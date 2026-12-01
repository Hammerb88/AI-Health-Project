"""Which combination therapies to pursue, given a tumor's mutations (XGBoost, 5-fold CV).

Question: for a patient starting first-line therapy, does adding a companion drug
(the "combination") help more or less depending on which mutations the tumor has?

Design (observational, so read results as hypotheses, not treatment advice):

* Patients: pre-treatment samples only (label_A == 0), so the mutations were present
  when the treatment was chosen. Metastatic-setting starts only (adjuvant_start == 0).
* Comparisons (anchor class vs anchor + companion started within 30 days):
    breast   : endocrine therapy  vs  endocrine + CDK4/6 inhibitor
    prostate : ADT                vs  ADT + AR-pathway inhibitor
    crc      : FOLFOX/CAPOX       vs  + anti-VEGF (bevacizumab)
    crc      : FOLFOX/CAPOX       vs  + irinotecan (FOLFOXIRI)
    nsclc    : EGFR TKI           vs  TKI + chemotherapy or anti-VEGF (small; exploratory)
* Outcome: durable benefit = 1 if the patient stayed on the first treatment episode for
  >= 365 days (breast, prostate, NSCLC), or for CRC, did not start a new line
  (irinotecan / anti-EGFR / anti-VEGF not part of the starting regimen) within 365 days.
  Patients censored before 365 days without an event are dropped.
* Model: S-learner. One XGBoost classifier per comparison predicts durable benefit from
  mutations + clinical covariates + a `combo` flag. Stratified 5-fold CV (stratified on
  outcome x arm), repeated 5 times. Each held-out patient is scored twice, with combo=1
  and combo=0; the difference is that patient's estimated benefit from the combination
  (CATE, in percentage points of durable-benefit probability).
* Per-mutation summary: mean CATE in mutated vs wild-type patients, a bootstrap 95% CI
  on that difference, the raw (unadjusted) durable-benefit rates by arm in each group,
  and a logistic-regression interaction test (combo x mutation, adjusted for covariates)
  as an independent check of the XGBoost signal.
* Policy check: patients whose actual treatment matched the model's recommendation vs
  those who did not, with inverse-propensity weighting (cross-fitted propensity model).

Run from data/:  python combo_therapy_xgb.py
Outputs: derived/models/combo/*.parquet|csv, reports/models/combo/*.csv|png|md
(<comparison>_shap.png: out-of-fold SHAP beeswarm per comparison)
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

DATA = Path(__file__).resolve().parent
DERIVED = DATA / "derived"
OUT = DERIVED / "models" / "combo"
REP = DATA / "reports" / "models" / "combo"

N_FOLDS = 5
N_REPEATS = 5
HORIZON = 365          # days defining "durable benefit"
MIN_MUT = 15           # minimum mutated patients for a feature to be summarized
MIN_MUT_PER_ARM = 5    # ...and at least this many mutated patients in each arm
N_BOOT = 1000
SEED = 2026

XGB_PARAMS = dict(n_estimators=300, learning_rate=0.03, max_depth=3, min_child_weight=5,
                  subsample=0.8, colsample_bytree=0.6, reg_lambda=5.0,
                  eval_metric="logloss", tree_method="hist", n_jobs=2)

ALT_SUFFIXES = ("_mut", "_amp", "_del", "_sv")
VARIANT_FEATURES = ["EGFR_T790M", "EGFR_sensitizing", "ESR1_LBD", "ESR1_fusion",
                    "AR_LBD", "BRAF_V600E", "KRAS_any"]
NUM_COVARS = ["age_at_collection", "tmb_log1p", "FGA", "n_mutations_oncogenic_log1p",
              "log_patient_id", "FACETS_PURITY"]
CAT_COVARS = ["stage_at_dx", "subclass", "sample_type", "biopsy_organ_coarse", "panel_version"]
LR_COVARS = ["age_at_collection", "log_patient_id", "stage4"]   # for the interaction check

COMPARISONS = {
    "breast_cdk46": dict(cohort="breast", label="Endocrine + CDK4/6i vs endocrine",
                         combo=lambda d: d.companion_cdk46.fillna(False).astype(bool),
                         exclude=lambda d: d.cc.apply(lambda l: bool(l & {"taxane", "anthracycline", "other_chemo", "platinum"}))),
    "prostate_ari": dict(cohort="prostate", label="ADT + AR-pathway inhibitor vs ADT",
                         combo=lambda d: d.cc.apply(lambda l: "ar_inhibitor" in l),
                         exclude=lambda d: d.cc.apply(lambda l: bool(l & {"taxane", "platinum", "other_chemo"}))),
    "crc_antivegf": dict(cohort="crc", label="FOLFOX/CAPOX + bevacizumab vs FOLFOX/CAPOX",
                         combo=lambda d: d.cc.apply(lambda l: "anti_vegf" in l),
                         exclude=lambda d: d.cc.apply(lambda l: bool(l & {"irinotecan", "anti_egfr_mab"}))),
    "crc_irinotecan": dict(cohort="crc", label="FOLFOXIRI vs FOLFOX/CAPOX",
                           combo=lambda d: d.cc.apply(lambda l: "irinotecan" in l),
                           exclude=lambda d: d.cc.apply(lambda l: bool(l & {"anti_vegf", "anti_egfr_mab"}))),
    "nsclc_chemo": dict(cohort="nsclc", label="EGFR TKI + chemo/anti-VEGF vs TKI (exploratory)",
                        combo=lambda d: d.cc.apply(lambda l: bool(l & {"platinum", "other_chemo", "taxane", "anti_vegf"})),
                        exclude=lambda d: pd.Series(False, index=d.index)),
}

CRC_NEXT_LINE = {"irinotecan": "irinotecan_first_day", "anti_egfr_mab": "anti_egfr_mab_first_day",
                 "anti_vegf": "anti_vegf_first_day"}


# --------------------------------------------------------------------------- data

def load_cohort(cohort: str) -> pd.DataFrame:
    m = pd.read_parquet(DERIVED / f"model_table_{cohort}.parquet")
    m = m[m.label_A == 0]
    e = pd.read_parquet(DERIVED / "exposure.parquet")
    e = e[e.cohort == cohort]
    e = e.drop(columns=[c for c in e.columns if c in m.columns and c != "PATIENT_ID"])
    d = m.merge(e, on="PATIENT_ID", how="inner", validate="one_to_one")
    d = d[d.adjuvant_start == 0].copy()
    d["cc"] = d.concurrent_classes.apply(lambda l: set(l) if l is not None else set())
    return d


def add_outcome(d: pd.DataFrame, cohort: str) -> pd.DataFrame:
    """durable = 1/0; NaN where censored before HORIZON with no event."""
    fu = d.followup_days.astype(float)
    if cohort == "crc":
        nxt = pd.Series(np.inf, index=d.index)
        for cls, col in CRC_NEXT_LINE.items():
            t = d[col] - d.class_start
            t = t.where((t > 30) & ~d.cc.apply(lambda l: cls in l))
            nxt = np.minimum(nxt, t.fillna(np.inf))
        y = pd.Series(np.nan, index=d.index)
        y[nxt <= HORIZON] = 0
        y[(nxt > HORIZON) & (fu >= HORIZON)] = 1
        d["time"] = np.minimum(nxt, fu)
    else:
        dur = (d.episode_stops.str[0] - d.episode_starts.str[0]).astype(float)
        stopped = (fu - (dur)) > 60            # off drug well before last contact
        y = pd.Series(np.nan, index=d.index)
        y[dur >= HORIZON] = 1
        y[(dur < HORIZON) & stopped] = 0
        d["time"] = dur
    d["durable"] = y
    return d


def feature_matrix(d: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    alt = [c for c in d.columns if c.endswith(ALT_SUFFIXES) and pd.api.types.is_numeric_dtype(d[c])]
    alt += [c for c in VARIANT_FEATURES if c in d.columns]
    prev = d[alt].mean()
    n_alt = d[alt].sum()
    alt = [c for c in alt if prev[c] >= 0.02 and n_alt[c] >= 10]
    X = d[alt + [c for c in NUM_COVARS if c in d.columns]].astype(float).copy()
    cats = [c for c in CAT_COVARS if c in d.columns and d[c].nunique() > 1]
    X = pd.concat([X, pd.get_dummies(d[cats].astype(str), prefix=cats, dtype=float)], axis=1)
    X.columns = [c.replace("[", "(").replace("]", ")").replace("<", "lt") for c in X.columns]
    return X, alt


# --------------------------------------------------------------------------- model

def fit_predict_cate(X: pd.DataFrame, t: np.ndarray, y: np.ndarray):
    """Repeated stratified 5-fold S-learner. Returns OOF p(y), OOF CATE, fold metrics, importances."""
    n = len(y)
    strat = y.astype(int) * 2 + t
    Xt = X.assign(combo=t.astype(float))
    oof_p = np.zeros((N_REPEATS, n))
    shap_oof = np.zeros((n, Xt.shape[1]))     # out-of-fold TreeSHAP, repeat 0
    cate = np.zeros((N_REPEATS, n))
    rows, imps = [], []
    pos = y.mean()
    for r in range(N_REPEATS):
        skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED + r)
        for k, (tr, te) in enumerate(skf.split(Xt, strat)):
            clf = xgb.XGBClassifier(**XGB_PARAMS, random_state=SEED + r,
                                    scale_pos_weight=1.0)
            clf.fit(Xt.iloc[tr], y[tr])
            p = clf.predict_proba(Xt.iloc[te])[:, 1]
            oof_p[r, te] = p
            p1 = clf.predict_proba(Xt.iloc[te].assign(combo=1.0))[:, 1]
            p0 = clf.predict_proba(Xt.iloc[te].assign(combo=0.0))[:, 1]
            cate[r, te] = p1 - p0
            auc = roc_auc_score(y[te], p) if len(np.unique(y[te])) == 2 else np.nan
            brier = np.mean((p - y[te]) ** 2)
            rows.append(dict(repeat=r, fold=k, n_test=len(te), auc=auc, brier=brier,
                             brier_null=np.mean((pos - y[te]) ** 2)))
            g = clf.get_booster().get_score(importance_type="total_gain")
            imps.append(pd.Series(g, name=f"r{r}f{k}"))
            if r == 0:
                shap_oof[te] = clf.get_booster().predict(
                    xgb.DMatrix(Xt.iloc[te]), pred_contribs=True)[:, :-1]
    imp = pd.concat(imps, axis=1).fillna(0).mean(axis=1)
    imp = (imp / imp.sum()).sort_values(ascending=False)
    shap_df = pd.DataFrame(shap_oof, columns=Xt.columns)
    return oof_p.mean(0), cate.mean(0), cate, pd.DataFrame(rows), imp, shap_df, Xt


def cross_fit_propensity(X: pd.DataFrame, t: np.ndarray) -> np.ndarray:
    ps = np.zeros(len(t))
    skf = StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED)
    Xs = (X - X.mean()) / X.std().replace(0, 1)
    Xs = Xs.fillna(0)
    for tr, te in skf.split(Xs, t):
        lr = LogisticRegression(C=0.1, max_iter=2000).fit(Xs.iloc[tr], t[tr])
        ps[te] = lr.predict_proba(Xs.iloc[te])[:, 1]
    return np.clip(ps, 0.05, 0.95)


def interaction_test(d: pd.DataFrame, feat: str, t: np.ndarray, y: np.ndarray):
    """Logistic regression y ~ combo * feat + covariates. Returns (OR, lo, hi, p) for the interaction."""
    Z = pd.DataFrame({"combo": t, "mut": d[feat].values})
    Z["combo_x_mut"] = Z.combo * Z.mut
    for c in LR_COVARS:
        Z[c] = d[c].values if c in d.columns else (d.stage_at_dx.values == "Stage 4").astype(float)
    Z = Z.astype(float)
    Z = (Z.fillna(Z.median()))
    try:
        res = sm.Logit(y, sm.add_constant(Z)).fit(disp=0, method="lbfgs", maxiter=500)
        b, se = res.params["combo_x_mut"], res.bse["combo_x_mut"]
        if not np.isfinite(se) or se > 10:
            return (np.nan,) * 4
        return np.exp(b), np.exp(b - 1.96 * se), np.exp(b + 1.96 * se), res.pvalues["combo_x_mut"]
    except Exception:
        return (np.nan,) * 4


def mutation_summary(d, X, alt, t, y, cate, rng):
    rows = []
    for f in alt:
        mut = d[f].fillna(0).values.astype(bool)
        known = d[f].notna().values
        n_m = int(mut.sum())
        if n_m < MIN_MUT or (mut & (t == 1)).sum() < MIN_MUT_PER_ARM or (mut & (t == 0)).sum() < MIN_MUT_PER_ARM:
            continue
        wt = known & ~mut
        c_m, c_w = cate[mut], cate[wt]
        boots = [rng.choice(c_m, len(c_m)).mean() - rng.choice(c_w, len(c_w)).mean() for _ in range(N_BOOT)]
        rate = lambda mask, arm: y[mask & (t == arm)].mean() if (mask & (t == arm)).any() else np.nan
        OR, lo, hi, p = interaction_test(d, f, t, y)
        rows.append(dict(
            feature=f, n_mutated=n_m, n_mut_combo=int((mut & (t == 1)).sum()),
            cate_mutated_pp=100 * c_m.mean(), cate_wildtype_pp=100 * c_w.mean(),
            diff_pp=100 * (c_m.mean() - c_w.mean()),
            diff_lo_pp=100 * np.percentile(boots, 2.5), diff_hi_pp=100 * np.percentile(boots, 97.5),
            pct_mutated_recommend_combo=100 * (c_m > 0).mean(),
            raw_rate_mut_combo=rate(mut, 1), raw_rate_mut_mono=rate(mut, 0),
            raw_rate_wt_combo=rate(wt, 1), raw_rate_wt_mono=rate(wt, 0),
            lr_interaction_OR=OR, lr_OR_lo=lo, lr_OR_hi=hi, lr_p=p))
    s = pd.DataFrame(rows)
    if s.empty:
        return s
    # Benjamini-Hochberg on the LR interaction p-values
    p = s.lr_p.fillna(1).values
    o = np.argsort(p)
    q = np.empty_like(p)
    q[o] = np.minimum.accumulate((p[o] * len(p) / (np.arange(len(p)) + 1))[::-1])[::-1]
    s["lr_q"] = np.minimum(q, 1)
    s["supported"] = (np.sign(s.diff_lo_pp) == np.sign(s.diff_hi_pp)) & (s.lr_p < 0.05) & \
                     (np.sign(np.log(s.lr_interaction_OR)) == np.sign(s.diff_pp))
    return s.sort_values("diff_pp", ascending=False)


def policy_value(t, y, cate, ps):
    """IPW estimate of the durable-benefit rate if everyone followed the model vs observed policies."""
    rec = (cate > 0).astype(int)
    w = np.where(t == 1, 1 / ps, 1 / (1 - ps))
    follow = rec == t
    v = lambda mask: np.sum(w[mask] * y[mask]) / np.sum(w[mask])
    return dict(pct_recommended_combo=100 * rec.mean(),
                ipw_rate_model_policy=v(follow),
                ipw_rate_all_combo=v(t == 1), ipw_rate_all_mono=v(t == 0),
                observed_rate=y.mean(),
                n_matched=int(follow.sum()))


# --------------------------------------------------------------------------- report

def plot_shap(name, label, shap_df, Xt, top=20):
    """Beeswarm of out-of-fold SHAP values (log-odds of durable benefit), top features by mean |SHAP|."""
    import shap
    plt.figure()
    shap.summary_plot(shap_df.values, Xt, max_display=top, show=False, plot_size=(9, 0.38 * top + 1.5))
    ax = plt.gca()
    ax.set_xlabel("SHAP value (impact on log-odds of durable benefit; out-of-fold)")
    ax.set_title(f"{label}\nSHAP, XGBoost (5-fold CV, held-out patients)", fontsize=11)
    plt.tight_layout()
    plt.savefig(REP / f"{name}_shap.png", dpi=130, bbox_inches="tight")
    plt.close("all")


def plot_comparison(name, label, summ, imp):
    fig, ax = plt.subplots(1, 2, figsize=(13, 6), gridspec_kw=dict(width_ratios=[1.3, 1]))
    top = pd.concat([summ.head(10), summ.tail(10)]).drop_duplicates("feature").sort_values("diff_pp")
    yy = np.arange(len(top))
    col = np.where(top.supported, np.where(top.diff_pp > 0, "#1b7f5b", "#b3412f"), "#8a8a8a")
    ax[0].errorbar(top.diff_pp, yy, xerr=[top.diff_pp - top.diff_lo_pp, top.diff_hi_pp - top.diff_pp],
                   fmt="none", ecolor="#bbbbbb", lw=1.2)
    ax[0].scatter(top.diff_pp, yy, c=col, s=36, zorder=3)
    ax[0].axvline(0, color="#444", lw=0.8)
    ax[0].set_yticks(yy, [f"{f}  (n={n})" for f, n in zip(top.feature, top.n_mutated)], fontsize=8)
    ax[0].set_xlabel("Extra benefit of combination in mutated vs wild-type\n(percentage points of P(durable), 95% bootstrap CI)")
    ax[0].set_title("Mutations that modify combination benefit\n(colored = also significant in adjusted LR interaction test)", fontsize=10)
    ti = imp.head(15)[::-1]
    ax[1].barh(ti.index, ti.values, color="#4a6fa5")
    ax[1].set_xlabel("Share of total gain")
    ax[1].set_title("XGBoost feature importance", fontsize=10)
    ax[1].tick_params(axis="y", labelsize=8)
    fig.suptitle(label, fontsize=12)
    fig.tight_layout()
    fig.savefig(REP / f"{name}.png", dpi=130)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    REP.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    cache, overview, all_summ, all_pat = {}, [], [], []
    for name, cfg in COMPARISONS.items():
        c = cfg["cohort"]
        if c not in cache:
            cache[c] = add_outcome(load_cohort(c), c)
        d = cache[c]
        d = d[~cfg["exclude"](d)]
        d = d[d.durable.notna()].reset_index(drop=True)
        t = cfg["combo"](d).astype(int).values
        y = d.durable.astype(int).values
        X, alt = feature_matrix(d)
        print(f"\n== {name}: n={len(d)}  combo={t.sum()}  mono={(1 - t).sum()}  "
              f"durable rate combo={y[t == 1].mean():.2f} mono={y[t == 0].mean():.2f}  features={X.shape[1]}")

        p, cate, cate_reps, folds, imp, shap_df, Xt = fit_predict_cate(X, t, y)
        plot_shap(name, cfg["label"], shap_df, Xt)
        shap_df.abs().mean().sort_values(ascending=False).rename("mean_abs_shap").to_csv(
            OUT / f"{name}_shap_mean_abs.csv")
        ps = cross_fit_propensity(X, t)
        summ = mutation_summary(d, X, alt, t, y, cate, rng)
        pol = policy_value(t, y, cate, ps)
        cate_rep_sd = cate_reps.std(0).mean()

        ov = dict(comparison=name, label=cfg["label"], n=len(d), n_combo=int(t.sum()),
                  n_mono=int((1 - t).sum()), rate_combo=y[t == 1].mean(), rate_mono=y[t == 0].mean(),
                  cv_auc_mean=folds.auc.mean(), cv_auc_sd=folds.auc.std(),
                  brier=folds.brier.mean(), brier_null=folds.brier_null.mean(),
                  propensity_auc=roc_auc_score(t, ps),
                  mean_cate_pp=100 * cate.mean(), cate_sd_pp=100 * cate.std(),
                  cate_seed_sd_pp=100 * cate_rep_sd,
                  combo_importance_rank=int(list(imp.index).index("combo")) + 1 if "combo" in imp.index else None,
                  n_features=X.shape[1], n_alt_features=len(alt), **pol)
        overview.append(ov)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in ov.items() if k not in ("label",)})

        folds.assign(comparison=name).to_csv(OUT / f"{name}_folds.csv", index=False)
        imp.rename("gain_share").to_csv(OUT / f"{name}_importance.csv")
        if not summ.empty:
            summ.insert(0, "comparison", name)
            summ.to_csv(REP / f"{name}_mutations.csv", index=False)
            all_summ.append(summ)
            plot_comparison(name, cfg["label"], summ, imp)
            print(summ[["feature", "n_mutated", "n_mut_combo", "diff_pp", "diff_lo_pp", "diff_hi_pp",
                        "lr_interaction_OR", "lr_p", "supported"]].head(8).round(3).to_string(index=False))
            print(summ[["feature", "n_mutated", "n_mut_combo", "diff_pp", "diff_lo_pp", "diff_hi_pp",
                        "lr_interaction_OR", "lr_p", "supported"]].tail(5).round(3).to_string(index=False))
        all_pat.append(pd.DataFrame(dict(comparison=name, PATIENT_ID=d.PATIENT_ID, SAMPLE_ID=d.SAMPLE_ID,
                                         combo_received=t, durable=y, p_durable_oof=p,
                                         cate_pp=100 * cate, propensity=ps,
                                         recommend_combo=(cate > 0).astype(int))))

    ov = pd.DataFrame(overview)
    ov.to_csv(REP / "overview.csv", index=False)
    pd.concat(all_pat).to_parquet(OUT / "patient_cate.parquet", index=False)
    summ = pd.concat(all_summ) if all_summ else pd.DataFrame()
    summ.to_csv(REP / "all_mutations.csv", index=False)
    write_readme(ov, summ)
    print(f"\nWrote {REP} and {OUT}")


def write_readme(ov: pd.DataFrame, summ: pd.DataFrame):
    f = lambda v, n=2: "" if pd.isna(v) else f"{v:.{n}f}"
    L = ["# Combination therapy by mutation (XGBoost S-learner, 5-fold CV x 5 repeats)", "",
         "Produced by `data/combo_therapy_xgb.py`. Observational data: estimates are adjusted for the "
         "covariates in the model but not randomized, so treat them as hypotheses.", "",
         "Durable benefit = on first treatment episode >= 365 days (breast, prostate, NSCLC) or no new line "
         "within 365 days (CRC). Pre-treatment samples, metastatic-setting starts only.", "",
         "## Overview", "",
         "| Comparison | n (combo / mono) | Durable rate combo / mono | CV AUC | Mean CATE (pp) | Propensity AUC | IPW rate: model policy / all combo / all mono |",
         "|---|---|---|---|---|---|---|"]
    for r in ov.itertuples():
        L.append(f"| {r.label} | {r.n} ({r.n_combo} / {r.n_mono}) | {f(r.rate_combo)} / {f(r.rate_mono)} | "
                 f"{f(r.cv_auc_mean)} ± {f(r.cv_auc_sd)} | {f(r.mean_cate_pp, 1)} | {f(r.propensity_auc)} | "
                 f"{f(r.ipw_rate_model_policy)} / {f(r.ipw_rate_all_combo)} / {f(r.ipw_rate_all_mono)} |")
    L += ["", "## Mutations where both the XGBoost CATE and the adjusted interaction test agree", "",
          "`diff_pp`: extra benefit (percentage points) of the combination in mutated vs wild-type patients.", ""]
    if not summ.empty and summ.supported.any():
        s = summ[summ.supported].sort_values(["comparison", "diff_pp"], ascending=[True, False])
        L += ["| Comparison | Feature | n mutated (on combo) | diff_pp [95% CI] | LR interaction OR [95% CI] | p | q (BH) |",
              "|---|---|---|---|---|---|---|"]
        for r in s.itertuples():
            L.append(f"| {r.comparison} | {r.feature} | {r.n_mutated} ({r.n_mut_combo}) | {f(r.diff_pp, 1)} "
                     f"[{f(r.diff_lo_pp, 1)}, {f(r.diff_hi_pp, 1)}] | {f(r.lr_interaction_OR)} "
                     f"[{f(r.lr_OR_lo)}, {f(r.lr_OR_hi)}] | {f(r.lr_p, 3)} | {f(r.lr_q, 3)} |")
    else:
        L.append("None.")
    L += ["", "Per-comparison detail: `<comparison>_mutations.csv`, `<comparison>.png`, and "
          "`<comparison>_shap.png` (out-of-fold SHAP beeswarm). "
          "Per-patient estimates: `derived/models/combo/patient_cate.parquet`."]
    (REP / "README.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

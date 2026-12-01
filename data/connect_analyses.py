"""Connect Target A (what therapy selects for) to the combination-therapy model (who benefits).

Hypothesis chain (modeling_plan.md, I13): an alteration that Target A finds enriched AFTER a drug,
when present BEFORE treatment, should predict shorter durable benefit from that drug alone; if the
companion drug targets that escape route, it should predict more benefit from the combination.

Hypothesis set, fixed by rule before looking at the combination results (per cohort, from Target A):
  alteration features that are robust in the relaxed-tier SHAP ranking (selected model), OR have a
  strict-tier Firth adjusted q < 0.25 with SHAP agreement "Confirmed" or "Directional";
  minus features flagged site-confounded. Pooled-cohort results are not used (the combination
  comparisons are per cohort).

Tests: for each comparison, the combination model's adjusted interaction test (combo x mutation,
`lr_p` in all_mutations.csv) for the hypothesis features only, Holm-corrected within the comparison.
Alterations that Target A groups as one correlated cluster (phi > 0.7, e.g. the 11q13 amplicon or
identical ESR1 columns) are tested once, through the member with the most mutated patients, so the
same signal is not counted several times.
Features too rare before treatment to be tested are listed, not dropped silently (e.g. ESR1, T790M).

Inputs (run these first):
  python train_models.py ... && python explain.py && python confirm_strict.py   (Target A)
  python combo_therapy_xgb.py                                                    (combination model)
Outputs: reports/models/connect/{hypothesis_tests.csv, untestable.csv, selection_vs_benefit.png, README.md}

Run from data/:  python connect_analyses.py
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import combo_therapy_xgb as CB
import m3_common as M
import viz

MD = M.MODELS_DIR
OUT = M.REPORT_DIR / "connect"
Q_HYP = 0.25           # Firth adjusted q threshold for entering the hypothesis set
ALPHA = 0.05           # Holm family-wise level within each comparison
SHORT = {"breast_cdk46": "Breast: endocrine + CDK4/6i", "prostate_ari": "Prostate: ADT + AR-pathway inhibitor",
         "crc_antivegf": "CRC: FOLFOX/CAPOX + bevacizumab", "crc_irinotecan": "CRC: FOLFOXIRI vs FOLFOX/CAPOX",
         "nsclc_chemo": "NSCLC: TKI + chemo/anti-VEGF"}


def hypothesis_set() -> pd.DataFrame:
    fi = pd.read_csv(MD / "firth_strict.csv")
    fi = fi[fi.cohort.isin(M.CONTROL_COHORTS)]
    keep = (fi.robust == True) | ((fi.q_adj < Q_HYP) & fi.agreement.isin(["Confirmed", "Directional"]))  # noqa: E712
    h = fi[keep & (fi.site_confounded != True)].copy()  # noqa: E712
    h["reason"] = np.where(h.robust == True, "robust SHAP", f"Firth q < {Q_HYP}")  # noqa: E712
    rk = pd.read_csv(MD / "shap_ranking.csv")
    cl = rk[rk.selected & (rk.block == "X")].set_index(["cohort", "feature"]).cluster
    h["cluster"] = [cl.get((c, f)) for c, f in zip(h.cohort, h.feature)]
    return h[["cohort", "feature", "cluster", "log_or_adj", "ci_low_adj", "ci_high_adj", "q_adj", "or_adj",
              "n_altered_pre", "n_altered_post", "robust", "agreement", "reason"]]


def holm(p: pd.Series) -> pd.Series:
    p = p.astype(float)
    o = p.sort_values()
    m = len(o)
    adj = (o * (m - np.arange(m))).cummax().clip(upper=1)
    return adj.reindex(p.index)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    combo = pd.read_csv(CB.REP / "all_mutations.csv")
    hyp = hypothesis_set()
    tests, untestable = [], []
    for name, cfg in CB.COMPARISONS.items():
        h = hyp[hyp.cohort == cfg["cohort"]]
        cm = combo[combo.comparison == name].set_index("feature")
        t = h[h.feature.isin(cm.index)].copy()
        untestable += [{"comparison": name, "cohort": cfg["cohort"], "feature": f,
                        "n_altered_pre_target_A": n,
                        "why": "too few mutated patients in this comparison (pre-treatment) to test"}
                       for f, n in zip(h.feature[~h.feature.isin(cm.index)], h.n_altered_pre[~h.feature.isin(cm.index)])]
        if t.empty:
            continue
        cols = ["n_mutated", "n_mut_combo", "diff_pp", "diff_lo_pp", "diff_hi_pp", "raw_rate_mut_mono",
                "raw_rate_wt_mono", "raw_rate_mut_combo", "raw_rate_wt_combo", "lr_interaction_OR", "lr_OR_lo",
                "lr_OR_hi", "lr_p"]
        t = t.join(cm[cols], on="feature")
        # One test per correlated cluster: keep the member with the most mutated patients.
        t["group"] = [f"c{int(k)}" if pd.notna(k) else f for k, f in zip(t.cluster, t.feature)]
        members = t.groupby("group").feature.apply(lambda x: ", ".join(sorted(x)))
        t = t.sort_values("n_mutated", ascending=False).drop_duplicates("group")
        t["cluster_members"] = t.group.map(members)
        t["label_feature"] = [f if "," not in m else f"{f} (+{m.count(',')} linked)"
                              for f, m in zip(t.feature, t.cluster_members)]
        t.insert(0, "comparison", name)
        t.insert(1, "label", SHORT.get(name, cfg["label"]))
        # Prediction 1: enriched after the anchor drug -> lower durable benefit on the anchor alone (raw)
        t["mono_durable_diff_pp"] = 100 * (t.raw_rate_mut_mono - t.raw_rate_wt_mono)
        t["p_holm"] = holm(t.lr_p.fillna(1.0))
        t["interaction_significant"] = t.p_holm < ALPHA
        t["direction"] = np.where(t.log_or_adj > 0, "enriched after anchor", "depleted after anchor")
        tests.append(t)
    res = pd.concat(tests, ignore_index=True) if tests else pd.DataFrame()
    un = pd.DataFrame(untestable)
    res.to_csv(OUT / "hypothesis_tests.csv", index=False)
    un.to_csv(OUT / "untestable.csv", index=False)
    if not res.empty:
        plot(res)
    readme(hyp, res, un)
    print(f"{len(hyp)} hypothesis features, {len(res)} tests across {res.comparison.nunique() if len(res) else 0} "
          f"comparisons, {int(res.interaction_significant.sum()) if len(res) else 0} Holm-significant; "
          f"{len(un)} untestable. Wrote {OUT}")


def plot(res: pd.DataFrame) -> None:
    viz.apply_theme()
    comps = list(dict.fromkeys(res.comparison))
    fig, ax = plt.subplots(2, len(comps), figsize=(3.9 * len(comps), 7.4), squeeze=False)
    for i, c in enumerate(comps):
        g = res[res.comparison == c]
        for r, (ycol, lo, hi, ylab) in enumerate([
                ("mono_durable_diff_pp", None, None, "Durable on anchor alone,\nmutated − wild-type (pp, raw)"),
                ("diff_pp", "diff_lo_pp", "diff_hi_pp", "Extra benefit of combination,\nmutated − wild-type (pp)")]):
            a = ax[r, i]
            gs = g.sort_values(ycol)
            for _, x in gs.iterrows():
                col = viz.CAT[1] if (r == 1 and x.interaction_significant) else viz.CAT[0]
                a.errorbar(x.log_or_adj, x[ycol],
                           xerr=[[x.log_or_adj - x.ci_low_adj], [x.ci_high_adj - x.log_or_adj]],
                           yerr=None if lo is None else [[x[ycol] - x[lo]], [x[hi] - x[ycol]]],
                           fmt="o", ms=7, color=col, ecolor=viz.GRID, elinewidth=2, capsize=0,
                           mec=viz.SURFACE, mew=1.5, zorder=3)
            # Labels: spread vertically so none overlap; a thin leader line joins a moved label to its point.
            lo_y, hi_y = a.get_ylim()
            gap = 0.075 * (hi_y - lo_y)
            ys = list(gs[ycol])
            for k in range(1, len(ys)):
                ys[k] = max(ys[k], ys[k - 1] + gap)
            dx = 0.04 * np.ptp(a.get_xlim())
            for (_, x), ly in zip(gs.iterrows(), ys):
                a.annotate(x.label_feature, (x.log_or_adj, x[ycol]), xytext=(x.log_or_adj + dx, ly),
                           textcoords="data", fontsize=8, color=viz.INK_2, va="center",
                           arrowprops=dict(arrowstyle="-", color=viz.AXIS, lw=0.8) if ly != x[ycol] else None)
            a.axhline(0, color=viz.AXIS, lw=1)
            a.axvline(0, color=viz.AXIS, lw=1)
            viz.finish(a, title=g.label.iloc[0] if r == 0 else None,
                       xlabel="Target A: log OR, post vs pre (strict Firth)" if r == 1 else None,
                       ylabel=ylab if i == 0 else None)
    ax[1, 0].scatter([], [], color=viz.CAT[1], label="interaction Holm p < 0.05")
    ax[1, 0].scatter([], [], color=viz.CAT[0], label="not significant")
    ax[1, 0].legend(loc="best", fontsize=8)
    fig.suptitle("Selection vs benefit: alterations Target A links to therapy, tested in the combination model",
                 x=0.01, ha="left", fontsize=11, color=viz.INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT / "selection_vs_benefit.png", dpi=150)
    plt.close(fig)


def readme(hyp: pd.DataFrame, res: pd.DataFrame, un: pd.DataFrame) -> None:
    f = lambda v, n=2: "" if pd.isna(v) else f"{v:.{n}f}"
    L = ["# Connecting Target A to the combination-therapy model", "",
         "_Generated by `data/connect_analyses.py`. Observational: hypotheses, not treatment advice._", "",
         "Hypothesis set (fixed by rule before the combination results were read): per cohort, alterations "
         f"that are robust in the Target A SHAP ranking or have strict-tier Firth q < {Q_HYP} with SHAP agreement, "
         "excluding site-confounded features.", "",
         "Top row of the figure: raw durable-benefit rate on the anchor drug alone, mutated minus wild-type "
         "(prediction: alterations enriched after the drug go with less durable benefit). Bottom row: the "
         "combination model's extra benefit of the combination in mutated vs wild-type patients, with the "
         "adjusted interaction test Holm-corrected within each comparison.", "",
         "![Selection vs benefit](selection_vs_benefit.png)", "", "## Tests", ""]
    if res.empty:
        L.append("No hypothesis feature was common enough before treatment to test.")
    else:
        L += ["| Comparison | Feature (linked alterations tested once) | Target A OR (q) | n mutated (on combo) | Anchor-alone durable diff (pp) | "
              "Combination extra benefit, pp [95% CI] | Interaction OR | Holm p |", "|---|---|---|---|---|---|---|---|"]
        for r in res.itertuples():
            L.append(f"| {r.comparison} | {r.cluster_members} | {f(r.or_adj)} ({f(r.q_adj, 3)}) | {r.n_mutated} ({r.n_mut_combo}) | "
                     f"{f(r.mono_durable_diff_pp, 1)} | {f(r.diff_pp, 1)} [{f(r.diff_lo_pp, 1)}, {f(r.diff_hi_pp, 1)}] | "
                     f"{f(r.lr_interaction_OR)} | {f(r.p_holm, 3)} |")
    L += ["", "## Not testable (too rare before treatment)", ""]
    L += [f"- {r.comparison}: {r.feature}" for r in un.itertuples()] if len(un) else ["None."]
    (OUT / "README.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

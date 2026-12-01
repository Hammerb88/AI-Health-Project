# Combination therapy by mutation (XGBoost S-learner, 5-fold CV x 5 repeats)

Produced by `data/combo_therapy_xgb.py`. Observational data: estimates are adjusted for the covariates in the model but not randomized, so treat them as hypotheses.

Durable benefit = on first treatment episode >= 365 days (breast, prostate, NSCLC) or no new line within 365 days (CRC). Pre-treatment samples, metastatic-setting starts only.

## Overview

| Comparison | n (combo / mono) | Durable rate combo / mono | CV AUC | Mean CATE (pp) | Propensity AUC | IPW rate: model policy / all combo / all mono |
|---|---|---|---|---|---|---|
| Endocrine + CDK4/6i vs endocrine | 614 (242 / 372) | 0.81 / 0.53 | 0.78 ± 0.04 | 24.1 | 0.79 | 0.84 / 0.84 / 0.54 |
| ADT + AR-pathway inhibitor vs ADT | 687 (188 / 499) | 0.63 / 0.44 | 0.63 ± 0.04 | 7.4 | 0.73 | 0.56 / 0.56 / 0.46 |
| FOLFOX/CAPOX + bevacizumab vs FOLFOX/CAPOX | 988 (74 / 914) | 0.54 / 0.43 | 0.63 ± 0.03 | 5.6 | 0.59 | 0.57 / 0.57 / 0.43 |
| FOLFOXIRI vs FOLFOX/CAPOX | 966 (52 / 914) | 0.56 / 0.43 | 0.62 ± 0.04 | 5.9 | 0.63 | 0.51 / 0.51 / 0.43 |
| EGFR TKI + chemo/anti-VEGF vs TKI (exploratory) | 387 (38 / 349) | 0.68 / 0.76 | 0.71 ± 0.06 | 0.0 | 0.47 | 0.76 / 0.72 / 0.76 |

## Mutations where both the XGBoost CATE and the adjusted interaction test agree

`diff_pp`: extra benefit (percentage points) of the combination in mutated vs wild-type patients.

| Comparison | Feature | n mutated (on combo) | diff_pp [95% CI] | LR interaction OR [95% CI] | p | q (BH) |
|---|---|---|---|---|---|---|
| breast_cdk46 | TP53_mut | 127 (42) | -3.9 [-7.3, -0.6] | 0.30 [0.12, 0.77] | 0.013 | 0.223 |
| prostate_ari | FOXA1_mut | 86 (21) | -1.4 [-2.1, -0.6] | 0.32 [0.11, 0.95] | 0.039 | 0.852 |

Per-comparison detail: `<comparison>_mutations.csv`, `<comparison>.png`, and `<comparison>_shap.png` (out-of-fold SHAP beeswarm). Per-patient estimates: `derived/models/combo/patient_cate.parquet`.

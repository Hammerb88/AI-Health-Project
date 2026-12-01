# Running the modeling analysis

This runs three analyses and builds their reports:

- **Target A** classifies samples as collected before or after treatment, and finds which
  alterations drive that.
- **Target B** predicts how long a post-treatment sample's patient was on the drug.
- **The connection** tests whether alterations that Target A links to a drug also predict who
  benefits from adding a second drug, using the combination-therapy model.

Design decisions and every change since the original plan are in `../modeling_plan.md`
(Section 11.1, notes I1 to I13).

## 1. Setup (once)

You need Python 3.11 or newer.

```bash
python -m pip install "pandas>=2.2" numpy pyarrow scipy scikit-learn xgboost shap statsmodels joblib matplotlib pyyaml
```

You do **not** need the raw cBioPortal data. Every script reads the prepared tables in
`data/derived/`, which are in the repository.

Run every command below from the `data/` folder:

```bash
cd data
```

## 2. Optional: check that everything works first (about 2 hours)

Before a long run, you can do a trial run. It uses one repeat instead of five or twenty, and
writes to separate folders, so it never touches real results. Most of its time is one repeat of
Phase 1. To check only Target B, run just `python train_models.py targetB finalize` with these
settings, which takes about 5 minutes. In PowerShell:

```powershell
$env:M3_REPEATS = "1"; $env:M3_MODELS_DIR = "derived/models_trial"; $env:M3_REPORT_DIR = "reports/models_trial"
python train_models.py all
python explain.py; python confirm_strict.py; python report_models.py
Remove-Item Env:M3_REPEATS, Env:M3_MODELS_DIR, Env:M3_REPORT_DIR
```

In Git Bash, put the three settings in front of each command instead, for example
`M3_REPEATS=1 M3_MODELS_DIR=derived/models_trial M3_REPORT_DIR=reports/models_trial python train_models.py all`.

If this finishes without errors, delete the two `_trial` folders and do the real run. Trial-run
numbers are not meaningful, because one repeat is too few.

## 3. Target A (about 11 hours)

```bash
python train_models.py all --skip targetB
python explain.py
python confirm_strict.py
python report_models.py
```

Each command needs the one before it to have finished. Training is the slow part; the last
three commands take minutes. Results: `reports/models/README.md`, with figures M1 to M12 and
tables MT1 to MT7.

## 4. Target B (about 20 minutes)

Target B can run before or after Target A, or on a different computer. Running it adds one
figure and one table to the Target A report.

```bash
python train_models.py targetB finalize
python report_models.py
```

If Target B runs on another computer, copy back every file in `derived/models/` and
`derived/models/shap/` whose name starts with `targetB`, plus `selection_targetB.csv`, then run
`python train_models.py finalize` and `python report_models.py` on the computer that has the
Target A results.

## 5. The connection (minutes, after Target A)

```bash
python combo_therapy_xgb.py        # combination-therapy model; skip if its results are current
python connect_analyses.py
```

Results: `reports/models/connect/README.md` and the figure `selection_vs_benefit.png`. The
combination model does not depend on Target A, so it can run at any time. The connection script
needs both.

## 6. If a run stops

Every finished training job is saved as it completes, and every finished long stage is
recorded. **Rerun exactly the same command.** Finished stages are skipped, and the interrupted
stage picks up its saved jobs. Nothing is lost except the jobs that were running at that moment.

- To redo a stage that already finished, add `--force`.
- Saved work is tied to the current settings. If someone changes the covariates in
  `m3_common.py`, old saved work is ignored rather than mixed in.
- Training uses 8 CPU cores and makes the computer slow. Add `--jobs 4` to leave room.
- To keep a log, add `> derived/logs/run.txt 2>&1` to the end of a command. Please do this
  for long runs, so that any error message is saved.

## 7. Where the results go

| Folder | Contents |
|---|---|
| `reports/models/` | Target A and B report: README, figures, tables |
| `reports/models/connect/` | Connection report and figure |
| `reports/models/combo/` | Combination-therapy model report |
| `derived/models/` | Intermediate results: predictions, metrics, SHAP values, Firth estimates |
| `derived/models_archive/` | Earlier results, kept locally only (not on GitHub) |

## 8. If something fails

- **A line starting with `AssertionError`.** A built-in data check failed, and the message names
  the check. Do not skip it, because the results would not be valid.
- **`report_models.py` refuses to run.** The control check in `explain.py` failed, so the figures
  would be misleading. Look at `derived/models/control_gate.csv`.
- **`FileNotFoundError` in `explain.py`, `confirm_strict.py`, `report_models.py` or
  `connect_analyses.py`.** A step before it has not finished. Run the steps in order.
- **`ModuleNotFoundError`.** A package is missing. Rerun the install command in section 1.
- **Anything else.** Save the full error message (the log file from section 6) and share it.

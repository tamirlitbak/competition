# Netflix rating competition

Predict each user's rating of *Miss Congeniality*. Lower RMSE is better. See
[COMPETITION.md](COMPETITION.md), [EDA_SUMMARY.md](reports/EDA_SUMMARY.md), and
[BLENDING_RESULTS.md](reports/BLENDING_RESULTS.md) for the task, data findings, and latest results.

All analysis summaries are collected in [reports/](reports/README.md).

## Current step: Ridge / XGBoost OOF blending diagnostics

Phase 4A is committed. Step 1 compares fixed averages of the existing ten-fold
Ridge and retuned original-99 XGBoost predictions. No estimator is trained and
no test data or submissions are used. The five XGBoost weights are 0, 0.25,
0.50, 0.75 and 1. Selecting a minimum from these OOF scores is exploratory;
it is not an independently evaluated weight-learning procedure.

Read [BLENDING_RESULTS.md](reports/BLENDING_RESULTS.md) and
[05_Ridge_XGBoost_Blending.ipynb](notebooks/05_Ridge_XGBoost_Blending.ipynb).
Refresh only the report:

```bash
PYTHONPATH=src .venv/bin/python -m competition.report_blending
```

To create new derived experiments without fitting any models:

```bash
PYTHONPATH=src .venv/bin/python -m competition.blending --config configs/oof_blending.json
```

Only the three interior weights create new run IDs; endpoints reuse the parents.
The fixed manifest is `outputs/experiments/oof_blending_round.json`. Parent hashes,
weights, code/environment, fold scores and OOF values use the existing tracking
system. The existing `competition.train --reproduce ID` command replays a blend
from its archived code and frozen parent files, without refitting either parent.
Temporal feature design is the next separately authorized step.

## Phase 4A: user feature engineering

The competition objective is test RMSE below 0.74. Local OOF scores guide development;
no test predictions or submissions are produced in this phase. The original Phase 3
baseline is reused, and a newly retuned original-ratings control separates changes
in tuning from changes in representation. A prespecified full factorial comparison
adds rating statistics (A), activity/missingness (B), and relative ratings (C),
retaining the 99 original inputs in every configuration. See
[USER_FEATURE_RESULTS.md](reports/USER_FEATURE_RESULTS.md) and the executed
[feature-engineering notebook](notebooks/04_User_Feature_Engineering.ipynb).

Run the complete eight-experiment round explicitly:

```bash
PYTHONPATH=src .venv/bin/python -m competition.train --config configs/user_features.json
```

Use `--model xgb_user_a` (or another configured key) for one new experiment. Every
new configuration receives its own nested Optuna TPE search: all trials score all
three inner folds; 48 trials can extend to 80 using a prespecified inner-only rule.
Six independent outer-fold processes each run sequential, seeded studies and
single-thread XGBoost fits. Deterministic row-local feature calculations use only
that user's predictors, preserve NaNs and never read the target or test data.
No data-learned transformation is fitted before CV.

A complete round writes `user_features_round.json` plus an immutable round manifest.
The convenience pointer contains the eight new runs; the report prepends the saved
Phase 3 XGBoost ID from the recorded configuration. Historical pointers remain intact.
Refresh the report without retraining:

```bash
PYTHONPATH=src .venv/bin/python -m competition.report_user_features
```

Completed outer folds are checkpointed under each run's `folds/` directory. If the
process has stopped before completion, resume the SAME run with its archived source:

```bash
PYTHONPATH=src .venv/bin/python -m competition.train --resume INCOMPLETE_EXPERIMENT_ID
```

Resume verifies saved configuration, environment, raw inputs, source and checkpoint
hashes. It skips completed outer folds; an unfinished inner study is repeated.
Do not resume a still-running process. Completed experiments should be reported or
replayed, never resumed. A successful resumed individual run does not recreate the
full-round pointer automatically. Full `--reproduce ID` replay repeats all original
searches in an isolated output directory, verifies raw/clipped OOF agreement, and
registers a new ID. Source snapshots include uncommitted modeling code.


Selected-parameter refit verification can be run without repeating hyperparameter searches:

```bash
PYTHONPATH=src .venv/bin/python -m competition.verification
```

This extracts each run's exact source, refits its ten outer models with saved selected
settings, and checks every raw/clipped OOF prediction against the saved values.
Successful checks are reused only while input/artifact fingerprints remain unchanged.
Per-run and round verification files record the scope. This does not replace full
`--reproduce` search replay; the report distinguishes these checks explicitly.

## Phase 3: XGBoost and 10-fold validation

From Phase 3 onward, new model comparisons use
`KFold(n_splits=10, shuffle=True, random_state=42)`. Historical five-fold results,
fold files, and the baseline notebook remain available under their original IDs.
Never compare different CV protocols as though they used identical validation sets.

Run the current Ridge/XGBoost round from the project root:

```bash
PYTHONPATH=src .venv/bin/python -m competition.train --config configs/xgboost_baseline.json
```

The default training configuration is now `configs/xgboost_baseline.json`.
Use `--model ridge_99` or `--model xgboost_99` to run only one model. Every invocation
creates a new experiment ID; do not restart an already running training process.
An experiment marked `running` may still be active; confirm the process state before
retrying. This runner writes its completed experiment artifacts after all outer folds.

Ridge keeps the original mean-imputation, missingness-indicator, scaling pipeline
and five-fold inner alpha search. XGBoost uses exactly 99 original rating columns,
with zero converted to NaN and native missing-value routing. It adds no indicators,
user summaries, dates, genres, or other engineered predictors.

The XGBoost search is prespecified in the configuration and source snapshot:

1. Evaluate four anchors (depths 1, 2, 3, 5) and 24 seeded random candidates on
   the first of three inner folds. Continuous regularization/learning-rate ranges
   use log-uniform draws; row/column sampling uses uniform draws.
2. Complete the other two inner folds for the six strongest screening candidates.
   Select by mean clipped RMSE across those same three folds. Screening is a
   computational compromise: it can discard a candidate that would win full CV.
3. Use clipped RMSE for inner early stopping (patience 80). Start with a cap of
   1,800 rounds and double a reached cap up to 7,200; raise an error if that cap
   is also exhausted. Record all extensions and best tree counts.
4. Refit on all 9,000 outer training users using the selected parameters and the
   median of their three best tree counts. The refit has no evaluation set or
   early stopping. Predict the untouched 1,000 outer validation users.

The same seed-42 candidate list is considered separately in each outer training
sample. XGBoost uses CPU histogram trees and one worker for reproducibility.
Inner early-stopping scores are selection diagnostics; the outer OOF results
estimate the entire procedure's performance. The median tree-count transfer is
an explicit practical rule, not a tuned choice based on outer results.

Refresh the new report, then open the new notebook with the project interpreter:

```bash
PYTHONPATH=src .venv/bin/python -m competition.report_xgboost
```

See `reports/XGBOOST_RESULTS.md` and `notebooks/03_XGBoost_Baseline.ipynb`. Both load the
same fixed `outputs/experiments/xgboost_round.json` manifest. The historical
`baseline_round.json` is unchanged. Reports contain the full ten-fold comparison,
actual per-fold parameters, clipping effects, and OOF error analysis.

The central ledger retains its original rows and adds columns for folds 6-10;
these cells are empty for five-fold experiments. The exact pre-expansion CSV is
backed up as `experiment_log_before_10fold.csv`. Each run's `cv_settings` and
`cv_id` identify its protocol. XGBoost run folders add `xgboost_search.csv`,
`inner_folds.csv`, and the actual refit parameters in `hyperparameters.json` and
`fold_metrics.csv`. All historical run folders remain unchanged.

The existing `--reproduce EXPERIMENT_ID` command runs archived code in an isolated
output directory, verifies raw and clipped OOF agreement, then appends the result
to the current ledger. This allows old five-fold code to retain its original schema
while the central ledger evolves. Only dependency versions recorded by that run
are required to match; a newly installed unrelated package does not invalidate it.
A replay repeats the original search and can take as long as the original run.

## Setup in PyCharm

Open this existing project and select `.venv/bin/python` as its interpreter.
The project requires Python 3.10 or later. From the repository root:

```bash
.venv/bin/python -m pip install -e '.[dev,eda]'
.venv/bin/python -m pytest -q
```

Keep the supplied files unchanged in `data/raw/`. Commands below explicitly set
`PYTHONPATH=src` so they also work when an IDE or macOS skips an editable-install
path file. Notebook setup adds that same relative source directory automatically.

## Run and reproduce experiments

Run all four baselines (this performs the full CV and nested Ridge search):

```bash
PYTHONPATH=src .venv/bin/python -m competition.train --config configs/baselines.json
```

Run just one configured model:

```bash
PYTHONPATH=src .venv/bin/python -m competition.train --model ridge_99
```

Read `outputs/experiments/experiment_log.csv`, choose an `experiment_id`, and replay it:

```bash
PYTHONPATH=src .venv/bin/python -m competition.train --reproduce EXPERIMENT_ID
```

Replace `EXPERIMENT_ID` with the saved ID. Replay verifies the training-file hashes,
Python and numerical-package versions, and the archived configuration/source checksums.
It then runs the **archived code**, not whichever source version is currently open.
Raw and clipped OOF predictions must match the original within `1e-12` numerical
tolerance. A successful replay receives a new ID and links back through
`reproduction_of`; the original run remains intact. Small platform/BLAS differences
can prevent numerical agreement even with matching package versions; platform and
thread-library metadata are saved for diagnosis.

If the environment changed, recreate the recorded Python version and install the
run's `requirements_lock.txt` in an isolated environment. Install the project with
`--no-deps` after restoring the lock. `environment_freeze.txt` records the original
full environment, while the portable lock excludes the old editable-project path.
Original competition files remain local and must be supplied separately on another
computer. A source snapshot is not a data backup.

Refresh the human-readable report from saved results, without retraining:

```bash
PYTHONPATH=src .venv/bin/python -m competition.report
```

Then open and run `notebooks/02_Baseline_Models.ipynb` from the project root or
`notebooks/`. It reads saved artifacts and performs no fitting. Both the report and
notebook use `outputs/experiments/baseline_round.json` to choose the same four runs.
A new complete baseline round updates this convenience pointer but also saves an
immutable `round_<first-experiment-id>.json`. To report an older/custom comparison:

```bash
PYTHONPATH=src .venv/bin/python -m competition.report --experiments ID_1 ID_2 ID_3 ID_4
```

The notebook's result-loading cell can likewise provide an explicit list of IDs.
Replays and individual-model runs do not replace the baseline-round pointer.

## Historical Phase 2 statistical protocol

- Outer validation: `KFold(n_splits=5, shuffle=True, random_state=42)`. The saved
  assignment is shared by all models: 8,000 training and 2,000 validation users per fold.
- `row_id` is zero-based; `source_row` is the one-based line in the original training
  files. These are positional labels, not observed user IDs, and never become features.
- Ratings of zero become `NaN` before selection. Marker conversion learns no
  parameters. All learned preprocessing stays inside the fitted pipeline.
- Dummy predicts the outer training target mean. Linear-14 uses the complete first
  14 ratings. Linear-99 and Ridge-99 use mean imputation, missingness indicators,
  and standardization, fitted only to their training rows. These runs have 99 rating
  columns plus 85 missingness indicators. Scaling does not change the unpenalized
  linear model's fitted prediction space; it makes the Ridge penalty comparable
  across columns, including the flags. Intercepts are unpenalized.
- Ridge uses five inner shuffled seed-42 folds within each outer training set.
  Start with 11 alpha values from `1e-4` through `1e6`, extend the search if the
  best candidate is a boundary, then refine between its neighboring candidates.
  All stages use the same inner folds. A numerical guard at `1e-12`/`1e12` raises
  an explicit error if an optimum still cannot be bracketed; it never silently
  accepts that boundary. Inner fold assignments and every candidate score are saved.
- Both inner selection and outer evaluation use predictions clipped to `[1,5]`.
  Values remain continuous; no integer rounding. Raw predictions and raw scores
  are retained. The future submission writer applies the same clipping rule.
- Mean CV RMSE averages fold RMSEs; its SD uses `ddof=1`. Overall OOF RMSE is
  calculated from all 10,000 held-out predictions. Training RMSE is the mean of
  the five **in-sample outer-training** RMSEs, not a full-data fitted-model score.
  Search-result SD uses scikit-learn's `ddof=0` convention.
- The instructor's `0.7769` was measured on the hidden competition test set and
  is not directly comparable to CV. Earlier target-aware EDA informed hypotheses;
  nested CV controls alpha selection, not all prior exploratory choices.

No test-set predictions, fitted full-data model, or submission are created in this
stage. The five selected Ridge alphas evaluate a tuning procedure; a later final
fit should repeat the inner search on all training users.

## Saved artifacts and extending the workflow

`outputs/experiments/experiment_log.csv` is the central, append-only ledger of
completed runs. Each unique run folder contains:

- `config.json`, `hyperparameters.json`, and `metadata.json`: model choices,
  package/platform details, input hashes, source hash, Git commit and dirty status.
- `source_snapshot.zip`, `working_tree.patch`, and environment files: actual
  reproducible code, including uncommitted changes. Git HEAD alone is insufficient.
- `outer_folds.csv`, `fold_metrics.csv`, `metrics.json`, and
  `oof_predictions.csv`: original row positions, targets, raw/bounded predictions,
  per-fold and aggregate errors, and missing counts for error analysis.
- For Ridge, `inner_folds.csv` and `ridge_search.csv`: original-row inner validation
  assignments, all candidate losses, search stages, and selected alpha per outer fold.

Shared folds also live in `data/processed/`, identified by settings and ordered-input
hashes. Existing folds are checked against the prescribed KFold before reuse.
Failed runs keep diagnostic folders marked `failed` but do not enter the completed
ledger. An interrupted process may leave a `running` folder. A ledger lock fails
explicitly on simultaneous writers; it never replaces history. After a hard process
interruption, inspect any `.experiment_log.lock` before removing a stale lock.

To add a future experiment, copy/edit the JSON configuration and use `--config`.
Reuse the existing model types where possible; for a new estimator, add a small
branch in `build_pipeline` and keep evaluation/tracking in the shared runner.
New parameter searches must remain inside the outer training fold. Feature
definitions belong in `features.py`; record the chosen feature group and
preprocessing in each configuration. The reporting notebook is a view of results,
not a separate experimental implementation.

Raw data, processed folds, run folders, virtual environments, and IDE settings
are ignored by Git as before. **Back up local experiment artifacts separately**:
pushing source code alone does not transfer the ledger, OOF files, or replay archives.
The executed notebook and `reports/BASELINE_RESULTS.md` provide reviewable result summaries;
report image links point to generated local artifacts.

## Project structure

- `src/competition/data.py`: numeric file reading and missing markers.
- `src/competition/features.py`: fixed predictor selection in movie order.
- `src/competition/validation.py`: clipping, metrics, and persisted folds.
- `src/competition/train.py`: pipelines, nested tuning, experiment and replay commands.
- `src/competition/tracking.py`: run folders, source snapshots, and CSV ledger.
- `src/competition/report.py`: shared saved-result analysis for notebook and Markdown.
- `src/competition/xgb_tuning.py`: native-missing XGBoost search and outer-training refit.
- `src/competition/report_xgboost.py`: Phase 3 analysis using the shared report functions.
- `src/competition/predict.py`: future bounded submission export, unused in this round.
- `reports/`: EDA and modeling summaries, with an index in `reports/README.md`.
- `configs/`: readable experiment settings.
- `notebooks/`: EDA and baseline learning notebooks.
- `tests/`: synthetic checks of leakage, alignment, scoring, tracking, and replay guards.

# Netflix rating competition

Predict each user's rating of *Miss Congeniality*. Lower RMSE is better. See
[COMPETITION.md](COMPETITION.md), [EDA_SUMMARY.md](reports/EDA_SUMMARY.md), and
[COLLABORATIVE_FILTERING_RESULTS.md](reports/COLLABORATIVE_FILTERING_RESULTS.md) for the task, data findings and first submitted ensemble.

Open the [submission index](outputs/submissions/README.md) to find **Ensemble 1** (collaborative filtering) and **Ensemble 2** (session kernels and proxy films), their prediction filenames, experiment IDs, and course scores.

All analysis summaries are collected in [reports/](reports/README.md).

## Collaborative filtering and local submission

The [Ensemble 1 report](reports/COLLABORATIVE_FILTERING_RESULTS.md) and [executed notebook](notebooks/11_Collaborative_Filtering.ipynb) compare movie factors, temporal neighborhoods, ordinal models, masked multi-task learning and boosted models. The nested ensemble reuses the existing ten outer folds and frozen parent predictions. Install the optional research dependencies with `.venv/bin/python -m pip install -e '.[recommender]'`.

```bash
PYTHONPATH=src .venv/bin/python -m competition.train --config configs/research_ensemble.json
PYTHONPATH=src .venv/bin/python -m competition.research_ensemble --export ENSEMBLE_ID
PYTHONPATH=src .venv/bin/python -m competition.report_research
```

Submission files are local, versioned by experiment ID and intended for manual upload. See [configs/README.md](configs/README.md) for all candidate training configurations.

## Full nested XGBoost 115 study

The selected representation is fixed at 99 original ratings + 10 user-A summaries +
6 local temporal rating summaries. All ten existing seed-42 outer folds are assessed.
Three inner folds select parameters and early stopping. Optuna starts with 60 trials
per outer fold and extends in blocks of 20 under a fixed inner-only improvement rule,
up to 120. Two workers run independent outer folds; each study is sequential.

```bash
PYTHONPATH=src .venv/bin/python -m competition.train --config configs/xgb_115_nested.json
PYTHONPATH=src .venv/bin/python -m competition.report_xgb115
```

The existing `--resume EXPERIMENT_ID` command now restores the study, sampler RNG and
completed inner evaluations as well as completed outer folds. Binary checkpoints
are atomically written with checksums and bind to exact ordered training inputs and
settings. Only load checkpoints created by this project in the recorded environment.
`--reproduce EXPERIMENT_ID` remains a new full archived search, not a results viewer.

The report [XGB_115_RESULTS.md](reports/XGB_115_RESULTS.md) and executed notebook
[10_XGBoost_115_Nested_CV.ipynb](notebooks/10_XGBoost_115_Nested_CV.ipynb) compare full
OOF predictions with existing Ridge, original-99 XGBoost and previous/fixed new blends.
The new blend pointer is separate from the historical blending round. No test inputs,
all-data final fit or submission is produced.

## Focused XGBoost feature-combination decision

Ten prespecified representations compare original ratings, user A and local temporal
rating/activity/calendar groups on outer folds 2, 5 and 8 from the existing ten-fold
partition. Each fit uses three inner folds and the same 18 candidates. This is a
feature-selection study covering 3,000 unique validation users, not final training
or a complete ten-fold estimate. No test files are read. Two independent workers
and candidate/fold checkpoints avoid repeating completed work after interruption.

```bash
PYTHONPATH=src .venv/bin/python -m competition.train --config configs/feature_decision.json
PYTHONPATH=src .venv/bin/python -m competition.report_feature_decision
```

Run one configured representation with `--model MODEL_KEY`. Resume an incomplete
experiment through `competition.train --resume EXPERIMENT_ID`, which uses archived
source and candidate/fold checkpoints. Replay a completed representation with
`--reproduce EXPERIMENT_ID`. Both actions retain the existing ledger/history.
The report [XGB_FEATURE_COMPARISON.md](reports/XGB_FEATURE_COMPARISON.md) and notebook
[09_XGB_Feature_Comparison.ipynb](notebooks/09_XGB_Feature_Comparison.ipynb) read saved
results. They report partial nested CV explicitly; full OOF fields remain blank.
The project owner chooses the next final-training feature set after reviewing them.

## Combined user and temporal pilot

The new 115-column representation combines all 99 original movie ratings, the existing
10 user group-A summaries and 6 local temporal rating summaries. It reuses exactly
the saved temporal pilot's development/confirmation users, three inner folds and
12 candidates. Frozen control and temporal-only results are reused, never refitted.
Comparison guards reject changed reference artifacts, inputs, partitions or search
settings before fitting. The new configuration has a 15-minute training budget;
the initial run was also bounded by an external 900-second process timeout.

```bash
PYTHONPATH=src .venv/bin/python -m competition.train --config configs/combined_user_time_pilot.json
PYTHONPATH=src .venv/bin/python -m competition.report_combined_pilot
```

The first command creates one new pilot experiment. Report another completed run
with `--experiment EXPERIMENT_ID`. The saved-result report and executed notebook are
[COMBINED_USER_TEMPORAL_RESULTS.md](reports/COMBINED_USER_TEMPORAL_RESULTS.md) and
[08_Combined_User_Temporal_Pilot.ipynb](notebooks/08_Combined_User_Temporal_Pilot.ipynb).
Replay uses the existing `competition.train --reproduce EXPERIMENT_ID` mechanism;
retain the two frozen reference run folders alongside the new source/config archive.
This reused confirmation set supports exploratory comparison, not full OOF inference.
No test loading, full ten-fold run or automatic next stage occurs.

## Step 3: bounded temporal-feature pilot

Step 3 connects the temporal groups to the existing feature selector, training
loader, XGBoost inner fitter and experiment tracker. It isolates outer fold 1,
uses only the other 9,000 training users, and splits those into 7,200 development
and 1,800 confirmation users. Inner tuning uses three folds on development only.
The control and each temporal group receive identical splits/candidates. No test
inputs are loaded. Read [TEMPORAL_PILOT_RESULTS.md](reports/TEMPORAL_PILOT_RESULTS.md)
and [07_Temporal_Feature_Pilot.ipynb](notebooks/07_Temporal_Feature_Pilot.ipynb).

```bash
PYTHONPATH=src .venv/bin/python -m competition.train --config configs/temporal_pilot.json
PYTHONPATH=src .venv/bin/python -m competition.report_temporal_pilot
```

The first command creates a new pilot round; the second only reports saved results.
A measured fit selects a shared 4/8/12-candidate prefix based on runtime, not score.
The initial run has a 30-minute external hard timeout; the permanent runner also
checks its deadline between fits. Resolved candidates are archived for replay with
`competition.train --reproduce ID`. No full ten-fold round starts automatically.

Pilot rows have type `xgboost_pilot` and a separate CV protocol ID. External-fold
and OOF score fields stay blank. Explicit pilot metrics live in metrics.json and
the ledger's serialized pilot_metrics; the generated summary CSV displays them.
Do not compare pilot RMSE directly with full ten-fold OOF scores. Date hashes are
recorded for reproducibility while the original external fold identity is kept.
Temporal ten-fold training in a later stage should use a tuner that accepts added
columns (such as the existing Optuna tuner); the legacy Phase 3 tuner intentionally
accepts only the original 99 ratings.

## Step 2: temporal feature design and integrity

Step 2 defines 16 row-local temporal features in three groups: calendar (3),
activity relative to the supplied target date (7), and local rating summaries (6).
The original 99 rating columns are preserved. Definitions and constants are fixed
in `configs/temporal_features.json`; they have not been tuned using target ratings.
No models, target-rating analyses, CV scores or submission predictions are produced.
Test predictors are checked only for schema and transformation compatibility.

Read [TEMPORAL_FEATURE_DESIGN.md](reports/TEMPORAL_FEATURE_DESIGN.md) and
[06_Temporal_Feature_Design.ipynb](notebooks/06_Temporal_Feature_Design.ipynb).
Rebuild the target-free audit and summary without training:

```bash
PYTHONPATH=src .venv/bin/python -m competition.report_temporal
```

`src/competition/temporal_features.py` exposes the feature constructor and group
selector. Step 2 left the trainer unchanged; Step 3 now integrates this entry point through
the shared training-only feature loader. Preserve the existing ten-fold assignments when adding
those predictors and record date-input fingerprints separately from the fold ID.

## Step 1: Ridge / XGBoost OOF blending diagnostics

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
- `src/competition/temporal_pilot.py`: balanced internal tuning and confirmation under a time budget.
- `src/competition/report_temporal_pilot.py`: saved-pilot analysis and explicit evaluation scope.
- `src/competition/temporal_features.py`: row-local temporal groups and predictor-only input checks.
- `src/competition/report_temporal.py`: target-free temporal design audit and summary.
- `src/competition/feature_decision.py`: focused nested feature comparisons and subset checkpoints.
- `src/competition/report_feature_decision.py`: saved-result ranking and matched group additions.
- `src/competition/predict.py`: future bounded submission export, unused in this round.
- `reports/`: EDA and modeling summaries, with an index in `reports/README.md`.
- `configs/`: readable experiment settings.
- `notebooks/`: EDA and baseline learning notebooks.
- `tests/`: synthetic checks of leakage, alignment, scoring, tracking, and replay guards.

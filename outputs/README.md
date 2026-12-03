# Generated outputs

Use the [submission index](submissions/README.md) to find a submitted prediction file by ensemble number and trace it to its scored experiment.

- `experiments/experiment_log.csv`: completed runs, appended automatically.
- `experiments/<experiment_id>/`: exact configuration, source/environment records,
  fold scores, raw and clipped OOF predictions, and any inner-search results.
- `experiments/baseline_round.json`: selected baseline comparison; immutable round
  manifests preserve previous selections.
- `experiments/reports/`: tables and figures computed from saved runs.
- `submissions/<ensemble_id>/`: validated local test predictions, component forecasts and the export manifest.

Generated contents are local and Git-ignored. Back them up separately when moving
machines. Read the root README for the run, report, and archived-code replay commands.


Phase 4A adds `user_features_round.json`, ordered `feature_columns.json`,
`feature_gain.csv` (training total gain by fold), complete Optuna trial histories in
`xgboost_search.csv`, and hashed completed outer-fold checkpoints under each run's
`folds/` directory. The original ratings baseline remains an existing experiment;
the eight new procedures share the same external CV ID. Full tables and five figures
are generated under `experiments/reports/user_<round-hash>/`. These local artifacts
remain Git-ignored and require separate backup, including for interrupted-run resume.

Step 1 adds `oof_blending_round.json` and three derived fixed-weight experiments
of type `oof_blend`. Each stores source/environment, parent fingerprints, weights,
fold scores and row-aligned OOF. Training RMSE is empty because no estimator is
fitted. Reports live under `experiments/reports/blend_<comparison-hash>/`.
Endpoints reuse existing parent runs; archived blend replay creates a new ID and
checks OOF agreement without refitting parents. The minimum score is exploratory.

Step 2 writes only target-free audit artifacts under
`experiments/reports/temporal_design_<input-config-source-hash>/`: feature dictionary,
training summaries, schema checks, training temporal-feature CSV, input/source
fingerprints, environment and two figures. `source_index` in the CSV is bookkeeping,
not a feature. No test-feature CSV, model run, OOF, CV score or submission is created;
the central experiment ledger remains unchanged.

Step 3 adds `temporal_pilot_round.json` and four `xgboost_pilot` runs. These store
pilot_partitions.csv, inner_folds.csv, inner_search.csv, feature_columns.json,
hyperparameters.json and confirmation_predictions.csv, plus the usual source and
environment records. The predictions cover only the 1,800 internal confirmation
users, never the 1,000 unused outer users or 10,000 OOF users. External CV/OOF
columns remain blank in the central ledger; named pilot metrics are stored in
metrics.json and serialized pilot_metrics. Pilot report tables and figures live
under experiments/reports/temporal_pilot_<round-hash>/. Archived replay repeats one
entire pilot variant and receives a new experiment ID without replacing history.

## Combined user and temporal pilot

`experiments/combined_user_time_pilot_round.json` points to one new combined pilot
and two reused reference runs. The new run has the usual xgboost_pilot artifacts;
its 1,800 confirmation predictions are not OOF predictions. Full-CV score fields
remain blank. `reports/combined_pilot_*/` holds comparison, selected-parameter and
paired-error tables plus one figure. `combined_user_time_verification.json` records
checks and their scope. Preserve all three run folders for archive reproduction.

## Focused feature-combination comparison

`experiments/feature_decision_round.json` identifies ten completed feature-comparison
runs. Each is registered as xgboost_feature_decision and records a subset CV ID.
Only evaluated outer folds 2,5,8 and their mean/SD populate CV columns; full OOF
fields stay empty. `partial_validation_predictions.csv` has 3,000 unique original
rows, not a full 10,000-user OOF vector. Per-fold inner searches, checkpoints and
row assignments remain under each run's folds/ directory. Candidate checkpoints
allow unfinished searches to reuse completed candidate/fold evaluations.
`reports/feature_decision_*/` contains saved comparison/contrast/error tables and
a figure. `feature_decision_verification.json` records verification scope.

## Full XGBoost 115 run and fixed blends

`experiments/xgb_115_round.json` points to the new full ten-fold model. Each fold's
`optuna/search_state.bin` preserves completed trials, exact TPE sampler state and
inner history; `in_progress.bin` preserves completed inner evaluations for the
active trial. Checksummed atomic files detect corruption and different input rows
or settings. `progress.json` exposes current inner-only progress. Completed fold
checksums recursively include these files. Reproduce/resume uses the existing CLI.

`xgb_115_blending_round.json` identifies three derived fixed OOF blends and their
parent endpoints, preserving the old blending pointer. The new model has full
10,000-row OOF predictions; blends reuse bounded parent predictions without fitting.
`reports/xgb115_*/` contains comparisons, per-fold selected parameters, tuning effort,
errors and training gain importance. `xgb_115_verification.json` records actual
verification scope; a completed-study restore/refit is not a full search replay.

## Collaborative filtering and submission artifacts

`experiments/research_ensemble_round.json` identifies the Ensemble 1 round. The Ensemble 2 round is recorded in `experiments/occasion_portfolio_round.json`. The submission index pins the exact selected experiment from each round. Its run directory contains the original-order OOF predictions, per-fold weights, configurations, source snapshot and the internal calibration predictions with row IDs. A completed internal parent or fold can be resumed from its verified checkpoint.

`submissions/ENSEMBLE_ID/predictions.txt` contains one continuous rating per test row. Adjacent files preserve the component predictions, deployed weights, refit settings and checksums. A repeated export validates and reuses the existing file. The local export does not write to the course's Google Sheet.

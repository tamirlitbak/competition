# Generated outputs

- `experiments/experiment_log.csv`: completed runs, appended automatically.
- `experiments/<experiment_id>/`: exact configuration, source/environment records,
  fold scores, raw and clipped OOF predictions, and any inner-search results.
- `experiments/baseline_round.json`: selected baseline comparison; immutable round
  manifests preserve previous selections.
- `experiments/reports/`: tables and figures computed from saved runs.
- `submissions/`: reserved for a future submission stage; no predictions are
  generated there by baseline training or reporting.

Generated contents are local and Git-ignored. Back them up separately when moving
machines. Read the root README for the run, report, and archived-code replay commands.


Phase 4A adds `user_features_round.json`, ordered `feature_columns.json`,
`feature_gain.csv` (training total gain by fold), complete Optuna trial histories in
`xgboost_search.csv`, and hashed completed outer-fold checkpoints under each run's
`folds/` directory. The original ratings baseline remains an existing experiment;
the eight new procedures share the same external CV ID. Full tables and five figures
are generated under `experiments/reports/user_<round-hash>/`. These local artifacts
remain Git-ignored and require separate backup, including for interrupted-run resume.

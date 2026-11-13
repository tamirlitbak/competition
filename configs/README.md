# Experiment configurations

`baselines.json` defines the shared outer/inner CV settings, Ridge search grid,
and four model specifications. The runner saves a complete single-model config
inside every new experiment folder. Historical configurations are not overwritten.

To change a future experimental choice, create a new JSON configuration here and
run `PYTHONPATH=src .venv/bin/python -m competition.train --config configs/NAME.json`
from the repository root. Do not edit archived run configurations. Use the replay
command in the root README to reproduce a historical experiment.

`features` selects `none`, `first_14`, or `all_99`. `preprocessing` selects `none`
or `mean_imputation_indicators_standard_scaling`. The configured `type` chooses
an estimator in `build_pipeline`. Defaults fixed in code (such as intercept and
Ridge solver) are also recorded in each run's hyperparameters and source snapshot.

## Phase 3

`xgboost_baseline.json` is the current default: shared ten-fold outer evaluation,
the existing five-fold inner Ridge search, and a three-fold XGBoost screening and
confirmation procedure. It writes `xgboost_round.json`; the older configuration
still explicitly reproduces Phase 2's five-fold procedure.

XGBoost uses `features=all_99` and `preprocessing=native_missing`. Search ranges,
seeds, finalist count, patience, and round-cap limits are recorded in
`xgboost_search`. The four fixed anchor candidates are defined in
`src/competition/xgb_tuning.py` and preserved in every source snapshot.


## Phase 4A

`user_features.json` specifies eight experiments: an equally retuned no-engineering
control, A, B, C, AB, AC, BC and ABC. The historical baseline ID is recorded under
`comparison_baseline`. Features `user_a` through `user_abc` append deterministic,
row-local summaries to the original ratings. A has ten rating summaries, B three
affine-equivalent activity representations, and C 198 centered rating columns.
Exact definitions are in `src/competition/user_features.py` and the results report.

`xgboost_search.method=optuna` selects the new tuner while the Phase 3 configuration
keeps its original implementation. Every trial scores all three inner folds. Search
ranges, TPE startup size, total/maximum trials, extension rule, early-stopping patience,
and tree caps are explicit. The extension trigger depends only on inner scores.
`outer_workers=6` parallelizes independent outer folds, not adaptive trials within
a shared study. Folds and study seeds remain fixed. Completed outer-fold checkpoints
support `--resume`; full archive replay remains available through `--reproduce`.

## Step 1: OOF blending

`oof_blending.json` freezes the existing ten-fold Ridge and retuned XGBoost parent
IDs and artifact hashes, plus the five fixed XGBoost weights. Run it through
`competition.blending`, not `competition.train --config`. No model is fitted.
The best observed weight remains exploratory. Full archived replay of one
registered interior blend uses `competition.train --reproduce ID`.

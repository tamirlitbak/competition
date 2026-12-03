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

## Step 2: temporal design

`temporal_features.json` fixes three groups and their definitions before any target
analysis: a +/-30-day inclusive window, a 90-day distance-weight half-life and at
least three ratings on each side for the before/after mean gap. Use
`competition.report_temporal`, not the training CLI. These are design hypotheses,
not optimized values. Test inputs receive compatibility checks only. Future CV
settings identify the existing splits; adding dates must not change fold identity.

## Step 3: bounded temporal pilot

`temporal_pilot.json` is dispatched by the existing training CLI through
`mode=temporal_pilot`. It freezes the outer isolation fold, development/confirmation
split, candidate generator, runtime-only workload adaptation, 30-minute deadline
and Step 2 feature definitions. Saved per-run configs contain resolved_candidates;
archive replay uses that exact list and does not choose workload from a new timing.
No confirmation or outer labels choose hyperparameters or early-stopping rounds.

## One combined user and temporal pilot

`combined_user_time_pilot.json` defines one 115-feature variant using existing user A
and local temporal ratings. It freezes all 12 candidate dictionaries from the prior
pilot and records the two reference IDs and artifact checksums. Exact search settings,
row partitions, training inputs and temporal definitions are validated before fitting.
Only its wall-time budget changes to 900 seconds. Original references are not rerun.
Run through `competition.train --config configs/combined_user_time_pilot.json`.

## Focused feature-combination decision

`feature_decision.json` freezes ten representations, outer folds [2,5,8], three
inner folds and 18 common candidates. This factorial comparison includes user A
present/absent and activity/calendar present/absent around local temporal ratings,
plus original-rating and user-A-only anchors. Each representation gets the same
search. No outer-score-based pruning or automatic full ten-fold run occurs.
Results use a distinct subset ID; full OOF fields stay blank. Two independent
workers are used, with candidate/outer-fold checkpoints and archived-source resume.

## Full nested XGBoost 115 study

`xgb_115_nested.json` fixes 115 predictors, ten outer/three inner folds, 18 enqueued
anchors and 24 startup trials, followed by TPE. Each outer study starts at 60 trials
and extends by 20 only if the latest block improves the previous best inner RMSE by
at least 0.0002; the guard is 120. Positive L1/gamma values are log-scaled, with a
separate exact-zero option. All selection and early stopping use clipped RMSE.
Persistent search records the study/sampler state, ordered-input/settings identity
and pending inner fits. Historical configurations retain their prior categorical
penalty behavior. The full-model config freezes reference IDs/hashes and five blend
weights before training. `xgb_115_blending.json`, created after the parent completes,
freezes its actual parent IDs/hashes and uses a separate round-manifest path.

## Collaborative filtering experiments

Each config uses the same persisted 10-fold split. Run one with `PYTHONPATH=src .venv/bin/python -m competition.train --config configs/NAME.json`. Optional PyTorch and CatBoost dependencies are listed under the `recommender` extra. The wrapper's `preprocessing: none` field means that the estimator performs its own training-only factor estimation, scaling or encoding.

| Config | What it estimates |
| --- | --- |
| `collaborative.json` | Static factor completion, target-day movie neighborhoods and a user-similarity kernel |
| `covariance_cf.json` | A covariance adjustment for movies rated together, plus chronology |
| `masked_cf.json`, `transfer_cf.json`, `attentive_cf.json` | Auxiliary masked ratings, frozen time-conditioned profiles, and ordinal attention |
| `ordinal_cf.json`, `threshold_cf.json` | Personal rating thresholds and shared exceedance logits |
| `neighbor_boost.json` | Direct boosted trees and cross-fitted collaborative residual correction |
| `multiview_cf.json` | Cross-fitted predictions from taste, movie selection, timing and rating-scale views |
| `session_mf.json` | Alternating regularized estimates of persistent user and user-day factors |
| `research_ensemble.json` | Frozen parents, internal weight calibration, fixed anchors and deployment |

The ensemble's `comparison_experiments` and `parent_hashes` pin the exact parents. Running an individual config creates new IDs without redirecting a historical ensemble.

## TabPFN-3.5-Fast on Apple Silicon

`tabpfn_35_fast.json` uses the same 115 predictors and saved ten folds as the full XGBoost 115 study. The local regressor averages four estimators, predicts the conditional mean and uses the competition's [1, 5] clipping rule. Install the optional `tabpfn` dependency in the project environment. The first download requires personal acceptance of the Prior Labs model license.

For the 16 GB M2 Air, use `tabpfn_35_fast_low_memory.json`. It uses all 9,000 training users, processes the network's temporary feature representations in blocks of up to 65,536 cells and one output group at a time, and keeps the standard MPS limit. The original configuration above is preserved for comparison. The block settings apply to the installed TabPFN 10.3.0 implementation.

Run the first saved outer fold (9,000 context users and 1,000 held-out users).

```sh
PYTHONPATH=src .venv/bin/python -m competition.train --config configs/tabpfn_35_fast_low_memory.json --pilot-only
```

In the printed experiment directory, `folds/fold_1/metrics.json` records fit time, prediction time, peak process RSS and sampled Metal allocations. Timings exclude the model download. The two memory measures can overlap. `pilot_comparison.csv` compares the same users with each submitted ensemble, both alone and with a prespecified 25% TabPFN blend. A single fold is a feasibility measurement. The historical ensemble predictions are reused exactly as saved.

To finish the other nine folds after reviewing resources, pass the pilot's experiment ID to `--resume`. The runner reuses the completed checkpoint and appends the result to the main ledger after all ten folds complete.

```sh
PYTHONPATH=src .venv/bin/python -m competition.train --resume EXPERIMENT_ID
```

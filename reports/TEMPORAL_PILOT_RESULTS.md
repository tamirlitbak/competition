# Step 3: Temporal feature pilot

Four controlled pilot variants inside one outer training sample. This report is generated from saved artifacts; it does not train models.

## Pilot results

| model_name | features | selected_inner_mean_rmse | selected_inner_std_rmse | pilot_confirmation_rmse | gain_vs_control | development_training_rmse | elapsed_seconds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Temporal pilot: Original 99 control | 99 | 0.762373 | 0.006305 | 0.754803 | 0.000000 | 0.728631 | 58.413471 |
| Temporal pilot: Calendar | 102 | 0.761501 | 0.005964 | 0.754470 | 0.000333 | 0.721697 | 63.267196 |
| Temporal pilot: Activity | 106 | 0.761717 | 0.007044 | 0.752260 | 0.002543 | 0.719150 | 67.453551 |
| Temporal pilot: Local ratings | 105 | 0.759049 | 0.009166 | 0.750815 | 0.003988 | 0.717091 | 73.524893 |

**Observed pilot:** control confirmation RMSE is 0.754803. The strongest temporal candidate is Temporal pilot: Local ratings, RMSE 0.750815, with signed gain +0.003988. Positive gains favor the candidate. All variants predict the same 1,800 confirmation users after parameters/tree counts have been selected on development data only.

**Decision:** Priority candidates for a later full nested ten-fold evaluation (up to two largest positive gains): Temporal pilot: Local ratings, Temporal pilot: Activity. Promotion is exploratory model-family selection, not proof of improvement. No combination or full external-CV run is started in this step.

![Confirmation comparison](../outputs/experiments/reports/temporal_pilot_64f52542815d/confirmation_comparison.png)

**Observed:** the control's development-training RMSE is 0.728631, giving a confirmation-minus-training gap of 0.026172. The strongest temporal candidate's gap is 0.033724. These compare different user sets; a gap alone does not prove harmful overfitting. Target-conditioned errors also depend on small cohort counts.

## Validation and budget

This is a limited pilot, not a ten-fold external evaluation. The persisted seed-42 ten-fold
assignment isolates outer fold 1 (1,000 users), which is never scored. Its other 9,000 users
are randomly split with seed 42 into 7,200 development and 1,800 confirmation users.
Three shuffled seed-42 inner folds on development data choose parameters and early-stopping
round counts. Every candidate is evaluated on all three inner folds. All variants use the
same splits, candidate list and original 99 ratings; each temporal group is appended alone.

A timed depth-3 fit on the widest input representation sets only a balanced workload budget.
Its result is reused as that candidate's first inner-fold result. Timing, not RMSE, chooses
between the prespecified 4/8/12-candidate prefixes. The resolved candidate list is archived
and full replay uses that exact list, without selecting workload again. Candidate generation
reuses the established fixed depth anchors (1,2,3,5) and seeded random search implementation.

The established clipped-RMSE inner fitter handles native NaNs and early stopping. The chosen
settings are refitted on all 7,200 development users, with the median of the three inner best
tree counts and no eval_set. Confirmation predictions are clipped to [1,5], never rounded.
No test inputs are loaded. Calendar, activity and local-rating definitions/constants remain
exactly those fixed in Step 2. No interactions between feature groups are tested here.


```json
{
  "benchmark_reused": true,
  "benchmark_seconds": 1.6189649999141693,
  "benchmark_variant": "temporal_pilot_activity",
  "candidates_per_variant": 12,
  "conservative_estimated_seconds": 932.5238399505615,
  "planned_inner_fits": 144
}
```

The completed round took 265.4 seconds including preparation and provenance recording. A 1,800-second external process timeout bounds the initial execution; the runner also checks its deadline between fits. No full ten-fold run follows automatically.

## Tuning

**Observed:** each variant evaluated 12 candidates on all three inner folds. The round records 144 candidate/fold evaluations. Inner minima are selected scores and use early stopping, so they are optimistic diagnostics. The confirmation set did not choose parameters, tree counts, window widths, half-lives or support thresholds.

| model_key | model_name | max_depth | learning_rate | n_estimators | min_child_weight | subsample | colsample_bytree | reg_lambda | reg_alpha | gamma |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| temporal_pilot_control | Temporal pilot: Original 99 control | 2 | 0.047833 | 313 | 8.896960 | 0.741926 | 0.759972 | 23.173467 | 0.000000 | 0.062289 |
| temporal_pilot_calendar | Temporal pilot: Calendar | 2 | 0.047833 | 383 | 8.896960 | 0.741926 | 0.759972 | 23.173467 | 0.000000 | 0.062289 |
| temporal_pilot_activity | Temporal pilot: Activity | 2 | 0.047833 | 413 | 8.896960 | 0.741926 | 0.759972 | 23.173467 | 0.000000 | 0.062289 |
| temporal_pilot_local_ratings | Temporal pilot: Local ratings | 2 | 0.047833 | 402 | 8.896960 | 0.741926 | 0.759972 | 23.173467 | 0.000000 | 0.062289 |

![Inner search](../outputs/experiments/reports/temporal_pilot_64f52542815d/inner_search.png)

## Target-group diagnostics on confirmation users

| target | temporal_pilot_control | temporal_pilot_calendar | temporal_pilot_activity | temporal_pilot_local_ratings | n_users |
| --- | --- | --- | --- | --- | --- |
| 1 | 1.978283 | 1.959013 | 1.965852 | 1.937486 | 35.000000 |
| 2 | 1.099996 | 1.104274 | 1.091956 | 1.098442 | 144.000000 |
| 3 | 0.602121 | 0.601242 | 0.598209 | 0.600924 | 621.000000 |
| 4 | 0.493930 | 0.494921 | 0.494668 | 0.489538 | 653.000000 |
| 5 | 0.974962 | 0.975565 | 0.974659 | 0.973468 | 347.000000 |

Target-conditioned errors describe remaining difficulties, not a permissible target-dependent weighting rule.

## Limitations and tracking

Confirmation scores are not comparable directly with earlier ten-fold OOF scores: user
sets, training sizes and tuning effort differ. The appropriate reference is the freshly
trained pilot control. Confirmation labels were excluded from tuning, but choosing a group
from their four scores still introduces model-selection optimism. This is one 1,800-user
confirmation sample. Earlier EDA and other experiments have exposed the data more broadly.
No full OOF RMSE, external-fold SD, significance claim or competition test score is reported.

The central ledger records these as xgboost_pilot under a separate pilot CV ID. Full external
fold/OOF score columns are intentionally blank. Pilot scores have explicit names in metrics.json
and the serialized pilot_metrics ledger field; the summary CSV and this report show them directly.
Source/configuration, four training-input fingerprints, feature columns, all candidates, inner
and confirmation row assignments, selected parameters and raw/clipped confirmation predictions
are saved in the existing experiment folders. Historical run folders and ledger rows are preserved.


## Next task

**Decision:** Priority candidates for a later full nested ten-fold evaluation (up to two largest positive gains): Temporal pilot: Local ratings, Temporal pilot: Activity. Promotion is exploratory model-family selection, not proof of improvement. No combination or full external-CV run is started in this step.

Full confirmation of a promoted configuration belongs to Step 4, using the same persisted outer assignments and fully internal tuning. Keep the pilot as exploratory evidence even if its ranking changes.

## Reproduce

| experiment_id | model_name |
| --- | --- |
| 20261114T082630429867Z_temporal_pilot_control_cc970dd2 | Temporal pilot: Original 99 control |
| 20261114T082728861267Z_temporal_pilot_calendar_8fb0950a | Temporal pilot: Calendar |
| 20261114T082832149334Z_temporal_pilot_activity_d640797f | Temporal pilot: Activity |
| 20261114T082939621777Z_temporal_pilot_local_ratings_5633a936 | Temporal pilot: Local ratings |

Create a new bounded pilot round from the repository root:
```bash
PYTHONPATH=src .venv/bin/python -m competition.train --config configs/temporal_pilot.json
```

Replay a single archived pilot variant, including its exact resolved search, development refit and confirmation predictions:
```bash
PYTHONPATH=src .venv/bin/python -m competition.train --reproduce EXPERIMENT_ID
```

Refresh this report without training:
```bash
PYTHONPATH=src .venv/bin/python -m competition.report_temporal_pilot
```

Fixed manifest: outputs/experiments/temporal_pilot_round.json. Full summary tables and figures: `outputs/experiments/reports/temporal_pilot_64f52542815d/`. See [07_Temporal_Feature_Pilot.ipynb](../notebooks/07_Temporal_Feature_Pilot.ipynb).

## Verification

Archived search/refit replay verified: True. Maximum confirmation prediction difference: 0. Scope and integrity checks are recorded in outputs/experiments/temporal_pilot_verification.json.

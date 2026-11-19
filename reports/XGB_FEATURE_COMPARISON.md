# Focused XGBoost feature-combination decision

## Purpose and interpretation

Compare existing feature groups before choosing the next full XGBoost training study.
This task does not fit a final full-data model, run full ten-fold assessment or make
competition predictions. L denotes the six local temporal rating summaries. User A
contains ten user rating summaries; Activity has seven temporal activity summaries;
Calendar has three supplied-target-date terms. Every variant retains all 99 ratings.

The measured leader is L + User A (115 predictors), with partial held-out RMSE 0.756628. The runner-up is L+Calendar + User A (0.757123); their gap is 0.000495. The previous 115-feature candidate remains the measured leader; none of the tested extensions improves its pooled score. These are candidates for the next full nested ten-fold study, not a definitive population ranking or a final fitted model.

## Prespecified comparison

Two anchors (99 ratings; ratings plus user A) accompany the complete 2 x 2 x 2 design
built around L: User A present/absent, Activity present/absent, Calendar present/absent.
This yields ten representations and avoids assuming the 115-feature candidate is best.
User B's three affine-equivalent activity counts and user C's 198 centered ratings were
excluded from this focused round based on their previous weak full-CV results. This is
not an exhaustive search over all possible features; no new feature definitions,
window widths, half-lives, thresholds, external metadata or genres are introduced.

The persisted KFold(10, shuffle=True, random_state=42) assignments are unchanged.
Outer folds 2, 5 and 8 were fixed before this round's results, giving 3,000 unique
held-out users per representation. Each outer fit uses its other 9,000 users. Three
shuffled seed-42 inner folds select from the same 18 fixed parameter dictionaries:
the previous 12 candidates plus six prespecified shallow regularization alternatives.
Every candidate is scored on all three inner folds. Each feature family selects its
own parameters. Inner-only early stopping selects tree counts; their median is used
for a refit on all outer training users, without eval_set. Outer labels do not choose
parameters, tree counts or feature definitions. No outer-score-based pruning is used.

Ratings of zero become NaN before row-local transformations. Valid derived zeros are
retained; XGBoost uses native missing routing without mean imputation or scaling.
All tuning, early stopping, training diagnostics and held-out metrics use predictions
clipped to [1,5], never rounded. Raw predictions are also archived. Test files are not
loaded. The original control is refitted because this evaluation/search differs from
prior pilot protocols, not because old successful runs are missing.

## Results

| model | features | fold_2_rmse | fold_5_rmse | fold_8_rmse | mean_cv_rmse | std_cv_rmse | partial_validation_rmse | gain_vs_115 | wins_vs_115 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L + User A | 115 | 0.760001 | 0.751028 | 0.758823 | 0.756617 | 0.004876 | 0.756628 | 0.000000 | 0 |
| L+Calendar + User A | 118 | 0.759197 | 0.752131 | 0.760017 | 0.757115 | 0.004336 | 0.757123 | -0.000495 | 1 |
| L+Activity + User A | 122 | 0.762413 | 0.751254 | 0.758469 | 0.757379 | 0.005659 | 0.757393 | -0.000765 | 1 |
| L+Activity+Calendar + User A | 125 | 0.759785 | 0.754042 | 0.761015 | 0.758281 | 0.003722 | 0.758287 | -0.001659 | 1 |
| L | 105 | 0.759794 | 0.752825 | 0.763094 | 0.758571 | 0.005242 | 0.758583 | -0.001955 | 1 |
| L+Activity+Calendar | 115 | 0.760916 | 0.754304 | 0.760848 | 0.758689 | 0.003798 | 0.758696 | -0.002068 | 0 |
| L+Activity | 112 | 0.758454 | 0.757316 | 0.760992 | 0.758921 | 0.001882 | 0.758922 | -0.002294 | 1 |
| L+Calendar | 108 | 0.761196 | 0.759523 | 0.760336 | 0.760352 | 0.000837 | 0.760352 | -0.003724 | 0 |
| User A | 109 | 0.760144 | 0.754691 | 0.768155 | 0.760997 | 0.006772 | 0.761017 | -0.004389 | 0 |
| Original 99 | 99 | 0.760851 | 0.756322 | 0.769221 | 0.762131 | 0.006544 | 0.762150 | -0.005522 | 0 |

The pooled partial RMSE uses all 3,000 held-out residuals. Mean and SD summarize only
these three folds (SD uses ddof=1). They are not full ten-fold results. Fold SD is not
a confidence interval, and the training sets overlap; no significance claim is made.

![Partial validation and fold consistency](../outputs/experiments/reports/feature_decision_1bb7ce44c2c6/comparison.png)

## Matched feature additions

| addition | context | partial_rmse_gain | folds_improved | smallest_fold_gain | largest_fold_gain |
| --- | --- | --- | --- | --- | --- |
| User A | l | 0.001955 | 2 | -0.000207 | 0.004270 |
| User A | l_activity | 0.001529 | 2 | -0.003960 | 0.006063 |
| User A | l_calendar | 0.003229 | 3 | 0.000319 | 0.007392 |
| User A | l_activity_calendar | 0.000409 | 2 | -0.000167 | 0.001131 |
| Activity | l | -0.000339 | 2 | -0.004491 | 0.002102 |
| Activity | l_calendar | 0.001656 | 2 | -0.000512 | 0.005219 |
| Calendar | l | -0.001769 | 1 | -0.006697 | 0.002758 |
| Calendar | l_activity | 0.000227 | 2 | -0.002462 | 0.003013 |
| Activity | l_a | -0.000765 | 1 | -0.002412 | 0.000354 |
| Activity | l_calendar_a | -0.001164 | 0 | -0.001911 | -0.000588 |
| Calendar | l_a | -0.000495 | 1 | -0.001194 | 0.000804 |
| Calendar | l_activity_a | -0.000894 | 1 | -0.002788 | 0.002628 |

Positive gain favors adding that group while holding other groups fixed. User A,
Activity and Calendar can have context-dependent value; the smallest pooled score
alone does not prove an addition is reliably useful. These compare full tuning
procedures, including different column-sampling opportunities, not causal effects.

## Inner selection and training diagnostics

| model | selected_inner_rmse | training_rmse |
| --- | --- | --- |
| Original 99 | 0.758985 | 0.722360 |
| User A | 0.759185 | 0.693864 |
| L | 0.756433 | 0.703506 |
| L + User A | 0.756194 | 0.668617 |
| L+Activity | 0.755712 | 0.695871 |
| L+Activity + User A | 0.755614 | 0.660104 |
| L+Calendar | 0.755968 | 0.692246 |
| L+Calendar + User A | 0.755570 | 0.697007 |
| L+Activity+Calendar | 0.755996 | 0.700541 |
| L+Activity+Calendar + User A | 0.755870 | 0.698984 |

Selected inner minima are optimistic tuning scores. Training errors are in-sample;
their gaps are descriptive and do not alone prove harmful overfitting.

## Errors by target rating

| target | L + User A | L+Calendar + User A | Original 99 | n_users |
| --- | --- | --- | --- | --- |
| 1 | 1.845996 | 1.835298 | 1.837421 | 63 |
| 2 | 1.142118 | 1.144382 | 1.157323 | 266 |
| 3 | 0.603185 | 0.605987 | 0.602300 | 1023 |
| 4 | 0.504725 | 0.505213 | 0.511149 | 1115 |
| 5 | 0.968111 | 0.967471 | 0.979351 | 533 |

The table shows the two measured leaders, the previous 115-feature representation and
the original control, deduplicated when these overlap. Extreme-rating cohort sizes
are shown. These are descriptive diagnostics, not target-dependent prediction rules.

## Selected parameters per outer fold

| model | fold | max_depth | learning_rate | n_estimators | min_child_weight | reg_lambda | reg_alpha | colsample_bytree |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Original 99 | 2 | 2 | 0.047833 | 306 | 8.896960 | 23.173467 | 0.000000 | 0.759972 |
| Original 99 | 5 | 3 | 0.030000 | 398 | 30.000000 | 50.000000 | 2.000000 | 0.900000 |
| Original 99 | 8 | 2 | 0.050000 | 509 | 30.000000 | 50.000000 | 0.500000 | 0.650000 |
| User A | 2 | 4 | 0.064417 | 142 | 18.562480 | 13.134523 | 0.006219 | 0.709245 |
| User A | 5 | 3 | 0.050000 | 262 | 10.000000 | 20.000000 | 0.500000 | 0.650000 |
| User A | 8 | 3 | 0.076798 | 202 | 14.277417 | 13.724053 | 0.055280 | 0.734359 |
| L | 2 | 3 | 0.030000 | 525 | 30.000000 | 50.000000 | 2.000000 | 0.900000 |
| L | 5 | 3 | 0.030000 | 520 | 30.000000 | 50.000000 | 2.000000 | 0.900000 |
| L | 8 | 2 | 0.050000 | 502 | 30.000000 | 50.000000 | 0.500000 | 0.650000 |
| L + User A | 2 | 3 | 0.030000 | 441 | 30.000000 | 50.000000 | 2.000000 | 0.900000 |
| L + User A | 5 | 5 | 0.050000 | 160 | 10.000000 | 10.000000 | 0.000000 | 0.800000 |
| L + User A | 8 | 3 | 0.030000 | 725 | 30.000000 | 50.000000 | 2.000000 | 0.900000 |
| L+Activity | 2 | 3 | 0.050000 | 320 | 10.000000 | 20.000000 | 0.500000 | 0.650000 |
| L+Activity | 5 | 3 | 0.076798 | 155 | 14.277417 | 13.724053 | 0.055280 | 0.734359 |
| L+Activity | 8 | 3 | 0.030000 | 504 | 30.000000 | 50.000000 | 2.000000 | 0.900000 |
| L+Activity + User A | 2 | 5 | 0.036124 | 321 | 26.578648 | 30.869124 | 0.054560 | 0.797748 |
| L+Activity + User A | 5 | 3 | 0.030000 | 601 | 30.000000 | 50.000000 | 2.000000 | 0.900000 |
| L+Activity + User A | 8 | 3 | 0.030000 | 656 | 30.000000 | 50.000000 | 2.000000 | 0.900000 |
| L+Calendar | 2 | 2 | 0.050000 | 451 | 30.000000 | 50.000000 | 0.500000 | 0.650000 |
| L+Calendar | 5 | 4 | 0.064417 | 229 | 18.562480 | 13.134523 | 0.006219 | 0.709245 |
| L+Calendar | 8 | 2 | 0.050000 | 501 | 30.000000 | 50.000000 | 0.500000 | 0.650000 |
| L+Calendar + User A | 2 | 3 | 0.030000 | 497 | 30.000000 | 50.000000 | 2.000000 | 0.900000 |
| L+Calendar + User A | 5 | 3 | 0.050000 | 354 | 10.000000 | 20.000000 | 0.500000 | 0.650000 |
| L+Calendar + User A | 8 | 2 | 0.050000 | 577 | 30.000000 | 50.000000 | 0.500000 | 0.650000 |
| L+Activity+Calendar | 2 | 3 | 0.030000 | 487 | 30.000000 | 50.000000 | 2.000000 | 0.900000 |
| L+Activity+Calendar | 5 | 3 | 0.050000 | 318 | 10.000000 | 20.000000 | 0.500000 | 0.650000 |
| L+Activity+Calendar | 8 | 2 | 0.047833 | 468 | 8.896960 | 23.173467 | 0.000000 | 0.759972 |
| L+Activity+Calendar + User A | 2 | 3 | 0.030000 | 500 | 30.000000 | 50.000000 | 2.000000 | 0.900000 |
| L+Activity+Calendar + User A | 5 | 2 | 0.050000 | 446 | 30.000000 | 50.000000 | 0.500000 | 0.650000 |
| L+Activity+Calendar + User A | 8 | 3 | 0.030000 | 648 | 30.000000 | 50.000000 | 2.000000 | 0.900000 |

Full parameter dictionaries and all 1,620 candidate/fold evaluations are archived.
The common list is a moderate feature-comparison search, not proof of maximal XGBoost
performance. Broader adaptive tuning belongs to the next approved training task.

## Decision limits and recommended next step

**Provisional recommendation:** prioritize L + User A (115 predictors;
archived family key `decision_l_a`)
for the next approved stronger-tuning/full-ten-fold study. It beats the original-rating
control in 3/3 folds and the runner-up in 2/3. The margin
over the runner-up is 0.000495;
this small difference is not proof of a definitive ranking. No final model is trained here.

Retain the leading representation and inspect its runner-up and paired fold differences
before choosing the final feature set with the project owner. If the margin is small
or reverses across folds, retain a short list rather than claiming a definitive winner.
The next task can apply stronger inner tuning and full ten-fold evaluation to the
chosen feature set. This report does not automatically start that task.

Feature-family selection on these outer results makes the winning score optimistic
for that selection. Earlier EDA, full-CV experiments and pilot comparisons already
used these labels more broadly; this is not a newly untouched validation sample.
The later ten-fold result will still reflect adaptive project choices. It should not
be described as perfectly unbiased. No hidden-test score below 0.74 has been observed.
Do not directly compare these partial-CV scores to previous full-OOF or single-pilot scores.

## Tracking, checkpoints and reproduction

| model | experiment_id |
| --- | --- |
| L + User A | 20261114T183546667750Z_decision_l_a_41abafd6 |
| L+Calendar + User A | 20261114T185744438619Z_decision_l_calendar_a_29b3f5ef |
| L+Activity + User A | 20261114T184621475252Z_decision_l_activity_a_fc97d59c |
| L+Activity+Calendar + User A | 20261114T190842851940Z_decision_l_activity_calendar_a_891cd8fa |
| L | 20261114T183403959866Z_decision_l_0aa7f378 |
| L+Activity+Calendar | 20261114T190144722844Z_decision_l_activity_calendar_62004c49 |
| L+Activity | 20261114T184315636295Z_decision_l_activity_1f7c3f0f |
| L+Calendar | 20261114T185233579954Z_decision_l_calendar_b5451e0f |
| User A | 20261114T182659668562Z_decision_user_a_4755c867 |
| Original 99 | 20261114T182659212340Z_decision_control_0cc60f59 |

The existing append-only ledger labels runs xgboost_feature_decision under a distinct
subset CV ID. Fold 2/5/8 values and their mean/SD are populated; other folds and full
OOF metric columns remain empty. partial_validation_predictions.csv holds the 3,000
rows. Source/config snapshots, environments, four training fingerprints, all original
outer assignments, inner training-only assignments, searches and selected parameters
are saved. Completed inner candidates and outer folds can be reused after interruption.

Run a new comparison round from the repository root:
```bash
PYTHONPATH=src .venv/bin/python -m competition.train --config configs/feature_decision.json
```
Run one configured family by adding --model MODEL_KEY. Resume an incomplete run with
its archived source, using --resume EXPERIMENT_ID. Replay a completed representation
with --reproduce EXPERIMENT_ID; replay creates a new registered experiment.

Refresh this report without training:
```bash
PYTHONPATH=src .venv/bin/python -m competition.report_feature_decision
```

Manifest: outputs/experiments/feature_decision_round.json. Verification scope is recorded
in outputs/experiments/feature_decision_verification.json. See the executed
[09_XGB_Feature_Comparison.ipynb](../notebooks/09_XGB_Feature_Comparison.ipynb).

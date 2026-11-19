# XGBoost 115: full nested ten-fold assessment

## Observed results

XGB 115 OOF RMSE is 0.753949, versus 0.757559 for the original-99 control: signed gain +0.003610. It wins in 8/10 matched folds. These compare complete feature+tuning procedures; tuning budgets differ.

The best measured member of the five fixed new-family weights is New blend: 75% XGB, OOF RMSE 0.752460. Selecting this minimum reuses OOF labels; it is exploratory, not an unbiased optimized-ensemble score.

| label | mean_cv_rmse | std_cv_rmse | overall_oof_rmse | training_rmse | training_gap |
| --- | --- | --- | --- | --- | --- |
| New blend: 75% XGB | 0.752282 | 0.017237 | 0.752460 |  |  |
| New blend: 50% XGB | 0.752814 | 0.016613 | 0.752979 |  |  |
| XGB 115 | 0.753756 | 0.018011 | 0.753949 | 0.646107 | 0.107649 |
| New blend: 25% XGB | 0.755348 | 0.016173 | 0.755504 |  |  |
| Previous 50/50 blend | 0.755776 | 0.015802 | 0.755925 |  |  |
| XGB 99 | 0.757405 | 0.016098 | 0.757559 | 0.685076 | 0.072329 |
| Ridge 99 | 0.759863 | 0.015950 | 0.760014 | 0.747165 | 0.012699 |

![Performance and paired folds](../outputs/experiments/reports/xgb115_f258c3f08e95/performance.png)

## Fixed representation and validation

The fixed 115 predictors are 99 original ratings, ten user-A rating summaries and six
local temporal rating summaries. The feature decision round chose this family; no
new features, genres, date windows or thresholds are introduced here. Zero original
ratings become NaN; valid engineered zeros remain numeric. All summaries are row-local,
label-free and reuse supplied training predictor dates. XGBoost handles NaNs natively.
No mean imputation, scaling or test predictors enter the procedure.

All ten persisted KFold(n_splits=10, shuffle=True, random_state=42) outer assignments
are retained. Within each outer sample of 9,000 users, three shuffled seed-42 folds
choose parameters and early stopping, using only those users. After selection, the
median of the three best tree counts is refitted on all 9,000 users without eval_set.
Every user has exactly one external OOF prediction in original order. Predictions
are continuous and clipped to [1,5] for tuning, early stopping and all reported errors;
raw predictions are retained for diagnostics. No all-10,000-user final fit, test
predictions or submission is created.

## Tuning procedure and results

The existing Optuna mechanism was extended with atomically saved study/sampler state
and in-progress inner fits. Eighteen fixed candidates from the feature comparison are
queued, followed by six random startup trials and TPE. The base is 60 trials per outer
fold. Additional blocks of 20 are requested only if the latest block improves the
previous inner best by at least 0.0002, up to a 120-trial guard. This is a practical
inner-search stopping rule, not a significance test. No external fold result changes
parameters, bounds, early stopping or the extension rule. Independent outer folds
use two workers; trials within a study and individual XGBoost fits are single-threaded.

The depth range is 1-6, learning rate 0.015-0.12, min_child_weight 1-128, subsample
0.65-1, colsample_bytree 0.55-1 and reg_lambda 0.05-500. L1 and gamma each allow exact
zero or log-scaled positive values (0.0001-20 and 0.0001-2 respectively). Initial tree
caps are 2,400 and extend up to 9,600 if needed for inner early stopping; patience is
100 rounds. Enabled/disabled penalty sampler fields never enter XGBoost parameters.

The inner studies used 860 trials and 2580 candidate/fold evaluations. Median inner improvement beyond the 18 anchors is 0.001829. 1/10 studies reached the 120-trial guard. Inner improvements are selection diagnostics, not outer effect estimates.

| fold | trials | inner_evaluations | anchor_best_rmse | final_best_inner_rmse | gain_beyond_anchors | last_block_gain | tree_cap_extensions | guard_reached |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 100 | 300 | 0.756608 | 0.754600 | 0.002008 | -0.000554 | 1 | False |
| 2 | 100 | 300 | 0.756477 | 0.753320 | 0.003157 | -0.000572 | 0 | False |
| 3 | 100 | 300 | 0.756422 | 0.754736 | 0.001686 | -0.000262 | 1 | False |
| 4 | 100 | 300 | 0.758848 | 0.757050 | 0.001798 | -0.000099 | 3 | False |
| 5 | 80 | 240 | 0.757512 | 0.755651 | 0.001860 | 0.000147 | 0 | False |
| 6 | 60 | 180 | 0.756771 | 0.755046 | 0.001725 | 0.000131 | 0 | False |
| 7 | 80 | 240 | 0.755665 | 0.754433 | 0.001232 | 0.000149 | 3 | False |
| 8 | 60 | 180 | 0.754366 | 0.753385 | 0.000980 | -0.000143 | 3 | False |
| 9 | 60 | 180 | 0.760314 | 0.758318 | 0.001996 | 0.000115 | 0 | False |
| 10 | 120 | 360 | 0.760222 | 0.756667 | 0.003555 | -0.000115 | 2 | True |

![Inner search and selected depth](../outputs/experiments/reports/xgb115_f258c3f08e95/tuning.png)

| fold | trial_id | inner_rmse | max_depth | learning_rate | n_estimators | min_child_weight | reg_lambda | reg_alpha | gamma | subsample | colsample_bytree |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 60 | 0.754600 | 4 | 0.018045 | 556 | 20.992037 | 17.870827 | 0.000000 | 0.000000 | 0.661946 | 0.757183 |
| 2 | 66 | 0.753320 | 5 | 0.016256 | 513 | 29.779332 | 8.732918 | 0.003814 | 0.000000 | 0.721477 | 0.633475 |
| 3 | 71 | 0.754736 | 4 | 0.018767 | 702 | 2.189239 | 76.463116 | 0.000000 | 0.000000 | 0.694175 | 0.657152 |
| 4 | 65 | 0.757050 | 6 | 0.016469 | 427 | 21.077716 | 1.041334 | 0.000000 | 0.000000 | 0.731644 | 0.600878 |
| 5 | 77 | 0.755651 | 6 | 0.021605 | 368 | 50.760749 | 0.290200 | 0.000000 | 0.000000 | 0.787907 | 0.679850 |
| 6 | 52 | 0.755046 | 4 | 0.016617 | 632 | 85.648553 | 0.145957 | 1.187052 | 0.092370 | 0.844462 | 0.815145 |
| 7 | 75 | 0.754433 | 3 | 0.015300 | 981 | 1.849365 | 58.153379 | 0.000000 | 0.000000 | 0.734048 | 0.866715 |
| 8 | 30 | 0.753385 | 4 | 0.039285 | 282 | 16.389666 | 0.123149 | 3.926892 | 0.003137 | 0.802948 | 0.846599 |
| 9 | 44 | 0.758318 | 6 | 0.018850 | 340 | 56.715429 | 0.479105 | 0.002281 | 0.000000 | 0.668588 | 0.769417 |
| 10 | 98 | 0.756667 | 6 | 0.015058 | 548 | 111.150919 | 0.373420 | 0.000000 | 0.000650 | 0.668197 | 0.616490 |

Inner minima participate in selection and early stopping and are optimistic diagnostics.
A guard reached while still improving, or a repeatedly selected range boundary, remains
an open tuning question; this report does not claim mathematical exhaustion of XGBoost.

## Fold comparison and error analysis

| fold | New blend: 25% XGB | New blend: 50% XGB | New blend: 75% XGB | Previous 50/50 blend | Ridge 99 | XGB 115 | XGB 99 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.769178 | 0.766740 | 0.766170 | 0.768347 | 0.773465 | 0.767472 | 0.768644 |
| 2 | 0.748848 | 0.750457 | 0.754149 | 0.750936 | 0.749334 | 0.759892 | 0.758916 |
| 3 | 0.763528 | 0.761386 | 0.760764 | 0.765167 | 0.767179 | 0.761667 | 0.767828 |
| 4 | 0.757775 | 0.751567 | 0.747566 | 0.759929 | 0.766138 | 0.745808 | 0.760232 |
| 5 | 0.750466 | 0.748880 | 0.749455 | 0.751253 | 0.754200 | 0.752186 | 0.753752 |
| 6 | 0.755924 | 0.753126 | 0.752293 | 0.755883 | 0.760666 | 0.753431 | 0.756977 |
| 7 | 0.777245 | 0.776682 | 0.778197 | 0.775303 | 0.779882 | 0.781780 | 0.776886 |
| 8 | 0.769107 | 0.764803 | 0.762514 | 0.768496 | 0.775392 | 0.762257 | 0.767189 |
| 9 | 0.722333 | 0.717941 | 0.715794 | 0.721445 | 0.728929 | 0.715913 | 0.719805 |
| 10 | 0.739078 | 0.736561 | 0.735917 | 0.741004 | 0.743450 | 0.737153 | 0.743823 |

**Matched upgrade comparison:** the earlier 115-feature screen is compared below
only on its original folds/users, using the new model's corresponding OOF subset.
Training sets and feature family match; the search and early-stopping protocol were
strengthened, so this assesses their combined upgrade rather than trial count alone.
The old family was selected using those outcomes; this remains descriptive.

| fold | n_users | previous_115_screen_rmse | new_115_rmse | gain |
| --- | --- | --- | --- | --- |
| 2 | 1000 | 0.760001 | 0.759892 | 0.000108 |
| 5 | 1000 | 0.751028 | 0.752186 | -0.001159 |
| 8 | 1000 | 0.758823 | 0.762257 | -0.003434 |
| Pooled matched subset | 3000 | 0.756628 | 0.758124 | -0.001496 |

On the same 3,000 feature-screen users, the upgraded procedure worsens RMSE from 0.756628 to 0.758124 (signed gain -0.001496); 1/3 folds improve. Additional inner optimization does not guarantee better external predictions. The search and early-stopping settings changed together, and these cohorts previously informed family selection.

The new model has mean in-sample training RMSE 0.646107 and mean external RMSE 0.753756, a gap of 0.107649. A gap alone does not prove harmful overfitting.

![Rating and missingness errors](../outputs/experiments/reports/xgb115_f258c3f08e95/errors.png)

| label | target_sd | prediction_sd | mean_error | missing_abs_error_spearman |
| --- | --- | --- | --- | --- |
| Ridge 99 | 0.957544 | 0.572161 | -0.000994 | 0.035118 |
| XGB 99 | 0.957544 | 0.581116 | -0.000223 | 0.029502 |
| XGB 115 | 0.957544 | 0.585266 | -0.001351 | 0.029491 |
| Previous 50/50 blend | 0.957544 | 0.572884 | -0.000609 | 0.032399 |
| New blend: 25% XGB | 0.957544 | 0.571507 | -0.001083 | 0.034324 |
| New blend: 50% XGB | 0.957544 | 0.573497 | -0.001172 | 0.033178 |
| New blend: 75% XGB | 0.957544 | 0.578104 | -0.001262 | 0.031542 |

Target-cohort and missingness counts accompany RMSE in the saved rating_errors.csv and
missing_errors.csv tables. Cohorts describe residual difficulties and do not support
prediction rules requiring the unknown target. Prediction SD below target SD can
reflect conditional-mean prediction under squared loss, not necessarily a defect.

## Clipping and training importance

| label | raw_oof_rmse | overall_oof_rmse | n_clipped | rmse_reduction |
| --- | --- | --- | --- | --- |
| Ridge 99 | 0.760123 | 0.760014 | 38.000000 | 0.000109 |
| XGB 99 | 0.757590 | 0.757559 | 15.000000 | 0.000030 |
| XGB 115 | 0.753965 | 0.753949 | 14.000000 | 0.000016 |
| Previous 50/50 blend | 0.755925 | 0.755925 | 0.000000 | 0.000000 |
| New blend: 25% XGB | 0.755504 | 0.755504 | 0.000000 | 0.000000 |
| New blend: 50% XGB | 0.752979 | 0.752979 | 0.000000 | 0.000000 |
| New blend: 75% XGB | 0.752460 | 0.752460 | 0.000000 | 0.000000 |

The model is fitted with squared error; clipping is applied to prediction-based scores.
Mean normalized training gain is averaged after normalization within each outer fit:

| label | mean | std |
| --- | --- | --- |
| Two Weeks Notice | 0.154959 | 0.012075 |
| user_common14_mean | 0.127817 | 0.027290 |
| The Wedding Planner | 0.107534 | 0.006784 |
| Sister Act | 0.071820 | 0.005958 |
| Sweet Home Alabama | 0.064108 | 0.014447 |
| time_same_day_mean | 0.028561 | 0.003165 |
| What Women Want | 0.014366 | 0.002360 |
| time_near_window_mean | 0.014050 | 0.002005 |
| Erin Brockovich | 0.012994 | 0.001788 |
| How to Lose a Guy in 10 Days | 0.012177 | 0.002513 |
| Dirty Dancing | 0.011554 | 0.001403 |
| time_near_window_mean_delta | 0.011301 | 0.002577 |
| user_std | 0.011195 | 0.002979 |
| Tomb Raider | 0.010866 | 0.000911 |
| time_weight_effective_n | 0.009727 | 0.001805 |

| group | mean | std |
| --- | --- | --- |
| Local temporal ratings | 0.081933 | 0.006377 |
| Original ratings | 0.741568 | 0.012802 |
| User A | 0.176499 | 0.017125 |

Gain is a training diagnostic, not a causal effect or proof of incremental predictive
value. Correlated variables share credit, and continuous/high-cardinality inputs can
receive biased importance. The supplied movie-title file is used only for readable
labels. No external movie information is added.

## Fixed blends and interpretation limits

Five XGBoost weights (0,0.25,0.5,0.75,1) were fixed before training and average already
clipped parent OOF predictions. Endpoints reuse Ridge/new-XGB IDs; the three interior
weights are registered as separate derived experiments. Neither parents nor weights
are refitted for this comparison. Selecting the minimum weight or model uses OOF
outcomes, so the measured winner is exploratory. Learning weights for an unbiased
stacking assessment would require a properly nested procedure, not arbitrary re-splits
of globally generated OOF data.

These full ten-fold scores are comparable across the listed shared-fold experiments.
They are not directly comparable to the earlier three-fold feature screen, the
1,800-user confirmation pilot or a hidden competition test score. Fold SD is not a
confidence interval; training sets overlap. Prior EDA, feature-family selection and
previous experiments already exposed these labels. Nested CV isolates the current
parameter search, not all adaptive project decisions. The best listed model is a
candidate, and no test RMSE below 0.74 has been measured.

## Reproduction and next decision

| label | experiment_id |
| --- | --- |
| New blend: 75% XGB | 20261114T215808917437Z_xgb115_blend_xgb75_13721f59 |
| New blend: 50% XGB | 20261114T215808639553Z_xgb115_blend_xgb50_5b760242 |
| XGB 115 | 20261114T194529809456Z_xgb_115_nested_109fe437 |
| New blend: 25% XGB | 20261114T215808241661Z_xgb115_blend_xgb25_5ba9e599 |
| Previous 50/50 blend | 20261113T160739817880Z_oof_blend_xgb50_127e880e |
| XGB 99 | 20261112T181459335879Z_xgb_user_control_3b37671f |
| Ridge 99 | 20261111T181708073732Z_ridge_99_12659ee5 |

All runs append to the existing ledger. Configs, source snapshots, input fingerprints,
environments, selected parameters, every inner score, row assignments, raw/clipped
OOF predictions and fold/trial checkpoints remain in the existing experiment folders.
Original data and historical results are preserved. The study checkpoint preserves
sampler RNG and in-progress evaluations; interrupted studies resume without discarding
completed work. Completed fold checksums include the nested study files.

Run a new model experiment from the repository root:
```bash
PYTHONPATH=src .venv/bin/python -m competition.train --config configs/xgb_115_nested.json
```
Resume an incomplete experiment with `--resume EXPERIMENT_ID`, or replay a completed
archived experiment with `--reproduce EXPERIMENT_ID`. The latter runs the full search
again and creates a new ledger row. It is not needed simply to read results.
Refresh this report without training:
```bash
PYTHONPATH=src .venv/bin/python -m competition.report_xgb115
```

See [10_XGBoost_115_Nested_CV.ipynb](../notebooks/10_XGBoost_115_Nested_CV.ipynb).
Verification scope is recorded in outputs/experiments/xgb_115_verification.json.
A completed-study restore plus selected-parameter refit is distinct from a fresh full
search replay; the verification record identifies which checks were actually run.
Further feature engineering, model families, all-data fitting and submissions remain
separate decisions after reviewing these results.

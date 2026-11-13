# Phase 4A: User feature engineering

Generated from the fixed saved user-feature round. Refresh with `PYTHONPATH=src .venv/bin/python -m competition.report_user_features`.

## Results

| model_name | mean_cv_rmse | std_cv_rmse | overall_oof_rmse | training_rmse |
| --- | --- | --- | --- | --- |
| XGBoost (99 Original Movies) | 0.758605 | 0.016876 | 0.758774 | 0.721687 |
| XGBoost retuned control | 0.757405 | 0.016098 | 0.757559 | 0.685076 |
| XGBoost A | 0.757822 | 0.016977 | 0.757993 | 0.692553 |
| XGBoost B | 0.758368 | 0.016048 | 0.758521 | 0.690077 |
| XGBoost C | 0.760328 | 0.015916 | 0.760478 | 0.710767 |
| XGBoost AB | 0.758265 | 0.017526 | 0.758447 | 0.700595 |
| XGBoost AC | 0.758645 | 0.016823 | 0.758813 | 0.699986 |
| XGBoost BC | 0.760087 | 0.016701 | 0.760252 | 0.709820 |
| XGBoost ABC | 0.758938 | 0.016215 | 0.759093 | 0.708735 |

| model_name | feature_groups | n_features | gain_vs_original | gain_vs_retuned | wins_vs_retuned |
| --- | --- | --- | --- | --- | --- |
| XGBoost (99 Original Movies) | None | 99 | 0.000000 | -0.001215 | 4 |
| XGBoost retuned control | None | 99 | 0.001215 | 0.000000 | 0 |
| XGBoost A | A | 109 | 0.000781 | -0.000434 | 3 |
| XGBoost B | B | 102 | 0.000253 | -0.000962 | 2 |
| XGBoost C | C | 297 | -0.001704 | -0.002919 | 2 |
| XGBoost AB | AB | 112 | 0.000327 | -0.000888 | 3 |
| XGBoost AC | AC | 307 | -0.000039 | -0.001254 | 2 |
| XGBoost BC | BC | 300 | -0.001478 | -0.002693 | 3 |
| XGBoost ABC | ABC | 310 | -0.000320 | -0.001534 | 3 |

**Observed:** the overall measured leader is XGBoost retuned control (OOF 0.757559). The strongest engineered configuration is XGBoost A (groups A, 109 columns), with OOF RMSE **0.757993**. Its signed reduction is +0.000781 versus the original Phase 3 reference and -0.000434 versus the equally retuned original-ratings control. It improves 3/10 paired folds against that control. The retuned control has OOF RMSE 0.757559, versus 0.758774 for the original reference. Positive reductions favor the candidate; negative values represent deterioration. A measured minimum is not proof of superiority.

**Observed standalone groups:** A: OOF 0.757993, signed gain -0.000434, 3/10 improved folds; B: OOF 0.758521, signed gain -0.000962, 2/10 improved folds; C: OOF 0.760478, signed gain -0.002919, 2/10 improved folds. A strong marginal association or frequent tree use does not establish incremental value: the original ratings already contain the inputs to these summaries.

![Performance](../outputs/experiments/reports/user_d4d369bb4704/performance.png)

**Observed:** the strongest engineered configuration has mean training RMSE 0.692553 and mean validation RMSE 0.757822, a gap of 0.065269; the control gap is 0.072329. Training errors are optimistic, including selection by inner validation. A larger gap alone does not prove harmful overfitting; paired held-out errors determine the observed benefit.

## Feature definitions and statistical rationale

Zero rating markers become NaN before feature construction. Every configuration uses
XGBoost native missing-value routing, with no mean imputation or scaling.

A adds ten summaries: observed-history mean, median, sample SD, 25th/75th quantiles,
common-first-14 mean and sample SD, and proportions rated <=2, >=4, and exactly 5.
Proportions divide by the number observed, excluding missing ratings. B adds observed count,
missing count, and missing proportion. These are affine equivalents and represent only one
underlying activity quantity; they are retained explicitly for transparency. C appends 198
relative ratings: 99 centered on observed-history mean and 99 on common-first-14 mean.
A missing original rating remains NaN in both relative versions. All configurations retain
the 99 original ratings. Totals are 109 (A), 102 (B), 297 (C), 112 (AB), 307 (AC),
300 (BC), and 310 (ABC).

These are deterministic functions of one user's predictors. They neither add external
information nor learn statistics from other users, so computing them before splitting is
safe. They change the representation and ease of learning useful relationships. For trees,
an explicit average or centered difference can expose a relationship that would require
many axis-aligned splits on the original columns. Some summaries and representations overlap;
individual feature gains are not independent contributions or causal effects. Redundant B columns
can also change their exposure under column subsampling, without adding independent information.

### Observed training-user summaries

| feature | count | mean | std | min | 25% | 50% | 75% | max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| user_mean | 10000.000000 | 3.928990 | 0.367880 | 2.035294 | 3.678469 | 3.925532 | 4.185797 | 5.000000 |
| user_median | 10000.000000 | 4.068050 | 0.534343 | 2.000000 | 4.000000 | 4.000000 | 4.000000 | 5.000000 |
| user_std | 10000.000000 | 0.895033 | 0.179015 | 0.000000 | 0.774526 | 0.880935 | 1.006080 | 1.755881 |
| user_q25 | 10000.000000 | 3.395225 | 0.585993 | 1.000000 | 3.000000 | 3.000000 | 4.000000 | 5.000000 |
| user_q75 | 10000.000000 | 4.612225 | 0.492860 | 3.000000 | 4.000000 | 5.000000 | 5.000000 | 5.000000 |
| user_common14_mean | 10000.000000 | 3.998757 | 0.477155 | 1.500000 | 3.714286 | 4.000000 | 4.357143 | 5.000000 |
| user_common14_std | 10000.000000 | 0.783487 | 0.240675 | 0.000000 | 0.633324 | 0.755929 | 0.928783 | 1.905746 |
| user_low_share | 10000.000000 | 0.077692 | 0.070816 | 0.000000 | 0.026316 | 0.059524 | 0.108108 | 0.741176 |
| user_high_share | 10000.000000 | 0.696032 | 0.151835 | 0.047059 | 0.597403 | 0.707194 | 0.811111 | 1.000000 |
| user_five_share | 10000.000000 | 0.329912 | 0.181705 | 0.000000 | 0.193548 | 0.305882 | 0.444746 | 1.000000 |
| user_n_rated | 10000.000000 | 83.758600 | 11.108099 | 28.000000 | 78.000000 | 86.000000 | 92.000000 | 99.000000 |
| user_n_missing | 10000.000000 | 15.241400 | 11.108099 | 0.000000 | 7.000000 | 13.000000 | 21.000000 | 71.000000 |
| user_missing_proportion | 10000.000000 | 0.153954 | 0.112203 | 0.000000 | 0.070707 | 0.131313 | 0.212121 | 0.717172 |

**Observed input behavior:** 70.14% of users have median predictor rating 4, so the median alone has limited resolution. There are 2 zero-spread user histories. Centering stays defined for these users; no division by their SD is performed. Each relative representation retains all 152,414 original missing entries. These facts explain the representation choices, not their predictive value. In the summary table, the std column describes variation between users; the user_std row describes each user's within-history spread.

## Prespecified experiment and validation design

All runs share the persisted KFold(n_splits=10, shuffle=True, random_state=42)
assignments. Each outer training sample contains 9,000 users; its 1,000 held-out users are
excluded from all tuning and early stopping. Optuna TPE uses seed 42, sequential trials and
three shuffled seed-42 inner folds. Four fixed depth anchors (1,2,3,5) precede the adaptive
search. Start with 48 complete trials, including 16 startup trials. If the last block of 16
improves the earlier best inner RMSE by at least 0.001, add 16 trials, up to 80. All choices
and the extension rule are specified before outer results; there is no single-fold screening
or trial pruning. Every trial fits all three inner folds using clipped RMSE for early stopping
(patience 100), starting at 2,400 rounds and extending a reached cap up to 9,600. Refit all
outer training users with the selected settings and median inner best tree count, without
an eval_set or early stopping. Each XGBoost fit uses one CPU thread. Independent outer folds
may execute in separate processes without changing each sequential study's trial order.

The original Phase 3 baseline is reused without retraining. A new no-engineering control
receives the same Optuna procedure as every engineered configuration. Comparing features
against this control helps distinguish representation effects from changed tuning. These
are comparisons of tuned procedures, not identical fitted hyperparameters. All OOF values
are clipped to [1,5], never rounded. Fold SD uses ddof=1; training RMSE is the average of
in-sample outer-training errors, not an independent score.

### Recorded search settings

```json
{
  "early_stopping_rounds": 100,
  "extension_min_improvement": 0.001,
  "extension_trials": 16,
  "inner_cv": {
    "n_splits": 3,
    "random_state": 42,
    "shuffle": true
  },
  "max_rounds": 2400,
  "max_rounds_limit": 9600,
  "max_trials": 80,
  "method": "optuna",
  "n_startup_trials": 16,
  "n_trials": 48,
  "parameter_ranges": {
    "colsample_bytree": [
      0.6,
      1.0
    ],
    "gamma": [
      0.0,
      0.001,
      0.01,
      0.1,
      0.5,
      2.0
    ],
    "learning_rate": [
      0.02,
      0.15
    ],
    "max_depth": [
      1,
      6
    ],
    "min_child_weight": [
      1,
      100
    ],
    "reg_alpha": [
      0.0,
      0.001,
      0.01,
      0.1,
      1.0,
      5.0,
      15.0
    ],
    "reg_lambda": [
      0.05,
      200
    ],
    "subsample": [
      0.6,
      1.0
    ]
  },
  "random_state": 42
}
```

## Paired outer-fold comparison

| fold | xgboost_99 | xgb_user_control | xgb_user_a | xgb_user_b | xgb_user_c | xgb_user_ab | xgb_user_ac | xgb_user_bc | xgb_user_abc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 0.771095 | 0.768644 | 0.770215 | 0.771216 | 0.775752 | 0.774022 | 0.771117 | 0.776444 | 0.774494 |
| 2 | 0.763960 | 0.758916 | 0.761039 | 0.759703 | 0.762692 | 0.757818 | 0.760742 | 0.763989 | 0.758853 |
| 3 | 0.765774 | 0.767828 | 0.769918 | 0.765858 | 0.765368 | 0.768682 | 0.764847 | 0.766870 | 0.764626 |
| 4 | 0.758407 | 0.760232 | 0.751660 | 0.758468 | 0.760477 | 0.757512 | 0.762381 | 0.759400 | 0.761910 |
| 5 | 0.756368 | 0.753752 | 0.753554 | 0.754747 | 0.755564 | 0.753988 | 0.752931 | 0.756966 | 0.754074 |
| 6 | 0.762140 | 0.756977 | 0.757454 | 0.759216 | 0.761779 | 0.757820 | 0.758774 | 0.761110 | 0.756983 |
| 7 | 0.781035 | 0.776886 | 0.782424 | 0.779936 | 0.782632 | 0.781688 | 0.781509 | 0.780637 | 0.782131 |
| 8 | 0.765506 | 0.767189 | 0.767515 | 0.768149 | 0.768975 | 0.768062 | 0.769263 | 0.770184 | 0.768331 |
| 9 | 0.720348 | 0.719805 | 0.721794 | 0.721950 | 0.726866 | 0.718997 | 0.720330 | 0.724306 | 0.724384 |
| 10 | 0.741417 | 0.743823 | 0.742648 | 0.744439 | 0.743175 | 0.744058 | 0.744553 | 0.740961 | 0.743590 |

![Paired differences](../outputs/experiments/reports/user_d4d369bb4704/paired_folds.png)

## Joint effects of feature groups

| pair | context | mean_mse_interaction | positive_folds |
| --- | --- | --- | --- |
| AB | None | 0.000770 | 6 |
| AB | C | -0.000770 | 5 |
| AC | None | 0.003188 | 8 |
| AC | B | 0.001648 | 7 |
| BC | None | 0.001802 | 5 |
| BC | A | 0.000262 | 5 |

**Observed:** factorial MSE contrasts range from -0.000770 to +0.003188; 5/6 have a positive mean. **Interpretation:** the factorial contrasts use MSE, not RMSE: positive `MSE(A)+MSE(B)-MSE(AB)-MSE(control)` means a joint gain beyond the sum of the two standalone gains. A positive contrast can occur even when the joint model is worse than the control; inspect its absolute OOF gain as well. Conditional contrasts repeat the calculation with the third group present. These describe complete tuned procedures, not causal effects or fixed-parameter structural interactions. The ten overlapping training samples make fold contrasts dependent; counts and dispersion are descriptive.

## Tuning

**Observed:** 4,000 complete trials and 12,000 trial/fold evaluations were recorded across 80 outer searches. Trial counts range from 48 to 64. There were 3 tree-cap extensions, each requiring an additional fit. Every trial is evaluated on all three inner folds; no trial is selected from a single-fold screen. Cumulative inner minima are optimization diagnostics, not unbiased generalization scores. The control selected depths 3–5 and 193–520 trees; the strongest engineered configuration selected depths 2–5 and 249–655 trees. Control learning rates ranged from 0.02001 to 0.04406. Some control rates are close to the search's lower limit; smaller rates with more trees remain an untested tuning direction, not an established improvement.

![Tuning](../outputs/experiments/reports/user_d4d369bb4704/tuning_progress.png)

### Selected hyperparameters for every configuration and fold

| model_key | fold | max_depth | learning_rate | min_child_weight | subsample | colsample_bytree | reg_lambda | reg_alpha | gamma | n_estimators |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| xgboost_99 | 1 | 2 | 0.048426 | 35.545315 | 0.682962 | 0.990249 | 12.362437 | 1.393982 | 0.000000 | 337 |
| xgboost_99 | 2 | 4 | 0.063289 | 7.164850 | 0.766049 | 0.808269 | 0.632306 | 0.001220 | 0.262247 | 113 |
| xgboost_99 | 3 | 2 | 0.048426 | 35.545315 | 0.682962 | 0.990249 | 12.362437 | 1.393982 | 0.000000 | 358 |
| xgboost_99 | 4 | 2 | 0.022493 | 3.222775 | 0.881671 | 0.822813 | 0.759943 | 0.454207 | 0.157404 | 751 |
| xgboost_99 | 5 | 2 | 0.048426 | 35.545315 | 0.682962 | 0.990249 | 12.362437 | 1.393982 | 0.000000 | 358 |
| xgboost_99 | 6 | 2 | 0.043661 | 3.317206 | 0.698913 | 0.679963 | 11.155435 | 0.000000 | 0.062289 | 390 |
| xgboost_99 | 7 | 3 | 0.038876 | 1.824050 | 0.855676 | 0.668237 | 0.204272 | 0.210982 | 0.000000 | 245 |
| xgboost_99 | 8 | 2 | 0.048426 | 35.545315 | 0.682962 | 0.990249 | 12.362437 | 1.393982 | 0.000000 | 381 |
| xgboost_99 | 9 | 2 | 0.037375 | 25.359054 | 0.825259 | 0.657559 | 82.315056 | 0.000000 | 0.000000 | 607 |
| xgboost_99 | 10 | 2 | 0.048426 | 35.545315 | 0.682962 | 0.990249 | 12.362437 | 1.393982 | 0.000000 | 398 |
| xgb_user_control | 1 | 4 | 0.020011 | 13.360186 | 0.758703 | 0.823007 | 23.648804 | 5.000000 | 0.500000 | 520 |
| xgb_user_control | 2 | 4 | 0.022653 | 7.576843 | 0.602797 | 0.632369 | 0.067325 | 0.100000 | 0.010000 | 353 |
| xgb_user_control | 3 | 3 | 0.023902 | 9.479572 | 0.602640 | 0.971999 | 1.063763 | 0.100000 | 0.500000 | 463 |
| xgb_user_control | 4 | 4 | 0.033789 | 17.708143 | 0.605256 | 0.986135 | 0.126565 | 0.010000 | 0.100000 | 193 |
| xgb_user_control | 5 | 4 | 0.044063 | 42.350160 | 0.604007 | 0.693503 | 19.005726 | 0.100000 | 0.001000 | 233 |
| xgb_user_control | 6 | 5 | 0.021756 | 25.965446 | 0.651943 | 0.632302 | 0.100541 | 5.000000 | 2.000000 | 358 |
| xgb_user_control | 7 | 4 | 0.020153 | 36.212325 | 0.753772 | 0.761779 | 0.513308 | 0.100000 | 0.100000 | 428 |
| xgb_user_control | 8 | 5 | 0.024876 | 38.536466 | 0.621043 | 0.601067 | 0.939289 | 1.000000 | 2.000000 | 308 |
| xgb_user_control | 9 | 4 | 0.024583 | 3.667350 | 0.697900 | 0.639268 | 23.646818 | 0.100000 | 0.001000 | 442 |
| xgb_user_control | 10 | 3 | 0.020902 | 18.261259 | 0.753411 | 0.704923 | 2.881031 | 5.000000 | 0.100000 | 476 |
| xgb_user_a | 1 | 3 | 0.030884 | 11.385202 | 0.737147 | 0.891406 | 0.213634 | 5.000000 | 2.000000 | 377 |
| xgb_user_a | 2 | 4 | 0.027801 | 53.526750 | 0.606300 | 0.636858 | 23.631534 | 0.010000 | 2.000000 | 427 |
| xgb_user_a | 3 | 4 | 0.029259 | 1.553193 | 0.700416 | 0.938184 | 0.813109 | 0.010000 | 0.001000 | 279 |
| xgb_user_a | 4 | 4 | 0.038318 | 9.690457 | 0.668930 | 0.600276 | 0.359652 | 5.000000 | 2.000000 | 249 |
| xgb_user_a | 5 | 3 | 0.027279 | 3.199376 | 0.710749 | 0.907681 | 33.052798 | 1.000000 | 0.100000 | 495 |
| xgb_user_a | 6 | 4 | 0.030082 | 13.558014 | 0.702580 | 0.646359 | 0.104346 | 0.010000 | 0.100000 | 278 |
| xgb_user_a | 7 | 5 | 0.022455 | 31.740933 | 0.698592 | 0.756089 | 15.491341 | 1.000000 | 2.000000 | 330 |
| xgb_user_a | 8 | 3 | 0.030052 | 7.060624 | 0.816421 | 0.693190 | 23.646818 | 5.000000 | 0.500000 | 523 |
| xgb_user_a | 9 | 3 | 0.023783 | 7.792009 | 0.719383 | 0.720699 | 18.800794 | 0.010000 | 2.000000 | 558 |
| xgb_user_a | 10 | 2 | 0.034218 | 15.020268 | 0.717511 | 0.865376 | 65.029360 | 0.010000 | 0.100000 | 655 |
| xgb_user_b | 1 | 4 | 0.033160 | 10.371851 | 0.657176 | 0.637839 | 15.551248 | 5.000000 | 2.000000 | 313 |
| xgb_user_b | 2 | 4 | 0.025642 | 2.257479 | 0.769001 | 0.641138 | 2.461905 | 5.000000 | 0.010000 | 347 |
| xgb_user_b | 3 | 4 | 0.033057 | 57.860093 | 0.696057 | 0.639049 | 1.926439 | 5.000000 | 0.010000 | 332 |
| xgb_user_b | 4 | 4 | 0.033789 | 17.708143 | 0.605256 | 0.986135 | 0.126565 | 0.010000 | 0.100000 | 193 |
| xgb_user_b | 5 | 5 | 0.035328 | 30.025425 | 0.785988 | 0.626577 | 0.188680 | 0.100000 | 2.000000 | 259 |
| xgb_user_b | 6 | 3 | 0.020190 | 73.364589 | 0.701134 | 0.841735 | 0.056408 | 5.000000 | 0.010000 | 587 |
| xgb_user_b | 7 | 3 | 0.024023 | 4.445302 | 0.656677 | 0.702321 | 0.590423 | 5.000000 | 0.100000 | 433 |
| xgb_user_b | 8 | 4 | 0.029606 | 8.544287 | 0.721989 | 0.632794 | 0.377529 | 5.000000 | 0.100000 | 300 |
| xgb_user_b | 9 | 2 | 0.021908 | 4.473636 | 0.708540 | 0.931495 | 1.256056 | 15.000000 | 0.100000 | 1142 |
| xgb_user_b | 10 | 4 | 0.020503 | 8.000900 | 0.760198 | 0.833879 | 5.131977 | 0.010000 | 0.500000 | 421 |
| xgb_user_c | 1 | 2 | 0.023880 | 21.627899 | 0.659329 | 0.722089 | 21.613724 | 0.100000 | 2.000000 | 659 |
| xgb_user_c | 2 | 4 | 0.024998 | 2.890092 | 0.822698 | 0.699435 | 4.149868 | 0.000000 | 0.010000 | 283 |
| xgb_user_c | 3 | 3 | 0.022866 | 37.479310 | 0.746896 | 0.788834 | 5.409624 | 0.100000 | 0.001000 | 370 |
| xgb_user_c | 4 | 2 | 0.022646 | 19.199555 | 0.683979 | 0.910037 | 0.424932 | 5.000000 | 0.010000 | 626 |
| xgb_user_c | 5 | 2 | 0.024977 | 2.161276 | 0.887752 | 0.716919 | 0.267487 | 1.000000 | 0.010000 | 615 |
| xgb_user_c | 6 | 2 | 0.089846 | 18.140837 | 0.738199 | 0.917081 | 0.994795 | 5.000000 | 0.100000 | 166 |
| xgb_user_c | 7 | 2 | 0.020176 | 3.236787 | 0.766008 | 0.929088 | 25.357539 | 1.000000 | 0.100000 | 637 |
| xgb_user_c | 8 | 3 | 0.032691 | 7.019585 | 0.679106 | 0.925582 | 4.965503 | 5.000000 | 2.000000 | 369 |
| xgb_user_c | 9 | 3 | 0.026368 | 1.499255 | 0.813509 | 0.628972 | 1.740377 | 0.100000 | 2.000000 | 378 |
| xgb_user_c | 10 | 2 | 0.042638 | 13.558014 | 0.843318 | 0.865340 | 4.449883 | 0.000000 | 0.000000 | 298 |
| xgb_user_ab | 1 | 2 | 0.080048 | 6.767266 | 0.797778 | 0.942956 | 36.884193 | 1.000000 | 0.100000 | 302 |
| xgb_user_ab | 2 | 4 | 0.031374 | 13.558014 | 0.649441 | 0.635250 | 21.988904 | 1.000000 | 0.500000 | 337 |
| xgb_user_ab | 3 | 3 | 0.038383 | 3.378917 | 0.624379 | 0.636671 | 0.921039 | 0.010000 | 0.500000 | 287 |
| xgb_user_ab | 4 | 2 | 0.028928 | 2.309921 | 0.604102 | 0.901651 | 19.719366 | 1.000000 | 0.001000 | 637 |
| xgb_user_ab | 5 | 3 | 0.020366 | 1.350035 | 0.684065 | 0.752897 | 84.973240 | 0.000000 | 0.000000 | 725 |
| xgb_user_ab | 6 | 4 | 0.034767 | 18.200289 | 0.610131 | 0.692993 | 0.118909 | 0.010000 | 2.000000 | 224 |
| xgb_user_ab | 7 | 3 | 0.023561 | 23.829494 | 0.613508 | 0.625478 | 29.166427 | 0.000000 | 0.010000 | 600 |
| xgb_user_ab | 8 | 3 | 0.024935 | 23.300573 | 0.726323 | 0.641019 | 18.979266 | 0.100000 | 0.500000 | 713 |
| xgb_user_ab | 9 | 3 | 0.027923 | 12.836443 | 0.651101 | 0.765115 | 4.883984 | 5.000000 | 2.000000 | 467 |
| xgb_user_ab | 10 | 4 | 0.024885 | 7.956761 | 0.759405 | 0.724804 | 5.928309 | 1.000000 | 0.010000 | 350 |
| xgb_user_ac | 1 | 2 | 0.022132 | 1.882682 | 0.655511 | 0.698529 | 0.864760 | 0.100000 | 2.000000 | 714 |
| xgb_user_ac | 2 | 3 | 0.023268 | 3.388009 | 0.759985 | 0.912274 | 4.571091 | 0.100000 | 0.010000 | 457 |
| xgb_user_ac | 3 | 2 | 0.036839 | 5.553789 | 0.731788 | 0.619842 | 2.310079 | 0.010000 | 0.500000 | 414 |
| xgb_user_ac | 4 | 2 | 0.029347 | 3.455340 | 0.712072 | 0.611313 | 0.248015 | 1.000000 | 0.010000 | 534 |
| xgb_user_ac | 5 | 3 | 0.020958 | 10.016834 | 0.702358 | 0.888312 | 1.843298 | 0.100000 | 0.100000 | 471 |
| xgb_user_ac | 6 | 3 | 0.021851 | 11.358057 | 0.841083 | 0.808999 | 1.403443 | 0.000000 | 0.100000 | 471 |
| xgb_user_ac | 7 | 3 | 0.026752 | 1.866710 | 0.608214 | 0.842275 | 36.741149 | 0.010000 | 0.100000 | 366 |
| xgb_user_ac | 8 | 2 | 0.024008 | 2.186549 | 0.768934 | 0.712819 | 0.118196 | 1.000000 | 0.000000 | 689 |
| xgb_user_ac | 9 | 4 | 0.023482 | 18.173443 | 0.626467 | 0.658520 | 0.374416 | 0.000000 | 0.100000 | 335 |
| xgb_user_ac | 10 | 3 | 0.029349 | 12.752076 | 0.678830 | 0.965683 | 1.056287 | 0.100000 | 0.100000 | 374 |
| xgb_user_bc | 1 | 2 | 0.025531 | 3.567762 | 0.736267 | 0.603627 | 5.063432 | 5.000000 | 2.000000 | 640 |
| xgb_user_bc | 2 | 2 | 0.022858 | 9.696822 | 0.638804 | 0.762285 | 4.682514 | 5.000000 | 0.010000 | 700 |
| xgb_user_bc | 3 | 3 | 0.057339 | 7.162787 | 0.643157 | 0.612572 | 0.061735 | 0.100000 | 0.500000 | 164 |
| xgb_user_bc | 4 | 2 | 0.026607 | 1.937499 | 0.820807 | 0.860985 | 5.719097 | 15.000000 | 0.100000 | 575 |
| xgb_user_bc | 5 | 3 | 0.034769 | 1.529601 | 0.768834 | 0.769885 | 0.668451 | 5.000000 | 0.100000 | 264 |
| xgb_user_bc | 6 | 3 | 0.063905 | 11.711620 | 0.733372 | 0.977644 | 2.255186 | 5.000000 | 0.010000 | 135 |
| xgb_user_bc | 7 | 3 | 0.028308 | 21.657027 | 0.660224 | 0.795035 | 0.294834 | 0.000000 | 2.000000 | 298 |
| xgb_user_bc | 8 | 2 | 0.021908 | 4.473636 | 0.708540 | 0.931495 | 1.256056 | 15.000000 | 0.100000 | 961 |
| xgb_user_bc | 9 | 4 | 0.024002 | 9.696822 | 0.638804 | 0.692245 | 1.972868 | 1.000000 | 2.000000 | 307 |
| xgb_user_bc | 10 | 2 | 0.020306 | 1.444446 | 0.758867 | 0.964963 | 0.108278 | 15.000000 | 0.100000 | 886 |
| xgb_user_abc | 1 | 2 | 0.021908 | 4.473636 | 0.708540 | 0.931495 | 1.256056 | 15.000000 | 0.100000 | 886 |
| xgb_user_abc | 2 | 3 | 0.025390 | 1.146448 | 0.712533 | 0.636310 | 0.050062 | 1.000000 | 0.500000 | 412 |
| xgb_user_abc | 3 | 2 | 0.044033 | 10.900337 | 0.618619 | 0.645117 | 0.666565 | 5.000000 | 0.500000 | 330 |
| xgb_user_abc | 4 | 2 | 0.024679 | 5.254817 | 0.626841 | 0.621634 | 0.203622 | 5.000000 | 0.001000 | 551 |
| xgb_user_abc | 5 | 3 | 0.022128 | 1.426189 | 0.671153 | 0.720712 | 0.078125 | 5.000000 | 0.000000 | 447 |
| xgb_user_abc | 6 | 3 | 0.026766 | 7.400888 | 0.907677 | 0.859360 | 2.461905 | 5.000000 | 0.001000 | 469 |
| xgb_user_abc | 7 | 2 | 0.024025 | 3.337625 | 0.631907 | 0.868421 | 0.182236 | 1.000000 | 0.001000 | 567 |
| xgb_user_abc | 8 | 3 | 0.020474 | 1.795923 | 0.810005 | 0.838818 | 0.139098 | 5.000000 | 0.100000 | 624 |
| xgb_user_abc | 9 | 2 | 0.044407 | 9.836960 | 0.728088 | 0.862584 | 0.489254 | 5.000000 | 0.001000 | 369 |
| xgb_user_abc | 10 | 2 | 0.025365 | 2.340047 | 0.832827 | 0.880157 | 42.257370 | 0.010000 | 0.100000 | 592 |

## Error analysis

**Observed:** for the strongest engineered configuration, actual rating 1 has the largest target-group RMSE (1.8135; n=213). Target-conditioned errors describe remaining compression and rare groups; they do not justify stretching predictions or changing class weights without a separate validated experiment.

**Observed:** XGBoost A has OOF RMSE 0.7362 with 0-9 missing ratings (n=3,631), versus 0.8233 with 30-99 missing ratings (n=1,098). The rank correlation between missing count and absolute error is only 0.028; this is a weak individual-level association. Mean targets also differ (3.558 versus 3.740), so cohort RMSE differences are not a causal effect of missingness. The activity-only model's signed gain against the control is -0.000962.

![Subgroup errors](../outputs/experiments/reports/user_d4d369bb4704/subgroup_errors.png)

| model_name | target | n | rmse | mean_prediction |
| --- | --- | --- | --- | --- |
| XGBoost (99 Original Movies) | 3 | 3378 | 0.605710 | 3.389137 |
| XGBoost (99 Original Movies) | 4 | 3648 | 0.500165 | 3.743788 |
| XGBoost (99 Original Movies) | 5 | 1896 | 0.966924 | 4.146209 |
| XGBoost (99 Original Movies) | 2 | 865 | 1.146977 | 3.016498 |
| XGBoost (99 Original Movies) | 1 | 213 | 1.806137 | 2.676906 |
| XGBoost retuned control | 3 | 3378 | 0.605693 | 3.390199 |
| XGBoost retuned control | 4 | 3648 | 0.496151 | 3.744827 |
| XGBoost retuned control | 5 | 1896 | 0.964066 | 4.143909 |
| XGBoost retuned control | 2 | 865 | 1.148756 | 3.015058 |
| XGBoost retuned control | 1 | 213 | 1.810253 | 2.669806 |
| XGBoost A | 3 | 3378 | 0.608857 | 3.391855 |
| XGBoost A | 4 | 3648 | 0.496759 | 3.743995 |
| XGBoost A | 5 | 1896 | 0.962206 | 4.144779 |
| XGBoost A | 2 | 865 | 1.146587 | 3.011392 |
| XGBoost A | 1 | 213 | 1.813490 | 2.675232 |
| XGBoost B | 3 | 3378 | 0.607806 | 3.390038 |
| XGBoost B | 4 | 3648 | 0.498236 | 3.744286 |
| XGBoost B | 5 | 1896 | 0.963522 | 4.144101 |
| XGBoost B | 2 | 865 | 1.149279 | 3.015024 |
| XGBoost B | 1 | 213 | 1.809351 | 2.677640 |
| XGBoost C | 3 | 3378 | 0.604657 | 3.388648 |
| XGBoost C | 4 | 3648 | 0.496894 | 3.743139 |
| XGBoost C | 5 | 1896 | 0.968434 | 4.136900 |
| XGBoost C | 2 | 865 | 1.149790 | 3.025747 |
| XGBoost C | 1 | 213 | 1.845933 | 2.735211 |
| XGBoost AB | 3 | 3378 | 0.609147 | 3.391635 |
| XGBoost AB | 4 | 3648 | 0.498582 | 3.742786 |
| XGBoost AB | 5 | 1896 | 0.963150 | 4.145180 |
| XGBoost AB | 2 | 865 | 1.146031 | 3.009413 |
| XGBoost AB | 1 | 213 | 1.809236 | 2.668914 |
| XGBoost AC | 3 | 3378 | 0.607669 | 3.391772 |
| XGBoost AC | 4 | 3648 | 0.496654 | 3.742840 |
| XGBoost AC | 5 | 1896 | 0.966211 | 4.137268 |
| XGBoost AC | 2 | 865 | 1.147223 | 3.022636 |
| XGBoost AC | 1 | 213 | 1.815794 | 2.691839 |
| XGBoost BC | 3 | 3378 | 0.605829 | 3.388866 |
| XGBoost BC | 4 | 3648 | 0.498966 | 3.744907 |
| XGBoost BC | 5 | 1896 | 0.966621 | 4.138832 |
| XGBoost BC | 2 | 865 | 1.147306 | 3.024030 |
| XGBoost BC | 1 | 213 | 1.840628 | 2.730483 |
| XGBoost ABC | 3 | 3378 | 0.608269 | 3.388811 |
| XGBoost ABC | 4 | 3648 | 0.497861 | 3.745413 |
| XGBoost ABC | 5 | 1896 | 0.967349 | 4.137609 |
| XGBoost ABC | 2 | 865 | 1.139441 | 3.012929 |
| XGBoost ABC | 1 | 213 | 1.826931 | 2.707373 |

### Errors by rating availability

| model_name | missing_group | n | mean_target | rmse |
| --- | --- | --- | --- | --- |
| XGBoost (99 Original Movies) | 0-9 | 3631 | 3.557973 | 0.733229 |
| XGBoost (99 Original Movies) | 10-19 | 3555 | 3.597750 | 0.756586 |
| XGBoost (99 Original Movies) | 20-29 | 1716 | 3.690559 | 0.773123 |
| XGBoost (99 Original Movies) | 30-99 | 1098 | 3.740437 | 0.823503 |
| XGBoost A | 0-9 | 3631 | 3.557973 | 0.736207 |
| XGBoost A | 10-19 | 3555 | 3.597750 | 0.754079 |
| XGBoost A | 20-29 | 1716 | 3.690559 | 0.767847 |
| XGBoost A | 30-99 | 1098 | 3.740437 | 0.823326 |
| XGBoost retuned control | 0-9 | 3631 | 3.557973 | 0.733233 |
| XGBoost retuned control | 10-19 | 3555 | 3.597750 | 0.756105 |
| XGBoost retuned control | 20-29 | 1716 | 3.690559 | 0.770102 |
| XGBoost retuned control | 30-99 | 1098 | 3.740437 | 0.819147 |

## How the fitted trees use the features

![Training gains](../outputs/experiments/reports/user_d4d369bb4704/gain_groups.png)

### Most-used features in the strongest engineered configuration

| feature | movie_title | gain_share |
| --- | --- | --- |
| movie_35 | Two Weeks Notice | 0.169721 |
| user_common14_mean |  | 0.162880 |
| movie_49 | The Wedding Planner | 0.126410 |
| movie_33 | Sister Act | 0.083473 |
| movie_10 | Sweet Home Alabama | 0.080622 |
| movie_14 | What Women Want | 0.016188 |
| movie_69 | Erin Brockovich | 0.015041 |
| movie_74 | Tomb Raider | 0.013454 |
| movie_05 | Pretty Woman | 0.012896 |
| movie_21 | How to Lose a Guy in 10 Days | 0.012704 |
| movie_44 | Dirty Dancing | 0.012047 |
| user_low_share |  | 0.010245 |
| user_five_share |  | 0.008770 |
| user_std |  | 0.008762 |
| movie_34 | Double Jeopardy | 0.008733 |

**Observed fitted use:** user_common14_mean is the strongest engineered input by mean normalized training gain (16.29%) in XGBoost A. A model can use a summary frequently without outperforming the original-ratings control. Correlated substitutes make this split-gain attribution non-unique.

Training gain is normalized within each fitted outer model before averaging. Correlated substitutes and many C columns make individual/group attribution non-unique; the ablation scores provide the held-out evidence.

## Clipping

| model_name | raw_oof_rmse | overall_oof_rmse | n_clipped | rmse_reduction |
| --- | --- | --- | --- | --- |
| XGBoost (99 Original Movies) | 0.758900 | 0.758774 | 36 | 0.000126 |
| XGBoost retuned control | 0.757590 | 0.757559 | 15 | 0.000030 |
| XGBoost A | 0.758033 | 0.757993 | 15 | 0.000040 |
| XGBoost B | 0.758562 | 0.758521 | 14 | 0.000041 |
| XGBoost C | 0.760485 | 0.760478 | 11 | 0.000008 |
| XGBoost AB | 0.758507 | 0.758447 | 20 | 0.000060 |
| XGBoost AC | 0.758825 | 0.758813 | 11 | 0.000012 |
| XGBoost BC | 0.760266 | 0.760252 | 10 | 0.000014 |
| XGBoost ABC | 0.759101 | 0.759093 | 9 | 0.000008 |

## Limitations

The feature groups and combinations were specified in advance, but earlier target-aware
EDA informed their design and many experiments now reuse the same folds. The minimum among
these scores is subject to selection optimism. Fold scores are dependent because training
sets overlap; no significance claim is made from win counts or fold SD. Finite TPE search
has no guarantee of finding a global optimum, and adaptive study lengths may differ by
configuration. Early-stopping scores used for selection are optimistic; only outer scores
assess the entire procedure. Factorial comparisons include retuning and do not isolate a
fixed-parameter causal effect. Group-level ablations do not isolate individual A summaries
or distinguish the two centering choices inside C; those require targeted later ablations.
Training gain is biased by available splits, feature count,
and correlated substitutes; it is a diagnostic, not held-out permutation importance.
No test inputs are used by training or selection, no dates or genres are engineered, and
no test predictions or competition submissions are generated.

## Next steps

**Recommendation:** Retain the retuned original-ratings control as the current reference: none of the tested engineered configurations improved its OOF score. **Next hypotheses:** investigate supplied relative-date and activity-span features in the next phase. Matrix completion and ensembles remain later phases. Before adopting many small CV-selected changes, add independent confirmation and eventually compare authorized competition submissions. The ultimate project target is test RMSE below 0.74; these are local OOF scores.

## Verification

**Verified reproduction scope:** 80 outer refits across all eight new procedures were repeated from their exact archived source using the stored selected parameters. All 10,000 raw and clipped OOF values per procedure matched within rtol/atol 1e-12. Raw inputs and source/configuration hashes were checked for these refits. The saved integrity audit also verified preserved historical artifacts, identical training source/search policies across feature groups, exact inner/outer assignments, OOF alignment and trial selections. In addition, one complete 64-trial inner search and its outer refit were replayed for outer fold 1 of the retuned control, including agreement of every trial row and selected parameter. The full hyperparameter searches of all eight experiments were not repeated. Use --reproduce for a full archived experiment replay. Notebook execution and unit tests are separate checks; the reproducibility claims above refer to saved verification artifacts.

## Artifacts and reproduction

| experiment_id | model_name | cv_id | code_hash |
| --- | --- | --- | --- |
| 20261111T181727525596Z_xgboost_99_a866131d | XGBoost (99 Original Movies) | kfold_10_seed42_03f0072790fe1397 | ddc1c0620b2da502e6a4056e1cc9eba3bf1b79b0c439b95f4368130bbaaec428 |
| 20261112T181459335879Z_xgb_user_control_3b37671f | XGBoost retuned control | kfold_10_seed42_03f0072790fe1397 | fa392f610ee8bbf7076beebc114267cd0fd8d37bd4ec3a0a072d23ab96d59cb8 |
| 20261112T184440237119Z_xgb_user_a_0dac426d | XGBoost A | kfold_10_seed42_03f0072790fe1397 | 8243137d1ebeff6e65a968979979b3dc3113ef6e970cd3f22f9faefc1b9af6bc |
| 20261112T192008352326Z_xgb_user_b_02d69968 | XGBoost B | kfold_10_seed42_03f0072790fe1397 | 39b2474154221f68d90443df4686e39fda210aedf89dd399e8922892ecc7ad2c |
| 20261112T194719591958Z_xgb_user_c_80936601 | XGBoost C | kfold_10_seed42_03f0072790fe1397 | b63fb14d00e066723a471b5d82fa085d3dfc49f7f807d711347b7bf8d65af72a |
| 20261112T212205091736Z_xgb_user_ab_e03bdd22 | XGBoost AB | kfold_10_seed42_03f0072790fe1397 | 09c110e2d2031fb53afded42142b4bf6cc80304c3eaf5a32de05b19e5a434d7a |
| 20261112T215543557185Z_xgb_user_ac_56239401 | XGBoost AC | kfold_10_seed42_03f0072790fe1397 | 09c110e2d2031fb53afded42142b4bf6cc80304c3eaf5a32de05b19e5a434d7a |
| 20261112T234328510673Z_xgb_user_bc_f18f1062 | XGBoost BC | kfold_10_seed42_03f0072790fe1397 | eacbcb0a241f2a061fa896b19bf64562fb2436d78ef7612c9b523c924078e41e |
| 20261113T011841009828Z_xgb_user_abc_444bbaed | XGBoost ABC | kfold_10_seed42_03f0072790fe1397 | eacbcb0a241f2a061fa896b19bf64562fb2436d78ef7612c9b523c924078e41e |

Complete tables and five figures: `outputs/experiments/reports/user_d4d369bb4704/`. The fixed manifest is `outputs/experiments/user_features_round.json`. Per-run folders contain full configs, ordered feature columns, source/environment snapshots, all inner trials, selected parameters, raw/clipped OOF predictions, training gain, and hashed completed-fold checkpoints.

```bash
PYTHONPATH=src .venv/bin/python -m competition.train --config configs/user_features.json
PYTHONPATH=src .venv/bin/python -m competition.train --reproduce EXPERIMENT_ID
PYTHONPATH=src .venv/bin/python -m competition.train --resume INCOMPLETE_EXPERIMENT_ID
```

A new run/replay creates a new ID. Resume reuses the original ID and exact archived code, checks saved inputs/config/environment, skips completed hashed outer folds and only retries unfinished folds. Confirm that its previous process has stopped before resuming. A partial inner study in an unfinished fold is repeated. Original folds and historical artifacts remain intact.

## Method reference

[Optuna reproducibility guidance](https://optuna.readthedocs.io/en/v4.2.0/faq.html#how-can-i-obtain-reproducible-optimization-results) supports seeded sequential studies; independent outer-fold processes do not share study state.

# Phase 3: XGBoost baseline on the original movie ratings

This report is generated from persisted experiment artifacts. The notebook uses the same analysis functions. Run `PYTHONPATH=src .venv/bin/python -m competition.report_xgboost` from the project root to refresh it.

## Methods and validation

The task is numerical prediction of each user's 1-5 rating of *Miss Congeniality*. All 10,000 training users retain their original row positions. The new evaluation protocol is `KFold(n_splits=10, shuffle=True, random_state=42)`: each outer fit uses 9,000 users and predicts the other 1,000. Both models share exactly these persisted splits. Every user has one OOF prediction.

XGBoost receives exactly the 99 original movie ratings. Zero becomes NaN through a deterministic marker conversion; native missing-value handling learns split directions during fitting. No mean imputation, scaling, missingness indicators, dates, genres, user summaries, or other new predictors are added to XGBoost. Ridge retains the earlier pipeline: fold-fitted mean imputation, missingness indicators, standardization, and a tuned L2 penalty. The comparison concerns these two complete procedures; it does not isolate the estimator from its missing-data representation.

Ridge reuses its existing tuning implementation with inner CV `{"n_splits": 5, "random_state": 42, "shuffle": true}` and search settings `{"alpha_grid": [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0, 1000000.0], "refine_points": 9}`.

XGBoost uses a prespecified two-stage anchor/random search within outer-training users only. The first inner fold screens every candidate; the top candidates complete the other two inner folds. Final selection compares three-fold mean clipped RMSE only among these finalists. Each inner fit applies early stopping with clipped RMSE. The selected candidate's median best tree count is used in a refit on all 9,000 outer-training users. The outer validation set never serves as an eval_set. The same seeded candidate set is reused across outer folds. Shallow anchor trees provide a low-interaction reference, while random candidates explore stronger interactions, shrinkage, row/column sampling, and coefficient/split regularization. The saved search settings below define the seeds, candidate counts, parameter ranges, and stopping rules for exact reproduction.

```json
{
  "early_stopping_rounds": 80,
  "inner_cv": {
    "n_splits": 3,
    "random_state": 42,
    "shuffle": true
  },
  "max_rounds": 1800,
  "max_rounds_limit": 7200,
  "n_finalists": 6,
  "n_random_candidates": 24,
  "parameter_ranges": {
    "colsample_bytree": [
      0.6,
      1.0
    ],
    "gamma": [
      0.001,
      0.5
    ],
    "learning_rate": [
      0.02,
      0.15
    ],
    "max_depth": [
      2,
      7
    ],
    "min_child_weight": [
      1,
      64
    ],
    "reg_alpha": [
      0.001,
      10
    ],
    "reg_lambda": [
      0.1,
      100
    ],
    "subsample": [
      0.65,
      1.0
    ]
  },
  "random_state": 42
}
```

All evaluation and selection predictions are clipped to [1,5]. Mean CV RMSE averages the ten fold RMSEs; SD uses ddof=1. Overall OOF RMSE pools squared errors before taking the square root. Training RMSE averages the ten in-sample outer-training RMSEs. Earlier five-fold results remain in the ledger and their original run folders; the cv_id and saved settings distinguish protocols. A five-to-ten-fold score difference also changes training-set size and is not a controlled model comparison.

## Paired ten-fold performance

| model_name | mean_cv_rmse | std_cv_rmse | overall_oof_rmse | training_rmse | validation_minus_training |
| --- | --- | --- | --- | --- | --- |
| Ridge Regression (99 Movies) | 0.759863 | 0.015950 | 0.760014 | 0.747165 | 0.012699 |
| XGBoost (99 Original Movies) | 0.758605 | 0.016876 | 0.758774 | 0.721687 | 0.036918 |

| fold | ridge_99 | xgboost_99 | ridge_minus_xgboost |
| --- | --- | --- | --- |
| 1 | 0.773465 | 0.771095 | 0.002370 |
| 2 | 0.749334 | 0.763960 | -0.014626 |
| 3 | 0.767179 | 0.765774 | 0.001405 |
| 4 | 0.766138 | 0.758407 | 0.007731 |
| 5 | 0.754200 | 0.756368 | -0.002168 |
| 6 | 0.760666 | 0.762140 | -0.001474 |
| 7 | 0.779882 | 0.781035 | -0.001153 |
| 8 | 0.775392 | 0.765506 | 0.009886 |
| 9 | 0.728929 | 0.720348 | 0.008580 |
| 10 | 0.743450 | 0.741417 | 0.002033 |

**Observed:** XGBoost's OOF RMSE is **0.758774**, compared with **0.760014** for Ridge. XGBoost is lower by 0.001240 RMSE; the signed relative reduction is 0.16%. It improves in **6/10** paired outer folds. The measured leader is **XGBoost (99 Original Movies)**.

**Interpretation:** each fold compares exactly the same held-out users. Fold variation is descriptive; the overlapping training samples make these ten differences dependent. These results assess the specified search procedures, rather than proving that one model family always wins.

![Performance comparison](../outputs/experiments/reports/xgboost_b6546b3e6f72/performance.png)

**Observed:** XGBoost has mean training RMSE 0.721687 and mean validation RMSE 0.758605, a gap of 0.036918. Ridge's corresponding gap is 0.012699.

**Interpretation:** a flexible tree ensemble can fit training data more closely. Training error is optimistic and its gap alone does not establish harmful overfitting. Judge whether that flexibility helps using the paired outer errors, together with the regularization and early-stopping results.

## Tuning results

**Observed:** the search performed 280 candidate evaluations across ten outer folds, using 400 candidate-fold evaluations. Selected depths range from 2 to 4; the final refit uses 113-751 trees. The recorded final tree-cap flag occurs in 0 inner fits; there were 0 cap extensions. Inspect the saved search table for the complete trial history and settings.

**Interpretation:** early-stopping scores also participate in selecting candidates, so their minima are optimistic selection diagnostics. The outer folds provide the held-out performance estimate. The selected tree count is transferred to a refit on all outer training users without an outer eval_set. No tree count or hyperparameter is chosen using outer validation errors.

| outer_fold | candidates | inner_fits | cap_reached_fits | cap_extensions | smallest_best_tree_count | largest_best_tree_count |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 28 | 40 | 0 | 0 | 23 | 685 |
| 2 | 28 | 40 | 0 | 0 | 26 | 928 |
| 3 | 28 | 40 | 0 | 0 | 27 | 778 |
| 4 | 28 | 40 | 0 | 0 | 30 | 842 |
| 5 | 28 | 40 | 0 | 0 | 23 | 590 |
| 6 | 28 | 40 | 0 | 0 | 22 | 817 |
| 7 | 28 | 40 | 0 | 0 | 26 | 924 |
| 8 | 28 | 40 | 0 | 0 | 26 | 961 |
| 9 | 28 | 40 | 0 | 0 | 29 | 811 |
| 10 | 28 | 40 | 0 | 0 | 29 | 863 |

### Random-search parameter space

| parameter | lower | upper | random_sampling |
| --- | --- | --- | --- |
| colsample_bytree | 0.600000 | 1.000000 | Uniform |
| gamma | 0.001000 | 0.500000 | Zero with probability 0.35; otherwise log-uniform |
| learning_rate | 0.020000 | 0.150000 | Log-uniform |
| max_depth | 2.000000 | 7.000000 | Discrete uniform |
| min_child_weight | 1.000000 | 64.000000 | Log-uniform |
| reg_alpha | 0.001000 | 10.000000 | Zero with probability 0.35; otherwise log-uniform |
| reg_lambda | 0.100000 | 100.000000 | Log-uniform |
| subsample | 0.650000 | 1.000000 | Uniform |

Anchor depths: 1, 2, 3, 5. The complete anchor settings are included in the saved search table and report CSV artifacts.

### Ridge alpha by outer fold

| model_name | fold | alpha |
| --- | --- | --- |
| Ridge Regression (99 Movies) | 1 | 1778.279410 |
| Ridge Regression (99 Movies) | 2 | 1778.279410 |
| Ridge Regression (99 Movies) | 3 | 1778.279410 |
| Ridge Regression (99 Movies) | 4 | 1778.279410 |
| Ridge Regression (99 Movies) | 5 | 1778.279410 |
| Ridge Regression (99 Movies) | 6 | 1778.279410 |
| Ridge Regression (99 Movies) | 7 | 1778.279410 |
| Ridge Regression (99 Movies) | 8 | 1778.279410 |
| Ridge Regression (99 Movies) | 9 | 1778.279410 |
| Ridge Regression (99 Movies) | 10 | 1778.279410 |

### XGBoost selected tree settings

| fold | candidate_id | max_depth | learning_rate | n_estimators | mean_inner_rmse |
| --- | --- | --- | --- | --- | --- |
| 1 | 4 | 2 | 0.048426 | 337 | 0.758763 |
| 2 | 20 | 4 | 0.063289 | 113 | 0.760202 |
| 3 | 4 | 2 | 0.048426 | 358 | 0.758664 |
| 4 | 12 | 2 | 0.022493 | 751 | 0.760675 |
| 5 | 4 | 2 | 0.048426 | 358 | 0.760581 |
| 6 | 9 | 2 | 0.043661 | 390 | 0.758391 |
| 7 | 18 | 3 | 0.038876 | 245 | 0.758418 |
| 8 | 4 | 2 | 0.048426 | 381 | 0.756674 |
| 9 | 26 | 2 | 0.037375 | 607 | 0.763929 |
| 10 | 4 | 2 | 0.048426 | 398 | 0.762922 |

### XGBoost selected regularization and sampling

| fold | min_child_weight | subsample | colsample_bytree | reg_lambda | reg_alpha | gamma |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 35.545315 | 0.682962 | 0.990249 | 12.362437 | 1.393982 | 0.000000 |
| 2 | 7.164850 | 0.766049 | 0.808269 | 0.632306 | 0.001220 | 0.262247 |
| 3 | 35.545315 | 0.682962 | 0.990249 | 12.362437 | 1.393982 | 0.000000 |
| 4 | 3.222775 | 0.881671 | 0.822813 | 0.759943 | 0.454207 | 0.157404 |
| 5 | 35.545315 | 0.682962 | 0.990249 | 12.362437 | 1.393982 | 0.000000 |
| 6 | 3.317206 | 0.698913 | 0.679963 | 11.155435 | 0.000000 | 0.062289 |
| 7 | 1.824050 | 0.855676 | 0.668237 | 0.204272 | 0.210982 | 0.000000 |
| 8 | 35.545315 | 0.682962 | 0.990249 | 12.362437 | 1.393982 | 0.000000 |
| 9 | 25.359054 | 0.825259 | 0.657559 | 82.315056 | 0.000000 | 0.000000 |
| 10 | 35.545315 | 0.682962 | 0.990249 | 12.362437 | 1.393982 | 0.000000 |

![Tuning diagnostics](../outputs/experiments/reports/xgboost_b6546b3e6f72/tuning.png)

## Error analysis

| target | ridge_99 | xgboost_99 | ridge_minus_xgboost | n_users |
| --- | --- | --- | --- | --- |
| 1 | 1.844572 | 1.806137 | 0.038435 | 213 |
| 2 | 1.143425 | 1.146977 | -0.003552 | 865 |
| 3 | 0.590011 | 0.605710 | -0.015700 | 3378 |
| 4 | 0.509128 | 0.500165 | 0.008964 | 3648 |
| 5 | 0.974096 | 0.966924 | 0.007172 | 1896 |

**Observed:** XGBoost's largest target-group RMSE occurs at actual rating 1 (1.8061; n=213). For actual rating 1, mean prediction is 2.677 and RMSE is 1.8061 (n=213); for actual rating 5, mean prediction is 4.146 and RMSE is 0.9669 (n=1,896). Prediction SD is 0.583, versus target SD 0.958.

**Interpretation:** target-conditioned errors expose rare extremes and remaining compression. A conditional-mean predictor can naturally have less variation than the outcome. These plots are not calibration tests conditional on predicted values and do not justify stretching predictions without an independently validated experiment.

![Errors by actual rating](../outputs/experiments/reports/xgboost_b6546b3e6f72/rating_errors.png)

**Observed:** XGBoost's Spearman correlation between missing count and absolute OOF error is 0.028. Its highest-error missingness group is 30-99 missing ratings (RMSE 0.8235; n=1,098).

**Limitation:** groups also differ in target composition. This diagnostic does not isolate a causal effect of missingness. Missing count is used only for analysis here; XGBoost receives exactly the 99 original movie columns and learns a default missing-value direction at tree splits.

![Errors by missingness](../outputs/experiments/reports/xgboost_b6546b3e6f72/missingness.png)

## Clipping

| model_name | raw_oof_rmse | overall_oof_rmse | n_clipped | rmse_reduction |
| --- | --- | --- | --- | --- |
| Ridge Regression (99 Movies) | 0.760123 | 0.760014 | 38 | 0.000109 |
| XGBoost (99 Original Movies) | 0.758900 | 0.758774 | 36 | 0.000126 |

**Observed:** XGBoost clipped 36 OOF predictions. Raw RMSE 0.758900 becomes 0.758774 after clipping. Clipping to [1,5] cannot increase squared error when observed ratings lie in that interval; predictions remain continuous rather than rounded.

## Limitations and next experiments

These are outer-CV results, not competition test scores. The instructor's 0.7769 test RMSE is not directly comparable. Early target-aware EDA has informed hypotheses, and choosing between model families adds selection uncertainty. Repeated future experimentation on the same folds can gradually adapt to validation; further independent confirmation may eventually be needed. Search coverage is finite and does not establish a globally optimal XGBoost configuration. First-fold screening saves computation but can discard a candidate that would perform better on the three-fold average; this limitation is part of the evaluated training procedure.

**Hypotheses for the next phase:** test predictor-only user mean, spread, and history size; ratings relative to a user's common-14 mean; and supplied date summaries such as relative lags, activity span, and before/same/after-target counts. Compare feature groups incrementally against this fixed ten-fold reference, keeping learned transformations inside training folds. No proposed feature has been implemented or shown to improve performance in this phase. The reported instructor permission for genre features can be considered separately later.

## Artifacts and reproduction

| experiment_id | model_name | cv_id | code_hash |
| --- | --- | --- | --- |
| 20261111T181708073732Z_ridge_99_12659ee5 | Ridge Regression (99 Movies) | kfold_10_seed42_03f0072790fe1397 | ddc1c0620b2da502e6a4056e1cc9eba3bf1b79b0c439b95f4368130bbaaec428 |
| 20261111T181727525596Z_xgboost_99_a866131d | XGBoost (99 Original Movies) | kfold_10_seed42_03f0072790fe1397 | ddc1c0620b2da502e6a4056e1cc9eba3bf1b79b0c439b95f4368130bbaaec428 |

The central ledger is `outputs/experiments/experiment_log.csv`. The selected comparison is fixed by `outputs/experiments/xgboost_round.json`; historical baseline manifests remain separate. Each experiment stores configuration, environment/source snapshots, fold scores, and raw/clipped OOF predictions. XGBoost also stores its candidate search and internal assignments. Row identifiers are positional labels, never features. Full tables and figures for this report are in `outputs/experiments/reports/xgboost_b6546b3e6f72/`. No test predictions or submission files are produced by this analysis.

```bash
PYTHONPATH=src .venv/bin/python -m competition.train --reproduce 20261111T181727525596Z_xgboost_99_a866131d
```

## Method references

[XGBoost missing-value handling](https://xgboost.readthedocs.io/en/stable/faq.html) and [Python estimator and early-stopping API](https://xgboost.readthedocs.io/en/stable/python/python_api.html).

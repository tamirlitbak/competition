# Step 1: Ridge / XGBoost OOF blending diagnostics

Predicting the 1–5 Miss Congeniality rating. This step reuses 10,000 saved training-user OOF predictions; no estimator is trained.

## Results

| model_name | xgboost_weight | mean_cv_rmse | std_cv_rmse | overall_oof_rmse | gain_vs_xgboost | folds_better_than_xgboost |
| --- | --- | --- | --- | --- | --- | --- |
| Ridge Regression (99 Movies) | 0.000000 | 0.759863 | 0.015950 | 0.760014 | -0.002455 | 3 |
| OOF blend: 75% Ridge + 25% XGBoost | 0.250000 | 0.757108 | 0.015821 | 0.757257 | 0.000302 | 5 |
| OOF blend: 50% Ridge + 50% XGBoost | 0.500000 | 0.755776 | 0.015802 | 0.755925 | 0.001634 | 8 |
| OOF blend: 25% Ridge + 75% XGBoost | 0.750000 | 0.755876 | 0.015895 | 0.756026 | 0.001533 | 9 |
| XGBoost retuned control | 1.000000 | 0.757405 | 0.016098 | 0.757559 | 0.000000 | 0 |

**Observed exploratory minimum:** OOF blend: 50% Ridge + 50% XGBoost, OOF RMSE **0.755925**, a reduction of 0.001634 against the retuned XGBoost control; 8/10 paired folds improve. All five weights were specified before this analysis. Selecting the minimum among them still uses the evaluation labels, so its score is exploratory rather than an unbiased estimate of an optimized blending procedure. The next lowest score is 0.756026 at XGBoost weight 0.75, only 0.000101 higher; it improves 9/10 folds. Both are provisional candidates.

![Diversity and fixed weights](../outputs/experiments/reports/blend_4c8950b9b021/diversity_and_scores.png)

## Question and method

Can different errors make a fixed average useful? We compare the existing ten-fold Ridge with the retuned Phase 4A original-99 XGBoost control. Weights for XGBoost are fixed at 0, 0.25, 0.50, 0.75 and 1. Parents are clipped first; their weighted average is clipped again to [1,5] and never rounded. Thus the blend's prediction_raw column is the bounded-parent average before final clipping, not a blend of unbounded estimator outputs. Training RMSE is not applicable; no blend is fitted.

Parent artifacts, ordered rows, targets, missing counts and exact KFold(10, shuffle=True, random_state=42) assignments are verified. Parent OOF/configuration/metrics hashes are frozen in configs/oof_blending.json. Endpoints reuse existing parent IDs; only the three new interior blends enter the central append-only ledger.

## Error complementarity

| diagnostic | value |
| --- | --- |
| users | 10000.000000 |
| residual_pearson | 0.984943 |
| residual_spearman | 0.983629 |
| prediction_pearson | 0.974036 |
| mean_absolute_prediction_difference | 0.101347 |
| ridge_closer_share | 0.497500 |
| xgboost_closer_share | 0.501200 |
| tie_share | 0.001300 |
| opposite_error_sign_share | 0.050500 |

**Observed:** signed residual Pearson correlation is 0.984943. Ridge is closer for 49.75% of users, XGBoost for 50.12%, and ties occur for 0.13%. The errors have opposite signs for 5.05%. High correlation limits diversity but does not prevent a modest averaging gain. Closer-model labels require the target and cannot be used as a prediction-time rule.

## Paired folds

| fold | ridge_99 | oof_blend_xgb25 | oof_blend_xgb50 | oof_blend_xgb75 | xgb_user_control |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.773465 | 0.770233 | 0.768347 | 0.767816 | 0.768644 |
| 2 | 0.749334 | 0.749331 | 0.750936 | 0.754138 | 0.758916 |
| 3 | 0.767179 | 0.765589 | 0.765167 | 0.765914 | 0.767828 |
| 4 | 0.766138 | 0.762225 | 0.759929 | 0.759263 | 0.760232 |
| 5 | 0.754200 | 0.752047 | 0.751253 | 0.751822 | 0.753752 |
| 6 | 0.760666 | 0.757544 | 0.755883 | 0.755694 | 0.756977 |
| 7 | 0.779882 | 0.776826 | 0.775303 | 0.775323 | 0.776886 |
| 8 | 0.775392 | 0.771252 | 0.768496 | 0.767139 | 0.767189 |
| 9 | 0.728929 | 0.724464 | 0.721445 | 0.719889 | 0.719805 |
| 10 | 0.743450 | 0.741569 | 0.741004 | 0.741756 | 0.743823 |

![Paired gains](../outputs/experiments/reports/blend_4c8950b9b021/paired_folds.png)

## Where models differ

| target | ridge_99 | oof_blend_xgb25 | oof_blend_xgb50 | oof_blend_xgb75 | xgb_user_control | n_users |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 1.844572 | 1.833271 | 1.823766 | 1.816085 | 1.810253 | 213 |
| 2 | 1.143425 | 1.142571 | 1.143178 | 1.145242 | 1.148756 | 865 |
| 3 | 0.590011 | 0.591316 | 0.594386 | 0.599192 | 0.605693 | 3378 |
| 4 | 0.509128 | 0.503192 | 0.499024 | 0.496668 | 0.496151 | 3648 |
| 5 | 0.974096 | 0.970141 | 0.967145 | 0.965119 | 0.964066 | 1896 |

| missing_group | ridge_99 | oof_blend_xgb25 | oof_blend_xgb50 | oof_blend_xgb75 | xgb_user_control | n_users |
| --- | --- | --- | --- | --- | --- | --- |
| 0-9 | 0.735920 | 0.733211 | 0.731856 | 0.731863 | 0.733233 | 3631 |
| 10-19 | 0.755835 | 0.753754 | 0.753105 | 0.753890 | 0.756105 | 3555 |
| 20-29 | 0.773492 | 0.770447 | 0.768863 | 0.768748 | 0.770102 | 1716 |
| 30-99 | 0.827661 | 0.823165 | 0.820237 | 0.818895 | 0.819147 | 1098 |

| group | n | mean_prediction_difference | ridge_rmse | xgboost_rmse |
| --- | --- | --- | --- | --- |
| Q1: most similar | 2500 | 0.018614 | 0.718886 | 0.717741 |
| Q2 | 2500 | 0.059493 | 0.758669 | 0.759414 |
| Q3 | 2500 | 0.110452 | 0.745975 | 0.745352 |
| Q4: most different | 2500 | 0.216830 | 0.813407 | 0.805092 |

**Interpretation:** actual-rating and missingness groups describe where the same models differ. They do not establish causal effects or justify target-dependent blend weights. Prediction-disagreement quartiles use predictors of disagreement only, but any rule learned from their observed errors still needs separate validation. For the observed candidate, target-3 RMSE is 0.5944 versus 0.6057 for XGBoost, while target-1 RMSE is 1.8238 versus 1.8103. With 30 or more missing ratings, the candidate has RMSE 0.8202 versus 0.8191. The overall gain is not uniform across cohorts.

## Arithmetic check

For fixed weight w, MSE(blend) = (1−w)^2 MSE(Ridge) + w^2 MSE(XGBoost) + 2w(1−w) mean(error_Ridge × error_XGBoost). The cross-product includes bias; correlation alone does not determine the optimal average. The identity was checked against all five saved scores to 1e-12.

| xgboost_weight | mse_from_cross_products | diversity_reduction_vs_weighted_parent_mse |
| --- | --- | --- |
| 0.000000 | 0.577621 | 0.000000 |
| 0.250000 | 0.573438 | 0.003252 |
| 0.500000 | 0.571423 | 0.004336 |
| 0.750000 | 0.571575 | 0.003252 |
| 1.000000 | 0.573896 | 0.000000 |

## Limitations

The parents share the exact seed-42 ten-fold assignments, with inner tuning already completed inside their training folds. This step learns no weights or estimator parameters. The parent pair was chosen using previous CV results, and the best of five weights is reported after seeing these OOF scores. Earlier EDA and repeated reuse of the same folds add selection optimism. Fold training sets overlap; fold SD and win counts are descriptive, not confidence intervals or significance tests. No test inputs, test targets, full-data fit, submission, temporal features, CatBoost or matrix completion are used here.

## Decision and next task

**Recommendation:** retain fixed averaging as a candidate for the later ensemble stage. Confirmation should evaluate fixed choices on an additional protocol, or learn blend weights using inner OOF predictions generated entirely within each outer training set. Splitting this existing global OOF table again does not recreate that fully nested procedure: some parent models trained on targets belonging to the new held-out subset. This step is complete; temporal feature design is the next separate task, not executed here.

## Artifacts and reproduction

| experiment_id | model_name | cv_id |
| --- | --- | --- |
| 20261111T181708073732Z_ridge_99_12659ee5 | Ridge Regression (99 Movies) | kfold_10_seed42_03f0072790fe1397 |
| 20261113T160739438458Z_oof_blend_xgb25_81150230 | OOF blend: 75% Ridge + 25% XGBoost | kfold_10_seed42_03f0072790fe1397 |
| 20261113T160739817880Z_oof_blend_xgb50_127e880e | OOF blend: 50% Ridge + 50% XGBoost | kfold_10_seed42_03f0072790fe1397 |
| 20261113T160740098108Z_oof_blend_xgb75_a30807c6 | OOF blend: 25% Ridge + 75% XGBoost | kfold_10_seed42_03f0072790fe1397 |
| 20261112T181459335879Z_xgb_user_control_3b37671f | XGBoost retuned control | kfold_10_seed42_03f0072790fe1397 |

Tables and figures: `outputs/experiments/reports/blend_4c8950b9b021/`. Fixed manifest: `outputs/experiments/oof_blending_round.json`. Each derived run stores parent fingerprints, source/environment snapshots, weights, fold scores and OOF predictions. Historical models and data remain unchanged.

Refresh without creating experiments:
```bash
PYTHONPATH=src .venv/bin/python -m competition.report_blending
```

Create a new set of fixed-weight derived runs (no training):
```bash
PYTHONPATH=src .venv/bin/python -m competition.blending --config configs/oof_blending.json
```

Replay one derived experiment from its exact archive, with a new ID and 1e-12 OOF agreement checks:
```bash
PYTHONPATH=src .venv/bin/python -m competition.train --reproduce EXPERIMENT_ID
```

A replay regenerates the weighted averages only; it does not refit either parent. The source data and generated experiment folders remain local and Git-ignored, as in previous phases.

## Verification

Archived-code blend replay verified: True. Maximum OOF prediction difference: 0. Scope: archived-code blend replay; no parent models retrained. Original model/data artifacts and the historical ledger prefix were preserved (772 file fingerprints checked). Evidence: outputs/experiments/oof_blending_verification.json.

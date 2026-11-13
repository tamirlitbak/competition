# Baseline results and experiment infrastructure

Generated from the saved experiments listed below (first run: 2026-11-10T17:36:41.285774+00:00). All numeric observations are computed from persisted results; rerun `PYTHONPATH=src .venv/bin/python -m competition.report` to refresh.

## Data and evaluation

Predict each user's 1-5 rating of *Miss Congeniality* from supplied movie ratings. The 10,000 labeled rows remain in their original order. The first 14 predictor movies are complete; zero in the other movie columns means missing. Dates and genres are not used in this baseline round. Test targets are unavailable, and the test set is not predicted or used to fit preprocessing.

Outer CV: `{"n_splits": 5, "random_state": 42, "shuffle": true}`. Every model uses the same saved fold assignment. Each user has exactly one OOF prediction. Mean CV RMSE is the arithmetic mean of five fold RMSEs; fold SD uses `ddof=1`. Overall OOF RMSE pools all squared errors before taking the square root. With equal fold sizes it is the square root of the mean fold MSE, so it need not equal mean CV RMSE.

All learned preprocessing is fitted within the training fold. Both all-99 models use movie-wise mean imputation, missingness indicators, and standard scaling. Indicators are created from missingness seen in the fitting sample. Standardization gives Ridge a comparable penalty across columns; the intercept is unpenalized. The 14-movie linear model needs no imputation. Dummy predicts its training-fold target mean.

Ridge inner CV: `{"n_splits": 5, "random_state": 42, "shuffle": true}`. Saved search settings: `{"alpha_grid": [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0, 1000000.0], "refine_points": 9}`. The broad logarithmic grid is refined around the best region; boundary expansion depends only on inner scores. Imputation and scaling are fitted again inside every inner training fold. Selection and evaluation use clipped RMSE. All predictions are clipped to [1, 5], with raw values retained.

## Model specifications

| model_name | features | preprocessing | hyperparameters |
| --- | --- | --- | --- |
| Dummy Regressor | No predictors (training-fold target mean) | None | strategy=mean |
| Linear Regression (14 Movies) | First 14 movie ratings | None | fit_intercept=True |
| Linear Regression (99 Movies) | All 99 movie ratings + missingness indicators | Fold-fitted movie means + missing indicators + standard scaling | fit_intercept=True |
| Ridge Regression (99 Movies) | All 99 movie ratings + missingness indicators | Fold-fitted movie means + missing indicators + standard scaling | Intercept; Cholesky solver; alpha by fold: [1778.28, 1778.28, 1778.28, 1778.28, 1778.28] |

## Performance

| model_name | fold_1_rmse | fold_2_rmse | fold_3_rmse | fold_4_rmse | fold_5_rmse | mean_cv_rmse | std_cv_rmse | overall_oof_rmse | training_rmse | validation_minus_training |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Dummy Regressor | 0.952652 | 0.962699 | 0.961896 | 0.970550 | 0.939962 | 0.957552 | 0.011702 | 0.957609 | 0.957480 | 0.000072 |
| Linear Regression (14 Movies) | 0.814046 | 0.823087 | 0.815357 | 0.829131 | 0.790397 | 0.814403 | 0.014745 | 0.814510 | 0.812699 | 0.001704 |
| Linear Regression (99 Movies) | 0.764637 | 0.769286 | 0.760777 | 0.782960 | 0.738413 | 0.763214 | 0.016200 | 0.763352 | 0.744333 | 0.018882 |
| Ridge Regression (99 Movies) | 0.761532 | 0.768363 | 0.758736 | 0.779968 | 0.736014 | 0.760923 | 0.016153 | 0.761060 | 0.746470 | 0.014453 |

**Observed:** Ridge Regression (99 Movies) has the lowest overall OOF RMSE, **0.761060**. Its advantage over the next model is 0.002292 RMSE. These are held-out predictions from the specified outer splits, not a score on the competition test set. Choosing the winner among these results adds model-selection uncertainty.

![Model comparison](../outputs/experiments/reports/8b7d4696b438/performance.png)

**Observed:** the leading model's mean validation-minus-training RMSE is 0.014453. Training RMSE averages predictions on the five outer training sets after fitting (and, for Ridge, tuning); it is an optimistic in-sample diagnostic, not a generalization estimate or a full-data model score. A gap reflects fitting flexibility and sample size; its presence alone does not prove harmful overfitting.

## Ridge tuning

| model_name | fold | alpha |
| --- | --- | --- |
| Ridge Regression (99 Movies) | 1 | 1778.279410 |
| Ridge Regression (99 Movies) | 2 | 1778.279410 |
| Ridge Regression (99 Movies) | 3 | 1778.279410 |
| Ridge Regression (99 Movies) | 4 | 1778.279410 |
| Ridge Regression (99 Movies) | 5 | 1778.279410 |

**Observed:** Ridge selected outer-fold alpha values 1778.28, 1778.28, 1778.28, 1778.28, 1778.28. Each alpha was selected using only the corresponding outer training users. The curves show mean inner-fold clipped RMSE; they are not additional outer performance estimates. The saved inner-search SD follows scikit-learn's population convention (ddof=0), while the reported outer-fold SD uses ddof=1. The five selected values describe a tuning procedure, not a single final alpha for deployment. A later full-data fit should repeat the same inner search on all training users.

![Inner Ridge search](../outputs/experiments/reports/8b7d4696b438/ridge_search.png)

## Clipping

| model_name | raw_oof_rmse | overall_oof_rmse | n_clipped | rmse_reduction |
| --- | --- | --- | --- | --- |
| Dummy Regressor | 0.957609 | 0.957609 | 0 | 0.000000 |
| Linear Regression (14 Movies) | 0.814510 | 0.814510 | 0 | 0.000000 |
| Linear Regression (99 Movies) | 0.763652 | 0.763352 | 68 | 0.000300 |
| Ridge Regression (99 Movies) | 0.761168 | 0.761060 | 37 | 0.000109 |

**Observed:** clipping changed 105 predictions across the selected experiments. The largest OOF RMSE reduction was 0.000300, for Linear Regression (99 Movies). Because all true ratings lie in [1, 5], projecting predictions into that interval cannot increase squared error for any observation. Raw predictions remain saved for diagnosis; no rounding to integer ratings is performed.

## Paired fold improvements

| comparison | folds_improved | mean_rmse_reduction | min_reduction | max_reduction | fold_1_reduction | fold_2_reduction | fold_3_reduction | fold_4_reduction | fold_5_reduction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| linear_14 versus dummy | 5 | 0.143148 | 0.138606 | 0.149565 | 0.138606 | 0.139612 | 0.146539 | 0.141419 | 0.149565 |
| linear_99 versus linear_14 | 5 | 0.051189 | 0.046171 | 0.054579 | 0.049409 | 0.053802 | 0.054579 | 0.046171 | 0.051984 |
| ridge_99 versus linear_99 | 5 | 0.002292 | 0.000923 | 0.003105 | 0.003105 | 0.000923 | 0.002041 | 0.002992 | 0.002398 |

**Observed:** linear_14 versus dummy: lower RMSE in 5/5 folds; mean reduction 0.143148. linear_99 versus linear_14: lower RMSE in 5/5 folds; mean reduction 0.051189. ridge_99 versus linear_99: lower RMSE in 5/5 folds; mean reduction 0.002292.

**Interpretation:** positive reductions favor the candidate. Fold errors share training data, so the fold SD is descriptive variation, not a confidence interval; five paired results do not justify a strong significance claim. The first-14 to all-99 comparison changes both movie coverage and missingness indicators. An ablation is needed to isolate the value of the indicators.

## Initial error analysis

**Observed:** for Ridge Regression (99 Movies), actual rating 1 has the largest subgroup RMSE (1.8495; n=213). Users with actual rating 1 receive a mean prediction of 2.753 (n=213), while those with rating 5 receive 4.138 (n=1,896). Its OOF prediction SD is 0.570, compared with target SD 0.958.

**Interpretation:** predictions have less spread than observed outcomes, with residual error at the extremes. Squared-error regression estimates a conditional mean, which can have smaller variance than the outcome. This target-conditioned view is not a calibration test conditional on predicted values, and it does not justify stretching predictions or balancing target classes without new validation.

![Errors by rating](../outputs/experiments/reports/8b7d4696b438/rating_errors.png)

**Observed:** for Ridge Regression (99 Movies), the Spearman correlation between missing-rating count and absolute OOF error is 0.036. The highest-error missingness bin is 30-99 missing movies (RMSE 0.8293; n=1,098).

**Limitation:** group sizes and target composition differ. This association cannot establish that missingness causes error or that a new missingness feature will improve the model. The existing indicators already encode which movies are missing, while these bins summarize only how many.

![Errors by missingness](../outputs/experiments/reports/8b7d4696b438/missingness_errors.png)

## Limitations and next steps

The instructor's **0.7769** is a competition **test-set** RMSE and is not directly comparable to these CV scores. No claim about beating that test benchmark is supported here. The earlier target-aware EDA used all labeled observations: nested CV prevents alpha-tuning leakage but cannot undo prior exploratory exposure. These results do not estimate the improvement from each feature group separately.

**Next hypotheses to test:** retain these splits and use the strongest baseline as the comparison point. First isolate missingness indicators with an all-99 ablation, then compare permitted user summaries and date features one group at a time. Only subsequent experiments can establish incremental value. Keep transformations and any feature selection within training folds. If many choices are made using these same CV results, add an independent confirmation procedure. No test predictions or submission files were created.

## Saved experiments and reproducibility

| experiment_id | model_name | cv_id | code_hash |
| --- | --- | --- | --- |
| 20261110T173641285774Z_dummy_c23f6057 | Dummy Regressor | kfold_5_seed42_cb140336df6d5354 | 58b9f6cdf2605fd87a79cf7144240b3a2799100e8127cfcd61c66a4f4cc412ab |
| 20261110T173641784927Z_linear_14_9defcac3 | Linear Regression (14 Movies) | kfold_5_seed42_cb140336df6d5354 | 58b9f6cdf2605fd87a79cf7144240b3a2799100e8127cfcd61c66a4f4cc412ab |
| 20261110T173642177471Z_linear_99_e2238afb | Linear Regression (99 Movies) | kfold_5_seed42_cb140336df6d5354 | 58b9f6cdf2605fd87a79cf7144240b3a2799100e8127cfcd61c66a4f4cc412ab |
| 20261110T173642871256Z_ridge_99_460fdecb | Ridge Regression (99 Movies) | kfold_5_seed42_cb140336df6d5354 | 58b9f6cdf2605fd87a79cf7144240b3a2799100e8127cfcd61c66a4f4cc412ab |

The central `outputs/experiments/experiment_log.csv` records completed experiments without replacing prior rows. Each run directory contains its configuration, metadata, code snapshot, environment record, fold scores, and raw/clipped OOF predictions; Ridge also stores all inner-search results. `row_id` is zero-based and `source_row` is the one-based line in the original training files. Do not use either as a feature. See README for run and replay commands. Numerical result tables and figures for this report are stored in `outputs/experiments/reports/8b7d4696b438/`. The manifest `outputs/experiments/baseline_round.json` fixes the experiments shown here; subsequent replay runs can append to the registry without changing this comparison.

## Method references

The implementation follows scikit-learn's [Pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html), [SimpleImputer](https://scikit-learn.org/stable/modules/generated/sklearn.impute.SimpleImputer.html), and [nested cross-validation](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html) documentation.

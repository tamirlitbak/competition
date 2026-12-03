# Target-aware collaborative research and next submission

**Recommended submission:** Ten-member nested ensemble. Its pooled RMSE on 10,000 held-out training predictions is **0.744392**, a gain of **0.000479** over the scored ensemble's matched OOF predictions. The course returned **0.74068** for Ensemble 1. The team reported an official test RMSE of **0.74074** for Ensemble 2 on 2026-11-27. The change from Ensemble 1 was **+0.00006** (Ensemble 2 minus Ensemble 1).

## Matched comparisons

| Model | OOF RMSE | Gain vs incumbent | Folds improved | 80% incumbent + 20% model |
| --- | ---: | ---: | ---: | ---: |
| Official incumbent | 0.744871 | — | — | — |
| Joint target-inclusive matrix factorization | 0.757644 | -0.012773 | 0/10 | 0.744890 |
| Taste and chronology kernel (initial range) | 0.746579 | -0.001708 | 1/10 | 0.744467 |
| Taste and chronology kernel (expanded range) | 0.746294 | -0.001423 | 2/10 | 0.744557 |
| Transfer from similar films | 0.750878 | -0.006007 | 1/10 | 0.744648 |
| Conditional categorical energy model | 0.762106 | -0.017234 | 0/10 | 0.745534 |
| Within-occasion kernel | 0.746752 | -0.001881 | 1/10 | 0.744521 |
| Nine-member nested ensemble | 0.744421 | +0.000451 | 8/10 | 0.744665 |
| Ten-member nested ensemble | 0.744392 | +0.000479 | 7/10 | 0.744650 |
| Ten-member ensemble with rating-scale calibration | 0.744479 | +0.000393 | 6/10 | 0.744597 |

Positive gain means lower error. The last column is a fixed-weight sensitivity check using bounded OOF predictions. It is descriptive. The export candidate uses the nested weights listed below. All models use the same shuffled ten-fold assignment, seed 42.

## What was tested

- **Joint factorization.** Alternating ridge solves fitted stable and target-day movie loadings for 100 movies, including the training target with weight three. Each user's prediction solves for their factors from only 99 auxiliary movies. A CatBoost correction learned from internal cross-fitted residuals.
- **Session kernel.** The exact kernel compares imputed tastes, ordinal response patterns, observation indicators, rating chronology and time-local surprises. Movie relevance and scaling are learned inside each fitting set. Linear, quadratic and radial similarities are combined. The initial internal search reached its upper penalty bound in every fold, prompting a separate expanded search.
- **Proxy-film transfer.** Each internal fitting split identified eight related auxiliary films. The shared CatBoost correction learned from errors on the target and sampled auxiliary queries. Each query's own rating was removed from every predictor. Original users stayed together across all inner and outer boundaries.
- **Categorical energy model.** Tied five-category movie embeddings model long-term preferences and time-local preferences. Each update predicts the target and eight observed auxiliary ratings, hiding the queried film from its context. The prediction is the mean of its five-star distribution.
- **Occasion kernel.** Within a person's rating day, compare each movie to its peers by rating level, percentile, surprise and composition. Partial pooling stabilizes small sessions. Compare the target day with the nearest earlier and later observed occasions. The same exact kernel solver and five-penalty internal search evaluate this addition.

For each outer fold, 6,750 users fit the new ensemble members used in calibration and 2,250 others supplied calibration predictions. Final outer predictions came from parents trained on 9,000 users. The new ensemble reused checksummed inner predictions from unchanged members. Two historical anchor shares remained at 16% and 8%. The other members used nonnegative weights summing to the remaining 76%, with the existing shrinkage penalty.

The expanded kernel selected penalties of 8 in 5 folds, 16 in 5 folds. Adding the occasion kernel to the nine-member ensemble reduced pooled OOF RMSE by 0.000028. A separate six-covariate ridge correction allowed the forecast to change with the user’s rating level, spread and target-day context. Coefficients were shrunk toward zero and fitted on internal calibration users. The corrected ensemble scored 0.000086 higher than the selected ensemble. The matrix factorization and energy challengers also failed to improve the scored ensemble at a fixed 20% share.

## Evidence for the recommendation

| Fold | Scored ensemble | Recommended ensemble | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 0.757005 | 0.756173 | +0.000832 |
| 2 | 0.738350 | 0.738965 | -0.000615 |
| 3 | 0.755093 | 0.754631 | +0.000462 |
| 4 | 0.742744 | 0.743117 | -0.000373 |
| 5 | 0.740880 | 0.741783 | -0.000903 |
| 6 | 0.745180 | 0.744594 | +0.000586 |
| 7 | 0.770701 | 0.769542 | +0.001159 |
| 8 | 0.753939 | 0.752186 | +0.001753 |
| 9 | 0.713968 | 0.712587 | +0.001381 |
| 10 | 0.729337 | 0.728849 | +0.000487 |

The approximate 95% paired interval for the OOF RMSE gain is **[-0.000235, +0.001193]**. This user-level delta-method calculation treats the two sets of predictions as fixed. Overlapping training folds, adaptive model development, and deployment on a new population introduce additional uncertainty. The hidden-test gain can differ in size or direction.

| True stars | Users | Incumbent RMSE | New RMSE |
| ---: | ---: | ---: | ---: |
| 1 | 213 | 1.7807 | 1.7818 |
| 2 | 865 | 1.1203 | 1.1192 |
| 3 | 3378 | 0.5976 | 0.5967 |
| 4 | 3648 | 0.4971 | 0.4966 |
| 5 | 1896 | 0.9412 | 0.9411 |

Each subgroup is defined by its observed outcome. These outcomes are unavailable at prediction time.

## Deployment and reproduction

Weights learned from the full training OOF table were applied to full-data component predictions. Previously scored components were reused by checksum. The file contains 2,931 continuous predictions in source order with range **[1.345352, 4.977827]**.

| Member | Deployed weight |
| --- | ---: |
| cf_cat_direct | 19.1% |
| xgb_115_nested | 16.0% |
| cf_occasion_kernel | 14.9% |
| cf_session_kernel_wide | 13.7% |
| cf_proxy_boost | 12.7% |
| cf_attention | 8.0% |
| cf_session_mf | 7.9% |
| cf_cat_resid | 5.0% |
| cf_multiview | 2.7% |
| cf_covariance | 0.0% |

Experiment ID: `20261120T143312428011Z_cf_occasion_portfolio_b8779cc6`. Submission SHA-256: `f821935d1a62ae41296824d53f021f1349ac37364e77ae7e8e22168e55898667`.

```bash
PYTHONPATH=src .venv/bin/python -m competition.train --reproduce 20261120T143312428011Z_cf_occasion_portfolio_b8779cc6
PYTHONPATH=src .venv/bin/python -m competition.research_ensemble --export 20261120T143312428011Z_cf_occasion_portfolio_b8779cc6
PYTHONPATH=src .venv/bin/python -m competition.report_target_research
```

The [round index](target_research_round.json) pins all experiment IDs. The local file is [predictions.txt](../outputs/submissions/20261120T143312428011Z_cf_occasion_portfolio_b8779cc6/predictions.txt). Experiment and submission directories are excluded from Git.

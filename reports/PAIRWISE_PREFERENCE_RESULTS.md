# Learning within-user movie preferences

The pair-pretrained model identified the preferred auxiliary film on 77.55% of 319,936 sampled untied comparisons from 9,998 held-out users. The same encoder before pair training reached 75.65%.

## Target rating on the shared outer folds

| Model | Pooled OOF RMSE | Folds 5–10 RMSE | Gain vs Ensemble 2 | Folds won vs Ensemble 2 |
| --- | ---: | ---: | ---: | ---: |
| Ensemble 2 | 0.744392 | 0.741804 | +0.000000 | — |
| Existing residual CatBoost | 0.747433 | 0.745880 | -0.003041 | 1/10 |
| No pair training | 0.748142 | 0.746207 | -0.003750 | 0/10 |
| Pair-pretrained | 0.748795 | 0.746563 | -0.004403 | 0/10 |
| 20% control | 0.744504 | 0.742046 | -0.000112 | 4/10 |
| 20% pretrained | 0.744615 | 0.742117 | -0.000223 | 2/10 |
| Nested control | 0.744464 | 0.741835 | -0.000072 | 3/10 |
| Nested pretrained | 0.744488 | 0.741819 | -0.000095 | 1/10 |

Positive gain means lower RMSE. Fold win counts treat differences below half a millionth as ties. The fixed blend averages bounded forecasts at 80/20. In each nested ensemble the original eight adjustable members and the added member compete for 76% of the weight on 2,250 internal users. The 16% XGBoost and 8% attention shares are fixed. Folds 5–10 are a consistency check on historical CV.

| Matched comparison | OOF gain from pair learning | Approximate paired 95% interval | Folds won |
| --- | ---: | ---: | ---: |
| Pair-pretrained vs No pair training | -0.000653 | [-0.001743, +0.000437] | 4/10 |
| 20% pretrained vs 20% control | -0.000111 | [-0.000328, +0.000106] | 4/10 |
| Nested pretrained vs Nested control | -0.000024 | [-0.000181, +0.000133] | 3/10 |
| 20% pretrained vs Ensemble 2 | -0.000223 | [-0.000550, +0.000105] | 2/10 |
| Nested pretrained vs Ensemble 2 | -0.000095 | [-0.000252, +0.000061] | 1/10 |

Intervals use matched users and treat the stored predictions as fixed. Training sets overlap and the same ten folds have been used in earlier rounds. The official hidden-test gap requires a course score.

## Auxiliary task and transfer

| Predictor | Pair accuracy | Pair log loss |
| --- | ---: | ---: |
| Training movie means | 70.75% | — |
| Frozen initial encoder | 75.65% | 0.52414 |
| Pair-trained encoder | 77.55% | 0.46593 |

Each eligible user supplied 12 randomly ordered, untied pairs per epoch for 20 fixed epochs. Sampling was uniform among that user's eligible pairs, with replacement. Users whose ratings were all tied still participated in target-star training and evaluation. The same 32 sampled comparisons per eligible outer-validation user were scored by both encoders. They are repeated measurements within users.

Both arms initialized 16-dimensional item loadings and film means from auxiliary ratings of outer-training users. A film's utility combines its bias, the user's persistent taste and a taste profile weighted toward its supplied rating date. Binary cross-entropy on the difference in utility trains the encoder with AdamW. Both query ratings and their evidence contributions are hidden in every pair. Dates of both queries are available. The control freezes the same factor initialization.

The pretraining arm used 2,159,520 to 2,159,760 sampled comparisons per outer fit. Repeated draws and pairs sharing a user are dependent.

The target head receives global and target-day vectors, 99 auxiliary utilities evaluated at the target date with the film itself excluded, and gaps between predicted and observed within-user ranks. Each arm adds these features to the same residual CatBoost procedure. A cross-fitted collaborative ridge supplies its baseline forecast. The supervised head learns continuous target stars using training users. All reported forecasts are clipped to [1, 5].

## Decision

Pair training changed ranking accuracy by +1.90 percentage points and won the ranking comparison in 10/10 folds. It raised standalone target RMSE by 0.000653 against the matched control. Its target RMSE was 0.001362 higher than the earlier residual CatBoost without the additional encoder views.

Retain the scored submissions. Neither pair-pretrained ensemble met the OOF screen of improving overall, improving on folds 5–10, winning at least four of those six, and beating its matched control on pooled RMSE.
The added member's mean effective weight in nested control was 8.13% (range 0.00% to 35.80%).
The added member's mean effective weight in nested pretrained was 6.32% (range 0.00% to 38.70%).

## Transfer across personal rating scales

These two dispersion groups were defined in the previous shared-error round. Both columns use the same users; subgroup scores are descriptive.

| Personal auxiliary rating SD | Users | Control target RMSE | Pretrained target RMSE |
| --- | ---: | ---: | ---: |
| Above 0.5 through 0.7 | 1,103 | 0.612781 | 0.614094 |
| Above 1.3 | 212 | 1.093091 | 1.099704 |

## Reproduction

Data use was limited to training users, auxiliary movie ratings and supplied dates. No test predictions were generated. The [experiment index](pairwise_round.json) pins each parent, model and ensemble run. Their folders contain predictions in original row order, fold scores, settings and source snapshots. The report verifies the evaluation-pair fingerprints, parent blends, calibration row IDs and outer scores.

```sh
PYTHONPATH=src .venv/bin/python -m competition.train --reproduce EXPERIMENT_ID
PYTHONPATH=src .venv/bin/python -m competition.report_pairwise
```

A separate refit from the archived source reproduced fold 1 on 1,000 held-out users. The largest absolute difference in bounded forecasts was 0.0e+00; the diagnostic pairs, accuracy and log loss matched as well.

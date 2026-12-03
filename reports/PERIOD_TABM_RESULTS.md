# TabM, Ridge and movie-quarter ratings

The primary reference is Ensemble 1, the best official submission. Ensemble 2 is the secondary reference. Positive gains below mean lower pooled OOF RMSE. The official scores are 0.74068 and 0.74074, respectively.

| Candidate | Standalone OOF | 80% Ensemble 1 + 20% candidate | Gain vs E1 | 80% Ensemble 2 + 20% candidate | Gain vs E2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reference alone | — | 0.744871 | — | 0.744392 | — |
| Ridge, existing | 0.757213 | 0.745842 | -0.000970 | 0.745515 | -0.001123 |
| Ridge, with quarters | 0.756995 | 0.745844 | -0.000972 | 0.745530 | -0.001137 |
| TabM, existing | 0.754477 | 0.745386 | -0.000515 | 0.745095 | -0.000703 |
| TabM, with quarters | 0.756910 | 0.745735 | -0.000864 | 0.745452 | -0.001059 |

## Paired comparisons

| Change | Standalone gain | Gain within Ensemble 1 blend | Gain within Ensemble 2 blend |
| --- | ---: | ---: | ---: |
| Ridge, existing → Ridge, with quarters | +0.000218 | -0.000002 | -0.000015 |
| TabM, existing → TabM, with quarters | -0.002432 | -0.000349 | -0.000356 |
| Ridge, existing → TabM, existing | +0.002736 | +0.000455 | +0.000420 |
| Ridge, with quarters → TabM, with quarters | +0.000085 | +0.000108 | +0.000078 |

| Candidate blended into E1 | Folds improved | Pooled gain on folds 5–10 | Approx. paired 95% interval for pooled gain |
| --- | ---: | ---: | --- |
| Ridge, existing | 0/10 | -0.000928 | [-0.001455, -0.000485] |
| Ridge, with quarters | 1/10 | -0.000818 | [-0.001450, -0.000494] |
| TabM, existing | 2/10 | -0.000553 | [-0.000985, -0.000045] |
| TabM, with quarters | 0/10 | -0.000782 | [-0.001353, -0.000374] |

Consider the candidate for further validation if the fixed Ensemble 1 blend gains at least 0.0003 pooled, wins at least 6/10 folds, and improves on folds 5-10 pooled. The threshold is a practical development decision, not a significance test.

Keep the existing submissions. No candidate met the rule.
TabM with the existing features was the strongest individual candidate. The quarter-relative features slightly improved standalone Ridge and increased standalone TabM error. Neither learner improved an ensemble.

As a post-hoc diagnostic, we also minimized the pooled squared error over every fixed two-model convex weight directly on the same OOF labels. The optimal candidate shares across the eight pairs ranged from 0.000% to 0.000%. This optimistic bound applies only to these saved forecasts and these users. The primary evaluation used the original 20% share.

The intervals condition on fixed OOF predictions. The historical folds have been reused throughout the competition. The six follow-up folds offer a consistency check on this development sample.

## Checking for a systematic Ensemble 1 error

For each user, average the difference between the quarter-specific and movie-wide expected ratings of the movies they rated. Quintiles are defined on folds 1–4 and applied unchanged to folds 5–10. The cells below give mean observed target minus Ensemble 1 prediction. A positive value indicates underprediction.

| Users | Correlation with signed error | Lowest fifth | 2 | 3 | 4 | Highest fifth |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Folds 1–4 | +0.0283 | -0.0361 | -0.0308 | +0.0400 | +0.0216 | +0.0043 |
| Folds 5–10 | -0.0064 | -0.0022 | +0.0086 | +0.0092 | -0.0164 | +0.0034 |

## Ensemble 1 gains by number of rated predictor movies

| Coverage | Users | Ridge | Ridge + quarters | TabM | TabM + quarters |
| --- | ---: | ---: | ---: | ---: | ---: |
| ≤60 | 433 | -0.002218 | -0.001462 | -0.002107 | -0.002849 |
| 61–80 | 2,638 | -0.001386 | -0.001425 | -0.001152 | -0.001467 |
| 81–99 | 6,929 | -0.000714 | -0.000757 | -0.000145 | -0.000478 |

## Methods and reproduction

Features come from the existing 115-column recipe (99 film ratings plus user and local-time summaries). The extended input adds 99 deviations from the expected rating of the same movie in its actual calendar quarter. Cell sums and counts are pooled toward the movie mean with 40 pseudo-ratings. Both reference means exclude the user when constructing fitting features. Held-out users use the frozen fitting-set means, and an unseen quarter uses the movie-wide mean. Missing values are mean-imputed and scaled within the fitting sample. Both arms receive the same indicators for original missing values. The raw quarter codes only index the lookup.

Ridge selects its quadratic penalty per fitting user. TabM 0.0.3 uses eight members, two 96-unit layers, 15% dropout and AdamW. The loss averages member-wise squared errors against standardized target stars. The prediction averages the members, returns to the star scale and is clipped to [1,5]. Both learners tune on the same 1,800 internal users relying only on 7,200 fitting users, then refit on all 9,000 outer training users. Period means, scalers, imputation and TabM target normalization are fitted again at each level. Each of the 10,000 training users has one outer prediction per candidate. Separate first-fold replays from the source archives reselected the same penalty and epoch count for the two quarter-enhanced models and exactly reproduced all 1,000 raw validation forecasts in each case.

| Method | Selected penalty per user or epochs, folds 1 through 10 |
| --- | --- |
| Ridge, existing | 0.2, 0.6, 0.2, 0.2, 0.2, 0.2, 0.6, 0.2, 0.2, 0.2 |
| Ridge, with quarters | 0.2, 0.6, 0.2, 0.6, 0.2, 0.2, 0.6, 0.2, 0.2, 0.6 |
| TabM, existing | 8, 8, 12, 6, 12, 6, 6, 8, 8, 6 |
| TabM, with quarters | 6, 4, 12, 4, 12, 8, 4, 8, 6, 6 |

[Experiment settings](../configs/period_tabm.json) · [Frozen run IDs](period_tabm_round.json) · [Official TabM implementation](https://github.com/yandex-research/tabm)

Rebuild the report or replay an individual run from the repository root.

```bash
PYTHONPATH=src .venv/bin/python -m competition.report_period_tabm
PYTHONPATH=src .venv/bin/python -m competition.train --reproduce EXPERIMENT_ID
```

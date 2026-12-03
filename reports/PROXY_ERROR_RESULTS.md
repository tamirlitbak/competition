# Do personal proxy-film errors help Ensemble 1?

Ensemble 1 remains the best official submission at **0.74068**. The signed gain below is incumbent RMSE minus corrected RMSE.

| Matched OOF result | Ensemble 1 | Corrected | Gain | Wins |
| --- | ---: | ---: | ---: | ---: |
| All 10,000 users | 0.744871 | 0.744976 | -0.000105 | 4/10 |
| Folds 5–10 | 0.742550 | 0.742614 | -0.000064 | 2/6 |

The approximate paired 95% interval for the pooled gain is [-0.000610, +0.000400]. It conditions on the predictions and omits uncertainty from repeated research on these users. The point estimate misses the practical rule of a gain of 0.0003, wins in at least six folds and a positive follow-up gain. Keep Ensemble 1.

## How the correction was learned

Three titles were fixed from the historical EDA. Each movie is predicted by the existing query-specific ridge using the other 98 movie columns and dates, including proximity to the supplied proxy date. The masked movie's rating is used only to form the auxiliary response and, after prediction, the observed minus predicted star error. The signal is the unweighted mean across a user's available proxy errors. Sweet Home Alabama is complete.

Inside each outer split, 6,750 users fit the auxiliary regressions and 2,250 separate users calibrate one slope, shrunk toward zero with penalty 200 and constrained to ±0.25. No intercept is added. The auxiliary regressions are refitted on all 9,000 outer training users before scoring the 1,000 outer validation users.

The internal reference uses the original five adjustable member recipes plus the original attention model. The cached fixed-recipe XGBoost on the same 115 features fills its 16% slot on calibration users. Adaptive weights are estimated on the other four fifths of the calibration group for each fifth scored. This approximation avoids redoing the historical nested XGBoost search. All final corrections are added to the actual archived seven-member Ensemble 1 forecast, clipped to [1,5], and compared user by user.

| Auxiliary film | Users with rating | Proxy-star RMSE | Correlation of surprise with signed E1 residual |
| --- | ---: | ---: | ---: |
| The Wedding Planner | 8,678 | 0.7258 | +0.0094 |
| Two Weeks Notice | 8,719 | 0.7423 | +0.0246 |
| Sweet Home Alabama | 10,000 | 0.7538 | -0.0003 |

## Size of the remaining signal

Even choosing the common slope after observing all 10,000 true target ratings gave +0.02983 and a gain of 0.000115. Letting each outer fold pick its own slope after observing its answers gave an optimistic gain of 0.000454. These are in-sample optima for this fixed signal. Neither is a deployable validation score or a bound on the hidden-test result. The calculation minimizes the exact squared error between consecutive clipping breakpoints.

| Outer fold | Learned slope | Ensemble 1 RMSE | Corrected RMSE | Gain |
| ---: | ---: | ---: | ---: | ---: |
| 1 | +0.0708 | 0.757005 | 0.757026 | -0.000021 |
| 2 | +0.0068 | 0.738350 | 0.738219 | +0.000131 |
| 3 | +0.0782 | 0.755093 | 0.756912 | -0.001819 |
| 4 | +0.0338 | 0.742744 | 0.741664 | +0.001081 |
| 5 | +0.0618 | 0.740880 | 0.741040 | -0.000160 |
| 6 | +0.1058 | 0.745180 | 0.745174 | +0.000006 |
| 7 | +0.0175 | 0.770701 | 0.770795 | -0.000094 |
| 8 | +0.0285 | 0.753939 | 0.754097 | -0.000157 |
| 9 | +0.0048 | 0.713968 | 0.713906 | +0.000062 |
| 10 | +0.0145 | 0.729337 | 0.729372 | -0.000035 |

## Reproduction

The original-order OOF file, individual film errors, calibration samples and coefficients are saved under the experiment ID. The archived-code replay reproduced all 10,000 forecasts.

[Configuration](../configs/proxy_errors.json) · [Pinned experiment IDs](proxy_errors_round.json)

```bash
PYTHONPATH=src .venv/bin/python -m competition.train --reproduce 20261130T180834918131Z_e1_proxy_errors_3b7ddc9f
PYTHONPATH=src .venv/bin/python -m competition.report_proxy_errors
```

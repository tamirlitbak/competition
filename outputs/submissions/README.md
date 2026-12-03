# Competition submissions

Open the prediction file beside this index in PyCharm or Finder. Each filename is a relative shortcut to the original export with one rating per test user in the supplied row order.

| Submission and research report | Local prediction file | 10-fold OOF RMSE | Official test RMSE | Training configuration |
| --- | --- | ---: | ---: | --- |
| [Ensemble 1 · Collaborative filtering](../../reports/COLLABORATIVE_FILTERING_RESULTS.md) | `ensemble_01_collaborative.txt` | 0.744871 | 0.74068 | [Collaborative ensemble](../../configs/research_ensemble.json) |
| [Ensemble 2 · Session kernels and proxy films](../../reports/TARGET_AWARE_RESEARCH.md) | `ensemble_02_kernels_and_proxy_films.txt` | 0.744392 | 0.74074 | [Occasion ensemble](../../configs/occasion_portfolio.json) |
| [Ensemble 3 · Proxy-film averaging](../../reports/COMPONENT_BAGGING_RESULTS.md) | `ensemble_03_proxy_film_bagging.txt` | 0.744270 | 0.74092 | [Component bagging](../../configs/focused_component_bagging.json) |

Ensemble 1 combined seven predictors. Ensemble 2 added two models based on user similarity and a model that learns from related films. Ensemble 3 retains the Ensemble 2 weights and averages the proxy-film component across training samples. The [course score record](../../reports/submission_scores.json) contains the official results received so far.

## Find the exact experiment

| Submission | Experiment ID |
| --- | --- |
| Ensemble 1 | `20261118T181827393430Z_cf_nested_portfolio_77ba63a4` |
| Ensemble 2 | `20261120T143312428011Z_cf_occasion_portfolio_b8779cc6` |
| Ensemble 3 | `20261130T172310280158Z_bagged_proxy_in_e2_6ecfb916` |

Search for the ID in `outputs/experiments/experiment_log.csv`. The matching directory under `outputs/experiments/` holds the out-of-fold predictions, fold metrics and blend weights. The directory with the same ID beside this index holds the original `predictions.txt`, `components.csv` and `manifest.json`.

## Ensemble 3 submission receipt

Submitted on November 30, 2026 to `Predictions!A1:A2931`. Column A was empty before submission. A fresh export from the saved sheet matched all 2,931 local values in source order to within 1e-14. Columns B through D matched the pre-submission export exactly. The team reported an official test RMSE of **0.74092** on December 3, 2026.

Prediction file SHA-256: `e4a907397d2149d8a0832b8bd21a488bf387888a0cba87444e0aa78d06be986f`.

To regenerate the file from its recorded experiment and the scored Ensemble 2 export, run this command at the project root:

```sh
PYTHONPATH=src .venv/bin/python -m competition.export_proxy_bagging
```

## Future submissions

Give each newly submitted version the next number and a short description, for example `ensemble_04_<description>.txt`. Add its report, experiment ID, OOF RMSE and official score to this index. Use **Pending** until the course returns the score. Numbers follow submission order and stay with the same prediction file as new submissions are added.

The prediction files and their shortcuts are local. When restoring the project on another computer, restore the export directories first. To recreate missing shortcuts, run the matching command from `outputs/submissions/`. An existing name is preserved.

```sh
ln -s 20261118T181827393430Z_cf_nested_portfolio_77ba63a4/predictions.txt ensemble_01_collaborative.txt
ln -s 20261120T143312428011Z_cf_occasion_portfolio_b8779cc6/predictions.txt ensemble_02_kernels_and_proxy_films.txt
ln -s 20261130T172310280158Z_bagged_proxy_in_e2_6ecfb916/predictions.txt ensemble_03_proxy_film_bagging.txt
```

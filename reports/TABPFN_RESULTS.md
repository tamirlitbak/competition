# TabPFN-3.5-Fast on all ten folds

The prespecified comparison gives TabPFN a 25% share in each of the two previously submitted ensembles. Every score below uses the same 10,000 held-out users. The weight was fixed before the single-fold pilot.

| Model | Overall OOF RMSE | Mean fold RMSE | Fold SD | Change against its ensemble | Folds improved |
| --- | ---: | ---: | ---: | ---: | ---: |
| TabPFN-3.5-Fast | 0.758884 | 0.758715 | 0.016837 | — | — |
| Ensemble 1 | 0.744871 | 0.744720 | 0.015848 | — | — |
| Ensemble 1 + 25% TabPFN | 0.745976 | 0.745822 | 0.015970 | +0.001105 | 1/10 |
| Ensemble 2 | 0.744392 | 0.744243 | 0.015733 | — | — |
| Ensemble 2 + 25% TabPFN | 0.745627 | 0.745474 | 0.015921 | +0.001234 | 0/10 |

**Decision.** Keep the existing ensembles for submission. Adding TabPFN at the prespecified weight raised pooled error for both. The single-fold gain for Ensemble 1 did not carry over to folds 2–10.

A negative change means lower error. Pooling only folds 2–10, which followed the feasibility pilot, gives RMSE changes of +0.001267 for Ensemble 1 and +0.001371 for Ensemble 2. Fold SD describes variation across splits. Reusing the competition folds for successive research rounds limits how precisely a small difference predicts a future score.

The official course test RMSEs remain 0.74068 for Ensemble 1 and 0.74074 for Ensemble 2. Only a new course score could establish the test RMSE of a TabPFN blend. [Official results](submission_scores.json)

## Computation and validation

The local Apple M2 GPU used TabPFN-3.5-Fast with four estimators, 115 predictors and the complete 9,000-user training fold. Each of the ten saved seed-42 splits held out 1,000 users. Fold 1 came from the completed pilot checkpoint. Smaller internal feature-processing blocks kept the network within its original GPU memory budget.

Measured fit and prediction time summed to 6.60 minutes over the ten folds. The maximum sampled Metal driver allocation was 2.49 GiB. The minimum and maximum clipped TabPFN predictions were 1.1417 and 4.9329. Clipping affected 0 predictions.

All parent and blend predictions were checked against the saved row IDs, fold numbers and target ratings. Every user contributed exactly one OOF prediction. The blended results reuse already-clipped predictions with identical row order. Evaluation used only the training files.

## Fold-level RMSE

| Fold | TabPFN | Ensemble 1 | E1 + 25% | Ensemble 2 | E2 + 25% |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.764985 | 0.757005 | 0.756672 | 0.756173 | 0.756194 |
| 2 | 0.758034 | 0.738350 | 0.740784 | 0.738965 | 0.741406 |
| 3 | 0.769922 | 0.755093 | 0.756274 | 0.754631 | 0.756031 |
| 4 | 0.760999 | 0.742744 | 0.744870 | 0.743117 | 0.744970 |
| 5 | 0.752691 | 0.740880 | 0.741642 | 0.741783 | 0.742302 |
| 6 | 0.757049 | 0.745180 | 0.745890 | 0.744594 | 0.745256 |
| 7 | 0.788202 | 0.770701 | 0.772771 | 0.769542 | 0.771904 |
| 8 | 0.766056 | 0.753939 | 0.754178 | 0.752186 | 0.752907 |
| 9 | 0.723294 | 0.713968 | 0.713992 | 0.712587 | 0.712908 |
| 10 | 0.745923 | 0.729337 | 0.731149 | 0.728849 | 0.730859 |

## Saved experiments

[TabPFN configuration](../configs/tabpfn_35_fast_low_memory.json) · [All original-order OOF predictions](../outputs/experiments/20261127T141019094973Z_tabpfn_35_fast_115_low_memory_3a75a54a/oof_predictions.csv) · [Comparison table](../outputs/experiments/20261127T141019094973Z_tabpfn_35_fast_115_low_memory_3a75a54a/full_comparison.csv) · [Per-fold differences](../outputs/experiments/20261127T141019094973Z_tabpfn_35_fast_115_low_memory_3a75a54a/comparison_by_fold.csv)

Each row of the experiment ledger records a completed run. The following IDs identify the local archived code, configuration and predictions.

- TabPFN-3.5-Fast — `20261127T141019094973Z_tabpfn_35_fast_115_low_memory_3a75a54a`
- Ensemble 1 + 25% TabPFN — `20261127T142004994424Z_ensemble_1_tabpfn25_e18b97fa`
- Ensemble 2 + 25% TabPFN — `20261127T142005447624Z_ensemble_2_tabpfn25_3190f489`

To repeat a run using its archived source and configuration, run the following from the repository root with its experiment ID. The blend replays require the local parent OOF artifacts.

```sh
PYTHONPATH=src .venv/bin/python -m competition.train --reproduce EXPERIMENT_ID
```

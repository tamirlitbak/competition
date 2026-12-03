# Focused subsample averaging in Ensemble 2

Averaging both components lowered pooled OOF RMSE by **0.000037** over 10,000 users. The joint candidate improved in **6/10** folds. The approximate 95% paired interval for the gain is **[-0.000162, +0.000237]**.

## Matched comparisons

| Frozen ensemble | OOF RMSE | Gain vs Ensemble 2 | Approximate paired 95% interval for gain | Folds improved |
| --- | ---: | ---: | ---: | ---: |
| Ensemble 2 | 0.744392 | +0.000000 | — | — |
| Proxy films only | 0.744270 | +0.000122 | [-0.000033, +0.000277] | 6/10 |
| Session kernel only | 0.744469 | -0.000076 | [-0.000180, +0.000027] | 4/10 |
| Both components | 0.744355 | +0.000037 | [-0.000162, +0.000237] | 6/10 |

Positive gain means lower RMSE. Differences below half a millionth count as ties for fold wins. The primary comparison was both components together. The other two isolate their contributions.

| Component alone | Original 9,000-user fit | Mean of three 6,750-user fits | Half original + half mean | Mean ensemble weight |
| --- | ---: | ---: | ---: | ---: |
| cf_proxy_boost | 0.750878 | 0.748297 | 0.748404 | 17.0% |
| cf_session_kernel_wide | 0.746294 | 0.746651 | 0.746121 | 18.5% |

## Results by outer fold

| Fold | Ensemble 2 | Both components | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 0.756173 | 0.755995 | +0.000178 |
| 2 | 0.738965 | 0.738938 | +0.000026 |
| 3 | 0.754631 | 0.754868 | -0.000237 |
| 4 | 0.743117 | 0.743047 | +0.000070 |
| 5 | 0.741783 | 0.740886 | +0.000897 |
| 6 | 0.744594 | 0.745301 | -0.000707 |
| 7 | 0.769542 | 0.769553 | -0.000011 |
| 8 | 0.752186 | 0.752138 | +0.000048 |
| 9 | 0.712587 | 0.712653 | -0.000066 |
| 10 | 0.728849 | 0.728667 | +0.000183 |

## Relation to the motivating diagnostic

The earlier exploratory calculation mixed eight adjustable members on users with at least two saved inner holdouts. This prespecified experiment changes only two members, with three fresh, fold-local draws for everyone.

| Prior inner holdouts | Users | Ensemble 2 | Both components | Gain |
| --- | ---: | ---: | ---: | ---: |
| At least two | 6,770 | 0.734421 | 0.734338 | +0.000083 |
| Zero or one | 3,230 | 0.764872 | 0.764926 | -0.000054 |

## Decision before submission

Keep the submitted ensembles as the official references. The primary gain spans both improvement and deterioration within its paired uncertainty interval. The proxy-only change is worth retaining as a candidate for a future ensemble. Extensive sampling of additional members or a new submission has little support from this experiment alone.

## Procedure and reproducibility

Each shuffled seed-42 outer fold contains 9,000 training users and 1,000 evaluation users. Three fixed seeds (817, 1613 and 2903), each combined with the fold number, generated samples of 75% without replacement. The same samples were used for both components. Each learner kept its original model seed and recipe. Each kernel fit reselected its penalty on an inner split of its 6,750 users. The proxy model learned its auxiliary movie selection and residual learner inside its sample.

For each affected component, the original bounded forecast receives one half of the weight and each of the three bounded refits receives one sixth. The other eight components and all existing outer-fold weights enter the final forecast as in Ensemble 2. The report independently reconstructs the output as a ten-component convex sum. The paired interval treats the OOF predictions as fixed. Adaptive model development, training-set overlap and hidden-test sampling add uncertainty.

Training row IDs, outer validation forecasts and sample-specific kernel searches are saved in the six fitting experiments. Each of the three ensemble comparisons has a separate ledger entry, original-order OOF file, source snapshot and checksummed parent configuration. No test inputs were needed.

[Frozen comparison settings](../configs/focused_component_bagging.json) · [Run index](component_bagging_round.json) · [Experiment ledger](../outputs/experiments/experiment_log.csv)

Run from the repository root to replay an individual fitting or ensemble experiment, or to rebuild this report:

```sh
PYTHONPATH=src .venv/bin/python -m competition.train --reproduce EXPERIMENT_ID
PYTHONPATH=src .venv/bin/python -m competition.report_component_bagging
```

Verification included replaying the joint comparison from its archived configuration across all 10,000 users (ledger ID `20261130T172348160913Z_bagged_both_in_e2_7d90b9ed`). Archived first-draw fits for the first outer fold of each component were also repeated. The maximum absolute difference was zero in each set of 1,000 held-out predictions. The run index records these two checks.

## Official submission result

The team reported a test RMSE of **0.74092** for Ensemble 3 on 2026-12-03. The submitted version averaged the proxy-film component only. Its OOF RMSE was 0.744270. The test RMSE difference from Ensemble 2 was +0.00018. [Official scores](submission_scores.json)

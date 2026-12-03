# Does predicting rating availability improve target-star forecasts?

Ensemble 2 scored **0.744392** on the 10,000 matched users. All blends use its original forecasts at 80% and one bounded candidate at 20%. Positive gain means lower RMSE.

| Study | Arm | Mean training RMSE | Standalone OOF | Blend OOF | Blend gain vs Ensemble 2 | Folds won |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Fixed duration | Control | 0.525696 | 0.826129 | 0.747799 | -0.003407 | 0/10 |
| Fixed duration | Joint | 0.549908 | 0.814191 | 0.746955 | -0.002562 | 2/10 |
| Inner stopping | Control | 0.730788 | 0.750824 | 0.744938 | -0.000546 | 2/10 |
| Inner stopping | Joint | 0.728193 | 0.751238 | 0.744941 | -0.000548 | 2/10 |

## Matched evidence and decision

- **Fixed duration.** The joint blend gained -0.002562 over Ensemble 2 (approximate paired 95% interval [-0.003904, -0.001221]) and +0.000845 over its matched control ([+0.000043, +0.001647]). On folds 5–10 the corresponding gains were -0.002584 and +0.001171, with 1/6 wins over Ensemble 2. The joint blend **missed** the research threshold.
- **Inner stopping.** The joint blend gained -0.000548 over Ensemble 2 (approximate paired 95% interval [-0.000906, -0.000190]) and -0.000002 over its matched control ([-0.000156, +0.000151]). On folds 5–10 the corresponding gains were -0.000740 and -0.000033, with 1/6 wins over Ensemble 2. The joint blend **missed** the research threshold.

Keep the scored ensembles. The fixed-duration joint model learned useful information for predicting availability and reduced the overfitting seen in its control. Selecting epochs inside the training fold reduced the target error in both arms. The two resulting blends have nearly identical errors, and both increase RMSE relative to Ensemble 2. This experiment gives little reason to invest further in this auxiliary loss for a submission.

Require at least 0.0003 pooled gain over Ensemble 2, lower pooled error than the control blend, positive follow-up gain vs both controls, and gains over Ensemble 2 in at least four of the six follow-up folds. This practical research threshold is independent of official scoring.

The paired intervals condition on the observed predictions. Prior use of these folds, overlap of training samples and repeated model choices limit inference about hidden users.

## Checking what the observation head learned

| Study | Queried user–movie positions | Movie prevalence log loss | Joint observation log loss |
| --- | ---: | ---: | ---: |
| Fixed duration | 160,000 | 0.450941 | 0.386054 |
| Inner stopping | 160,000 | 0.450941 | 0.432941 |

The baseline predicts each film's training prevalence. Log loss is measured on 16 uniformly sampled, hidden optional positions per validation user. Lower is better. Its scale differs from target-star RMSE.

## Users grouped by available predictor ratings

| Predictor movies rated | Users | Fixed joint gain vs Ensemble 2 | Inner-stopped joint gain vs Ensemble 2 | Inner-stopped joint gain vs matched control |
| --- | ---: | ---: | ---: | ---: |
| Up to 60 | 433 | -0.002124 | +0.002059 | +0.000151 |
| 61–80 | 2,638 | -0.001703 | -0.000459 | -0.000002 |
| 81–99 | 6,929 | -0.002940 | -0.000777 | -0.000014 |

## Model and verification

Both arms start with the same date-aware collaborative ridge. A shared neural encoder learns a correction to its cross-fitted training residuals and reconstructs held-out stars. On each pass, the model hides 16 of the 85 optional movie positions drawn without consulting their labels. It removes all five channels at each position, including its presence flag and date information. A 64-unit hidden layer produces a 16-dimensional taste profile. The target head uses the full auxiliary history. Only the joint arm gives binary observation log loss a nonzero weight. A missing rating is a known observation label of zero and supplies no star target.

Fixed-duration fits use 18 epochs. The secondary study followed inspection of the fixed-duration training gap. It compares 0, 1, 2, 4, 8, 12 and 18 epochs on 1,800 users inside each 9,000-user training fold by clipped target RMSE, then refits the selected duration. Epoch zero uses the ridge forecast alone. Both arms used identical inner partitions and initial seeds. Chosen epochs below are in outer-fold order.

- Control: [4, 0, 1, 4, 0, 1, 2, 1, 4, 4].
- Joint: [4, 0, 1, 4, 0, 2, 2, 8, 4, 4].

The report checks raw training fingerprints, shared outer rows, original source-row alignment, score agreement with the experiment ledger, inner holdouts, matched configurations and all four convex sums. Independent first-fold refits of each joint arm from its own source archive matched all 1,000 saved raw forecasts exactly, including reselecting four epochs in the inner-stopped arm. The test set was outside the research workflow.

[Fixed-duration settings](../configs/observation_cf.json) · [Inner stopping](../configs/observation_cf_stopping.json) · [Pinned experiment IDs](observation_cf_round.json)

From the repository root, rebuild this document or replay any indexed experiment using its archive.

```bash
PYTHONPATH=src .venv/bin/python -m competition.report_observation_cf
PYTHONPATH=src .venv/bin/python -m competition.train --reproduce EXPERIMENT_ID
```

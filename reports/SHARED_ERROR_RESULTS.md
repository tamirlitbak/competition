# Shared errors, genre preferences and personalized ensemble weights

The lowest new pooled OOF RMSE was **0.744386** (Nested genre ensemble). Ensemble 2 scored **0.744392** on the same 10,000 people. The best official score at this round was **0.74068**.

**Decision:** retain the two scored files. No challenger passed the promotion rule.

## Matched 10-fold evaluation

| Method | All users | Folds 1–4 | Folds 5–10 | Gain vs E2 | Folds won | Follow-up folds won |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ensemble 1 | 0.744871 | 0.748340 | 0.742550 | -0.000479 | 3/10 | 1/6 |
| Ensemble 2 | 0.744392 | 0.748258 | 0.741804 | +0.000000 | — | — |
| Personal stars | 0.754570 | 0.757450 | 0.752643 | -0.010177 | 0/10 | 0/6 |
| 20% personal stars | 0.744512 | 0.748083 | 0.742122 | -0.000120 | 4/10 | 2/6 |
| Calendar and coverage | 0.745174 | 0.749200 | 0.742477 | -0.000781 | 3/10 | 2/6 |
| Genre CatBoost | 0.748155 | 0.749974 | 0.746940 | -0.003763 | 0/10 | 0/6 |
| 20% genre CatBoost | 0.744512 | 0.747965 | 0.742202 | -0.000120 | 5/10 | 1/6 |
| Nested genre ensemble | 0.744386 | 0.748208 | 0.741826 | +0.000007 | 3/10 | 1/6 |
| Personalized ensemble weights | 0.744676 | 0.748608 | 0.742043 | -0.000283 | 2/10 | 1/6 |
| Fixed 115 XGBoost | 0.755940 | 0.759777 | 0.753371 | -0.011548 | 0/10 | 0/6 |
| Matched fixed shares | 0.744547 | 0.748239 | 0.742075 | -0.000154 | 4/10 | 1/6 |
| All weights learned | 0.744911 | 0.748632 | 0.742420 | -0.000519 | 3/10 | 1/6 |

Positive gain means lower RMSE. The displayed win counts treat differences below half a millionth as ties to avoid counting optimizer noise when the new member receives zero weight. The promotion rule required a gain on all users, a gain on folds 5–10, and wins in at least four of those six folds. Folds 1–4 informed the shared-error diagnosis. Folds 5–10 are a follow-up view of historical cross-validation with overlapping training sets. Previous research used all ten folds.

For Nested genre ensemble, the descriptive paired 95% interval for the OOF gain is [-0.000091, +0.000105]. It treats predictions as fixed and excludes uncertainty from refitting, model selection and the hidden test sample.

## What the two official ensembles missed

On the 4,000 discovery users, the signed residuals had correlation 0.99905 and the same sign for 98.42% of users. A positive residual means that the model underestimated the rating.

| Discovery group | Users | Mean target minus Ensemble 2 | Ensemble 2 RMSE |
| --- | ---: | ---: | ---: |
| Rating SD above 0.5 through 0.7 | 440 | +0.0035 | 0.6012 |
| Rating SD above 1.3 | 89 | -0.0309 | 1.1150 |
| 51–60 rated films | 126 | +0.1921 | 0.8401 |
| 81–99 rated films | 2736 | -0.0114 | 0.7250 |

Rating dispersion identified harder users. The two dispersion groups had little directional bias. A group with a large error variance can still have an accurately estimated conditional mean.

## Methods and interpretation

- **Personal stars.** Positive, smoothed frequencies of the user's five star values form a prior. Ratings near the target day borrow strength from the user's overall distribution. A multinomial model tilts the level and spread with collaborative, temporal and within-user rank features. L-BFGS fits a regularized combination of log loss and squared error. The forecast is the expected star value. The first optimizer hit its iteration limit before producing a complete run. The completed run used a longer iteration budget.
- **Calendar and coverage.** A ridge correction estimated short calendar trends, annual seasonality, weekday, rating count and same-day count effects on the internally held-out errors of Ensemble 2's adjustable component. The prior strength was 250 users. Applying the same correction to held-out outer users increased pooled error.
- **Genre preferences.** Nine fixed, hand-labeled groups use the supplied titles under the instructor's specific genre permission. The configuration lists each title and its one-based column. Unassigned movies remain in the original 99 predictors. Within each group the model compares star frequencies over the entire history, on the target day and within a smooth 30-day window. It also estimates how often a romantic comedy outranks a comparison genre, with half credit for ties. Four personal pseudo-ratings stabilize small groups. Adding these views to the same residual CatBoost changed its OOF RMSE from 0.747433 to 0.748155. This comparison isolates the new views within that pipeline.
- **Nested genre ensemble.** The existing 16% XGBoost and 8% attention shares stayed fixed. The new genre member competed for the other 76% using the original convex weight procedure. Its effective weight ranged from 0.0% to 24.4% across folds (mean 4.8%). The fixed 20% mixture provides a second, prespecified comparison.
- **Personalized ensemble weights.** A softmax adjusts the original eight free member weights as a function of personal spread, coverage, same-day count, relative and extreme forecasts and member disagreement. The two anchor shares stay fixed. Coefficients shrink toward constant weights. For the calendar, nested genre and personalized ensembles, each fold uses 2,250 internal calibration users disjoint from its 1,000 outer evaluation users. Unchanged member forecasts were reused by fingerprint.
- **Relaxing the two historical anchor shares.** A fixed 800-tree, depth-two XGBoost used the original 115 features. Its recipe was set before any of its scores were inspected. The matched control kept the old 16% and 8% shares with the new booster. The joint ensemble estimated all ten nonnegative weights on 2,250 calibration users per fold. The attention model selected its epochs strictly inside the 6,750 fitting users. Joint weighting changed RMSE by +0.000365 relative to this matched control. Across folds, the mean learned shares were 11.1% for XGBoost and 18.5% for attention. The old and new XGBoost recipes also differ when comparing directly with Ensemble 2.

## Reproduction and artifacts

The [round index](shared_error_round.json) names the completed experiments, the reference booster and the two implementation checks. Every scored run has an entry in the central ledger and 10,000 original-order OOF predictions. The two complete genre runs produced byte-identical OOF files. The final configuration explicitly orders genre groups so JSON serialization preserves the training feature order. Model selection used training users only. The report verifies exact inner row assignments and reconstructs all outer forecasts for each new nested ensemble from parent predictions, stored weights and any calibration coefficients.

[Personal-star settings](../configs/personal_stars.json) · [Genre anchors by supplied title](../configs/genre_preference.json) · [Joint weight settings](../configs/all_weights_learned.json) · [Experiment ledger](../outputs/experiments/experiment_log.csv)

```sh
PYTHONPATH=src .venv/bin/python -m competition.train --reproduce EXPERIMENT_ID
PYTHONPATH=src .venv/bin/python -m competition.report_shared_errors
```


## Next research question

The supplied training histories contain 22,794,541 pairs of auxiliary films rated differently by the same person. One next experiment is to pretrain a preference model to order two held-out films from the rest of that user's history and then calibrate its target star expectation inside training. The existing proxy model predicts absolute ratings for a few related films. Sample a fixed number of pairs per user and keep every pair from a held-out user out of training. Pairs that share users or movies are dependent. This is an untested hypothesis.

# Collaborative filtering and local submission

The nested ensemble reached **0.744871 OOF RMSE**, improving on the previous 0.752460 by 0.007588 on the same 10,000 users. It improved in **10/10** matched folds. The strongest individual challenger was **CatBoost correction of collaborative ridge** at **0.747433**. The difference between the ensemble's OOF result and 0.740000 is +0.004871. Official hidden-test RMSE: **0.74068**. The team reported the course result on 2026-11-20 for this exact prediction file. Signed difference from 0.74000 (test RMSE minus target): **+0.00068**. [Submission score record](submission_scores.json)

## Results on the shared outer folds

| method | OOF_RMSE | mean_fold_RMSE | fold_SD | train_RMSE | gain_vs_previous |
| --- | --- | --- | --- | --- | --- |
| Nested collaborative ensemble | 0.744871 | 0.744720 | 0.015848 | — | 0.007588 |
| CatBoost correction of collaborative ridge | 0.747433 | 0.747294 | 0.015234 | 0.683720 | 0.005026 |
| Persistent and user-day matrix factorization | 0.749617 | 0.749448 | 0.016750 | 0.672316 | 0.002843 |
| CatBoost on movie neighborhoods | 0.749721 | 0.749593 | 0.014597 | 0.628413 | 0.002739 |
| Session covariance and movie chronology | 0.750091 | 0.749928 | 0.016530 | 0.716412 | 0.002368 |
| Partially pooled ordinal logits | 0.750200 | 0.750037 | 0.016485 | 0.716683 | 0.002260 |
| Frozen auxiliary movie preferences | 0.750229 | 0.750081 | 0.015695 | 0.727294 | 0.002231 |
| Cross-fitted taste and timing views | 0.750490 | 0.750312 | 0.017204 | 0.681480 | 0.001970 |
| Time-aware item and user neighborhoods | 0.750585 | 0.750428 | 0.016196 | 0.720978 | 0.001874 |
| Time-aware item neighborhood | 0.750742 | 0.750587 | 0.016072 | 0.727691 | 0.001717 |
| New 115 OOF blend: 25% Ridge + 75% XGBoost | 0.752460 | 0.752282 | 0.017237 | — | 0.000000 |
| User-specific ordinal rating scale | 0.752934 | 0.752776 | 0.016253 | 0.729990 | -0.000474 |
| Ordinal multi-movie attention | 0.753371 | 0.753231 | 0.015292 | 0.731212 | -0.000911 |
| XGBoost 115: local temporal ratings + user A | 0.753949 | 0.753756 | 0.018011 | 0.646107 | -0.001490 |
| Movie factors and ordinal ridge | 0.757440 | 0.757276 | 0.016565 | 0.744498 | -0.004980 |
| Masked multi-movie recommender | 0.763640 | 0.763483 | 0.016284 | 0.708812 | -0.011180 |

Fold SD uses the sample convention. Training RMSE for a multi-stage model describes its final in-sample predictions. A derived ensemble has no single training RMSE.

## What changed the predictions

* **Time-local evidence.** The same factor-based regression moved from 0.757440 without timing to 0.750742 after adding session features. The latter allows each movie's influence to change when it was rated near the target. Similarity kernels and covariance adjustment provided smaller additional changes.
* **Collaborative structure.** Missing ratings were estimated from training-user movie factors. One alternative fitted persistent user tastes plus a separate latent profile for each user-day by alternating regularized least squares. Its OOF RMSE was 0.749617. For a new user both profiles are inferred from their supplied predictor ratings.
* **Supervised correction.** Direct CatBoost on empirical movie groups and target neighbors scored 0.749721. Correcting a collaborative regression with CatBoost scored 0.747433. Each correction target used a first-stage prediction made while that training user was withheld.
* **Sharing information across films.** A masked network trained on the target and auxiliary movies scored 0.763640. Freezing a representation learned from auxiliary ratings gave 0.750229. A separate model that estimates a five-star distribution and attends to similar films within a rating session gave 0.753371. Multi-task learning alone did not guarantee a gain.
* **Other hypotheses.** User-specific ordinal cut points, pooled threshold logits and separate models of taste, timing and movie selection were tested. The table retains every completed challenger.

## Choosing ensemble weights

In each outer training set, 6,750 users fit the five adjustable members and a separate 2,250 users calibrated convex weights. The objective was squared error plus a penalty of 0.002 times squared distance from equal weights. Members with a tuned penalty selected it again inside their 6,750 fitting users. The fixed anchor shares were 16% for the previous XGBoost and 8% for ordinal attention. Outer predictions reused the correctly matched parent OOF runs trained with 9,000 users. Every component was clipped to [1,5] before combination.

| member | mean_outer_weight | min_outer_weight | max_outer_weight | submission_weight |
| --- | --- | --- | --- | --- |
| cf_attention | 0.080000 | 0.080000 | 0.080000 | 0.080000 |
| cf_cat_direct | 0.153650 | 0.024630 | 0.227659 | 0.237852 |
| cf_cat_resid | 0.206449 | 0.000000 | 0.386709 | 0.155712 |
| cf_covariance | 0.095758 | 0.000000 | 0.280241 | 0.060743 |
| cf_multiview | 0.100079 | 0.000000 | 0.245742 | 0.127536 |
| cf_session_mf | 0.204064 | 0.057143 | 0.391859 | 0.178157 |
| xgb_115_nested | 0.160000 | 0.160000 | 0.160000 | 0.160000 |

For deployment, weights for the adjustable members were estimated using all 10,000 training OOF rows. The base procedures were refitted on all labeled users. The XGBoost anchor averages ten full-data fits, one for each training-only recipe from its historical nested search. This averaging is a deployment difference from scoring one XGBoost recipe per outer fold.

## Paired folds and extremes

| fold | previous_RMSE | ensemble_RMSE | gain |
| --- | --- | --- | --- |
| 1 | 0.766170 | 0.757005 | 0.009165 |
| 2 | 0.754149 | 0.738350 | 0.015799 |
| 3 | 0.760764 | 0.755093 | 0.005671 |
| 4 | 0.747566 | 0.742744 | 0.004821 |
| 5 | 0.749455 | 0.740880 | 0.008575 |
| 6 | 0.752293 | 0.745180 | 0.007113 |
| 7 | 0.778197 | 0.770701 | 0.007496 |
| 8 | 0.762514 | 0.753939 | 0.008574 |
| 9 | 0.715794 | 0.713968 | 0.001826 |
| 10 | 0.735917 | 0.729337 | 0.006581 |

| rating | users | old_RMSE | ensemble_RMSE | signed_error |
| --- | --- | --- | --- | --- |
| 1 | 213 | 1.803311 | 1.780727 | 1.639496 |
| 2 | 865 | 1.134281 | 1.120341 | 0.988271 |
| 3 | 3378 | 0.599334 | 0.597578 | 0.383293 |
| 4 | 3648 | 0.496260 | 0.497050 | -0.252970 |
| 5 | 1896 | 0.959243 | 0.941216 | -0.834087 |

Signed error is prediction minus observed rating. Conditioning on the true rating makes shrinkage toward the middle especially visible at the two ends. The extreme-group table cannot tell us which unlabelled test users have extreme ratings.

## Where the timing information applies

| same_day_movies | users | previous_RMSE | ensemble_RMSE | gain |
| --- | --- | --- | --- | --- |
| 0 | 686 | 0.704752 | 0.699356 | 0.005396 |
| 1 to 5 | 1606 | 0.720252 | 0.713910 | 0.006343 |
| 6 to 20 | 3744 | 0.756375 | 0.749333 | 0.007042 |
| 21 or more | 3964 | 0.769327 | 0.760402 | 0.008925 |

The groups count only the 99 predictor movies rated on the supplied target date. Within-group differences compare the complete procedures; they do not isolate a causal effect of timing.

## Independence and competition rules

All comparisons use the saved shuffled seed-42 ten-fold split. Outer labels were excluded from estimation of that fold's factors, trees, epoch selection and adjustable blend weights. Researchers had already seen these folds while deciding which families and fixed anchor shares to investigate. The score thus assesses this procedure on a repeatedly used development sample. Fold SD is descriptive. Friend and instructor test scores refer to different predictions on a hidden set, and do not establish our test performance.

All numerical inputs came from the class files. The public peer report suggested low-rank completion and blending. No peer predictions, learned weights, Netflix records or external movie metadata entered any fit. Our session models draw on the distinction between long-term tastes and local rating behavior in collaborative filtering. [Peer methods](https://github.com/ran9154/Statistical-Learning/blob/97a5f4c16de326d6feac784c3b8999856940ba9c/netflix_competition/models/results_01.md) · [Koren, 2008](https://www.cs.cornell.edu/courses/cs6241/2020sp/readings/Koren-2008-Factorization.pdf) · [BellKor, 2009](https://www.asc.ohio-state.edu/statistics/dmsl/GrandPrize2009_BPC_BellKor.pdf) · [Sedhain et al., 2015](https://akmenon.github.io/papers/autorec/autorec-paper.pdf) · [Zheng et al., 2016](https://proceedings.mlr.press/v48/zheng16.html)

## Submission and reproduction

The local file is [predictions.txt](../outputs/submissions/20261118T181827393430Z_cf_nested_portfolio_77ba63a4/predictions.txt). It contains 2,931 finite predictions in original test order, one per line, with no header. Range 1.305313 to 4.971177. SHA-256 is `199c49e7a5735a6b8b988d156a946142d7f866e78dc3b31c73238df1cf3f1003`. The neighboring manifest records full-data parameters, file hashes and weights. Upload is manual.

Run from the project root with the project interpreter. Install the optional recommender dependencies with `.venv/bin/python -m pip install -e '.[recommender]'`. The round config freezes all parent IDs and artifact hashes. Local data and ignored experiment artifacts are required to replay historical parents.

```bash
PYTHONPATH=src .venv/bin/python -m competition.train --config configs/collaborative.json
PYTHONPATH=src .venv/bin/python -m competition.train --config configs/research_ensemble.json
PYTHONPATH=src .venv/bin/python -m competition.train --resume INCOMPLETE_ID
PYTHONPATH=src .venv/bin/python -m competition.train --reproduce COMPLETED_ID
PYTHONPATH=src .venv/bin/python -m competition.research_ensemble --export 20261118T181827393430Z_cf_nested_portfolio_77ba63a4
PYTHONPATH=src .venv/bin/python -m competition.report_research
```

A new training command registers new IDs. The frozen ensemble still points to its original parents. To compare a new round, create a new config with its own parent IDs and hashes. The ensemble saves each internal member's calibration predictions and fold checksums. Reopening the results notebook reads saved predictions only. [Executed notebook](../notebooks/11_Collaborative_Filtering.ipynb)

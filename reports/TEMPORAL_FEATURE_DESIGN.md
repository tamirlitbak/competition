# Step 2: Temporal feature design and integrity

Predictor-only feature engineering for Miss Congeniality. No model training, target-rating analysis, RMSE, OOF predictions or submissions are produced in this step.

## Scope and fixed settings

```json
{
  "schema_version": 1,
  "stage": "Step 2: temporal feature design and integrity only",
  "groups": [
    "calendar",
    "activity",
    "local_ratings"
  ],
  "near_window_days": 30,
  "weight_half_life_days": 90,
  "minimum_side_count": 3,
  "date_origin": "1997-01-01",
  "lag_convention": "predictor rating day minus supplied target rating day; positive means after",
  "validate_test_schema_only": true,
  "training_budget_minutes": 0,
  "future_cv": {
    "n_splits": 10,
    "shuffle": true,
    "random_state": 42
  },
  "existing_cv_id": "kfold_10_seed42_03f0072790fe1397",
  "selection_policy": "Definitions and constants fixed before target-free inspection; no RMSE or target-rating analysis"
}
```

All features are deterministic functions of one user's 99 predictor ratings, their supplied dates,
and the supplied date of the Miss Congeniality rating. The target rating is never loaded. The first 14
movies are complete and rating/date missing masks must match. Original 0/0000 markers become NaN.
A derived zero lag, zero share, zero span or zero mean difference is a valid value.

Lag = predictor-rating day minus target-rating day. Positive means after. The competition provides
both directions for train and test, so after-target information is available here; this representation
would require revision for real-time forecasting before those ratings exist. The supplied target DATE
is a predictor, whereas the target RATING is unavailable in test and prohibited as an input.

The calendar origin is 1997-01-01. Month is encoded by sine/cosine with period 12; no extra year/month
aliases are added. Activity shares divide by observed ratings rather than 99. After share is omitted
because it equals 1 - before share - same-day share. Windows include both endpoints and same-day
ratings. The near window, half-life and minimum-side count are fixed design constants, not tuned.

Distance weights are proportional to 2^(-abs(lag)/half_life). Subtracting the minimum row distance
before exponentiation rescales all row weights equally and prevents all-weight underflow; it leaves
the normalized mean and effective size unchanged. The before/after mean gap excludes same-day ratings
and remains NaN unless each side meets the fixed support threshold. No blanket imputation occurs.


## Three candidate groups

| group | new_features | total_with_original_99 |
| --- | --- | --- |
| calendar | 3 | 102 |
| activity | 7 | 106 |
| local_ratings | 6 | 105 |
| all_three | 16 | 115 |

Every later modeling configuration retains the original 99 ratings. New columns total 16; all groups together give 115 columns. No predictive benefit is established.

## Feature dictionary

| group | feature | units | definition_and_motivation | missing_when |
| --- | --- | --- | --- | --- |
| calendar | time_target_day | days since 1997-01-01 | Supplied date of the target rating; allows a calendar trend | None |
| calendar | time_target_month_sin | unitless | sin(2*pi*(target month-1)/12); cyclic month representation | None |
| calendar | time_target_month_cos | unitless | cos(2*pi*(target month-1)/12); paired with sine | None |
| activity | time_history_span_days | days | Last minus first observed predictor-rating day; activity duration | None; zero is a valid single-day history |
| activity | time_median_signed_lag_days | days | Median predictor day minus target day; positive means after | None |
| activity | time_nearest_abs_lag_days | days | Closest observed predictor rating to the target day in either direction | None; zero means same day |
| activity | time_before_share | proportion | Strictly before-target rating count / observed rating count | None; zero is valid |
| activity | time_same_day_share | proportion | Same-day rating count / observed rating count | None; zero is valid |
| activity | time_near_window_share | proportion | Rating count within +/-30 days inclusive / observed rating count | None; zero is valid |
| activity | time_unique_date_share | proportion | Distinct observed rating days / observed rating count; session dispersion | None |
| local_ratings | time_same_day_mean | rating points | Mean of predictor ratings on the target day | No same-day predictor ratings |
| local_ratings | time_near_window_mean | rating points | Mean of predictor ratings within +/-30 days inclusive | No ratings in the window |
| local_ratings | time_near_window_mean_delta | rating points | Near-window mean minus all-observed-history mean | No ratings in the window |
| local_ratings | time_distance_weighted_mean | rating points | Mean with weights proportional to 2^(-abs(lag)/90); uses both directions | None |
| local_ratings | time_weight_effective_n | effective rating count | (sum weights)^2 / sum(weights^2); concentration, not an independent-user sample size | None |
| local_ratings | time_before_after_mean_gap | rating points | After-target mean minus before-target mean; requires >= 3 ratings on EACH side; excludes same-day ratings | Either side has fewer than 3 ratings |

## Data contract checks

| split | users | original_rating_columns | temporal_columns | combined_columns | paired_missing_masks | row_order_preserved |
| --- | --- | --- | --- | --- | --- | --- |
| train | 10000 | 99 | 16 | 115 | True | True |
| test: compatibility only | 2931 | 99 | 16 | 115 | True | True |

Cross-file user identity follows the provider's positional contract. Matching indices, dimensions and missing masks are structural checks, not independent proof of user identity. No row number becomes a feature.

Passed checks:
- provider dimensions, ordered columns and row correspondence
- valid rating/date values and paired missing masks; complete first 14
- 16 temporal columns; original 99 and NaNs preserved
- before + same + after counts equal observed count
- structural NaNs match empty windows and minimum-side support
- rating/proportion/effective-size bounds; no infinities
- row permutation and subsetting invariance
- test feature schema and row order only; no test-based choices

## Target-free observations from training predictors

| feature | count | mean | std | min | 50% | max | missing_count | missing_fraction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| time_target_day | 10000.000000 | 2303.675500 | 429.999636 | 1128.000000 | 2394.000000 | 2946.000000 | 0 | 0.000000 |
| time_target_month_sin | 10000.000000 | -0.048126 | 0.700256 | -1.000000 | 0.000000 | 1.000000 | 0 | 0.000000 |
| time_target_month_cos | 10000.000000 | -0.031044 | 0.711661 | -1.000000 | -0.000000 | 1.000000 | 0 | 0.000000 |
| time_history_span_days | 10000.000000 | 623.824900 | 489.777088 | 0.000000 | 509.000000 | 2175.000000 | 0 | 0.000000 |
| time_median_signed_lag_days | 10000.000000 | 103.794450 | 208.102273 | -1020.000000 | 20.000000 | 1467.000000 | 0 | 0.000000 |
| time_nearest_abs_lag_days | 10000.000000 | 1.209800 | 10.189228 | 0.000000 | 0.000000 | 602.000000 | 0 | 0.000000 |
| time_before_share | 10000.000000 | 0.159615 | 0.237583 | 0.000000 | 0.021505 | 1.000000 | 0 | 0.000000 |
| time_same_day_share | 10000.000000 | 0.251556 | 0.231299 | 0.000000 | 0.186813 | 1.000000 | 0 | 0.000000 |
| time_near_window_share | 10000.000000 | 0.466847 | 0.303299 | 0.000000 | 0.414141 | 1.000000 | 0 | 0.000000 |
| time_unique_date_share | 10000.000000 | 0.306570 | 0.171679 | 0.010989 | 0.287356 | 0.901099 | 0 | 0.000000 |
| time_same_day_mean | 9314.000000 | 3.895494 | 0.524441 | 1.000000 | 3.933333 | 5.000000 | 686 | 0.068600 |
| time_near_window_mean | 9892.000000 | 3.921773 | 0.448438 | 1.000000 | 3.939576 | 5.000000 | 108 | 0.010800 |
| time_near_window_mean_delta | 9892.000000 | -0.007267 | 0.268047 | -2.806818 | 0.001073 | 1.736264 | 108 | 0.010800 |
| time_distance_weighted_mean | 10000.000000 | 3.934081 | 0.383095 | 1.932127 | 3.936173 | 5.000000 | 0 | 0.000000 |
| time_weight_effective_n | 10000.000000 | 58.621842 | 20.914071 | 1.022550 | 60.645820 | 98.983458 | 0 | 0.000000 |
| time_before_after_mean_gap | 4601.000000 | -0.097129 | 0.428088 | -1.944444 | -0.103284 | 2.017544 | 5399 | 0.539900 |

**Observed:** 9,856 users have a supplied after-target predictor rating. The target date is outside the observed predictor-history interval for 71 users; 70 supplied histories occupy one day. Signed lags are retained, rather than assuming the target lies inside that history. These describe the supplied 99-movie subset, not the user's complete Netflix history.

![Timing](../outputs/experiments/reports/temporal_design_276d004487f0/timing_distributions.png)

**Observed:** 9,314/10,000 training users have a same-day predictor rating; 9,892 have a rating within +/-30 days. The before/after gap is defined for 4,601 users under the fixed minimum of 3 ratings on each side. Empty local histories remain NaN; zero would be a false rating. Future native-missing trees can route these NaNs; linear pipelines will need fold-fitted imputation and possibly indicators.

![Local rating availability](../outputs/experiments/reports/temporal_design_276d004487f0/local_rating_availability.png)

**Observed:** the distance-weighted mean differs from the all-history mean by 0.0822 rating points on average in absolute value. Median effective-size / observed-count ratio is 0.760. Effective size summarizes concentration of rating weights; ratings are not independent users. A representation difference does not establish predictive improvement.

## Interpretation and limitations

**Hypotheses for Step 3:** target-day trends and cyclic months may capture calendar effects; activity features may capture rating-session structure; local means may describe preferences nearer the target date. Before/after contrasts can also reflect movie composition and selection. None of these hypotheses has been tested against target ratings in this step.

These summaries describe a selected subset of movies. Local means and before/after gaps can change because different movies were rated, even without a change in preferences. The minimum of three ratings per side limits unsupported contrasts but does not guarantee precision. Window and half-life choices are hypotheses; they were not selected using target ratings or test distributions. Cyclic months are an optional representation, not evidence of seasonality.

## Next step and integration contract

Step 3 should begin with a timed pilot inside outer-training data, compare the three groups
separately against the original-99 XGBoost control, and promote only justified configurations to full
nested ten-fold evaluation. No full factorial sweep is prescribed. Keep the fixed ten-fold assignments
and CV ID. Their existing identity uses the original train-ratings/target-rating hashes: do not change
that fold identity just because dates are added. Record date/config/source fingerprints separately
as feature-input provenance. Continue to exclude outer validation from tuning and early stopping.

The entry point select_temporal_features preserves original ratings and appends requested groups;
it is intentionally not connected to train.py or features.py yet. A future training integration must
load only training predictors for fitting, retain all required input fingerprints, and keep every
learned imputation/scaling step inside the appropriate training fold. Test has only been checked for
schema/transform compatibility and must not guide parameter, window or feature choices.


## Reproduce

From the repository root:
```bash
PYTHONPATH=src .venv/bin/python -m competition.report_temporal
```

Artifacts: `outputs/experiments/reports/temporal_design_276d004487f0/` (local and Git-ignored). The feature CSV contains training predictors only; its source_index is bookkeeping, not a model input. Definitions, fixed configuration and raw predictor fingerprints are in audit.json. The experiment ledger is unchanged because no model was evaluated.

The executed notebook is [06_Temporal_Feature_Design.ipynb](../notebooks/06_Temporal_Feature_Design.ipynb). Original data and all earlier models, folds and experiment artifacts are preserved.

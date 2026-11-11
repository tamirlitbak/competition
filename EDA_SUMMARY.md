# EDA summary — Netflix rating competition

**Scope:** descriptive analysis of the supplied snapshot on 2026-11-04. See `notebooks/01_EDA.ipynb` for reproducible calculations, 17 figures, and interpretation. No models, imputation, cross-validation, test predictions, or submissions were produced. Findings below are observations; proposed features and models are hypotheses for later evaluation.

## Data contract and integrity

- The target is each user's 1–5 rating of *Miss Congeniality* (2000). It is ordinal, but the competition evaluates numerical predictions with RMSE.
- `train_ratings_all.txt` and `train_dates_all.txt`: 10,000 users × 99 predictor movies. The corresponding test matrices contain 2,931 users × 99 movies.
- `train_y_rating.txt`: 10,000 observed target ratings. `train_y_date.txt` and `test_y_date.txt`: 10,000 and 2,931 supplied target-rating dates. **No test target ratings are supplied.**
- Numeric files are headerless tab-delimited integers. `movie_titles.txt` instead contains 99 nonempty comma-separated `year,title` records plus a trailing blank line; split at the first comma.
- Row correspondence is the provider's **positional contract**, not an independently verifiable identity: there are no user IDs. Preserve original row order. Movie-column positions match successive title records by the supplied contract. Dimensions and identical rating/date missing masks support structural consistency, not semantic identity or alignment proof.
- All 29 structural checks pass: expected numeric dimensions, finite integer values, valid rating ranges, nonnegative date offsets, complete target information, and paired missing masks. No exact duplicate 99-rating profiles occur within or across splits.
- The first 14 predictor movies are fully observed for every train/test user. Every other movie has some missing ratings. Rating `0` and date `0000` mean missing, not observed zero. There are no literal nulls before marker conversion.
- Raw files were read without modification; the notebook records all eight SHA-256 hashes and verifies them again at completion. Existing source modules were left unchanged.

## Main observed findings

**Target.** Counts for ratings 1–5 are **213, 865, 3,378, 3,648, 1,896**. Mean **3.6149**, median/mode **4**, sample SD **0.9575**, skewness **−0.341**. Ratings 3–4 comprise **70.26%** of users. Low ratings are uncommon but relevant under squared error. Target spread is descriptive, not a validated baseline or an irreducible-error bound.

**Coverage and user habits.** Train has **152,414 missing rating cells (15.395%)**, test **45,548 (15.697%)**. Training users have 28–99 observed predictor ratings, median **86**, mean **83.759**; test mean **83.460**. The target correlates with the common-first-14 user mean at **Pearson 0.462 / Spearman 0.449**, stronger than the full-history user mean (**Pearson 0.408**) or any individual movie's marginal Pearson correlation. Rating count has a weak negative association (**−0.063**). User means also reflect movie selection, not only generosity.

**Movie profiles.** Highest observed mean: *The Shawshank Redemption Special Edition*, **4.629** (n=8,746); lowest: *The Royal Tenenbaums*, **2.728** (n=6,218). *Napoleon Dynamite* has the largest observed SD (**1.295**, n=5,704). These movies have different selected audiences, so means are not common-audience estimates of intrinsic movie quality.

**Missingness is structured.** *Sideways* has the most missing ratings (**47.02%**), followed by *Napoleon Dynamite* (**42.96%**). Observation indicators co-vary; the two *Kill Bill* indicators correlate **0.718**. For *Two Weeks Notice*, observed users' mean target is **3.674** (n=8,719), versus **3.212** among missing users (n=1,281), an unadjusted gap of **+0.463**. Some movies show negative gaps. These patterns support testing observation flags, but do not identify MCAR/MAR/MNAR, causality, or incremental predictive value.

**Movie-target associations.** Highest positive Pearson correlations: *The Wedding Planner* **0.434** (n=8,678), *Two Weeks Notice* **0.422** (n=8,719), *Sweet Home Alabama* **0.412** (n=10,000). Strongest negative: *Pulp Fiction* **−0.139** (n=7,856). Spearman generally agrees for the leading movies. Conditional means suggest some departures from equally spaced linear effects, but extreme rating groups can be small. All correlations use observed pairs; different movies select different users.

**Predictor dependence.** *The Two Towers* / *The Fellowship of the Ring*: **0.796** (n=8,410); *The Two Towers* / *The Return of the King*: **0.787**; *Kill Bill* pair: **0.765**. Redundancy motivates considering regularization. Pairwise-complete correlation matrices need not be positive semidefinite and should not be fed directly to PCA.

## Time and release-year patterns

The supplied date offsets are treated as valid and interpreted as instructed: days after **1997-01-01**. Training predictor dates span **1998-12-08–2005-01-26**; target dates **2000-02-03–2005-01-25**. Median observed user-history span is **509 days**, mean **623.82**. Target-day Pearson correlation with the target is weak (**0.045**); populated yearly target means vary modestly. The 2005 target cohort contains only **19 users**. Between-cohort differences do not establish individual changes over time.

Among **837,586** observed training predictor ratings, **135,848 (16.219%)** are before the target day, **202,479 (24.174%)** on the same day, and **499,259 (59.607%)** after. **9,856 users** have an after-target rating. Among 4,601 users with at least three ratings on both sides, the mean later-minus-earlier rating gap is **−0.097**. Movie composition and selection prevent interpreting this as a change in generosity.

After-target predictors are explicitly supplied in both splits and are available for this competition. They would be unavailable in a different real-time forecasting task. Relative lags use the supplied target date, not its rating.

The 17 movies released in 2004 have average missingness **22.202%**. Release-year comparisons reflect the selected titles, differing audiences, and the complete-first-14 design; they do not establish causal movie-age effects.

## Train versus test

Measured marginal differences are small: largest absolute movie missingness gap **1.864 percentage points** (*50 First Dates*); largest observed movie-mean gap **0.060 rating points** (*Lost in Translation*). Predictor-date views largely overlap: mean user-median day differs by **4.889 days** (standardized gap **0.016**); mean history spans are **623.825 versus 617.168 days** (standardized gap **−0.014**). Rating cells within users are dependent, so no cell-level independent-sample significance claims are made. Similar marginals cannot rule out joint or conditional shift; test target distributions are unobservable.

## Hypotheses and recommendations for the next stage

1. Establish numerical regression baselines, then compare regularized linear and tree-based approaches under a separately implemented validation protocol. No performance improvement is established by this EDA.
2. Test common-14 and full-history mean/SD summaries, history size, per-movie observation indicators, and ratings relative to user averages. Compare groups incrementally. The common-14 mean is already a linear combination of those ratings, so it does not add a new predictor direction to unregularized linear regression with all 14 included.
3. For linear models, test simple training-fold-fitted imputation plus missing indicators. For suitable tree models, compare native missing-value handling. Preserve original missingness and retain incomplete users.
4. Test relative day lags, same-day concentration, before/after counts, and activity spans. Calendar year/month, age-since-release, and user preferences by release period are additional candidates based on the supplied information.
5. Ridge is motivated by correlated movies; PCA is a later experiment requiring a suitable representation fitted inside training folds. An empirical pairwise matrix alone is insufficient justification.
6. Genre-based user summaries remain possible under the student's reported instructor permission, but no genre labels were added here.
7. Keep future preprocessing, data-learned grouping, and feature selection within training folds. Target-aware EDA has generated hypotheses using the full labeled sample, so future validation is not wholly independent of this exploration. Reserve an additional confirmation procedure if extensive tuning warrants it.

## Open questions

- Which observation, user-summary, and timing features add value beyond individual movie ratings?
- Are apparent nonlinear relationships stable across later validation splits?
- Do train and test share the same target relationship, beyond the similar observed marginal summaries?

## Reproduce

Open `notebooks/01_EDA.ipynb` using the project's `.venv` interpreter. From the repository root install EDA dependencies with `.venv/bin/python -m pip install -e '.[eda]'`. Run all cells from the root or `notebooks/`. The notebook stores executed outputs and package versions, and performs integrity/hash checks. No external metadata or original Netflix records are required.

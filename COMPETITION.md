# Statistical Learning Competition: Netflix Data

**Course:** Statistical Learning, Fall 2026-2027  
**Task:** Predict ratings for *Miss Congeniality* (2000)  
**Evaluation metric:** Root mean squared error (RMSE; lower is better)

> This document is a faithful Markdown conversion of the provided competition
> handout. The competition instructions and rules appear first. The final
> section, "Practical guidance for coding agents," is explicitly
> non-authoritative and does not add competition rules.

## The Netflix Prize

The Netflix Prize was a competition to predict user ratings of movies. Netflix
provided ratings of 17,770 movie titles by 480,189 users, along with the date of
each rating. The task was to predict ratings for 282,000 user-movie-date triples
that were not in the training set; all users and movies in the test set appeared
in the training set.

Netflix evaluated performance using RMSE on the test set and offered a
$1,000,000 reward to the first team to improve the performance of its existing
system by more than 10%. The prize was won in 2009.

- [Netflix Prize website](http://www.netflixprize.com/)

## Class Competition

The class competition simplifies the original Netflix Prize problem:

- The training data contain ratings from **10,000 users** for **99 movies**, as
  well as the dates on which those ratings were made.
- Every user rated the first **14 movies**. Ratings for the remaining **85
  movies** may be missing.
- The outcome is the rating each user gave to *Miss Congeniality* (2000). The
  date on which that rating was made is also provided.
- The task is to predict the *Miss Congeniality* rating for **2,931 additional
  users** in the test set.
- As in the training set, every test user rated the first 14 movies, while the
  remaining 85 movie ratings may be missing.
- The test set contains the same predictor information as the training set:
  ratings and rating dates for the 99 movies, plus the date on which the user
  rated *Miss Congeniality*. The test-set *Miss Congeniality* ratings are the
  values to predict.
- Performance is measured by **RMSE on the test set**.

## Data Sets

The competition data are tab-delimited text files available from the
[class homepage](http://www.tau.ac.il/~saharon/StatsLearn2026-7/).

| File | Contents |
| --- | --- |
| [`train_ratings_all.txt`](http://www.tau.ac.il/~saharon/StatsLearn2026-7/train_ratings_all.txt) | Ratings that the training users gave to each of the 99 movies. |
| [`test_ratings_all.txt`](http://www.tau.ac.il/~saharon/StatsLearn2026-7/test_ratings_all.txt) | The corresponding 99 movie ratings for the test users. |
| [`train_dates_all.txt`](http://www.tau.ac.il/~saharon/StatsLearn2026-7/train_dates_all.txt) | Dates on which the training-set ratings above were made. |
| [`test_dates_all.txt`](http://www.tau.ac.il/~saharon/StatsLearn2026-7/test_dates_all.txt) | Dates on which the test-set ratings above were made. |
| [`train_y_rating.txt`](http://www.tau.ac.il/~saharon/StatsLearn2026-7/train_y_rating.txt) | Ratings that the training users gave to *Miss Congeniality*; this is the training target. |
| [`train_y_date.txt`](http://www.tau.ac.il/~saharon/StatsLearn2026-7/train_y_date.txt) | Dates on which the training users rated *Miss Congeniality*. |
| [`test_y_date.txt`](http://www.tau.ac.il/~saharon/StatsLearn2026-7/test_y_date.txt) | Dates on which the test users rated *Miss Congeniality*. |
| [`movie_titles.txt`](http://www.tau.ac.il/~saharon/StatsLearn2026-7/movie_titles.txt) | Names and release dates of the 99 movies, in the same order as the columns in the rating and date files. |

### Data conventions

- Ratings range from **1 to 5**.
- A rating value of **`0` means the entry is missing**. It is not a valid
  rating of zero.
- Dates are represented as the number of days since **January 1, 1997**.
- Missing dates are represented by **`0000`**.

## Rules and Procedures

1. Teams may contain up to two students. Each student may belong to only one
   team.
2. Any modeling technique may be used, whether parametric or nonparametric.
3. **Do not include information from outside the data provided on the class
   website.** In particular, do not reverse-engineer Netflix data.
4. The competition uses an automated system. The setup and submission steps
   below must be followed or submissions will not count.

### 1. Set up the team's Google Sheet

1. Go to [Google Sheets](https://www.google.com/sheets/about/).
2. Create a new Google Sheet for the team's submissions.
3. Generate a shareable link that is readable and writable:
   1. Use the **Share** button and obtain a shareable URL.
   2. Set access to **Anyone with the link**, not **Restricted**.
   3. Grant **Editor** permission, not only Viewer permission, to anyone with
      the link.
4. Add a **second tab** to the Google Sheet. Competition results will be written
   there.

### 2. Sign up for the competition

Open the [competition signup Google Form](https://forms.gle/9i4xHygyp3GYd5vL6)
and follow its instructions exactly:

1. Enter a group name.
2. Enter member names and email addresses as instructed, separated by commas.
3. Enter the shareable URL of the Google Sheet created above.
4. A confirmation email containing the group details should arrive within a
   few minutes.

### 3. Submit weekly predictions

Approximately every **Thursday at noon** (subject to bugs and other issues), an
automated script will process the Google Sheets of all registered teams.

1. The first column of the main sheet (the first tab) must contain **exactly
   2,931 numbers**: that week's predictions.
2. The prediction column must contain **no header and no other content**. It
   must contain only the 2,931 numbers in cells 1 through 2,931.
3. Results will be posted in the **second tab** of the team's Google Sheet,
   assuming the sheet was configured with write permission and a second tab.
4. Other columns and other tabs or sub-sheets do not affect the submission. For
   example, old predictions may be stored in other columns of the first tab.

### 4. Leaderboard, end date, and presentation

- The current best test-set performance will be posted on the
  [class homepage](http://www.tau.ac.il/~saharon/StatsLearn2026-7/).
- The competition ends at noon on **Thursday, January 7, 2027** (written
  `7/1/2027` in the source). Each team's best score will be its competition
  score.
- The best-performing team will give a brief, approximately **15-minute**
  description of its methods in class on **Monday, January 11, 2027** (written
  `11/1/2027` in the source).

> The source specifies "noon" but does not state a time zone.

## Grading and Bonuses

The competition is optional and can only add bonus points to the course grade.

| Achievement | Bonus |
| --- | ---: |
| Beat the simple linear-regression test RMSE of `0.7769` by more than `0.0169`, reaching **RMSE below `0.76`** | 5 points |
| Win the competition and give a brief but informative presentation in class | Additional 5 points |
| Beat the much tougher threshold, **tentatively set at RMSE `0.745`** | Another 5 points (described as a "double bonus") |

The `0.745` threshold is explicitly described as tentative in the source
document.

## Points to Ponder from the Handout

- Can anything be gained by treating the rankings as categorical or ordinal?
- How should missing rankings be handled? Should dummy variables be used?
- What would be a good distance measure for k-NN and related methods?
- What are efficient k-NN approaches for data of this size?
- How should dates be used? Can the movie release year be used?

## Practical Guidance for Coding Agents (Non-Authoritative)

This section translates the handout into implementation guidance. It is not a
source of additional competition rules.

### Data-loading contract

- Read all supplied files as tab-delimited text.
- Preserve the original row order, especially for the 2,931 test users.
- Convert rating value `0` to a missing value before fitting models.
- Convert date value `0000` to a missing value before date transformations.
- Keep the 99 columns aligned with the order in `movie_titles.txt`.
- Use `train_y_rating.txt` as the training target.
- Treat `train_y_date.txt` and `test_y_date.txt` as supplied predictors, not as
  targets.

### Modeling and validation

- Use only the supplied competition files. Do not enrich the data with external
  movie, user, or Netflix information.
- Build validation splits only from the 10,000 training users and compare models
  using RMSE.
- Keep preprocessing inside the validation workflow so that imputation,
  scaling, feature selection, and tuning do not leak validation information.
- After selecting a model, refit it on all available training rows and generate
  exactly 2,931 predictions in the original test-row order.

### Submission check

Before copying predictions to the Google Sheet, verify that:

- there are exactly 2,931 values;
- every value is numeric and finite;
- there is no header or index column; and
- the values occupy only cells 1-2,931 of the first column in the first tab.


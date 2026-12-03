"""Guard fold-local smoothing, calendar boundaries, unseen periods and validation independence."""

import numpy as np
import pandas as pd

from competition.features import MOVIE_COLUMNS
from competition.period_features import QUARTERS, PeriodDesign, QuarterMeans, movie_quarters


def feature_frame(values, quarters):
    ratings = pd.DataFrame(np.tile(values, (99, 1)).T, columns=MOVIE_COLUMNS)
    timing = pd.DataFrame(np.tile(quarters, (99, 1)).T, columns=QUARTERS)
    return pd.concat([ratings, timing], axis=1)


def test_shrinkage_omits_the_fitting_users_rating_from_both_means():
    X = feature_frame([1.0, 5.0, 4.0], [0, 0, 1])
    ref = QuarterMeans(prior=2).fit(X)
    period, global_mean = ref.references(X, exclude_self=True)
    np.testing.assert_allclose(global_mean[0], 4.5)
    np.testing.assert_allclose(period[0], (5 + 2*4.5)/3)
    np.testing.assert_allclose(period[2], 3.0)  # A singleton quarter reverts to the other users.
    new = feature_frame([2.0, 4.0], [1, 4])
    estimate, _ = ref.references(new)
    np.testing.assert_allclose(estimate[0], (4 + 2*10/3)/3)
    np.testing.assert_allclose(estimate[1], 10/3)


def test_calendar_boundaries_and_missing_dates():
    dates = pd.DataFrame(np.tile([89.0, 90.0, np.nan], (99, 1)).T, columns=MOVIE_COLUMNS)
    q = movie_quarters(dates)
    assert q.iloc[1, 0] == q.iloc[0, 0] + 1
    assert (q.iloc[2] == -1).all()


def test_predictors_for_one_new_user_ignore_other_validation_users():
    fit = feature_frame([2.0, 4.0, 5.0, np.nan], [20, 20, 21, -1])
    val = feature_frame([1.0, 3.0, np.nan], [20, 22, -1])
    design = PeriodDesign(True, 40)
    fit_matrix = design.fit_transform(fit)
    together = design.transform(val)
    np.testing.assert_allclose(together[:1], design.transform(val.iloc[:1]))
    assert np.isfinite(together).all()
    assert fit_matrix.shape[1] == 99 * 3  # raw, relative and one flag per original movie

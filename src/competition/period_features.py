"""Fold-local film-by-quarter references for the existing 115-feature experiment."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import ShuffleSplit
from sklearn.preprocessing import StandardScaler

from competition.collaborative import ridge_path
from competition.features import MOVIE_COLUMNS
from competition.validation import clipped_rmse

QUARTERS = [f"quarter_{name}" for name in MOVIE_COLUMNS]


def movie_quarters(dates):
    """Calendar quarters from the supplied day offsets. Missing dates have a separate code."""
    values = dates.to_numpy(dtype=float)
    days = np.datetime64("1997-01-01") + np.nan_to_num(values).astype("timedelta64[D]")
    quarter = days.astype("datetime64[M]").astype(int) // 3
    return pd.DataFrame(np.where(np.isfinite(values), quarter, -1), index=dates.index, columns=QUARTERS)


class QuarterMeans:
    def __init__(self, prior=40):
        self.prior = prior

    def fit(self, frame):
        r = frame[MOVIE_COLUMNS].to_numpy()
        q = frame[QUARTERS].to_numpy(dtype=int)
        users, movies = np.nonzero(np.isfinite(r))
        self.first = q[users, movies].min()
        span = q[users, movies].max() - self.first + 1
        keys = (q[users, movies] - self.first) * len(MOVIE_COLUMNS) + movies
        size = int(span * len(MOVIE_COLUMNS))
        self.counts = np.bincount(keys, minlength=size).reshape(span, -1)
        self.sums = np.bincount(keys, weights=r[users, movies], minlength=size).reshape(span, -1)
        self.total_count = self.counts.sum(0)
        self.total_sum = self.sums.sum(0)
        return self

    def references(self, frame, exclude_self=False):
        """Return movie-quarter and all-period means. Only fitting rows may be subtracted."""
        r = frame[MOVIE_COLUMNS].to_numpy()
        q = frame[QUARTERS].to_numpy(dtype=int) - self.first
        in_range = (q >= 0) & (q < len(self.counts))
        safe_q = np.clip(q, 0, len(self.counts) - 1)
        movies = np.arange(len(MOVIE_COLUMNS))
        counts = np.where(in_range, self.counts[safe_q, movies], 0)
        sums = np.where(in_range, self.sums[safe_q, movies], 0)
        own = np.isfinite(r) & exclude_self
        own_rating = np.where(own, r, 0)
        other_count = self.total_count - own
        # A film with no other ratings falls back to the midpoint of the scale.
        global_mean = np.divide(self.total_sum - own_rating, other_count,
                                out=np.full(r.shape, 3.0), where=other_count > 0)
        period_mean = (sums - own_rating + self.prior * global_mean) / (counts - own + self.prior)
        return period_mean, global_mean


class PeriodDesign:
    """Both learners get identically imputed/scaled values and one set of original missing flags."""

    def __init__(self, use_period, prior):
        self.use_period = use_period
        self.prior = prior

    def values(self, frame, fitting):
        original = frame.drop(columns=QUARTERS) if self.use_period else frame
        if self.use_period:
            if fitting:
                self.reference = QuarterMeans(self.prior).fit(frame)
            expected, _ = self.reference.references(frame, exclude_self=fitting)
            relative = frame[MOVIE_COLUMNS].to_numpy() - expected
            values = np.column_stack([original.to_numpy(), relative])
        else:
            values = original.to_numpy()
        if fitting:
            self.imputer = SimpleImputer(keep_empty_features=True).fit(values)
            self.indicators = MissingIndicator(error_on_new=False).fit(original)
        return np.column_stack([self.imputer.transform(values), self.indicators.transform(original)])

    def fit_transform(self, frame):
        values = self.values(frame, fitting=True)
        self.scale = StandardScaler().fit(values)
        return self.scale.transform(values)

    def transform(self, frame):
        return self.scale.transform(self.values(frame, fitting=False))


class PeriodRidge(RegressorMixin, BaseEstimator):
    def __init__(self, use_period=False, prior=40, alpha=1000):
        self.use_period = use_period
        self.prior = prior
        self.alpha = alpha

    def fit(self, X, y):
        self.design_ = PeriodDesign(self.use_period, self.prior)
        self.ridge_ = Ridge(alpha=self.alpha, solver="cholesky").fit(self.design_.fit_transform(X), y)
        return self

    def predict(self, X):
        return self.ridge_.predict(self.design_.transform(X))


def tune_period_ridge(model, X, y, config):
    tr, val = next(ShuffleSplit(**config["inner_cv"]).split(X))
    design = PeriodDesign(model.use_period, model.prior)
    a = design.fit_transform(X.iloc[tr])
    b = design.transform(X.iloc[val])
    fractions = np.asarray(config["penalty_per_user"])
    fits = ridge_path(a, y[tr], fractions * len(tr))
    scores = [clipped_rmse(y[val], b @ coef + intercept) for coef, intercept in fits]
    best = int(np.argmin(scores))
    alpha = float(fractions[best] * len(X))
    table = pd.DataFrame(dict(penalty_per_user=fractions, inner_rmse=scores))
    table["selected"] = np.arange(len(table)) == best
    model.set_params(alpha=alpha).fit(X, y)
    return model, {"alpha": alpha, "penalty_per_user": float(fractions[best])}, table, [(tr, val)]

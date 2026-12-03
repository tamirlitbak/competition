"""Boosted trees over learned movie groups, target neighbors and session summaries."""

import numpy as np
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.cluster import KMeans
from sklearn.model_selection import KFold

from competition.collaborative import CollaborativeRegressor, MovieFactors


def target_neighbors(frame, target):
    ratings = frame.iloc[:, :99].to_numpy()
    user_mean = np.nanmean(ratings, axis=1)
    residual = ratings - user_mean[:, None]
    centered = residual - np.nanmean(residual, axis=0)
    cov = np.nansum(centered * (target - target.mean())[:, None], axis=0)
    scale = (
        np.nansum(centered**2, axis=0) ** 0.5 * np.isfinite(ratings).sum(axis=0) ** 0.5
    )
    order = np.argsort(cov / np.maximum(scale, 1))
    return [order[-5:], order[-15:], order[-30:], order[:12]]


def group_context(ratings, lags, movies, neutral):
    selected = ratings[:, movies]
    valid = np.isfinite(selected)
    delta = np.nan_to_num(selected - neutral[:, movies])
    count = valid.sum(1)
    gaps = np.where(valid, np.abs(lags[:, movies]), np.inf)
    same = gaps == 0
    close = np.exp(-gaps / 32)
    # A small denominator prior makes a one-movie group less influential.
    available = np.maximum(count, 1)
    return np.column_stack(
        [
            count / len(movies),
            np.nansum(selected, axis=1) / available,
            delta.sum(1) / (count + 2),
            same.sum(1) / (count + 1),
            (close * delta).sum(1) / (close.sum(1) + 2),
            (close * np.nan_to_num(selected - 3.5)).sum(1) / (close.sum(1) + 2),
        ]
    )


def fixed_features(frame, factors, groups):
    ratings = frame.iloc[:, :99].to_numpy()
    lags = frame.iloc[:, 99:198].to_numpy()
    filled, scores, neutral = factors.transform(ratings)
    observed = np.isfinite(ratings)
    near = np.where(observed, np.abs(lags), np.inf)
    stats = [
        np.nanmean(ratings, 1),
        np.nanstd(ratings, 1),
        observed.sum(1),
        frame.target_day.to_numpy(),
        np.nanmax(lags, 1),
        np.nanmin(lags, 1),
    ]
    for locality in (observed, near == 0, np.exp(-near / 40)):
        count = locality.sum(1)
        stats.extend(
            [
                np.log1p(count),
                (locality * np.nan_to_num(ratings - neutral)).sum(1) / (count + 2),
            ]
        )
        stats.extend(
            [
                (locality * (ratings == value)).sum(1) / (count + 2)
                for value in range(1, 6)
            ]
        )
    blocks = [filled, observed, scores, np.column_stack(stats)]
    blocks += [group_context(ratings, lags, group, neutral) for group in groups]
    return np.column_stack(blocks), neutral


def neighbor_features(frame, neighbors, neutral):
    ratings = frame.iloc[:, :99].to_numpy()
    lags = frame.iloc[:, 99:198].to_numpy()
    return np.column_stack(
        [group_context(ratings, lags, group, neutral) for group in neighbors]
    )


class NeighborhoodBoost(RegressorMixin, BaseEstimator):
    def __init__(self, residual=True, seed=42, iterations=650, depth=5):
        self.residual = residual
        self.seed = seed
        self.iterations = iterations
        self.depth = depth

    def fixed_inputs(self, frame):
        return fixed_features(frame, self.factors_, self.groups_)

    def make_base(self, n_rows):
        return CollaborativeRegressor(
            rank=10, temporal=True, landmarks=384, alpha=0.50 * n_rows, seed=self.seed
        )

    def fit(self, X, y):
        y = np.asarray(y)
        self.factors_ = MovieFactors(10).fit(X.iloc[:, :99].to_numpy())
        labels = KMeans(n_clusters=8, n_init=10, random_state=self.seed).fit_predict(
            self.factors_.basis
            / np.maximum(np.linalg.norm(self.factors_.basis, axis=1)[:, None], 0.01)
        )
        self.groups_ = [np.flatnonzero(labels == i) for i in np.unique(labels)]
        fixed, neutral = self.fixed_inputs(X)
        honest_neighbors = np.empty((len(X), 24))
        honest_base = np.zeros(len(X))
        for training, withheld in KFold(4, shuffle=True, random_state=self.seed).split(
            X
        ):
            neighbors = target_neighbors(X.iloc[training], y[training])
            honest_neighbors[withheld] = neighbor_features(
                X.iloc[withheld], neighbors, neutral[withheld]
            )
            if self.residual:
                base = self.make_base(len(training)).fit(X.iloc[training], y[training])
                honest_base[withheld] = base.predict(X.iloc[withheld])
        self.neighbors_ = target_neighbors(X, y)
        if self.residual:
            self.base_ = self.make_base(len(y)).fit(X, y)
        features = np.column_stack([fixed, honest_neighbors, honest_base])
        self.booster_ = CatBoostRegressor(
            iterations=self.iterations,
            depth=self.depth,
            learning_rate=0.035,
            l2_leaf_reg=12,
            random_seed=self.seed,
            thread_count=2,
            verbose=False,
            allow_writing_files=False,
        )
        self.booster_.fit(features, y - honest_base)
        return self

    def predict(self, X):
        fixed, neutral = self.fixed_inputs(X)
        neighbors = neighbor_features(X, self.neighbors_, neutral)
        base = self.base_.predict(X) if self.residual else np.zeros(len(X))
        return base + self.booster_.predict(np.column_stack([fixed, neighbors, base]))

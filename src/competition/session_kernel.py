"""Kernel ridge on taste, movie-selection and rating-session similarities."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import ShuffleSplit

from competition.collaborative import MovieFactors
from competition.ordinal_cf import rating_scale
from competition.validation import clipped_rmse


class TasteGeometry:
    def fit(self, X, y):
        ratings = X.iloc[:, :99].to_numpy()
        self.factors = MovieFactors(12).fit(ratings)
        movie_mean = self.factors.means
        personal = np.nanmean(ratings - movie_mean, axis=1)
        dev = ratings - movie_mean - personal[:, None]
        y_center = y - y.mean() - personal
        valid = np.isfinite(dev)
        product = np.nansum(dev * y_center[:, None], axis=0)
        norm = np.sqrt(np.nansum(dev**2, axis=0) * ((y_center**2) @ valid))
        affinity = np.abs(product / np.maximum(norm, 1))
        # A movie can be informative in either direction. Retain a floor so the
        # metric can still learn from movies with weak marginal associations.
        self.relevance = np.clip(affinity / max(affinity.mean(), 0.01), 0.35, 3)
        dates = X.iloc[:, 99:198].to_numpy() + X.target_day.to_numpy()[:, None]
        self.history = [np.sort(d[np.isfinite(d)]) for d in dates.T]
        blocks = self.blocks(X)
        self.scales = [(b.mean(0), np.maximum(b.std(0), floor)) for b, floor, _ in blocks]
        return self

    def blocks(self, X):
        ratings = X.iloc[:, :99].to_numpy()
        lags = X.iloc[:, 99:198].to_numpy()
        mask = np.isfinite(ratings)
        filled, factors, expected = self.factors.transform(ratings)
        surprises = np.where(mask, ratings - expected, 0)
        near = np.where(mask, np.exp(-np.abs(lags) / 40), 0)
        same = (lags == 0)
        cuts, centers = rating_scale(X)
        levels = np.nan_to_num(ratings, nan=1).astype(int) - 1
        relative = np.take_along_axis(centers, levels, axis=1) * mask
        dates = lags + X.target_day.to_numpy()[:, None]
        percentile = np.zeros_like(ratings)
        for j, history in enumerate(self.history):
            valid = mask[:, j]
            percentile[valid, j] = np.searchsorted(history, dates[valid, j]) / max(len(history), 1) - 0.5
        # Each movie's standing in the user's own rating chronology distinguishes
        # a bulk session from an isolated rating. Ties receive the same midpoint.
        chronology = np.zeros_like(ratings)
        batch = np.zeros_like(ratings)
        for row, valid in enumerate(mask):
            days, inverse, counts = np.unique(lags[row, valid], return_inverse=True, return_counts=True)
            midrank = (np.cumsum(counts) - 0.5 * counts) / counts.sum() - 0.5
            chronology[row, valid] = midrank[inverse]
            batch[row, valid] = np.log1p(counts[inverse])
        summary = [X.target_day.to_numpy(), np.nanstd(ratings, axis=1),
                   mask.mean(1), np.nanmean(ratings, axis=1)]
        for weights in (same, near, mask & (lags < 0), mask & (lags > 0)):
            n = weights.sum(1)
            summary.extend([np.log1p(n), (weights * surprises).sum(1) / (n + 3)])
            summary.extend((weights * (ratings == v)).sum(1) / (n + 3) for v in range(1, 6))
        r = self.relevance
        return [
            (filled, 0.25, r), (relative, 0.3, r),
            (np.maximum(3 - filled, 0), 0.35, r), (np.maximum(filled - 4, 0), 0.30, r),
            (mask.astype(float), 0.24, r), (factors, 0.15, 1),
            (near * surprises, 0.25, r), (same.astype(float), 0.25, r),
            (percentile, 0.22, 1), (chronology, 0.24, 1), (batch, 0.50, 1),
            (np.column_stack([*summary, cuts]), 0.15, 1),
        ]

    def transform(self, X):
        weights = [0.19, 0.12, 0.035, 0.035, 0.10, 0.14,
                   0.10, 0.055, 0.045, 0.045, 0.035, 0.10]
        parts = []
        for (block, _, relevance), (mean, scale), weight in zip(self.blocks(X), self.scales, weights):
            scaled = np.clip((block - mean) / scale, -4.5, 4.5)
            parts.append(scaled * np.sqrt(weight * relevance / block.shape[1]))
        return np.ascontiguousarray(np.column_stack(parts), dtype=np.float32)


def similarity(left, right):
    """A positive-semidefinite sum of linear, quadratic and radial kernels."""
    dot = left @ right.T
    distance = ((left * left).sum(1)[:, None] + (right * right).sum(1) - 2 * dot)
    return dot + 0.50 * dot**2 + 0.65 * np.exp(-0.85 * np.maximum(distance, 0))


def solve_weights(gram, y, penalty):
    matrix = np.array(gram, order="F", copy=True)
    matrix.flat[::len(matrix) + 1] += penalty
    factor = cho_factor(matrix, lower=True, check_finite=False, overwrite_a=True)
    return cho_solve(factor, np.asarray(y - y.mean(), dtype=matrix.dtype), check_finite=False)


class SessionKernel(RegressorMixin, BaseEstimator):
    geometry_class = TasteGeometry

    def __init__(self, penalties=(0.7, 2.5, 8.0), seed=42):
        self.penalties = penalties
        self.seed = seed

    def fit(self, X, y):
        y = np.asarray(y)
        split = ShuffleSplit(n_splits=1, test_size=0.20, random_state=self.seed)
        train, valid = next(split.split(X))
        geometry = self.geometry_class().fit(X.iloc[train], y[train])
        fitting = geometry.transform(X.iloc[train])
        inner = similarity(fitting, fitting)
        held = similarity(geometry.transform(X.iloc[valid]), fitting)
        scores = []
        for penalty in self.penalties:
            weights = solve_weights(inner, y[train], penalty)
            scores.append(clipped_rmse(y[valid], y[train].mean() + held @ weights))
        self.penalty_ = self.penalties[int(np.argmin(scores))]
        self.search_ = list(zip(self.penalties, scores))
        self.inner_split_ = (train, valid)
        del inner, held, fitting
        self.geometry_ = self.geometry_class().fit(X, y)
        self.rows_ = self.geometry_.transform(X)
        gram = similarity(self.rows_, self.rows_)
        self.weights_ = solve_weights(gram, y, self.penalty_)
        self.intercept_ = float(y.mean())
        return self

    def predict(self, X):
        rows = self.geometry_.transform(X)
        # Bound peak memory when computing in-sample diagnostics or exporting.
        return self.intercept_ + np.concatenate([
            similarity(rows[i:i+256], self.rows_) @ self.weights_
            for i in range(0, len(rows), 256)
        ])

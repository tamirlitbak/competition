"""Joint target and auxiliary movie factors with a cross-fitted rating correction."""

import numpy as np
from catboost import CatBoostRegressor
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import KFold


def rating_views(frame):
    ratings = frame.iloc[:, :99].to_numpy(dtype=float)
    lags = frame.iloc[:, 99:198].to_numpy(dtype=float)
    observed = np.isfinite(ratings)
    local = np.where(observed, 0.65 * (lags == 0) + 0.35 * np.exp(-np.abs(lags) / 45), 0)
    return ratings, observed, local


def user_scores(ratings, mask, local, means, stable, transient, penalty):
    """Solve a small regularized least-squares problem separately for every user."""
    def block(weights, left, right):
        products = (left[:, :, None] * right[:, None, :]).reshape(len(left), -1)
        return (weights @ products).reshape(len(weights), left.shape[1], right.shape[1])

    cross = block(mask * local, stable, transient)
    gram = np.concatenate([
        np.concatenate([block(mask, stable, stable), cross], axis=2),
        np.concatenate([cross.transpose(0, 2, 1), block(mask * local**2, transient, transient)], axis=2)
    ], axis=1)
    gram += penalty * np.eye(gram.shape[1])
    residual = np.nan_to_num(ratings - means) * mask
    rhs = np.column_stack([residual @ stable, (residual * local) @ transient])
    return np.linalg.solve(gram, rhs[:, :, None])[:, :, 0]


class JointMovieFactors:
    def __init__(self, rank, local_rank, iterations, target_weight):
        self.rank = rank
        self.local_rank = local_rank
        self.iterations = iterations
        self.target_weight = target_weight

    def fit(self, frame, target):
        ratings, observed, local = rating_views(frame)
        ratings = np.column_stack([ratings, target])
        # Film 100 participates in learning movie directions only for training users.
        mask = np.column_stack([observed, np.full(len(frame), self.target_weight)])
        local = np.column_stack([local, np.ones(len(frame))])
        self.means = np.nanmean(ratings, axis=0)
        deviations = np.nan_to_num(ratings - self.means)
        _, directions = np.linalg.eigh(deviations.T @ deviations)
        self.stable = 3.0 * directions[:, -self.rank:]
        self.transient = 1.8 * directions[:, -self.local_rank:]
        for _ in range(self.iterations):
            scores = user_scores(ratings, mask, local, self.means, self.stable, self.transient, 1.6)
            for movie in range(ratings.shape[1]):
                visible = mask[:, movie] > 0
                design = scores[visible].copy()
                design[:, self.rank:] *= local[visible, movie, None]
                weight = self.target_weight if movie == 99 else 1.0
                gram = design.T @ design + (22.0 / weight) * np.eye(design.shape[1])
                loading = np.linalg.solve(gram, design.T @ deviations[visible, movie])
                self.stable[movie] = loading[:self.rank]
                self.transient[movie] = loading[self.rank:]
        return self

    def features(self, frame):
        ratings, observed, local = rating_views(frame)
        # Even for training-row diagnostics, fold in on the 99 auxiliary films alone.
        scores = user_scores(ratings, observed, local, self.means[:-1], self.stable[:-1],
                             self.transient[:-1], 1.6)
        stable = self.means + scores[:, :self.rank] @ self.stable.T
        session = scores[:, self.rank:] @ self.transient.T
        base = stable[:, -1] + session[:, -1]
        expected = stable[:, :-1] + local * session[:, :-1]
        surprise = np.where(observed, ratings - expected, 0.0)
        stats = [base, stable[:, -1], session[:, -1], frame.target_day,
                 np.nanmean(ratings, axis=1), np.nanstd(ratings, axis=1)]
        for weights in (observed, local, local == 1):
            count = weights.sum(axis=1)
            stats.append(np.log1p(count))
            stats.extend((weights * (ratings == star)).sum(axis=1) / (count + 2)
                         for star in range(1, 6))
        # Movie coordinates and predictions have fixed meanings across inner fits.
        # Raw latent coordinates can rotate, so they are excluded from the correction.
        features = np.column_stack([*stats, ratings, stable[:, :-1],
                                    session[:, :-1], local, surprise * local])
        return base, features


class TargetFactorRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, rank=12, local_rank=5, iterations=7, target_weight=3.0,
                 trees=700, seed=42):
        self.rank = rank
        self.local_rank = local_rank
        self.iterations = iterations
        self.target_weight = target_weight
        self.trees = trees
        self.seed = seed

    def factors(self):
        return JointMovieFactors(self.rank, self.local_rank, self.iterations, self.target_weight)

    def fit(self, X, y):
        y = np.asarray(y)
        baseline = np.empty(len(y))
        features = None
        # Each calibration user's label is absent from the loadings that produced
        # their factor prediction. This makes regression on residuals meaningful.
        for train, held in KFold(3, shuffle=True, random_state=self.seed).split(X):
            fitted = self.factors().fit(X.iloc[train], y[train])
            base, view = fitted.features(X.iloc[held])
            if features is None:
                features = np.empty((len(y), view.shape[1]))
            baseline[held], features[held] = base, view
        self.correction_ = CatBoostRegressor(iterations=self.trees, depth=5, learning_rate=0.035,
                                             l2_leaf_reg=12, thread_count=2, verbose=False,
                                             allow_writing_files=False, random_seed=self.seed)
        self.correction_.fit(features, y - baseline)
        self.factors_ = self.factors().fit(X, y)
        return self

    def predict(self, X):
        base, view = self.factors_.features(X)
        return base + self.correction_.predict(view)

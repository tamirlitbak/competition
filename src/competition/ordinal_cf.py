"""Conditional normal-score regression for users with different star-rating scales."""

import numpy as np
import pandas as pd
from scipy.special import ndtr, ndtri
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import KFold

from competition.collaborative import CollaborativeDesign, ridge_path
from competition.validation import clipped_rmse


def rating_scale(frame):
    """Estimate each user's four rating cut points from that user's predictors alone."""
    ratings = frame.iloc[:, :99].to_numpy()
    lags = frame.iloc[:, 99:198].to_numpy()
    weights = 1 + np.where(np.isfinite(lags), np.exp(-np.abs(lags) / 45), 0)
    counts = np.column_stack(
        [(weights * (ratings == v)).sum(axis=1) for v in range(1, 6)]
    )
    probs = (counts + 1.5) / (counts.sum(axis=1, keepdims=True) + 7.5)
    thresholds = ndtri(np.cumsum(probs, axis=1)[:, :-1])
    density = np.exp(-0.5 * thresholds**2) / np.sqrt(2 * np.pi)
    edges = np.pad(density, ((0, 0), (1, 1)))
    conditional_means = (edges[:, :-1] - edges[:, 1:]) / probs
    return thresholds, conditional_means


def expected_stars(latent, thresholds, sigma):
    # For an integer-valued outcome, E[Y] = 1 + sum P(Y > k), k = 1,...,4.
    return 1 + ndtr((latent[:, None] - thresholds) / sigma).sum(axis=1)


class OrdinalCF(RegressorMixin, BaseEstimator):
    def __init__(self, penalty=0.48, sigma=0.8, rank=10, landmarks=384, seed=42):
        self.penalty = penalty
        self.sigma = sigma
        self.rank = rank
        self.landmarks = landmarks
        self.seed = seed

    def make_design(self):
        return CollaborativeDesign(self.rank, True, self.landmarks, self.seed)

    def matrix(self, frame, design, fitting):
        base = design.transform(frame, fit=fitting)
        cuts, centers = rating_scale(frame)
        ratings = frame.iloc[:, :99].to_numpy()
        positions = np.nan_to_num(ratings, nan=1).astype(int) - 1
        relative = np.take_along_axis(centers, positions, axis=1)
        relative[~np.isfinite(ratings)] = 0
        matrix = np.column_stack([base, relative, 2 * cuts])
        return matrix, cuts, centers

    def fit(self, X, y):
        self.design_ = self.make_design()
        matrix, _, centers = self.matrix(X, self.design_, True)
        latent_y = centers[np.arange(len(y)), np.asarray(y).astype(int) - 1]
        self.coef_, self.intercept_ = ridge_path(
            matrix, latent_y, [len(y) * self.penalty]
        )[0]
        return self

    def predict(self, X):
        matrix, cuts, _ = self.matrix(X, self.design_, False)
        return expected_stars(matrix @ self.coef_ + self.intercept_, cuts, self.sigma)


def tune_ordinal(model, frame, target, config):
    splits = list(KFold(**config["inner_cv"]).split(frame))
    penalties, spreads = config["penalties"], config["spreads"]
    candidates = [(p, s) for p in penalties for s in spreads]
    history = {pair: [] for pair in candidates}
    for train, valid in splits:
        design = model.make_design()
        matrix, _, centers = model.matrix(frame.iloc[train], design, True)
        held_out, cuts, _ = model.matrix(frame.iloc[valid], design, False)
        latent = centers[np.arange(len(train)), target[train].astype(int) - 1]
        for penalty, (coef, intercept) in zip(
            penalties, ridge_path(matrix, latent, [len(train) * p for p in penalties])
        ):
            z = held_out @ coef + intercept
            for sigma in spreads:
                history[penalty, sigma].append(
                    clipped_rmse(target[valid], expected_stars(z, cuts, sigma))
                )
    best = min(history, key=lambda pair: np.mean(history[pair]))
    params = dict(penalty=best[0], sigma=best[1])
    table = pd.DataFrame(
        [
            dict(
                penalty=p,
                sigma=s,
                mean_inner_rmse=np.mean(losses),
                selected=(p, s) == best,
                **{f"inner_fold_{i+1}_rmse": v for i, v in enumerate(losses)},
            )
            for (p, s), losses in history.items()
        ]
    )
    return model.set_params(**params).fit(frame, target), params, table, splits

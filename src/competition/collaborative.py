"""Inductive movie factors, time-local neighborhoods and nonlinear user similarity."""

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.spatial.distance import cdist
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from competition.validation import clipped_rmse


def pack_inputs(ratings, dates, target_days):
    """Keep one named row per user. A zero lag means a real same-day rating."""
    lags = dates.sub(target_days, axis=0).add_prefix("lag_")
    return pd.concat([ratings, lags, target_days.rename("target_day")], axis=1)


class MovieFactors:
    """Learn movie directions on training users, then fold each new user in separately."""

    def __init__(self, rank):
        self.rank = rank

    def fit(self, ratings):
        self.means = np.nanmean(ratings, axis=0)
        centered = ratings - self.means
        missing = np.isnan(centered)
        completed = np.nan_to_num(centered)
        # Update only unknown entries. Shrink each projection to limit extrapolation.
        for _ in range(12):
            _, directions = np.linalg.eigh(completed.T @ completed)
            self.basis = directions[:, -self.rank :]
            reconstruction = (completed @ self.basis) @ self.basis.T
            completed[missing] = 0.85 * reconstruction[missing]
        return self

    def transform(self, ratings):
        observed = np.isfinite(ratings)
        centered = np.nan_to_num(ratings - self.means)
        # Each small ridge solve conditions on that user's observed movies only.
        products = np.einsum("ji,jk->jik", self.basis, self.basis)
        gram = (observed @ products.reshape(len(self.means), -1)).reshape(
            -1, self.rank, self.rank
        )
        gram += 0.14 * np.eye(self.rank)
        scores = np.linalg.solve(gram, (centered @ self.basis)[:, :, None])[:, :, 0]
        expected = self.means + scores @ self.basis.T
        return np.where(observed, ratings, expected), scores, expected


def design_blocks(frame, factors, temporal):
    ratings = frame.iloc[:, :99].to_numpy()
    lags = frame.iloc[:, 99:198].to_numpy()
    observed = np.isfinite(ratings)
    filled, scores, expected = factors.transform(ratings)
    residual = np.where(observed, ratings - expected, 0.0)
    missing = ~observed
    levels = np.arange(1, 6)
    user_mean = np.nanmean(ratings, axis=1)
    style = [user_mean, np.nanstd(ratings, axis=1), observed.mean(axis=1)]
    style.extend(
        (ratings == level).sum(axis=1) / observed.sum(axis=1) for level in levels
    )

    # The two hinges allow a movie's extreme ratings to have asymmetric effects.
    blocks = [
        (filled, 1.0),
        (missing, 0.48),
        (np.maximum(3 - filled, 0), 0.44),
        (np.maximum(filled - 4, 0), 0.35),
        (scores, 1.0),
    ]
    if temporal:
        absolute = np.where(observed, np.abs(lags), np.inf)
        same = absolute == 0
        close = np.exp(-absolute / 32.0)
        # Learn which movies matter more when rated in the target session.
        blocks.extend(
            [
                (same, 0.45),
                (same * residual, 0.55),
                (close * (filled - factors.means), 0.60),
                (np.where(observed, np.sign(lags), 0), 0.25),
            ]
        )
        style.append(frame["target_day"].to_numpy())
        for weights in (same, close, np.exp(-absolute / 240.0)):
            count = weights.sum(axis=1)
            denom = count + 4
            delta = (weights * residual).sum(axis=1) / denom
            style.extend(
                [
                    np.log1p(count),
                    delta,
                    (weights * (filled - user_mean[:, None])).sum(axis=1) / denom,
                ]
            )
            style.extend(
                (weights * (ratings == level)).sum(axis=1) / denom for level in levels
            )
            # Project the local rating surprises onto movie-taste directions.
            blocks.append(
                ((weights * residual) @ factors.basis / np.sqrt(denom[:, None]), 0.65)
            )
    style = np.column_stack(style)
    blocks.append((style, 0.75))
    return blocks, scores, filled, missing, style


class CollaborativeDesign:
    """Training-only scales, movie factors and optional user kernel landmarks."""

    def __init__(self, rank, temporal, landmarks, seed, covariance=False):
        self.covariance = covariance
        self.factors = MovieFactors(rank)
        self.temporal = temporal
        self.landmarks = landmarks
        self.seed = seed

    def transform(self, frame, fit=False):
        if fit:
            self.factors.fit(frame.iloc[:, :99].to_numpy())
        blocks, scores, filled, missing, style = design_blocks(
            frame, self.factors, self.temporal
        )
        if self.covariance:
            from competition.gaussian_cf import SessionCovariance

            if fit:
                self.session_cov = SessionCovariance().fit(frame)
            blocks.extend(self.session_cov.transform(frame))
        if fit:
            self.scales = [StandardScaler().fit(block) for block, _ in blocks]
        # A floor keeps rare binary features from acquiring very large coefficients.
        linear = [
            (block - scale.mean_) / np.maximum(scale.scale_, 0.18) * weight
            for (block, weight), scale in zip(blocks, self.scales)
        ]
        if self.landmarks:
            geometry = [scores, filled, missing, style]
            if fit:
                self.geometry_scales = [
                    StandardScaler().fit(block) for block in geometry
                ]
            # Mix distances between taste profiles, observed movies and session context.
            geometry = np.column_stack(
                [
                    np.clip(
                        (block - scale.mean_) / np.maximum(scale.scale_, 0.25), -4, 4
                    )
                    * np.sqrt(weight / block.shape[1])
                    for block, scale, weight in zip(
                        geometry, self.geometry_scales, [0.47, 0.30, 0.10, 0.13]
                    )
                ]
            )
            if fit:
                rng = np.random.default_rng(self.seed)
                indices = rng.choice(
                    len(frame), min(self.landmarks, len(frame)), replace=False
                )
                self.anchors = geometry[indices].copy()
                basis = self.kernel(self.anchors)
                basis.flat[:: len(basis) + 1] += 1e-6
                self.cholesky = np.linalg.cholesky(basis)
            similarities = self.kernel(geometry)
            embedding = solve_triangular(self.cholesky, similarities.T, lower=True).T
            # Nyström features approximate an RBF kernel without an n_users squared solve.
            linear.append(18 * embedding)
        return np.column_stack(linear)

    def kernel(self, geometry):
        squared_distance = cdist(geometry, self.anchors, metric="sqeuclidean")
        return 0.5 * np.exp(-0.35 * squared_distance) + 0.5 * np.exp(
            -1.1 * squared_distance
        )


def ridge_path(design, target, alphas):
    mean = design.mean(axis=0)
    centered = design - mean
    target_mean = target.mean()
    gram = centered.T @ centered
    right = centered.T @ (target - target_mean)
    fits = []
    for alpha in alphas:
        penalized = gram.copy()
        penalized.flat[:: len(gram) + 1] += alpha
        coef = cho_solve(
            cho_factor(penalized, check_finite=False), right, check_finite=False
        )
        fits.append((coef, float(target_mean - mean @ coef)))
    return fits


class CollaborativeRegressor(RegressorMixin, BaseEstimator):
    def __init__(
        self,
        rank=10,
        temporal=True,
        landmarks=0,
        seed=42,
        alpha=300.0,
        covariance=False,
    ):
        self.covariance = covariance
        self.rank = rank
        self.temporal = temporal
        self.landmarks = landmarks
        self.seed = seed
        self.alpha = alpha

    def fit(self, X, y):
        self.design_ = CollaborativeDesign(
            self.rank, self.temporal, self.landmarks, self.seed, self.covariance
        )
        matrix = self.design_.transform(X, fit=True)
        self.coef_, self.intercept_ = ridge_path(matrix, np.asarray(y), [self.alpha])[0]
        return self

    def predict(self, X):
        return self.design_.transform(X) @ self.coef_ + self.intercept_


def tune_collaborative(model, frame, target, inner_cv, alphas):
    """Share each training-only representation across its inner penalty candidates."""
    splits = list(KFold(**inner_cv).split(frame))
    losses = []
    for training, validation in splits:
        design = CollaborativeDesign(
            model.rank, model.temporal, model.landmarks, model.seed, model.covariance
        )
        matrix = design.transform(frame.iloc[training], fit=True)
        held_out = design.transform(frame.iloc[validation])
        fits = ridge_path(matrix, target[training], alphas)
        losses.append(
            [
                clipped_rmse(target[validation], held_out @ coef + intercept)
                for coef, intercept in fits
            ]
        )
    table = pd.DataFrame(
        np.array(losses).T,
        columns=[f"inner_fold_{i+1}_rmse" for i in range(len(splits))],
    )
    table["alpha"] = alphas
    table["mean_inner_rmse"] = table.iloc[:, : len(splits)].mean(axis=1)
    winner = int(table.mean_inner_rmse.idxmin())
    table["selected"] = table.index == winner
    alpha = float(alphas[winner])
    model.set_params(alpha=alpha).fit(frame, target)
    return model, alpha, table, splits

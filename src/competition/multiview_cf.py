"""Cross-fitted predictions from taste, selection and target-session views."""

import numpy as np
from catboost import CatBoostRegressor
from scipy.linalg import cho_factor, cho_solve
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import KFold

from competition.collaborative import MovieFactors
from competition.ordinal_cf import rating_scale


class RatingViews:
    def features(self, frame, fit=False):
        ratings = frame.iloc[:, :99].to_numpy()
        lag = frame.iloc[:, 99:198].to_numpy()
        obs = np.isfinite(ratings)
        days = frame.target_day.to_numpy()[:, None] + lag
        if fit:
            self.factors = MovieFactors(10).fit(ratings)
            self.reference_days = [np.sort(days[obs[:, i], i]) for i in range(99)]
        filled, taste, neutral = self.factors.transform(ratings)
        residual = np.where(obs, ratings - neutral, 0)
        close = obs * np.exp(-np.nan_to_num(np.abs(lag)) / 45)
        same = obs & (lag == 0)
        cuts, centers = rating_scale(frame)
        index = np.nan_to_num(ratings, nan=1).astype(int) - 1
        ordinal = np.take_along_axis(centers, index, axis=1) * obs
        first_day = np.nanmin(days, axis=1, keepdims=True)
        age = np.where(obs, np.log1p(days - first_day), 0)
        signed = np.nan_to_num(np.sign(lag) * np.log1p(np.abs(lag)))
        percentile = np.zeros_like(ratings)
        for i, history in enumerate(self.reference_days):
            percentile[obs[:, i], i] = (
                np.searchsorted(history, days[obs[:, i], i]) / len(history) - 0.5
            )

        # Session size distinguishes a one-film day from a large batch of ratings.
        size = np.empty_like(ratings)
        for start in range(0, len(frame), 128):
            sl = slice(start, start + 128)
            size[sl] = np.log1p((days[sl, :, None] == days[sl, None, :]).sum(axis=2))
        popularity = np.nanmean(ratings, axis=1, keepdims=True)
        behavior = np.column_stack(
            [
                obs.sum(1),
                frame.target_day,
                (frame.target_day.to_numpy()[:, None] - first_day),
                np.nanmax(days, 1) - first_day[:, 0],
                np.nanstd(ratings, axis=1),
                cuts,
            ]
        )
        local = []
        for weights in [same, close, np.where(obs, np.exp(-np.abs(lag) / 240), 0)]:
            support = weights.sum(1, keepdims=True)
            local.extend(
                [
                    np.log1p(support),
                    (weights * residual).sum(1, keepdims=True) / (support + 2),
                    (weights * ordinal).sum(1, keepdims=True) / (support + 2),
                    (weights @ self.factors.basis) / np.sqrt(support + 2),
                    ((weights * residual) @ self.factors.basis) / np.sqrt(support + 2),
                ]
            )
        overview = np.column_stack([taste, behavior, popularity, *local])
        blocks = [
            np.column_stack([filled, np.maximum(3 - filled, 0), ordinal, obs, taste]),
            np.column_stack(
                [obs, age, size, percentile, signed, same, close, behavior]
            ),
            np.column_stack(
                [
                    same * residual,
                    close * residual,
                    close * ordinal,
                    same,
                    close,
                    *local,
                ]
            ),
            np.column_stack(
                [
                    ordinal,
                    np.maximum(filled - 4, 0),
                    size * residual,
                    percentile * residual,
                    cuts,
                ]
            ),
        ]
        if fit:
            self.scales = [(b.mean(0), np.maximum(b.std(0), 0.2)) for b in blocks]
        scaled = [np.clip((b - m) / s, -8, 8) for b, (m, s) in zip(blocks, self.scales)]
        all_views = np.column_stack(
            [scaled[0], 0.55 * scaled[1], 0.65 * scaled[2], 0.45 * scaled[3]]
        )
        return [*scaled, all_views], overview

    def fit(self, frame, y):
        blocks, _ = self.features(frame, fit=True)
        # Rating mean and three tail probabilities answer different questions.
        labels = np.column_stack([y, y <= 2, y >= 4, y == 5])
        self.means = labels.mean(0)
        self.fits = []
        for block, penalty in zip(blocks, [0.55, 0.70, 0.85, 0.70, 0.48]):
            mean = block.mean(0)
            centered = block - mean
            gram = centered.T @ centered
            gram.flat[:: len(gram) + 1] += len(y) * penalty
            coef = cho_solve(cho_factor(gram), centered.T @ (labels - self.means))
            self.fits.append((coef, self.means - mean @ coef))
        return self

    def predict(self, frame):
        blocks, overview = self.features(frame)
        preds = np.column_stack(
            [b @ coef + intercept for b, (coef, intercept) in zip(blocks, self.fits)]
        )
        return preds, overview


class MultiviewCF(RegressorMixin, BaseEstimator):
    def __init__(self, seed=42, iterations=500, depth=4):
        self.seed = seed
        self.iterations = iterations
        self.depth = depth

    def fit(self, X, y):
        y = np.asarray(y)
        # Film factors may change sign across fits. Only the supervised predictions
        # have matching semantics across folds; compute unsupervised context once.
        honest = np.empty((len(X), 20))
        for train, valid in KFold(4, shuffle=True, random_state=self.seed).split(X):
            view = RatingViews().fit(X.iloc[train], y[train])
            honest[valid], _ = view.predict(X.iloc[valid])
        self.view_ = RatingViews().fit(X, y)
        _, context = self.view_.predict(X)
        self.booster_ = CatBoostRegressor(
            iterations=self.iterations,
            depth=self.depth,
            learning_rate=0.032,
            l2_leaf_reg=14,
            thread_count=2,
            random_seed=self.seed,
            verbose=False,
            allow_writing_files=False,
        )
        self.booster_.fit(np.column_stack([honest, context]), y - honest[:, 16])
        return self

    def predict(self, X):
        summary, context = self.view_.predict(X)
        return summary[:, 16] + self.booster_.predict(
            np.column_stack([summary, context])
        )

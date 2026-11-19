"""Regularized matrix factorization with persistent and user-day taste factors."""

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.base import BaseEstimator, RegressorMixin
from catboost import CatBoostRegressor

from competition.collaborative import MovieFactors, ridge_path
from competition.ordinal_cf import rating_scale


def observations(frame):
    ratings = frame.iloc[:, :99].to_numpy()
    lag = frame.iloc[:, 99:198].to_numpy()
    user, item = np.where(np.isfinite(ratings))
    keys = np.stack((user, lag[user, item]), axis=1)
    sessions, session = np.unique(keys, axis=0, return_inverse=True)
    matrix = csr_matrix(
        (np.ones(len(user)), (session, item)), shape=(len(sessions), 99)
    )
    return ratings, user, item, session, sessions, matrix


def normal_matrices(mask, loadings, penalty):
    rank = loadings.shape[1]
    products = np.einsum("ij,ik->ijk", loadings, loadings)
    gram = np.asarray(mask @ products.reshape(99, -1)).reshape(-1, rank, rank)
    return gram + penalty * np.eye(rank)


def factor_scores(frame, mean, stable_load, session_load):
    ratings, user, item, sess, keys, mask = observations(frame)
    valid = np.isfinite(ratings)
    gram_u = normal_matrices(valid, stable_load, 1.8)
    gram_s = normal_matrices(mask, session_load, 4.5)
    values = ratings[user, item] - mean[item]
    user_scores = np.zeros((len(frame), stable_load.shape[1]))
    day_scores = np.zeros((len(keys), session_load.shape[1]))
    work = np.zeros_like(ratings)
    for _ in range(4):
        # Conditional ridge updates share a day effect only among that user's co-rated titles.
        work[user, item] = values - np.einsum(
            "ij,ij->i", day_scores[sess], session_load[item]
        )
        rhs = work @ stable_load
        user_scores = np.linalg.solve(gram_u, rhs[:, :, None])[:, :, 0]
        remainder = values - np.einsum("ij,ij->i", user_scores[user], stable_load[item])
        rhs = np.column_stack(
            [
                np.bincount(sess, weights=remainder * col[item], minlength=len(keys))
                for col in session_load.T
            ]
        )
        day_scores = np.linalg.solve(gram_s, rhs[:, :, None])[:, :, 0]
    return user_scores, day_scores, user, item, sess, keys, mask


class SessionMF(RegressorMixin, BaseEstimator):
    def __init__(self, rank=12, session_rank=4, iterations=10, seed=42):
        self.rank = rank
        self.session_rank = session_rank
        self.iterations = iterations
        self.seed = seed

    def learn_movies(self, frame):
        ratings = frame.iloc[:, :99].to_numpy()
        self.mean_ = np.nanmean(ratings, axis=0)
        directions = MovieFactors(self.rank).fit(ratings).basis
        self.stable_ = directions * np.sqrt(12.0)
        self.local_ = np.column_stack(
            [np.full(99, 0.45), directions[:, -(self.session_rank - 1) :] * 2]
        )
        for _ in range(self.iterations):
            u, s, user, item, sess, _, _ = factor_scores(
                frame, self.mean_, self.stable_, self.local_
            )
            for i in range(99):
                positions = item == i
                design = np.column_stack((u[user[positions]], s[sess[positions]]))
                gram = design.T @ design
                gram.flat[:: len(gram) + 1] += 24
                coefs = np.linalg.solve(
                    gram, design.T @ (ratings[user[positions], i] - self.mean_[i])
                )
                self.stable_[i] = coefs[: self.rank]
                self.local_[i] = coefs[self.rank :]

    def features(self, frame):
        u, s, _, _, _, keys, mask = factor_scores(
            frame, self.mean_, self.stable_, self.local_
        )
        ratings = frame.iloc[:, :99].to_numpy()
        lags = frame.iloc[:, 99:198].to_numpy()
        valid = np.isfinite(ratings)
        session_user = keys[:, 0].astype(int)
        day_count = np.asarray(mask.sum(axis=1)).ravel()
        local = []
        for kernel in [
            (keys[:, 1] == 0),
            np.exp(-np.abs(keys[:, 1]) / 45),
            np.exp(-np.abs(keys[:, 1]) / 240),
        ]:
            weights = kernel * day_count
            total = np.bincount(session_user, weights=weights, minlength=len(frame))
            profile = np.column_stack(
                [
                    np.bincount(
                        session_user, weights=weights * col, minlength=len(frame)
                    )
                    for col in s.T
                ]
            ) / (total[:, None] + 2)
            local.extend([profile, np.log1p(total)[:, None]])
        stable_pred = self.mean_ + u @ self.stable_.T
        imputed = np.where(valid, ratings, stable_pred)
        delta = np.where(valid, ratings - stable_pred, 0.0)
        close = np.where(valid, np.exp(-np.abs(lags) / 45), 0)
        cuts, _ = rating_scale(frame)
        # Express the local taste factors back in movie space for the supervised head.
        proxy = local[0] @ self.local_.T
        basic = np.column_stack(
            [u, *local, cuts, imputed, valid, delta * close, close, lags == 0, proxy]
        )
        auxiliary = np.column_stack([u, *local, cuts, imputed, valid, frame.target_day])
        return basic, auxiliary

    def fit(self, X, y):
        self.learn_movies(X)
        basic, aux = self.features(X)
        self.mean_x_ = basic.mean(0)
        self.scale_ = np.maximum(basic.std(0), 0.2)
        self.coef_, self.intercept_ = ridge_path(
            (basic - self.mean_x_) / self.scale_, np.asarray(y), [0.50 * len(X)]
        )[0]
        self.trees_ = CatBoostRegressor(
            iterations=950,
            depth=5,
            learning_rate=0.038,
            l2_leaf_reg=12,
            thread_count=2,
            random_seed=self.seed,
            allow_writing_files=False,
            verbose=False,
        )
        self.trees_.fit(aux, y)
        return self

    def predict(self, X):
        basic, aux = self.features(X)
        linear = ((basic - self.mean_x_) / self.scale_) @ self.coef_ + self.intercept_
        return 0.5 * linear + 0.5 * self.trees_.predict(aux)

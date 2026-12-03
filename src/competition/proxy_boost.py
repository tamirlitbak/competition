"""Transfer rating corrections from related movies to the competition target."""

import numpy as np
from catboost import CatBoostRegressor
from scipy.linalg import cho_factor, cho_solve
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.model_selection import KFold


def movie_data(frame):
    ratings = frame.iloc[:, :99].to_numpy(dtype=float)
    days = frame.iloc[:, 99:198].to_numpy(dtype=float) + frame.target_day.to_numpy()[:, None]
    return ratings, days


class MovieQueries:
    def fit(self, frame, target):
        ratings, _ = movie_data(frame)
        self.means = np.nanmean(ratings, axis=0)
        joint = np.column_stack([ratings, target])
        self.query_means = np.nanmean(joint, axis=0)
        user_bias = np.nanmean(ratings - self.means, axis=1)
        centered = joint - self.query_means - user_bias[:, None]
        mask = np.isfinite(centered).astype(float)
        value = np.nan_to_num(centered)
        shared_ss = (value**2).T @ mask
        shared = mask.T @ mask
        affinities = (value.T @ value) / np.sqrt(np.maximum(shared_ss * shared_ss.T, 1))
        self.affinities = affinities[:, :99] * (shared[:, :99] / (shared[:, :99] + 150))
        self.order = []
        for query, corr in enumerate(self.affinities):
            choices = np.arange(99)
            choices = choices[choices != query]
            self.order.append(choices[np.argsort(-corr[choices])])
        return self

    def views(self, frame, query):
        ratings, dates = movie_data(frame)
        query_day = frame.target_day.to_numpy() if query == 99 else dates[:, query]
        # Use the query date, then remove the entire query column from predictors.
        # For a proxy task, the competition target is never available as an input.
        order = self.order[query]
        r = ratings[:, order]
        seen = np.isfinite(r)
        delta = r - self.means[order]
        gap = dates[:, order] - query_day[:, None]
        same = gap == 0
        close = np.where(seen, np.exp(-np.abs(gap) / 45), 0)
        n = seen.sum(1)
        user_bias = np.nansum(delta, axis=1) / (n + 4)
        surprise = np.nan_to_num(delta - user_bias[:, None])
        # Ordinary ridge supplies a query-specific forecast. Its coefficients are
        # estimated on other users before the tree learns transferable corrections.
        linear = np.column_stack([np.nan_to_num(delta), 0.65 * seen, 0.85 * close * surprise,
                                  0.50 * same, 0.50 * np.maximum(-surprise, 0)])
        stats = [query_day, np.full(len(frame), self.query_means[query]), user_bias,
                 np.nanstd(r, axis=1), np.log1p(n)]
        corr = self.affinities[query, order]
        for positions in (np.arange(len(order)), np.arange(5), np.arange(16), np.arange(len(order)-12, len(order))):
            values = r[:, positions]
            observed = seen[:, positions]
            for weights in (observed, close[:, positions]):
                count = weights.sum(1)
                stats.extend([np.log1p(count),
                              (weights * surprise[:, positions]).sum(1) / (3 + count)])
                stats.extend((weights * (values == stars)).sum(1) / (3 + count) for stars in range(1, 6))
        # Nearest available films are query-relative: the same input column has
        # the same interpretation when learning from the target or a proxy film.
        affinity = np.broadcast_to(corr, r.shape)
        nearest = np.argsort(np.where(seen, -(corr + 0.10 * close), np.inf), axis=1)[:, :12]
        neighbor = [np.take_along_axis(v, nearest, axis=1) for v in (r, close, affinity)]
        day_mass = (same * np.nan_to_num(r)).sum(1)
        stats.extend([same.sum(1), day_mass / (same.sum(1) + 1),
                      (np.where(seen, gap < 0, False)).sum(1) / np.maximum(n, 1)])
        tree = np.column_stack([*stats, *neighbor, r[:, :15], close[:, :15], r[:, -6:]])
        return linear, tree

    def fit_query(self, train, y, query):
        linear, _ = self.views(train, query)
        self.mean_ = linear.mean(0)
        centered = linear - self.mean_
        self.intercept_ = float(np.mean(y))
        gram = centered.T @ centered
        gram.flat[::len(gram) + 1] += max(20, 0.055 * len(y))
        self.coef_ = cho_solve(cho_factor(gram, check_finite=False),
                               centered.T @ (y - self.intercept_), check_finite=False)

    def transform(self, frame, query):
        linear, tree = self.views(frame, query)
        base = np.clip(self.intercept_ + (linear - self.mean_) @ self.coef_, 1, 5)
        return base, np.column_stack([tree, base])


class ProxyBoost(RegressorMixin, BaseEstimator):
    def __init__(self, proxies=8, proxy_fraction=0.42, target_weight=3.0, trees=820, seed=42):
        self.proxies = proxies
        self.proxy_fraction = proxy_fraction
        self.target_weight = target_weight
        self.trees = trees
        self.seed = seed

    def fit(self, X, y):
        y = np.asarray(y)
        ratings, _ = movie_data(X)
        views, residuals, weights = [], [], []
        rng = np.random.default_rng(self.seed)
        for fitting, held in KFold(3, shuffle=True, random_state=self.seed).split(X):
            geometry = MovieQueries().fit(X.iloc[fitting], y[fitting])
            for query in [99, *geometry.order[99][:self.proxies]]:
                fit_rows, eval_rows = fitting, held
                labels = y if query == 99 else ratings[:, query]
                if query != 99:
                    fit_rows = fitting[np.isfinite(labels[fitting])]
                    eval_rows = held[np.isfinite(labels[held]) & (rng.random(len(held)) < self.proxy_fraction)]
                geometry.fit_query(X.iloc[fit_rows], labels[fit_rows], query)
                base, view = geometry.transform(X.iloc[eval_rows], query)
                views.append(view)
                residuals.append(labels[eval_rows] - base)
                weights.append(np.full(len(eval_rows), self.target_weight if query == 99 else 1.0))
        self.boost_ = CatBoostRegressor(iterations=self.trees, depth=5, learning_rate=0.045,
                                        l2_leaf_reg=14, random_seed=self.seed, thread_count=2,
                                        verbose=False, allow_writing_files=False)
        self.boost_.fit(np.vstack(views), np.concatenate(residuals), sample_weight=np.concatenate(weights))
        self.target_ = MovieQueries().fit(X, y)
        self.target_.fit_query(X, y, 99)
        return self

    def predict(self, X):
        base, view = self.target_.transform(X, 99)
        return base + self.boost_.predict(view)

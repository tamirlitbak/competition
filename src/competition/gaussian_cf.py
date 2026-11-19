"""Estimate stable taste covariance and excess same-session covariance from 99 movies."""

import numpy as np
from scipy.sparse import csr_matrix


def positive_part(matrix, floor=0.0):
    values, vectors = np.linalg.eigh((matrix + matrix.T) / 2)
    return (vectors * np.maximum(values, floor)) @ vectors.T


class SessionCovariance:
    def fit(self, frame):
        ratings = frame.iloc[:, :99].to_numpy()
        lags = frame.iloc[:, 99:198].to_numpy()
        observed = np.isfinite(ratings)
        self.means = np.nanmean(ratings, axis=0)
        self.scale = np.maximum(np.nanstd(ratings, axis=0), 0.2)
        values = np.nan_to_num((ratings - self.means) / self.scale)
        mask = observed.astype(float)
        counts = mask.T @ mask
        total = values.T @ values
        # One sparse row per user-day. Cross-products count same-day item pairs.
        users, items = np.where(observed)
        group_keys = np.column_stack([users, lags[users, items]])
        _, group = np.unique(group_keys, axis=0, return_inverse=True)
        sparse_values = csr_matrix((values[users, items], (group, items)))
        sparse_mask = csr_matrix((np.ones(len(users)), (group, items)))
        same_n = (sparse_mask.T @ sparse_mask).toarray()
        same_sum = (sparse_values.T @ sparse_values).toarray()
        static = (total - same_sum) / np.maximum(counts - same_n, 1)
        transient = same_sum / np.maximum(same_n, 1) - static
        transient *= same_n / (same_n + 500)
        # The diagonal cannot distinguish variance components from these pairs.
        # Allocate it explicitly, then project noisy pairwise estimates to PSD.
        np.fill_diagonal(static, 0.65)
        np.fill_diagonal(transient, 0.16)
        self.static = positive_part(static, 0.06)
        self.transient = positive_part(transient)
        self.date_distributions = [
            np.sort((lags[:, i] + frame.target_day.to_numpy())[observed[:, i]])
            for i in range(ratings.shape[1])
        ]
        return self

    def transform(self, frame):
        ratings = frame.iloc[:, :99].to_numpy()
        lags = frame.iloc[:, 99:198].to_numpy()
        obs = np.isfinite(ratings)
        dates = lags + frame.target_day.to_numpy()[:, None]
        clean_lag = np.nan_to_num(lags)
        residual = np.nan_to_num((ratings - self.means) / self.scale)
        whitened = np.empty_like(residual)
        session_size = np.empty_like(residual)
        for start in range(0, len(frame), 96):
            rows = slice(start, start + 96)
            visible = obs[rows]
            gap = np.abs(clean_lag[rows, :, None] - clean_lag[rows, None, :])
            together = gap == 0
            session_size[rows] = (together * visible[:, None, :]).sum(axis=2) * visible
            time_kernel = 0.7 * together + 0.3 * np.exp(-gap / 45)
            covariance = self.static + self.transient * time_kernel
            covariance *= visible[:, :, None] * visible[:, None, :]
            diag = np.arange(99)
            covariance[:, diag, diag] += 0.24
            whitened[rows] = np.linalg.solve(covariance, residual[rows, :, None])[
                :, :, 0
            ]
        same = obs & (clean_lag == 0)
        close = obs * np.exp(-np.abs(clean_lag) / 45)
        # Relative to a film's typical rating date, how early did this user rate it?
        percentile = np.zeros_like(ratings)
        for movie, history in enumerate(self.date_distributions):
            present = obs[:, movie]
            percentile[present, movie] = (
                np.searchsorted(history, dates[present, movie], side="right")
                / len(history)
                - 0.5
            )
        age = np.where(obs, dates - np.nanmin(dates, axis=1)[:, None], 0)
        log_lag = np.sign(clean_lag) * np.log1p(np.abs(clean_lag))
        day_size = np.log1p(session_size) * obs
        typical_size = day_size.sum(axis=1) / obs.sum(axis=1)
        # Covariance-adjusted innovations prevent correlated movies from counting twice.
        return [
            (whitened, 0.90),
            (whitened * same, 0.55),
            (whitened * close, 0.55),
            (percentile, 0.65),
            (percentile * residual, 0.28),
            (day_size, 0.60),
            (residual * day_size, 0.30),
            (np.log1p(age) * obs, 0.45),
            (log_lag, 0.38),
            (
                np.column_stack(
                    [
                        typical_size,
                        np.log1p(same.sum(1)),
                        np.log1p(np.nanmax(dates, 1) - np.nanmin(dates, 1)),
                    ]
                ),
                0.65,
            ),
        ]

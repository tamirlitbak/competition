"""Taste-neighbor residual signal from a held-out calibration sample."""

import numpy as np


def neighbor_signal(query, donors, movie_mean, residual, neighbors, overlap_shrinkage):
    """Average centered donor errors using similarity on jointly observed titles."""
    def tastes(ratings):
        deviation = ratings - movie_mean
        deviation -= np.nanmean(deviation, axis=1, keepdims=True)
        return np.nan_to_num(deviation), np.isfinite(ratings).astype(float)

    q, q_mask = tastes(query)
    d, d_mask = tastes(donors)
    support = q_mask @ d_mask.T
    norm = np.sqrt((q**2 @ d_mask.T) * (q_mask @ (d**2).T))
    cosine = np.divide(q @ d.T, norm, out=np.zeros_like(norm), where=norm > 0)
    similarity = np.maximum(cosine, 0) * support / (support + overlap_shrinkage)
    closest = np.argsort(-similarity, axis=1, kind="stable")[:, :neighbors]
    weights = np.take_along_axis(similarity, closest, axis=1) ** 2
    total = weights.sum(axis=1)
    centered_error = residual - residual.mean()
    weighted_error = (weights * centered_error[closest]).sum(axis=1)
    return np.divide(weighted_error, total, out=np.zeros_like(total), where=total > 0)

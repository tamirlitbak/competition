"""Validation metrics for comparing models."""

import numpy as np


def rmse(actual, predicted) -> float:
    """Return root mean squared error for equal-length, finite vectors."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if actual.ndim != 1 or predicted.ndim != 1 or actual.shape != predicted.shape or not actual.size:
        raise ValueError("actual and predicted must be nonempty vectors of equal length")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("actual and predicted must contain only finite numbers")
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))

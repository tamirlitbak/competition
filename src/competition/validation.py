"""Bounded prediction, RMSE, and persistent row-aligned cross-validation folds."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold


def rmse(actual, predicted) -> float:
    """Return RMSE for equal-length finite vectors; no implicit clipping here."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if actual.ndim != 1 or predicted.ndim != 1 or actual.shape != predicted.shape or not actual.size:
        raise ValueError("actual and predicted must be nonempty vectors of equal length")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("actual and predicted must contain only finite numbers")
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def clip_predictions(predicted) -> np.ndarray:
    """Apply the competition's [1, 5] prediction rule without rounding."""
    values = np.asarray(predicted, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Predictions must be a nonempty finite vector")
    return np.clip(values, 1.0, 5.0)


def clipped_rmse(actual, predicted) -> float:
    """Use the same bounded loss for tuning, validation, and future prediction."""
    return rmse(actual, clip_predictions(predicted))


def make_fold_assignments(n_rows: int, cv: dict) -> pd.DataFrame:
    """Store each row's validation fold; all other folds are its training set."""
    fold_numbers = np.zeros(n_rows, dtype=int)
    for fold, (_, valid_rows) in enumerate(KFold(**cv).split(np.arange(n_rows)), start=1):
        if np.any(fold_numbers[valid_rows] != 0):
            raise ValueError("A row was assigned twice")
        fold_numbers[valid_rows] = fold
    if np.any(fold_numbers == 0):
        raise ValueError("Every row must have exactly one validation fold")
    return pd.DataFrame({"row_id": np.arange(n_rows),
                         "source_row": np.arange(1, n_rows + 1), "fold": fold_numbers})


def load_or_create_folds(root: Path, n_rows: int, cv: dict, data_hashes: dict):
    """Reuse folds only for the same ordered input bytes and CV settings."""
    identity = {"n_rows": n_rows, "cv": cv, "data_hashes": data_hashes}
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    cv_id = f"kfold_{cv['n_splits']}_seed{cv['random_state']}_{digest[:16]}"
    folder = root / "data" / "processed"
    folder.mkdir(parents=True, exist_ok=True)
    csv_path = folder / f"{cv_id}.csv"
    metadata_path = folder / f"{cv_id}.json"
    expected = make_fold_assignments(n_rows, cv)
    if csv_path.exists() or metadata_path.exists():
        if not (csv_path.exists() and metadata_path.exists()):
            raise ValueError("Incomplete saved CV pair; inspect before retrying")
        saved = pd.read_csv(csv_path)
        if json.loads(metadata_path.read_text()) != identity or not saved.equals(expected):
            raise ValueError("Saved fold assignments do not match the data and KFold settings")
    else:
        # Exclusive creation protects an existing split from accidental replacement.
        with csv_path.open("x") as handle:
            expected.to_csv(handle, index=False)
        with metadata_path.open("x") as handle:
            json.dump(identity, handle, indent=2)
    return expected, cv_id


def subsample_rows(outer_training, fold, fraction, seed):
    """Draw distinct users exclusively from the outer training set, in source order."""
    if not 0 < fraction < 1:
        raise ValueError("Subsampling requires a fraction strictly between zero and one")
    size = int(np.floor(len(outer_training) * fraction))
    if size == 0:
        raise ValueError("Empty training subsample")
    rng = np.random.default_rng(np.random.SeedSequence([seed, int(fold)]))
    return np.sort(rng.choice(outer_training, size=size, replace=False))

"""Tests for user-level subsampling and frozen weighted component substitutions."""

import json

import numpy as np
import pandas as pd

from competition.component_bagging import replacements
from competition.tracking import file_hash
from competition.train import evaluate_model
from competition.validation import make_fold_assignments, subsample_rows


def test_fixed_weights_apply_only_to_replaced_components():
    weights = pd.DataFrame({"proxy": [0.25, 0], "kernel": [0.15, 0.4]})
    base = np.array([2.8, 4.0])
    original = {"proxy": np.array([3.0, 2.0]), "kernel": np.array([2.0, 4.0])}
    draws = {"proxy": [[2, 1], [4, 3], [4.5, 5]], "kernel": [[3, 2], [3, 4], [3, 3]]}
    both = replacements(base, weights, original, draws, 0.5)
    np.testing.assert_allclose(both, [2.8 + 0.25 * 0.25 + 0.15 * 0.5, 4.0 - 0.4 * 0.5])
    one = replacements(base, weights, original, {"proxy": draws["proxy"]}, 0.5)
    np.testing.assert_allclose(one, [2.8 + 0.25 * 0.25, 4.0])


def test_runner_fits_only_saved_users_and_resumes_the_same_draw(tmp_path):
    cv = dict(n_splits=5, shuffle=True, random_state=42)
    config = dict(cv=cv, model=dict(type="dummy", key="draw", preprocessing="none",
                                    training_subsample=dict(seed=37, fraction=0.75)))
    features = pd.DataFrame({"x": np.arange(60)})
    y = 1 + np.arange(60) % 5
    folds = make_fold_assignments(len(y), cv)
    args = (features, y, pd.Series(0, index=features.index), folds, config, tmp_path)
    oof = evaluate_model(*args)[0]
    for fold in range(1, 6):
        valid = folds.fold.to_numpy() == fold
        pool = np.flatnonzero(~valid)
        rows = subsample_rows(pool, fold, 0.75, 37)
        assert len(np.unique(rows)) == 36 and not valid[rows].any()
        assert np.any(rows != subsample_rows(pool, fold, 0.75, 38))
        folder = tmp_path / f"fold_{fold}"
        saved = pd.read_csv(folder / "training_rows.csv")
        np.testing.assert_array_equal(saved.row_id, rows)
        np.testing.assert_array_equal(saved.source_row, rows + 1)
        assert file_hash(folder / "training_rows.csv") == json.loads((folder / "complete.json").read_text())["training_rows.csv"]
        np.testing.assert_allclose(oof.loc[valid, "prediction"], np.mean(y[rows]))
    pd.testing.assert_frame_equal(oof, evaluate_model(*args)[0])

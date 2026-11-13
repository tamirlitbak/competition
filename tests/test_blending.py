"""Protect blend arithmetic and positional OOF integrity without fitting models."""

import numpy as np
import pandas as pd
import pytest

from competition.blending import blend_predictions, blend_scores, validate_pair
from competition.validation import make_fold_assignments, rmse


def pair_fixture():
    assignments = make_fold_assignments(
        12, {"n_splits": 3, "shuffle": True, "random_state": 42}
    )
    target = np.array([1, 2, 3, 4, 5, 3] * 2, dtype=float)
    ridge = assignments.assign(
        target=target, prediction_raw=target + 0.2, n_missing=np.arange(12)
    )
    ridge["prediction"] = ridge.prediction_raw.clip(1, 5)
    xgb = ridge.copy()
    xgb["prediction_raw"] = target - 0.2
    xgb["prediction"] = xgb.prediction_raw.clip(1, 5)
    return ridge, xgb, assignments, target


def test_convex_blend_uses_bounded_parents_and_can_cancel_errors():
    ridge, xgb, _, target = pair_fixture()
    prediction = blend_predictions(ridge.prediction, xgb.prediction, 0.5)
    assert np.all((prediction >= 1) & (prediction <= 5))
    assert rmse(target, prediction) < min(
        rmse(target, ridge.prediction), rmse(target, xgb.prediction)
    )
    np.testing.assert_array_equal(
        blend_predictions(ridge.prediction, xgb.prediction, 0), ridge.prediction
    )
    np.testing.assert_array_equal(
        blend_predictions(ridge.prediction, xgb.prediction, 1), xgb.prediction
    )
    assert blend_predictions([5], [2], 0.5)[0] == 3.5
    for weight in [-0.1, 1.1, np.nan]:
        with pytest.raises(ValueError):
            blend_predictions([2], [3], weight)
    with pytest.raises(ValueError):
        blend_predictions([6], [2], 0.5)


@pytest.mark.parametrize(
    "column", ["row_id", "source_row", "fold", "target", "n_missing"]
)
def test_alignment_rejects_changed_identity_or_target(column):
    ridge, xgb, assignments, target = pair_fixture()
    validate_pair(ridge, xgb, assignments, target)
    xgb.loc[0, column] += 1
    with pytest.raises((ValueError, AssertionError)):
        validate_pair(ridge, xgb, assignments, target)


def test_fold_metrics_and_missing_training_score_are_explicit():
    ridge, xgb, _, target = pair_fixture()
    prediction = blend_predictions(ridge.prediction, xgb.prediction, 0.25)
    folds, metrics = blend_scores(ridge, prediction)
    assert len(folds) == 3 and folds.n_valid.sum() == len(target)
    assert metrics["training_rmse"] is None and folds.training_rmse.isna().all()
    assert metrics["overall_oof_rmse"] == pytest.approx(rmse(target, prediction))
    assert metrics["overall_oof_rmse"] ** 2 == pytest.approx(np.mean(folds.rmse**2))
    assert metrics["std_cv_rmse"] == pytest.approx(folds.rmse.std(ddof=1))

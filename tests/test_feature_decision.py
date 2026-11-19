"""Check partial nested CV, cached search integrity and fixed feature combinations."""

from pathlib import Path
import time
import json

import numpy as np
import pandas as pd
import pytest

from competition.features import MOVIE_COLUMNS, select_features
from competition.feature_decision import fit_outer_fold, subset_identity, ledger_record
from competition.temporal_pilot import search_candidates
from competition.validation import make_fold_assignments


def test_feature_factorial_preserves_originals_and_existing_115_definition():
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / "configs/feature_decision.json").read_text())
    ratings = pd.DataFrame(np.full((2, 99), 4.0), columns=MOVIE_COLUMNS, index=[10, 3])
    dates = ratings * 25
    target = pd.Series([100.0, 200.0], index=ratings.index)
    counts = []
    for model in config["models"]:
        result = select_features(
            ratings,
            model["features"],
            dates=dates,
            target_days=target,
            temporal_settings=config["temporal_features"],
        )
        counts.append(result.shape[1])
        assert result.columns.is_unique and result.index.equals(ratings.index)
        pd.testing.assert_frame_equal(result.iloc[:, :99], ratings)
    assert counts == [99, 109, 105, 115, 112, 122, 108, 118, 115, 125]
    assert (
        len({json.dumps(p, sort_keys=True) for p in config["resolved_candidates"]})
        == 18
    )


def test_outer_labels_never_enter_search_or_early_stopping_and_fold_checkpoint_reuses(
    monkeypatch, tmp_path
):
    import competition.feature_decision as decision
    import competition.train as training

    assignments = make_fold_assignments(
        100, {"n_splits": 10, "shuffle": True, "random_state": 42}
    )
    features = pd.DataFrame({"x": np.arange(100)})
    target = np.repeat(3.0, 100)
    valid = assignments.loc[assignments.fold.eq(2), "row_id"].to_numpy()
    outer_train = assignments.loc[assignments.fold.ne(2), "row_id"].to_numpy()
    target[valid] = 5
    calls = []

    def fake_search(x, y, splits, candidates, settings, deadline, checkpoint, **kwargs):
        np.testing.assert_array_equal(x.index, outer_train)
        assert np.all(y == 3) and len(splits) == 3
        for tr, va in splits:
            assert set(x.index[tr]).isdisjoint(valid)
            assert set(x.index[va]).isdisjoint(valid)
        calls.append("search")
        return {"n_estimators": 10}, pd.DataFrame(
            {"rmse": [0.5] * 3, "selected": [True] * 3}
        )

    class Pipeline:
        def set_params(self, **kwargs):
            assert kwargs == {"model__n_estimators": 10}
            return self

        def fit(self, x, y):
            np.testing.assert_array_equal(x.index, outer_train)
            assert np.all(y == 3)
            return self

        def predict(self, x):
            return np.full(len(x), 5.5)

    monkeypatch.setattr(decision, "search_candidates", fake_search)
    monkeypatch.setattr(training, "build_pipeline", lambda model: Pipeline())
    config = {
        "model": {"key": "test"},
        "resolved_candidates": [{}],
        "xgboost_search": {
            "inner_cv": {"n_splits": 3, "shuffle": True, "random_state": 42}
        },
    }
    fit_outer_fold(features, target, assignments, 2, config, tmp_path)
    saved = pd.read_csv(tmp_path / "predictions.csv")
    assert saved.prediction.eq(5).all() and saved.prediction_raw.eq(5.5).all()
    fit_outer_fold(features, target, assignments, 2, config, tmp_path)
    assert len(calls) == 1
    (tmp_path / "predictions.csv").write_text("corrupt")
    with pytest.raises(ValueError, match="checkpoint changed"):
        fit_outer_fold(features, target, assignments, 2, config, tmp_path)


def test_inner_checkpoint_skips_completed_fits_and_rejects_parameter_changes(
    monkeypatch,
):
    import competition.temporal_pilot as pilot

    calls = []

    def fit(*args):
        calls.append(1)
        return {
            "rmse": 0.6,
            "raw_rmse": 0.6,
            "best_n_estimators": 15,
            "fit_seconds": 0.01,
        }

    monkeypatch.setattr(pilot, "timed_inner_fit", fit)
    saved = pd.DataFrame(
        [
            {
                "candidate_id": 0,
                "inner_fold": 1,
                "max_depth": 2,
                "rmse": 0.5,
                "raw_rmse": 0.5,
                "best_n_estimators": 10,
                "fit_seconds": 0.01,
            }
        ]
    )
    x = pd.DataFrame({"x": [1, 2]})
    splits = [(np.array([0]), np.array([1])), (np.array([1]), np.array([0]))]
    _, history = search_candidates(
        x,
        np.array([3.0, 3.0]),
        splits,
        [{"max_depth": 2}],
        {"random_state": 42},
        time.monotonic() + 5,
        resume_history=saved,
    )
    assert len(calls) == 1 and len(history) == 2 and history.iloc[0].rmse == 0.5
    with pytest.raises(ValueError, match="parameters changed"):
        search_candidates(
            x,
            np.array([3.0, 3.0]),
            splits,
            [{"max_depth": 3}],
            {"random_state": 42},
            time.monotonic() + 5,
            resume_history=saved,
        )


def test_subset_identity_and_ledger_do_not_claim_full_oof(tmp_path):
    assert subset_identity("fixed", [2, 5, 8]) != subset_identity("fixed", [1, 5, 8])
    with pytest.raises(ValueError):
        subset_identity("fixed", [2, 2, 8])
    with pytest.raises(ValueError):
        subset_identity("fixed", list(range(1, 11)))
    metadata = {
        "experiment_id": "id",
        "created_at_utc": "today",
        "cv_id": "subset",
        "code_hash": "hash",
    }
    config = {
        "model": {
            "key": "m",
            "name": "m",
            "features": "all_99",
            "preprocessing": "native_missing",
        },
        "cv": {"random_state": 42},
        "evaluation_folds": [2, 5, 8],
        "xgboost_search": {"inner_cv": {"n_splits": 3}},
    }
    metrics = {
        "mean_cv_rmse": 0.75,
        "std_cv_rmse": 0.01,
        "training_rmse": 0.7,
        "n_clipped": 0,
    }
    folds = [{"fold": f, "rmse": 0.75, "hyperparameters": {}} for f in [2, 5, 8]]
    row = ledger_record(tmp_path, metadata, config, metrics, folds)
    assert row["overall_oof_rmse"] == "" and row["raw_oof_rmse"] == ""
    assert row["fold_1_rmse"] == "" and row["fold_2_rmse"] == 0.75
    assert row["model_type"] == "xgboost_feature_decision"


def test_matched_contrasts_hold_other_groups_fixed_and_keep_gain_direction():
    from competition.report_feature_decision import matched_contrasts

    rows = []
    for context, activity, calendar in [
        ("l", False, False),
        ("l_activity", True, False),
        ("l_calendar", False, True),
        ("l_activity_calendar", True, True),
    ]:
        for user in [False, True]:
            # Construct known effects: A helps, activity helps, calendar hurts.
            score = 0.76 - 0.002 * user - 0.003 * activity + 0.001 * calendar
            key = "decision_" + context + ("_a" if user else "")
            rows.append(
                {"model_key": key, "model": key, "partial_validation_rmse": score}
            )
    summary = pd.DataFrame(rows)
    fold_table = summary.set_index("model").partial_validation_rmse.to_frame(2)
    fold_table[5] = fold_table[2] + 0.01
    fold_table[8] = fold_table[2] - 0.01
    contrasts = matched_contrasts({"summary": summary, "fold_table": fold_table})
    assert len(contrasts) == 12
    for addition, expected_gain, expected_wins in [
        ("User A", 0.002, 3),
        ("Activity", 0.003, 3),
        ("Calendar", -0.001, 0),
    ]:
        selected = contrasts.loc[contrasts.addition.eq(addition)]
        np.testing.assert_allclose(
            selected.partial_rmse_gain, expected_gain, atol=1e-12
        )
        assert selected.folds_improved.eq(expected_wins).all()

"""Check pilot isolation, balanced tuning, budget choices and feature integration."""

import time
import numpy as np
import pandas as pd
import pytest

from competition.features import MOVIE_COLUMNS, select_features
from competition.temporal_pilot import (
    pilot_partitions,
    choose_candidate_count,
    search_candidates,
)
from competition.validation import make_fold_assignments

CV = {"n_splits": 10, "shuffle": True, "random_state": 42}
INNER = {"n_splits": 3, "shuffle": True, "random_state": 42}
PILOT = {
    "isolation_outer_fold": 1,
    "confirmation_fraction": 0.2,
    "random_state": 42,
    "training_budget_seconds": 1800,
    "budget_reserve_seconds": 60,
    "timing_safety_multiplier": 4.0,
    "candidate_counts": [4, 8, 12],
}


def test_nested_pilot_positions_keep_confirmation_and_outer_rows_out_of_tuning():
    assignments = make_fold_assignments(100, CV)
    development, confirmation, splits, roles, inner = pilot_partitions(
        assignments, PILOT, INNER
    )
    outer = assignments.loc[assignments.fold.eq(1), "row_id"].to_numpy()
    assert (len(development), len(confirmation), len(outer)) == (72, 18, 10)
    assert set(development).isdisjoint(confirmation) and set(development).isdisjoint(
        outer
    )
    assert set(confirmation).isdisjoint(outer)
    assert set(inner.row_id) == set(development) and inner.row_id.is_unique
    for fold, (training, validation) in enumerate(splits, 1):
        assert set(development[training]).isdisjoint(development[validation])
        assert set(development[training]).isdisjoint(confirmation)
        assert set(development[validation]).isdisjoint(outer)
        assert set(inner.loc[inner.inner_fold.eq(fold), "row_id"]) == set(
            development[validation]
        )
    again = pilot_partitions(assignments, PILOT, INNER)
    np.testing.assert_array_equal(again[0], development)
    pd.testing.assert_frame_equal(again[3], roles)


def test_timing_only_workload_adaptation_and_budget_guard():
    assert choose_candidate_count(1.0, PILOT, 4, 3) == 12
    assert choose_candidate_count(4.0, PILOT, 4, 3) == 8
    assert choose_candidate_count(8.0, PILOT, 4, 3) == 4
    with pytest.raises(TimeoutError):
        choose_candidate_count(20.0, PILOT, 4, 3)


def test_inner_search_uses_all_folds_and_reuses_exact_benchmark(monkeypatch, tmp_path):
    import competition.temporal_pilot as pilot

    assignments = make_fold_assignments(100, CV)
    development, confirmation, splits, _, _ = pilot_partitions(
        assignments, PILOT, INNER
    )
    features = pd.DataFrame({"row_feature": development}, index=development)
    labels = np.full(len(development), 3.0)
    calls = []

    def fake_fit(x, y, training, validation, parameters, settings):
        assert set(x.index).isdisjoint(confirmation)
        assert set(x.index) == set(development)
        calls.append((parameters["max_depth"], validation.copy()))
        return {
            "rmse": 1 / parameters["max_depth"],
            "raw_rmse": 1 / parameters["max_depth"],
            "best_n_estimators": 10 + len(calls),
            "fit_seconds": 0.01,
        }

    monkeypatch.setattr(pilot, "timed_inner_fit", fake_fit)
    cached = {
        "candidate_id": 0,
        "inner_fold": 1,
        "result": {
            "rmse": 1.0,
            "raw_rmse": 1.0,
            "best_n_estimators": 10,
            "fit_seconds": 0.01,
        },
    }
    params, history = search_candidates(
        features,
        labels,
        splits,
        [{"max_depth": 1}, {"max_depth": 2}],
        {"random_state": 42},
        time.monotonic() + 10,
        tmp_path / "checkpoint.csv",
        cached,
    )
    assert len(calls) == 5 and len(history) == 6
    assert history.groupby("candidate_id").size().eq(3).all()
    assert params["max_depth"] == 2 and history.selected.sum() == 3
    assert params["n_estimators"] == int(
        np.rint(history.loc[history.selected, "best_n_estimators"].median())
    )
    assert "early_stopping_rounds" not in params and "eval_set" not in params
    with pytest.raises(TimeoutError):
        search_candidates(
            features, labels, splits, [{"max_depth": 1}], {"random_state": 42}, 0
        )


def test_feature_selector_keeps_legacy_and_temporal_zero_values():
    ratings = pd.DataFrame(np.full((2, 99), 4.0), columns=MOVIE_COLUMNS)
    dates = pd.DataFrame(np.full((2, 99), 100.0), columns=MOVIE_COLUMNS)
    ratings.iloc[0, 98] = np.nan
    dates.iloc[0, 98] = np.nan
    reference = pd.Series([100.0, 100.0])
    settings = {
        "near_window_days": 30,
        "weight_half_life_days": 90,
        "minimum_side_count": 3,
        "date_origin": "1997-01-01",
        "groups": ["calendar", "activity", "local_ratings"],
    }
    pd.testing.assert_frame_equal(select_features(ratings, "all_99"), ratings)
    selected = select_features(
        ratings,
        "temporal_activity",
        dates=dates,
        target_days=reference,
        temporal_settings=settings,
    )
    assert selected.shape == (2, 106)
    assert selected.time_history_span_days.eq(0).all()
    assert selected.time_same_day_share.eq(1).all()
    assert np.isnan(selected.iloc[0, 98])
    with pytest.raises(ValueError):
        select_features(ratings, "temporal_activity")


def test_full_training_records_date_hashes_without_changing_existing_fold_identity(
    monkeypatch, tmp_path
):
    import competition.train as training

    ratings = pd.DataFrame(np.full((50, 99), 4.0), columns=MOVIE_COLUMNS)
    base = {
        "train_ratings_all.txt": "ratings-hash",
        "train_y_rating.txt": "target-hash",
    }
    extra = {
        "train_ratings_all.txt": "ratings-hash",
        "train_dates_all.txt": "dates-hash",
        "train_y_date.txt": "reference-hash",
    }
    monkeypatch.setattr(
        training,
        "load_training_data",
        lambda root: (ratings, np.full(50, 3.0), dict(base)),
    )

    def saved_folds(root, n_rows, cv, hashes):
        assert hashes == base and n_rows == 50 and cv == CV
        return make_fold_assignments(50, cv), "existing-cv-id"

    monkeypatch.setattr(training, "load_or_create_folds", saved_folds)
    monkeypatch.setattr(
        training,
        "load_training_features",
        lambda root, config, frame: (frame.copy(), dict(extra)),
    )

    def snapshot(root, config, cv_id, hashes, reproduction_of):
        assert cv_id == "existing-cv-id"
        assert hashes == {**base, **extra}
        raise RuntimeError("snapshot reached before fitting")

    monkeypatch.setattr(training, "start_experiment", snapshot)
    config = {
        "cv": CV,
        "model": {
            "features": "temporal_calendar",
            "type": "xgboost",
            "preprocessing": "native_missing",
        },
    }
    with pytest.raises(RuntimeError, match="snapshot reached before fitting"):
        training.run_experiment(tmp_path, config)

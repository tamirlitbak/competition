"""Check row-local features, inner selection, and safe checkpoint reuse."""

from copy import deepcopy
import json
from pathlib import Path
import types

import numpy as np
import pandas as pd
import pytest

from competition.features import MOVIE_COLUMNS, select_features
from competition.train import evaluate_model
from competition.user_features import add_user_features
from competition.validation import make_fold_assignments


def sample_ratings():
    rng = np.random.default_rng(7)
    frame = pd.DataFrame(
        rng.integers(1, 6, (40, 99)).astype(float), columns=MOVIE_COLUMNS
    )
    frame.iloc[::2, 20:35] = np.nan
    return frame


def test_feature_groups_keep_originals_and_missing_relative_ratings():
    ratings = sample_ratings()
    for groups, extra in [("a", 10), ("b", 3), ("c", 198), ("abc", 211)]:
        result = select_features(ratings, "user_" + groups)
        pd.testing.assert_frame_equal(result.iloc[:, :99], ratings)
        assert result.shape == (40, 99 + extra)
    result = add_user_features(ratings, "abc")
    assert result.user_n_missing.iloc[0] == 15
    assert result.user_n_rated.iloc[0] == 84
    assert result.user_missing_proportion.iloc[0] == pytest.approx(15 / 99)
    assert result.user_low_share.iloc[0] == pytest.approx(
        (ratings.iloc[0].dropna() <= 2).mean()
    )
    for prefix in ["relative_history_", "relative_common14_"]:
        assert result[prefix + "movie_21"].isna().equals(ratings.movie_21.isna())
    assert result.relative_history_movie_01.iloc[0] == pytest.approx(
        ratings.movie_01.iloc[0] - ratings.iloc[0].mean()
    )
    assert result.user_std.iloc[0] == pytest.approx(ratings.iloc[0].std(ddof=1))


def test_user_features_do_not_depend_on_other_rows_or_targets():
    ratings = sample_ratings()
    full = add_user_features(ratings, "abc")
    single = add_user_features(ratings.iloc[[11]], "abc")
    pd.testing.assert_frame_equal(full.loc[[11]], single)
    shuffled = add_user_features(ratings.sample(frac=1, random_state=1), "abc")
    pd.testing.assert_frame_equal(full, shuffled.loc[full.index])
    with pytest.raises(ValueError):
        add_user_features(ratings.assign(target=3), "a")
    bad = ratings.copy()
    bad.iloc[0, 20] = 0
    with pytest.raises(ValueError):
        add_user_features(bad, "c")


def test_optuna_scores_all_inner_folds_and_refits_without_early_stopping(monkeypatch):
    import competition.xgb_optuna as module

    ratings = add_user_features(sample_ratings(), "ab")
    target = np.tile(np.arange(1.0, 6.0), 8)
    root = Path(__file__).resolve().parents[1]
    settings = deepcopy(
        json.loads((root / "configs/user_features.json").read_text())["xgboost_search"]
    )
    settings.update(n_trials=4, max_trials=4, n_startup_trials=4)
    calls = []

    def inner_fit(x, y, training, validation, parameters, settings):
        assert not set(training) & set(validation)
        np.testing.assert_array_equal(y, target)
        calls.append((training, validation))
        return {
            "rmse": 0.7 + abs(parameters["max_depth"] - 2) / 100,
            "raw_rmse": 0.8,
            "best_n_estimators": 12,
            "fitted_n_estimators": 22,
            "round_cap": 100,
            "cap_reached": False,
            "cap_extensions": 0,
            "n_train": len(training),
            "n_valid": len(validation),
        }

    refits = []

    class Estimator:
        def __init__(self, **kwargs):
            self.parameters = kwargs

        def fit(self, x, y, **kwargs):
            refits.append((len(x), kwargs, self.parameters))
            return self

    monkeypatch.setattr(module, "fit_inner_candidate", inner_fit)
    monkeypatch.setattr(module, "XGBRegressor", Estimator)
    model, params, search, assignments = module.tune_optuna(ratings, target, settings)
    assert len(calls) == 12 and search.groupby("candidate_id").size().eq(3).all()
    assert params["max_depth"] == 2 and params["n_estimators"] == 12
    assert len(refits) == 1 and refits[0][0] == 40 and refits[0][1] == {}
    assert "early_stopping_rounds" not in params and "eval_metric" not in params
    assert assignments.row_id.is_unique and len(assignments) == 40


def test_completed_fold_checkpoints_skip_fitting_and_reject_corruption(
    tmp_path, monkeypatch
):
    import competition.train as module

    ratings = sample_ratings()
    target = np.tile(np.arange(1.0, 6.0), 8)
    cv = {"n_splits": 5, "shuffle": True, "random_state": 42}
    assignments = make_fold_assignments(40, cv)
    config = {
        "cv": cv,
        "model": {"key": "dummy", "type": "dummy", "preprocessing": "none"},
    }
    checkpoints = tmp_path / "folds"
    first = evaluate_model(
        ratings, target, ratings.isna().sum(axis=1), assignments, config, checkpoints
    )

    def fail(*args, **kwargs):
        raise AssertionError("A completed fold must not fit again")

    monkeypatch.setattr(module, "build_pipeline", fail)
    repeated = evaluate_model(
        ratings, target, ratings.isna().sum(axis=1), assignments, config, checkpoints
    )
    pd.testing.assert_frame_equal(first[0], repeated[0])
    (checkpoints / "fold_1/predictions.csv").write_text("row_id,prediction_raw\n0,9\n")
    with pytest.raises(ValueError, match="checkpoint changed"):
        evaluate_model(
            ratings,
            target,
            ratings.isna().sum(axis=1),
            assignments,
            config,
            checkpoints,
        )


def test_optuna_extension_uses_prespecified_inner_improvement_rule(monkeypatch):
    import competition.xgb_optuna as module

    ratings = sample_ratings()
    target = np.tile(np.arange(1.0, 6.0), 8)
    root = Path(__file__).resolve().parents[1]
    settings = deepcopy(
        json.loads((root / "configs/user_features.json").read_text())["xgboost_search"]
    )
    settings.update(n_trials=6, max_trials=10, extension_trials=2, n_startup_trials=4)
    calls = []

    def inner_fit(x, y, training, validation, parameters, settings):
        number = len(calls) // 3
        calls.append(number)
        return {
            "rmse": 0.9 - 0.01 * number,
            "raw_rmse": 0.9,
            "best_n_estimators": 10,
            "fitted_n_estimators": 20,
            "round_cap": 100,
            "cap_reached": False,
            "cap_extensions": 0,
            "n_train": len(training),
            "n_valid": len(validation),
        }

    class Estimator:
        def __init__(self, **kwargs):
            pass

        def fit(self, x, y, **kwargs):
            return self

    monkeypatch.setattr(module, "fit_inner_candidate", inner_fit)
    monkeypatch.setattr(module, "XGBRegressor", Estimator)
    _, _, search, _ = module.tune_optuna(ratings, target, settings)
    assert len(calls) == 30 and search.candidate_id.nunique() == 10
    assert search.loc[search.selected, "candidate_id"].unique().tolist() == [9]


def test_engineered_optuna_dispatch_excludes_outer_validation(monkeypatch):
    import competition.xgb_optuna as module

    ratings = select_features(sample_ratings(), "user_ac")
    target = np.tile(np.arange(1.0, 6.0), 8)
    cv = {"n_splits": 10, "shuffle": True, "random_state": 42}
    assignments = make_fold_assignments(40, cv)
    calls = []

    def fake_tune(x, y, settings):
        fold = len(calls) + 1
        training = np.flatnonzero(assignments.fold.to_numpy() != fold)
        np.testing.assert_array_equal(x.index, training)
        np.testing.assert_array_equal(y, target[training])
        assert x.shape[1] == 307
        calls.append(training)
        local = make_fold_assignments(len(x), dict(cv, n_splits=3))
        inner = local[["row_id", "fold"]].rename(columns={"fold": "inner_fold"})
        fitted = types.SimpleNamespace(
            predict=lambda frame: np.full(len(frame), y.mean()),
            get_booster=lambda: types.SimpleNamespace(get_score=lambda **kwargs: {}),
        )
        return fitted, {"n_estimators": 1}, pd.DataFrame({"selected": [True]}), inner

    monkeypatch.setattr(module, "tune_optuna", fake_tune)
    config = {
        "cv": cv,
        "xgboost_search": {"method": "optuna"},
        "model": {
            "key": "xgb_user_ac",
            "type": "xgboost",
            "preprocessing": "native_missing",
        },
    }
    oof, folds, metrics, _, inner = evaluate_model(
        ratings, target, ratings.isna().sum(axis=1), assignments, config
    )
    assert len(calls) == 10 and len(oof) == 40 and oof.row_id.is_unique
    for fold, group in enumerate(inner, 1):
        assert not set(group.row_id) & set(
            np.flatnonzero(assignments.fold.to_numpy() == fold)
        )

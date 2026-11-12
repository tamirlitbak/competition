"""Guard inner-only XGBoost tuning, clipping, feature scope, and deterministic search."""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import KFold

from competition import xgb_tuning
from competition.validation import clipped_rmse, rmse


def search_settings():
    return {"random_state": 42,
            "inner_cv": {"n_splits": 3, "shuffle": True, "random_state": 42},
            "n_random_candidates": 4, "n_finalists": 2,
            "max_rounds": 100, "max_rounds_limit": 800, "early_stopping_rounds": 5,
            "parameter_ranges": {"max_depth": [2, 7], "learning_rate": [.02, .15],
                                 "min_child_weight": [1, 64], "subsample": [.65, 1],
                                 "colsample_bytree": [.6, 1], "reg_lambda": [.1, 100],
                                 "reg_alpha": [.001, 10], "gamma": [.001, .5]}}


def small_ratings():
    rng = np.random.default_rng(17)
    features = pd.DataFrame(rng.integers(1, 6, size=(60, 99)).astype(float))
    features.iloc[::3, 20] = np.nan
    target = rng.integers(1, 6, size=60).astype(float)
    return features, target


def test_candidate_search_is_deterministic_and_covers_regularization():
    settings = search_settings()
    first = xgb_tuning.candidate_parameters(settings)
    second = xgb_tuning.candidate_parameters(settings)
    assert first == second
    assert len(first) == 4 + settings["n_random_candidates"]
    assert [candidate["max_depth"] for candidate in first[:4]] == [1, 2, 3, 5]
    json.dumps(first, allow_nan=False)
    for candidate in first[4:]:
        for name, bounds in settings["parameter_ranges"].items():
            if candidate[name] == 0 and name in {"reg_alpha", "gamma"}:
                continue
            assert bounds[0] <= candidate[name] <= bounds[1]


def test_early_stopping_receives_only_inner_validation_and_clipped_metric(monkeypatch):
    features, target = small_ratings()
    calls = []

    class RecordedEstimator:
        def __init__(self, **parameters):
            self.parameters = parameters
            self.best_iteration = 2

        def fit(self, x, y, eval_set, verbose):
            calls.append((self.parameters, x.index.to_numpy(), eval_set[0][0].index.to_numpy()))
            assert x.isna().any().any()  # Native NaN representation reaches fitting.
            return self

        def get_booster(self):
            return self

        def num_boosted_rounds(self):
            return 8

        def predict(self, x):
            return np.full(len(x), 7.0)

    monkeypatch.setattr(xgb_tuning, "XGBRegressor", RecordedEstimator)
    training, validation = next(KFold(n_splits=3, shuffle=True, random_state=42).split(features))
    settings = search_settings()
    candidate = xgb_tuning.candidate_parameters(settings)[0]
    result = xgb_tuning.fit_inner_candidate(features, target, training, validation, candidate, settings)
    parameters, fit_rows, stop_rows = calls[0]
    np.testing.assert_array_equal(fit_rows, training)
    np.testing.assert_array_equal(stop_rows, validation)
    assert len(np.intersect1d(fit_rows, stop_rows)) == 0
    assert parameters["eval_metric"] is clipped_rmse
    assert result["rmse"] == clipped_rmse(target[validation], np.full(len(validation), 7.0))
    assert result["raw_rmse"] == rmse(target[validation], np.full(len(validation), 7.0))
    assert result["rmse"] < result["raw_rmse"]
    assert result["best_n_estimators"] == 3


def test_final_selection_uses_complete_inner_cv_and_refits_without_eval_set(monkeypatch):
    features, target = small_ratings()
    original = features.copy()
    settings = search_settings()
    settings["n_random_candidates"] = 0
    calls, refits = [], []

    def inner_fit(x, y, training, validation, parameters, config):
        depth = parameters["max_depth"]
        # Screening favors depth1, but complete inner CV favors depth2.
        inner_fold = next(i for i, (_, held_out) in enumerate(
            KFold(**config["inner_cv"]).split(x), 1) if np.array_equal(held_out, validation))
        score = {1: 0.5, 2: 0.6, 3: 0.9, 5: 1.0}[depth]
        if inner_fold > 1:
            score = 1.2 if depth == 1 else .55
        calls.append((depth, inner_fold, training, validation))
        return {"rmse": score, "raw_rmse": score, "best_n_estimators": 10 + inner_fold,
                "fitted_n_estimators": 20, "round_cap": 100, "cap_reached": False,
                "cap_extensions": 0, "n_train": len(training), "n_valid": len(validation)}

    class RecordedRefit:
        def __init__(self, **parameters):
            self.parameters = parameters

        def fit(self, x, y, **kwargs):
            refits.append((x.copy(), y.copy(), kwargs, self.parameters))
            return self

    monkeypatch.setattr(xgb_tuning, "fit_inner_candidate", inner_fit)
    monkeypatch.setattr(xgb_tuning, "XGBRegressor", RecordedRefit)
    fitted, chosen, search, assignments = xgb_tuning.tune_xgboost(features, target, settings)
    assert chosen["max_depth"] == 2
    assert chosen["n_estimators"] == 12
    assert len(search) == 4 + 2 * 2
    assert search["selected"].sum() == 3
    assert search.loc[search["selected"], "evaluated_folds"].eq(3).all()
    assert search.loc[~search["finalist"], "evaluated_folds"].eq(1).all()
    assert len(refits) == 1 and refits[0][2] == {}
    assert "early_stopping_rounds" not in chosen and "eval_metric" not in chosen
    pd.testing.assert_frame_equal(refits[0][0], original)
    pd.testing.assert_frame_equal(features, original)
    assert assignments["row_id"].tolist() == list(range(len(target)))
    assert assignments["row_id"].is_unique
    assert assignments.groupby("inner_fold").size().eq(20).all()
    json.dumps(chosen, allow_nan=False)


def test_xgboost_rejects_added_features_and_unconverted_zero_markers():
    features, target = small_ratings()
    with pytest.raises(ValueError, match="99 original"):
        xgb_tuning.tune_xgboost(features.assign(extra=1), target, search_settings())
    features.iloc[0, 0] = 0
    with pytest.raises(ValueError, match="NaN"):
        xgb_tuning.tune_xgboost(features, target, search_settings())

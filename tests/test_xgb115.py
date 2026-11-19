"""Verify deterministic interrupted TPE, input guards and nested checkpoint integrity."""

from copy import deepcopy
import json
from pathlib import Path
import types

import numpy as np
import pandas as pd
import pytest

from competition.features import MOVIE_COLUMNS
from competition.train import evaluate_model
from competition.validation import make_fold_assignments


def settings_fixture():
    settings = deepcopy(
        json.loads(
            (
                Path(__file__).resolve().parents[1] / "configs/xgb_115_nested.json"
            ).read_text()
        )["xgboost_search"]
    )
    settings.update(n_trials=8, max_trials=8, n_startup_trials=4, extension_trials=2)
    settings.pop("anchors")
    return settings


def install_fake_fitter(monkeypatch, calls, interrupt=None):
    import competition.xgb_optuna as module

    def fit(x, y, training, validation, parameters, settings):
        if interrupt is not None and len(calls) == interrupt:
            raise RuntimeError("simulated interruption")
        calls.append((dict(parameters), tuple(validation)))
        score = (
            0.7
            + 0.001 * (parameters["max_depth"] - 2) ** 2
            + 0.0001 * np.log(parameters["reg_lambda"]) ** 2
            + len(validation) * 0.00001
        )
        return {
            "rmse": score,
            "raw_rmse": score,
            "best_n_estimators": 10 + parameters["max_depth"],
            "fitted_n_estimators": 20,
            "round_cap": 100,
            "cap_reached": False,
            "cap_extensions": 0,
            "n_train": len(training),
            "n_valid": len(validation),
        }

    class Estimator:
        def __init__(self, **kwargs):
            assert "gamma_enabled" not in kwargs and "reg_alpha_enabled" not in kwargs

        def fit(self, x, y, **kwargs):
            assert not kwargs
            return self

    monkeypatch.setattr(module, "fit_inner_candidate", fit)
    monkeypatch.setattr(module, "XGBRegressor", Estimator)


def test_interrupted_tpe_reuses_inner_fits_and_preserves_sampler_sequence(
    monkeypatch, tmp_path
):
    import competition.xgb_optuna as module

    x = pd.DataFrame(np.full((30, 99), 4.0), columns=MOVIE_COLUMNS)
    y = np.tile(np.arange(1.0, 6.0), 6)
    settings = settings_fixture()
    original = []
    install_fake_fitter(monkeypatch, original)
    _, parameters, expected, _ = module.tune_optuna(x, y, settings)
    interrupted = []
    install_fake_fitter(monkeypatch, interrupted, interrupt=17)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        module.tune_optuna(x, y, settings, tmp_path)
    assert len(interrupted) == 17 and (tmp_path / "in_progress.bin").exists()
    resumed = []
    install_fake_fitter(monkeypatch, resumed)
    _, new_parameters, actual, _ = module.tune_optuna(x, y, settings, tmp_path)
    assert len(resumed) == 7 and interrupted + resumed == original
    assert parameters == new_parameters
    pd.testing.assert_frame_equal(
        expected.drop(columns="fit_seconds"),
        actual.drop(columns="fit_seconds"),
        check_exact=True,
    )
    module.tune_optuna(x, y, settings, tmp_path)
    assert len(resumed) == 7
    assert not (tmp_path / "in_progress.bin").exists()


def test_persistent_search_rejects_changed_training_rows_or_damaged_state(
    monkeypatch, tmp_path
):
    import competition.xgb_optuna as module

    x = pd.DataFrame(np.full((30, 99), 4.0), columns=MOVIE_COLUMNS)
    y = np.tile(np.arange(1.0, 6.0), 6)
    calls = []
    install_fake_fitter(monkeypatch, calls)
    settings = settings_fixture()
    module.tune_optuna(x, y, settings, tmp_path)
    changed = x.copy()
    changed.iloc[0, 0] = 3
    with pytest.raises(ValueError, match="inputs or settings changed"):
        module.tune_optuna(changed, y, settings, tmp_path)
    assert len(calls) == 24
    p = tmp_path / "search_state.bin"
    p.write_bytes(p.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="checksum"):
        module.tune_optuna(x, y, settings, tmp_path)


def test_recursive_fold_checkpoint_protects_saved_sampler_files(monkeypatch, tmp_path):
    import competition.xgb_optuna as tuning

    x = pd.DataFrame(np.full((40, 99), 4.0), columns=MOVIE_COLUMNS)
    y = np.tile(np.arange(1.0, 6.0), 8)
    cv = {"n_splits": 10, "shuffle": True, "random_state": 42}
    assignments = make_fold_assignments(40, cv)
    calls = []

    def tuner(frame, target, settings, checkpoint_dir):
        checkpoint_dir.mkdir(parents=True)
        (checkpoint_dir / "search_state.bin").write_bytes(b"state")
        calls.append(1)
        inner = make_fold_assignments(len(frame), dict(cv, n_splits=3)).rename(
            columns={"fold": "inner_fold"}
        )
        fitted = types.SimpleNamespace(
            predict=lambda data: np.full(len(data), 3.0),
            get_booster=lambda: types.SimpleNamespace(get_score=lambda **kwargs: {}),
        )
        return fitted, {"n_estimators": 1}, pd.DataFrame({"selected": [True]}), inner

    monkeypatch.setattr(tuning, "tune_optuna", tuner)
    config = {
        "cv": cv,
        "model": {"key": "test", "type": "xgboost", "preprocessing": "native_missing"},
        "xgboost_search": {"method": "optuna", "persistent_search": True},
    }
    evaluate_model(x, y, np.zeros(40), assignments, config, tmp_path)
    evaluate_model(x, y, np.zeros(40), assignments, config, tmp_path)
    assert len(calls) == 10
    hashes = json.loads((tmp_path / "fold_1/complete.json").read_text())
    assert "optuna/search_state.bin" in hashes
    (tmp_path / "fold_1/optuna/search_state.bin").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checkpoint changed"):
        evaluate_model(x, y, np.zeros(40), assignments, config, tmp_path)


def test_blend_allows_additional_dates_but_rejects_conflicting_original_inputs():
    from competition.blending import merge_parent_hashes

    ridge = {"train_ratings_all.txt": "ratings", "train_y_rating.txt": "target"}
    temporal = {
        **ridge,
        "train_dates_all.txt": "dates",
        "train_y_date.txt": "reference",
    }
    assert merge_parent_hashes(ridge, temporal) == temporal
    assert len(ridge) == 2
    with pytest.raises(ValueError, match="disagree"):
        merge_parent_hashes(ridge, {**temporal, "train_y_rating.txt": "changed"})
    with pytest.raises(ValueError, match="original ratings"):
        merge_parent_hashes(ridge, {"train_dates_all.txt": "dates"})

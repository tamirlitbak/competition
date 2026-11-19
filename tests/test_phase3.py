"""Protect historical experiments while adding nested 10-fold model evaluation."""

import csv
import json
from pathlib import Path
import sys
import types
import zipfile

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import KFold

from competition.tracking import append_experiment, file_hash
from competition.train import evaluate_model, reproduce_experiment
from competition.validation import load_or_create_folds, make_fold_assignments, rmse


CV10 = {"n_splits": 10, "shuffle": True, "random_state": 42}


def test_ten_fold_partition_is_exact_and_distinct_from_historical_folds(tmp_path):
    """Every row has one prescribed held-out fold, and old fold files remain intact."""
    hashes = {"ratings": "same-ordered-ratings", "target": "same-ordered-target"}
    old, old_id = load_or_create_folds(tmp_path, 100, dict(CV10, n_splits=5), hashes)
    old_file = tmp_path / "data/processed" / f"{old_id}.csv"
    old_bytes = old_file.read_bytes()
    current, current_id = load_or_create_folds(tmp_path, 100, CV10, hashes)
    assert current_id != old_id
    assert current.groupby("fold").size().eq(10).all()
    for fold, (train, valid) in enumerate(KFold(**CV10).split(np.arange(100)), 1):
        np.testing.assert_array_equal(current.loc[current.fold.eq(fold), "row_id"], valid)
        assert len(set(train) & set(valid)) == 0
    repeated, repeated_id = load_or_create_folds(tmp_path, 100, CV10, hashes)
    pd.testing.assert_frame_equal(current, repeated)
    assert current_id == repeated_id and old_file.read_bytes() == old_bytes


def test_ledger_extension_retains_every_historical_text_cell_and_accepts_old_replay(tmp_path):
    """Adding folds6-10 must preserve old scores exactly and remain backward compatible."""
    old = {"experiment_id": "old", "overall_oof_rmse": "0.7610597053776141",
           "cv_settings": '{"n_splits": 5}',
           **{f"fold_{fold}_rmse": str(0.7 + fold / 1000) for fold in range(1, 6)}}
    append_experiment(tmp_path, old)
    ledger = tmp_path / "outputs/experiments/experiment_log.csv"
    original_bytes = ledger.read_bytes()
    current = dict(old, experiment_id="new", cv_settings='{"n_splits": 10}')
    current.update({f"fold_{fold}_rmse": str(0.8 + fold / 1000) for fold in range(6, 11)})
    append_experiment(tmp_path, current)
    with ledger.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert {key: rows[0][key] for key in old} == old
    assert all(rows[0][f"fold_{fold}_rmse"] == "" for fold in range(6, 11))
    assert (ledger.parent / "experiment_log_before_10fold.csv").read_bytes() == original_bytes
    append_experiment(tmp_path, dict(old, experiment_id="old_replay"))
    with ledger.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["experiment_id"] for row in rows] == ["old", "new", "old_replay"]
    assert all(rows[2][f"fold_{fold}_rmse"] == "" for fold in range(6, 11))


def test_xgboost_tuning_receives_only_outer_training_rows_and_keeps_nan(monkeypatch):
    """Intercept the tuner boundary to independently verify held-out isolation."""
    features = pd.DataFrame(np.full((100, 99), 3.0),
                            columns=[f"movie_{number:02d}" for number in range(1, 100)])
    features.iloc[::2, 18] = np.nan
    targets = np.tile(np.arange(1.0, 6.0), 20)
    assignments = make_fold_assignments(len(features), CV10)
    calls = []

    def fake_tune(training_features, training_target, settings):
        fold = len(calls) + 1
        expected_train = np.flatnonzero(assignments.fold.ne(fold))
        np.testing.assert_array_equal(training_features.index, expected_train)
        np.testing.assert_array_equal(training_target, targets[expected_train])
        assert training_features.shape == (90, 99)
        assert training_features.iloc[:, 18].isna().sum() == features.iloc[expected_train, 18].isna().sum()
        calls.append(training_features.index.to_numpy())
        training_mean = float(training_target.mean())
        estimator = types.SimpleNamespace(
            predict=lambda values: np.full(len(values), training_mean),
            get_booster=lambda: types.SimpleNamespace(get_score=lambda **kwargs: {}))
        local = make_fold_assignments(len(training_features), dict(CV10, n_splits=3))
        local = local.rename(columns={"fold": "inner_fold"})[["row_id", "inner_fold"]]
        local["role"] = "validation"
        return estimator, {"n_estimators": 7, "max_depth": 2}, pd.DataFrame({"selected": [True]}), local

    replacement = types.ModuleType("competition.xgb_tuning")
    replacement.tune_xgboost = fake_tune
    monkeypatch.setitem(sys.modules, "competition.xgb_tuning", replacement)
    config = {"cv": CV10, "xgboost_search": {}, "model": {
        "key": "xgboost_99", "type": "xgboost", "preprocessing": "native_missing"}}
    oof, folds, metrics, searches, inner = evaluate_model(
        features, targets, features.isna().sum(axis=1), assignments, config)
    assert len(calls) == 10 and len(oof) == 100 and oof.row_id.is_unique
    np.testing.assert_array_equal(oof.row_id, np.arange(100))
    for fold in range(1, 11):
        held_out = assignments.fold.eq(fold)
        np.testing.assert_allclose(oof.loc[held_out, "prediction"], targets[~held_out].mean())
        saved_inner = inner[fold - 1]
        assert set(saved_inner.row_id) == set(np.flatnonzero(~held_out))
        assert not set(saved_inner.row_id) & set(np.flatnonzero(held_out))
    assert folds.n_train.eq(90).all() and folds.n_valid.eq(10).all()
    assert metrics["overall_oof_rmse"] == pytest.approx(rmse(targets, oof.prediction))
    assert all(json.loads(value)["n_estimators"] == 7 for value in folds.hyperparameters_json)


def _saved_report_fixture(root, n_splits):
    """Make small-file synthetic predictions with the competition's required row count."""
    experiment_id = f"synthetic_{n_splits}fold"
    directory = root / "outputs/experiments" / experiment_id
    directory.mkdir(parents=True)
    config = {"cv": dict(CV10, n_splits=n_splits)}
    (directory / "config.json").write_text(json.dumps(config))
    oof = make_fold_assignments(10000, config["cv"])
    oof["target"] = np.tile(np.arange(1.0, 6.0), 2000)
    oof["prediction_raw"] = 3.0
    oof["prediction"] = 3.0
    oof["n_missing"] = np.arange(10000) % 50
    oof.to_csv(directory / "oof_predictions.csv", index=False)
    fold_rows = []
    for fold, group in oof.groupby("fold"):
        fold_rows.append({"fold": fold, "n_valid": len(group), "n_train": 10000 - len(group),
                          "rmse": rmse(group.target, group.prediction), "alpha": np.nan})
    folds = pd.DataFrame(fold_rows)
    folds.to_csv(directory / "fold_metrics.csv", index=False)
    row = {"experiment_id": experiment_id, "model_key": "dummy", "model_name": "Dummy",
           "cv_id": f"synthetic_{n_splits}", "features": "none", "preprocessing": "none",
           "hyperparameters": '{"strategy":"mean"}', "overall_oof_rmse": rmse(oof.target, oof.prediction),
           "mean_cv_rmse": folds.rmse.mean(), "std_cv_rmse": folds.rmse.std(ddof=1),
           "training_rmse": 1.4, "raw_oof_rmse": rmse(oof.target, oof.prediction), "n_clipped": 0}
    row.update({f"fold_{int(fold.fold)}_rmse": fold.rmse for fold in folds.itertuples()})
    append_experiment(root, row)
    return experiment_id


def test_reporting_supports_both_protocols_and_refuses_mixed_comparison(tmp_path):
    from competition.report import load_results, result_tables

    old_id = _saved_report_fixture(tmp_path, 5)
    new_id = _saved_report_fixture(tmp_path, 10)
    for identifier, n_folds in [(old_id, 5), (new_id, 10)]:
        results = load_results(tmp_path, [identifier])
        tables = result_tables(results)
        assert len(results["folds"]) == n_folds
        assert len(results["oof"]) == 10000
        assert f"fold_{n_folds}_rmse" in tables["scores"]
        assert f"fold_{n_folds + 1}_rmse" not in tables["scores"]
    with pytest.raises(ValueError, match="same outer CV"):
        load_results(tmp_path, [old_id, new_id])


@pytest.mark.parametrize("comparison", [False, True])
def test_archived_replay_uses_isolated_ledger_then_appends_to_current_schema(tmp_path, monkeypatch, comparison):
    """Old code can emit its original five-fold schema without touching today's ledger."""
    import competition.train as training

    directory = tmp_path / "outputs/experiments/original"
    directory.mkdir(parents=True)
    raw = tmp_path / "data/raw/train.txt"
    raw.parent.mkdir(parents=True)
    raw.write_text("1\t2\n")
    configuration = directory / "config.json"
    reference = tmp_path / "outputs/experiments/saved_control"
    if comparison:
        reference.mkdir()
    configuration.write_text(json.dumps(
        {"comparison_experiments": {"control": "saved_control"}} if comparison else {}
    ))
    source_text = "# Exact historical source\n"
    import hashlib
    metadata = {"status": "complete", "config_hash": file_hash(configuration),
                "environment": {"python": "same", "packages": {"numpy": "same"}},
                "data_hashes": {"train.txt": file_hash(raw)},
                "source_hashes": {"src/competition/train.py": hashlib.sha256(source_text.encode()).hexdigest()}}
    (directory / "metadata.json").write_text(json.dumps(metadata))
    with zipfile.ZipFile(directory / "source_snapshot.zip", "w") as archive:
        archive.writestr("src/competition/train.py", source_text)
    current = {"experiment_id": "existing10", "overall_oof_rmse": "0.75",
               **{f"fold_{fold}_rmse": "0.75" for fold in range(1, 11)}}
    append_experiment(tmp_path, current)
    ledger = tmp_path / "outputs/experiments/experiment_log.csv"
    ledger_before = ledger.read_bytes()
    monkeypatch.setattr(training, "environment_info", lambda: {
        "python": "same", "packages": {"numpy": "same", "xgboost": "new-additional-package"}})

    def fake_archived_process(command, env, check):
        replay_root = Path(command[command.index("--root") + 1])
        assert replay_root != tmp_path
        if comparison:
            assert (replay_root / "outputs/experiments/saved_control").resolve() == reference
        assert (replay_root / "data/raw").resolve() == raw.parent
        assert (replay_root / "outputs/experiments/original").resolve() == directory
        assert Path(env["PYTHONPATH"], "competition/train.py").read_text() == source_text
        assert ledger.read_bytes() == ledger_before
        output = replay_root / "outputs/experiments/replayed5"
        output.mkdir()
        (output / "metrics.json").write_text('{"overall_oof_rmse":0.8}')
        row = {"experiment_id": "replayed5", "overall_oof_rmse": "0.8",
               **{f"fold_{fold}_rmse": "0.8" for fold in range(1, 6)}}
        append_experiment(replay_root, row)

    monkeypatch.setattr(training.subprocess, "run", fake_archived_process)
    reproduce_experiment(tmp_path, "original")
    with ledger.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0] == current
    assert rows[1]["experiment_id"] == "replayed5"
    assert rows[1]["fold_10_rmse"] == ""
    assert (directory.parent / "replayed5/metrics.json").exists()
    assert json.loads((directory / "metadata.json").read_text()) == metadata

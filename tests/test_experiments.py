"""Check the failure modes that matter for fair, reproducible model comparisons."""

import json
import zipfile

import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.model_selection import KFold

from competition.features import MOVIE_COLUMNS, select_features
from competition.tracking import append_experiment, file_hash
from competition.train import build_pipeline, evaluate_model, reproduce_experiment, tune_ridge
from competition.validation import (
    clip_predictions, clipped_rmse, load_or_create_folds, make_fold_assignments, rmse,
)


CV = {"n_splits": 5, "shuffle": True, "random_state": 42}
PREPROCESSING = "mean_imputation_indicators_standard_scaling"


def test_fold_files_match_kfold_and_reject_tampering(tmp_path):
    """Persist the prescribed split and fail instead of reusing changed row labels."""
    hashes = {"ratings.txt": "ordered-input-hash", "target.txt": "target-hash"}
    assignments, cv_id = load_or_create_folds(tmp_path, 50, CV, hashes)
    original = (tmp_path / "data/processed" / f"{cv_id}.csv").read_bytes()
    repeated, repeated_id = load_or_create_folds(tmp_path, 50, CV, hashes)
    pd.testing.assert_frame_equal(assignments, repeated)
    assert repeated_id == cv_id
    assert (tmp_path / "data/processed" / f"{cv_id}.csv").read_bytes() == original
    for fold, (training, validation) in enumerate(KFold(**CV).split(np.arange(50)), 1):
        assert np.array_equal(np.flatnonzero(assignments["fold"].eq(fold)), validation)
        assert len(np.intersect1d(training, validation)) == 0
    assert assignments["row_id"].tolist() == list(range(50))
    assert assignments["source_row"].tolist() == list(range(1, 51))
    assert assignments["fold"].value_counts().eq(10).all()
    # A damaged saved split must not be silently overwritten or accepted.
    path = tmp_path / "data/processed" / f"{cv_id}.csv"
    damaged = assignments.copy()
    damaged.loc[0, "fold"] = 99
    damaged.to_csv(path, index=False)
    with pytest.raises(ValueError, match="do not match"):
        load_or_create_folds(tmp_path, 50, CV, hashes)
    assert pd.read_csv(path).loc[0, "fold"] == 99


def test_imputer_and_scaler_only_learn_training_values():
    """Held-out extremes and missing values cannot alter fitted training statistics."""
    training = pd.DataFrame({"movie_a": [1.0, np.nan, 5.0, 3.0],
                             "movie_b": [2.0, 4.0, 4.0, 2.0]})
    validation = pd.DataFrame({"movie_a": [1_000_000.0, np.nan],
                               "movie_b": [-1_000_000.0, 5.0]})
    model = {"type": "ridge", "preprocessing": PREPROCESSING}
    fitted = build_pipeline(model).fit(training, [1.0, 3.0, 5.0, 4.0])
    imputer, scaler = fitted.named_steps["imputer"], fitted.named_steps["scaler"]
    np.testing.assert_allclose(imputer.statistics_, [3.0, 3.0])
    np.testing.assert_allclose(scaler.mean_, [3.0, 3.0, 0.25])
    np.testing.assert_allclose(scaler.var_, [2.0, 1.0, 0.1875])
    statistics_before = imputer.statistics_.copy()
    mean_before = scaler.mean_.copy()
    fitted.predict(validation)
    np.testing.assert_array_equal(imputer.statistics_, statistics_before)
    np.testing.assert_array_equal(scaler.mean_, mean_before)
    assert imputer.transform(validation)[1, 0] == 3.0


def test_dummy_oof_uses_only_other_folds_and_original_order():
    """Compare each OOF value to its independently calculated training-fold mean."""
    features = pd.DataFrame(np.full((50, 99), 3.0), columns=MOVIE_COLUMNS)
    target = np.concatenate([np.ones(15), np.full(15, 3.0), np.full(20, 5.0)])
    assignments = make_fold_assignments(len(target), CV)
    config = {"cv": CV, "model": {"key": "dummy", "type": "dummy", "preprocessing": "none"}}
    oof, folds, metrics, searches, inner = evaluate_model(
        features, target, np.zeros(len(target)), assignments, config)
    pd.testing.assert_frame_equal(oof[["row_id", "source_row", "fold"]], assignments)
    assert len(oof) == len(target) and oof["row_id"].is_unique
    for fold in range(1, 6):
        validation = assignments["fold"].eq(fold).to_numpy()
        expected = target[~validation].mean()
        np.testing.assert_allclose(oof.loc[validation, "prediction"], expected)
        recorded = folds.loc[folds["fold"].eq(fold)].iloc[0]
        assert recorded["training_rmse"] == pytest.approx(
            rmse(target[~validation], np.full((~validation).sum(), expected)))
    assert metrics["overall_oof_rmse"] == pytest.approx(rmse(target, oof["prediction"]))
    assert metrics["overall_oof_rmse"] == pytest.approx(np.sqrt(np.mean(folds["rmse"] ** 2)))
    assert metrics["std_cv_rmse"] == pytest.approx(folds["rmse"].std(ddof=1))
    assert not searches and not inner


def test_inner_search_scores_match_independent_fold_fits():
    """Verify saved inner scores, selected alpha, and outer-training refit statistics."""
    rng = np.random.default_rng(72)
    features = pd.DataFrame(rng.normal(size=(70, 15)))
    features.iloc[::4, 3] = np.nan
    target = np.clip(3.0 + 0.4 * features[0] + rng.normal(0, 0.9, len(features)), 1, 5).to_numpy()
    model = {"type": "ridge", "preprocessing": PREPROCESSING}
    pipeline = build_pipeline(model)
    inner_cv = {"n_splits": 3, "shuffle": True, "random_state": 17}
    settings = {"alpha_grid": [0.001, 0.1, 10, 1000, 100000], "refine_points": 5}
    fitted, alpha, search, splits = tune_ridge(pipeline, features, target, inner_cv, settings)
    assert search["selected"].sum() == 1
    assert search.loc[search["selected"], "alpha"].item() == alpha
    assert search.loc[search["selected"], "mean_inner_rmse"].item() == search["mean_inner_rmse"].min()
    assert fitted.named_steps["model"].alpha == alpha
    np.testing.assert_allclose(fitted.named_steps["imputer"].statistics_, features.mean().to_numpy())
    # Check more than the selected candidate so the saved search surface is trustworthy.
    for candidate in search.iloc[[0, len(search) // 2, -1]].itertuples():
        independent_scores = []
        for fold, (training, validation) in enumerate(splits, 1):
            assert len(np.intersect1d(training, validation)) == 0
            independent = clone(pipeline).set_params(model__alpha=candidate.alpha)
            independent.fit(features.iloc[training], target[training])
            expected = clipped_rmse(target[validation], independent.predict(features.iloc[validation]))
            assert getattr(candidate, f"inner_fold_{fold}_rmse") == pytest.approx(expected)
            independent_scores.append(expected)
        assert candidate.mean_inner_rmse == pytest.approx(np.mean(independent_scores))


def test_clipping_is_the_scored_rule_and_never_worsens_valid_rating_loss():
    actual = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    raw = np.array([-9.0, 1.5, 3.25, 4.5, 12.0])
    clipped = clip_predictions(raw)
    np.testing.assert_allclose(clipped, [1.0, 1.5, 3.25, 4.5, 5.0])
    assert clipped_rmse(actual, raw) == rmse(actual, clipped)
    assert np.all((actual - clipped) ** 2 <= (actual - raw) ** 2)
    assert not np.array_equal(clipped, np.rint(clipped))
    for invalid in [[np.nan], [np.inf], [], [[1, 2]]]:
        with pytest.raises(ValueError):
            clip_predictions(invalid)


def test_ledger_append_preserves_previous_records_and_rejects_duplicates(tmp_path):
    first = {"experiment_id": "first", "overall_oof_rmse": 0.9}
    second = {"experiment_id": "second", "overall_oof_rmse": 0.8}
    append_experiment(tmp_path, first)
    ledger = tmp_path / "outputs/experiments/experiment_log.csv"
    original_bytes = ledger.read_bytes()
    append_experiment(tmp_path, second)
    assert ledger.read_bytes().startswith(original_bytes)
    assert pd.read_csv(ledger)["experiment_id"].tolist() == ["first", "second"]
    saved_bytes = ledger.read_bytes()
    with pytest.raises(ValueError, match="already registered"):
        append_experiment(tmp_path, first)
    with pytest.raises(ValueError, match="schema changed"):
        append_experiment(tmp_path, {"experiment_id": "third", "different_metric": 1.0})
    assert ledger.read_bytes() == saved_bytes
    assert not (ledger.parent / ".experiment_log.lock").exists()


def test_feature_selection_rejects_reordered_or_target_augmented_inputs():
    ratings = pd.DataFrame(np.full((3, 99), 4.0), columns=MOVIE_COLUMNS)
    assert select_features(ratings, "first_14").shape == (3, 14)
    with pytest.raises(ValueError, match="ordered"):
        select_features(ratings.iloc[:, ::-1], "first_14")
    with pytest.raises(ValueError, match="ordered"):
        select_features(ratings.assign(target=3), "all_99")
    ratings.iloc[0, 0] = np.nan
    with pytest.raises(ValueError, match="complete"):
        select_features(ratings, "first_14")


def test_replay_checks_input_and_source_fingerprints_before_running(tmp_path, monkeypatch):
    """A replay must refuse changed inputs or source, before invoking training."""
    import competition.train as training_module

    experiment = tmp_path / "outputs/experiments/original"
    experiment.mkdir(parents=True)
    raw = tmp_path / "data/raw/ratings.txt"
    raw.parent.mkdir(parents=True)
    raw.write_text("1\t2\n")
    environment = {"python": "test-version", "packages": {"numpy": "test-version"}}
    monkeypatch.setattr(training_module, "environment_info", lambda: environment)
    config_path = experiment / "config.json"
    config_path.write_text("{}\n")
    metadata = {"status": "complete", "environment": environment, "config_hash": file_hash(config_path),
                "data_hashes": {"ratings.txt": file_hash(raw)},
                "source_hashes": {"src/competition/train.py": "incorrect-source-fingerprint"}}
    (experiment / "metadata.json").write_text(json.dumps(metadata))
    with zipfile.ZipFile(experiment / "source_snapshot.zip", "w") as archive:
        archive.writestr("src/competition/train.py", "# Archived training code\n")
    with pytest.raises(ValueError, match="snapshot checksum"):
        reproduce_experiment(tmp_path, "original")
    raw.write_text("5\t5\n")
    with pytest.raises(ValueError, match="Input changed"):
        reproduce_experiment(tmp_path, "original")


def test_submission_writer_clips_without_reordering_or_rounding(tmp_path):
    """Future exports must apply the identical rating bounds used for evaluation."""
    from competition.predict import write_submission

    raw = np.linspace(-1.0, 7.0, 2931)
    destination = write_submission(raw, tmp_path / "bounded_submission.txt")
    saved = np.loadtxt(destination)
    np.testing.assert_allclose(saved, clip_predictions(raw))
    assert saved.shape == (2931,)
    assert saved.min() == 1.0 and saved.max() == 5.0
    assert np.any((saved > 1) & (saved < 5) & (saved != np.rint(saved)))

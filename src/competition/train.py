"""Run reproducible baseline experiments; test-set predictions are deliberately absent."""

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import zipfile
import csv
import shutil

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import make_scorer
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from competition.data import read_numeric_table, ratings_to_missing
from competition.features import MOVIE_COLUMNS, select_features
from competition.recommenders import ESTIMATORS, SEARCH_FILES, fit_recommender, make_recommender
from competition.tracking import (append_experiment, environment_info, file_hash,
                                  start_experiment, write_json)
from competition.validation import clip_predictions, clipped_rmse, load_or_create_folds, rmse, subsample_rows


def load_training_data(root: Path):
    """Load only training ratings and targets, preserving every original row."""
    paths = {name: root / "data" / "raw" / name for name in
             ["train_ratings_all.txt", "train_y_rating.txt"]}
    hashes = {name: file_hash(path) for name, path in paths.items()}
    raw = read_numeric_table(paths["train_ratings_all.txt"])
    target_table = read_numeric_table(paths["train_y_rating.txt"])
    if raw.shape != (10000, 99) or target_table.shape != (10000, 1):
        raise ValueError("Competition training dimensions must be 10000x99 and 10000x1")
    if not raw.isin(range(6)).all().all() or not target_table.isin(range(1, 6)).all().all():
        raise ValueError("Invalid rating values or missing targets")
    if raw.iloc[:, :14].eq(0).any().any():
        raise ValueError("The first 14 movie columns must be complete")
    ratings = ratings_to_missing(raw)
    ratings.columns = MOVIE_COLUMNS
    target = target_table.iloc[:, 0].to_numpy(dtype=float)
    return ratings, target, hashes



def load_training_features(root, config, ratings):
    """Load training-only temporal predictors when requested, otherwise keep legacy selection.

    Return extra input fingerprints separately: dates must never change the
    existing fold identity based on original ratings and target-rating files.
    """
    feature_set = config["model"]["features"]
    if not feature_set.startswith("temporal_"):
        return select_features(ratings, feature_set), {}
    from competition.temporal_features import load_temporal_inputs
    temporal_ratings, dates, target_days, feature_hashes = load_temporal_inputs(root, "train")
    pd.testing.assert_frame_equal(temporal_ratings, ratings)
    if feature_set == "temporal_collaborative_inputs":
        from competition.collaborative import pack_inputs
        if config["model"]["type"] == "genre_preference":
            from competition.genre_preference import verify_titles
            title_file = root / "data/raw/movie_titles.txt"
            verify_titles(title_file, config["model"]["parameters"]["genre_anchors"])
            feature_hashes[title_file.name] = file_hash(title_file)
        return pack_inputs(ratings, dates, target_days), feature_hashes
    if feature_set == "temporal_local_ratings_user_a_period":
        from competition.period_features import movie_quarters
        base = select_features(ratings, "temporal_local_ratings_user_a", dates=dates, target_days=target_days,
                               temporal_settings=config["temporal_features"])
        return pd.concat([base, movie_quarters(dates)], axis=1), feature_hashes
    selected = select_features(ratings, feature_set, dates=dates, target_days=target_days,
                               temporal_settings=config["temporal_features"])
    return selected, feature_hashes


def build_pipeline(model: dict) -> Pipeline:
    """Build an unfitted estimator; every learned step is fitted by the CV loop."""
    steps = []
    preprocessing = model["preprocessing"]
    if preprocessing == "mean_imputation_indicators_standard_scaling":
        # Indicators retain missingness information; scaling also applies to those flags.
        steps = [("imputer", SimpleImputer(strategy="mean", add_indicator=True,
                                            keep_empty_features=True)),
                 ("scaler", StandardScaler())]
    elif preprocessing not in {"none", "native_missing"}:
        raise ValueError(f"Unknown preprocessing: {preprocessing}")
    if model["type"] == "dummy":
        estimator = DummyRegressor(strategy="mean")
    elif model["type"] == "linear":
        estimator = LinearRegression(fit_intercept=True)
    elif model["type"] == "ridge":
        estimator = Ridge(fit_intercept=True, solver="cholesky")
    elif model["type"] == "tabpfn":
        from competition.tabpfn_local import build_regressor
        estimator = build_regressor(model)
    elif model["type"] in ESTIMATORS:
        estimator = make_recommender(model)
    elif model["type"] == "xgboost":
        from xgboost import XGBRegressor
        estimator = XGBRegressor(objective="reg:squarederror", tree_method="hist", n_jobs=1,
                                 random_state=42, missing=np.nan)
    else:
        raise ValueError(f"Unknown model type: {model['type']}")
    return Pipeline(steps + [("model", estimator)])


def tune_ridge(pipeline: Pipeline, features, target, inner_cv: dict, settings: dict):
    """Select alpha using only inner validation scores, including preprocessing."""
    inner_splits = list(KFold(**inner_cv).split(features))
    scorer = make_scorer(clipped_rmse, greater_is_better=False)
    candidates = sorted(set(float(value) for value in settings["alpha_grid"]))
    if len(candidates) < 3 or candidates[0] <= 0 or not np.isfinite(candidates).all():
        raise ValueError("Use at least three distinct finite positive alpha candidates")
    history = []

    def search(values, stage):
        # The entire pipeline is cloned and fitted independently for every inner fold.
        searcher = GridSearchCV(pipeline, {"model__alpha": values}, scoring=scorer,
                                cv=inner_splits, refit=False, n_jobs=1, error_score="raise")
        searcher.fit(features, target)
        results = searcher.cv_results_
        for index, alpha in enumerate(values):
            record = {"stage": stage, "alpha": float(alpha),
                      "mean_inner_rmse": float(-results["mean_test_score"][index]),
                      "std_inner_rmse": float(results["std_test_score"][index])}
            for fold in range(inner_cv["n_splits"]):
                record[f"inner_fold_{fold + 1}_rmse"] = float(-results[f"split{fold}_test_score"][index])
            history.append(record)

    search(candidates, "coarse")
    # Expand only on inner evidence; outer validation targets never enter this function.
    extension = 0
    while True:
        table = pd.DataFrame(history)
        best = table.loc[table["mean_inner_rmse"].idxmin()]
        tested = sorted(table["alpha"].unique())
        if best["alpha"] not in (tested[0], tested[-1]):
            break
        extension += 1
        if best["alpha"] == tested[0]:
            values = [tested[0] / 100, tested[0] / 10]
        else:
            values = [tested[-1] * 10, tested[-1] * 100]
        if min(values) < 1e-12 or max(values) > 1e12:
            raise ValueError("Ridge optimum remains at a numerical search boundary; inspect inner scores")
        search(values, f"extension_{extension}")

    # Refine between neighboring coarse values, without spending outer-fold information.
    best_index = tested.index(best["alpha"])
    refined = np.geomspace(tested[best_index - 1], tested[best_index + 1],
                          settings["refine_points"])
    new_values = [float(value) for value in refined
                  if not np.any(np.isclose(value, tested, rtol=1e-12, atol=0))]
    if new_values:
        search(new_values, "refined")
    history = pd.DataFrame(history)
    best_index = history["mean_inner_rmse"].idxmin()
    alpha = float(history.loc[best_index, "alpha"])
    history["selected"] = history.index == best_index
    fitted = clone(pipeline).set_params(model__alpha=alpha).fit(features, target)
    return fitted, alpha, history, inner_splits


def evaluate_model(features, target, missing_counts, assignments, config: dict, checkpoint_dir=None, pilot_only=False):
    """Evaluate shared outer folds, optionally reusing completed, hashed checkpoints.

    Independent outer folds may run in separate processes. Each inner Optuna study
    and XGBoost fit remains sequential, so scheduling does not change trial order.
    """
    from joblib import Parallel, delayed
    if len(features) != len(target) or len(assignments) != len(target):
        raise ValueError("Features, target, and saved assignments must align")
    if (not np.array_equal(assignments.row_id, np.arange(len(target)))
            or not np.array_equal(assignments.source_row, np.arange(1, len(target)+1))):
        raise ValueError("Assignments must retain original row order")
    n_folds = config["cv"]["n_splits"]
    if not np.array_equal(np.sort(assignments.fold.unique()), np.arange(1, n_folds+1)):
        raise ValueError("Unexpected fold labels")

    def run_fold(fold):
        valid = np.flatnonzero(assignments.fold.to_numpy() == fold)
        training = np.flatnonzero(assignments.fold.to_numpy() != fold)
        checkpoint = Path(checkpoint_dir) / f"fold_{fold}" if checkpoint_dir else None
        if checkpoint and (checkpoint / "complete.json").exists():
            hashes = json.loads((checkpoint / "complete.json").read_text())
            if not all(file_hash(checkpoint / name) == digest for name, digest in hashes.items()):
                raise ValueError("Fold checkpoint changed")
            saved = pd.read_csv(checkpoint / "predictions.csv", float_precision="round_trip")
            if not np.array_equal(saved.row_id, valid):
                raise ValueError("Checkpoint validation positions changed")
            record = json.loads((checkpoint / "metrics.json").read_text())
            search = pd.read_csv(checkpoint / "search.csv") if (checkpoint / "search.csv").exists() else None
            inner = pd.read_csv(checkpoint / "inner.csv") if search is not None else None
            gain = pd.read_csv(checkpoint / "gain.csv") if (checkpoint / "gain.csv").exists() else None
            print(f"Reuse completed fold {fold}", flush=True)
            return valid, saved.prediction_raw.to_numpy(), record, search, inner, gain
        subsample = config["model"].get("training_subsample")
        if subsample:
            training = subsample_rows(training, fold, **subsample)
        x_train, x_valid = features.iloc[training], features.iloc[valid]
        y_train, y_valid = target[training], target[valid]
        alpha, params, search, inner, gain = None, None, None, None, None
        with threadpool_limits(limits=1):
            template = build_pipeline(config["model"])
            diagnostics = {}
            if config["model"]["type"] == "tabpfn":
                from competition.tabpfn_local import predict_fold
                raw_valid, diagnostics = predict_fold(
                    template.named_steps["model"], x_train, y_train, x_valid,
                    config["model"]["checkpoint_version"], **config["model"].get("inference_chunks", {}))
                raw_train = None
            elif config["model"]["type"] in ESTIMATORS:
                fitted, chosen, search, splits = fit_recommender(
                    template.named_steps["model"], x_train, y_train, config)
                params, alpha = chosen or None, chosen.get("alpha")
                if config["model"]["type"] == "pairwise_cf":
                    diagnostics.update(fitted.pair_diagnostics(x_valid, fold))
                if config["model"]["type"] == "observation_cf":
                    diagnostics.update(fitted.presence_diagnostics(x_valid, fold))
                if splits:
                    inner = pd.concat([pd.DataFrame({"inner_fold": i, "row_id": training[v]})
                                       for i, (_, v) in enumerate(splits, 1)], ignore_index=True)
            elif config["model"]["type"] == "ridge":
                fitted, alpha, search, splits = tune_ridge(template, x_train, y_train,
                                                           config["inner_cv"], config["ridge_search"])
                inner = pd.concat([pd.DataFrame({"inner_fold": i, "row_id": training[v]})
                                   for i, (_, v) in enumerate(splits, 1)], ignore_index=True)
            elif config["model"]["type"] == "xgboost":
                if config["xgboost_search"].get("method") == "optuna":
                    from competition.xgb_optuna import tune_optuna as tuner
                else:
                    from competition.xgb_tuning import tune_xgboost as tuner
                if config["xgboost_search"].get("persistent_search", False):
                    if checkpoint is None:
                        raise ValueError("Persistent search requires a fold checkpoint directory")
                    fitted, params, search, inner = tuner(
                        x_train, y_train, config["xgboost_search"],
                        checkpoint_dir=checkpoint / "optuna"
                    )
                else:
                    fitted, params, search, inner = tuner(x_train, y_train, config["xgboost_search"])
                inner["row_id"] = training[inner.row_id.to_numpy()]
                scores = fitted.get_booster().get_score(importance_type="total_gain")
                gain = pd.DataFrame({"feature": features.columns,
                                     "total_gain": [scores.get(name, 0.0) for name in features.columns],
                                     "outer_fold": int(fold)})
            else:
                fitted = clone(template).fit(x_train, y_train)
            if config["model"]["type"] != "tabpfn":
                raw_valid, raw_train = fitted.predict(x_valid), fitted.predict(x_train)
        record = {"fold": int(fold), "n_train": len(training), "n_valid": len(valid),
                  "rmse": clipped_rmse(y_valid, raw_valid), "raw_rmse": rmse(y_valid, raw_valid),
                  "training_rmse": clipped_rmse(y_train, raw_train) if raw_train is not None else None,
                  "raw_training_rmse": rmse(y_train, raw_train) if raw_train is not None else None, "alpha": alpha,
                  "n_clipped": int(np.count_nonzero(raw_valid != clip_predictions(raw_valid)))}
        record.update(diagnostics)
        if params is not None:
            record["hyperparameters_json"] = json.dumps(params, sort_keys=True)
        if search is not None:
            search.insert(0, "outer_fold", int(fold))
            inner["source_row"] = inner.row_id + 1
            inner.insert(0, "outer_fold", int(fold))
        if checkpoint:
            checkpoint.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"row_id": valid, "prediction_raw": raw_valid}).to_csv(
                checkpoint / "predictions.csv", index=False, float_format="%.17g")
            if subsample:
                pd.DataFrame({"row_id": training, "source_row": training + 1}).to_csv(
                    checkpoint / "training_rows.csv", index=False)
            write_json(checkpoint / "metrics.json", record)
            if search is not None:
                search.to_csv(checkpoint / "search.csv", index=False)
                inner.to_csv(checkpoint / "inner.csv", index=False)
            if gain is not None:
                gain.to_csv(checkpoint / "gain.csv", index=False)
            write_json(checkpoint / "complete.json", {
                str(path.relative_to(checkpoint)): file_hash(path)
                for path in checkpoint.rglob("*")
                if path.is_file() and path != checkpoint / "complete.json"})
        print(f"{config['model']['key']}: completed fold {fold}, RMSE={record['rmse']:.6f}", flush=True)
        return valid, raw_valid, record, search, inner, gain

    if pilot_only:
        if checkpoint_dir is None:
            raise ValueError("The pilot requires persistent fold checkpoints")
        run_fold(1)
        return None

    outcomes = Parallel(n_jobs=config.get("outer_workers", 1), backend="loky")(
        delayed(run_fold)(fold) for fold in range(1, n_folds+1))
    predictions, counts = np.full(len(target), np.nan), np.zeros(len(target), dtype=int)
    records, searches, inners, gains = [], [], [], []
    for valid, raw, record, search, inner, gain in outcomes:
        predictions[valid] = raw
        counts[valid] += 1
        records.append(record)
        if search is not None:
            searches.append(search)
            inners.append(inner)
        if gain is not None:
            gains.append(gain)
    if not np.all(counts == 1):
        raise ValueError("Every row must receive exactly one OOF prediction")
    if checkpoint_dir and gains:
        pd.concat(gains, ignore_index=True).to_csv(Path(checkpoint_dir).parent / "feature_gain.csv", index=False)
    bounded = clip_predictions(predictions)
    oof = assignments.copy()
    oof["target"], oof["prediction_raw"], oof["prediction"] = target, predictions, bounded
    oof["n_missing"] = np.asarray(missing_counts)
    folds = pd.DataFrame(records)
    mean_training_rmse = (float(folds.training_rmse.mean())
                          if folds.training_rmse.notna().any() else None)
    if "checkpoint_sha256" in folds and folds.checkpoint_sha256.nunique() != 1:
        raise ValueError("All folds must use identical pretrained weights")
    metrics = {"mean_cv_rmse": float(folds.rmse.mean()), "std_cv_rmse": float(folds.rmse.std(ddof=1)),
               "overall_oof_rmse": rmse(target, bounded), "training_rmse": mean_training_rmse,
               "raw_oof_rmse": rmse(target, predictions),
               "n_clipped": int(np.count_nonzero(predictions != bounded)), "n_rows": len(target), "std_ddof": 1}
    return oof, folds, metrics, searches, inners


def run_experiment(root: Path, config: dict, reproduction_of=None, resume_id=None, pilot_only=False) -> str:
    """Run one model and register it only after its artifacts are safely saved."""
    ratings, target, hashes = load_training_data(root)
    if (config["cv"].get("n_splits") not in (5, 10)
            or config["cv"].get("shuffle") is not True or config["cv"].get("random_state") != 42):
        raise ValueError("Use shuffled seed-42 folds: 10 for new work, 5 for historical runs")
    assignments, cv_id = load_or_create_folds(root, len(target), config["cv"], hashes)
    selected, feature_hashes = load_training_features(root, config, ratings)
    if any(feature_hashes.get(name, digest) != digest for name, digest in hashes.items()):
        raise ValueError("Original training files changed while temporal inputs were loaded")
    # Fold identity was computed above from the original two files. All four
    # temporal-training inputs are still recorded and checked for reproduction.
    hashes = {**hashes, **feature_hashes}
    start = time.perf_counter()
    with threadpool_limits(limits=1):
        if resume_id:
            folder = root / "outputs/experiments" / resume_id
            metadata = json.loads((folder / "metadata.json").read_text())
            if metadata["status"] == "complete":
                raise ValueError("A completed experiment must not be resumed")
            if metadata["data_hashes"] != hashes or json.loads((folder / "config.json").read_text()) != config:
                raise ValueError("Resume configuration or training inputs changed")
            source_root = Path(__file__).resolve().parents[2]
            if any(file_hash(source_root / name) != digest for name, digest in metadata["source_hashes"].items()):
                raise ValueError("Resume must use the exact archived source")
            metadata["status"] = "running"
        else:
            folder, metadata = start_experiment(root, config, cv_id, hashes, reproduction_of)
        write_json(folder / "feature_columns.json", list(selected.columns))
        try:
            result = evaluate_model(
                selected, target, ratings.isna().sum(axis=1), assignments, config,
                folder / "folds", pilot_only=pilot_only)
            if pilot_only:
                from competition.tabpfn_local import compare_pilot
                compare_pilot(root, folder, config["pilot"], assignments, target)
                metadata.update(status="pilot_complete", completed_fold=1,
                                elapsed_seconds=time.perf_counter() - start)
                write_json(folder / "metadata.json", metadata)
                return metadata["experiment_id"]
            oof, folds, metrics, searches, inner = result
            oof.to_csv(folder / "oof_predictions.csv", index=False, float_format="%.17g")
            folds.to_csv(folder / "fold_metrics.csv", index=False, float_format="%.17g")
            assignments.to_csv(folder / "outer_folds.csv", index=False)
            if searches:
                search_name = "xgboost_search.csv" if config["model"]["type"] == "xgboost" else "ridge_search.csv"
                search_name = SEARCH_FILES.get(config["model"]["type"], search_name)
                pd.concat(searches, ignore_index=True).to_csv(folder / search_name, index=False)
                pd.concat(inner, ignore_index=True).to_csv(folder / "inner_folds.csv", index=False)
            hyperparameters = {"fit_intercept": True} if config["model"]["type"] != "dummy" else {"strategy": "mean"}
            if config["model"]["type"] == "tabpfn":
                hyperparameters = {**config["model"]["parameters"],
                                   "checkpoint_version": config["model"]["checkpoint_version"],
                                   "checkpoint_sha256": folds.checkpoint_sha256.iloc[0],
                                   **config["model"].get("inference_chunks", {})}
            if searches and config["model"]["type"] == "ridge":
                hyperparameters.update({"solver": "cholesky", "alpha_by_outer_fold": folds["alpha"].tolist(),
                                       "search": config["ridge_search"]})
            if config["model"]["type"] == "xgboost":
                hyperparameters = {"params_by_outer_fold": [json.loads(value) for value in folds["hyperparameters_json"]],
                                   "search": config["xgboost_search"]}
            if config["model"]["type"] in ESTIMATORS:
                hyperparameters = dict(config["model"]["parameters"])
                if "training_subsample" in config["model"]:
                    hyperparameters["training_subsample"] = config["model"]["training_subsample"]
                if searches:
                    hyperparameters["params_by_outer_fold"] = [
                        json.loads(v) for v in folds.hyperparameters_json]
            if reproduction_of:
                previous = root / "outputs" / "experiments" / reproduction_of
                original = pd.read_csv(previous / "oof_predictions.csv")
                for column in ["row_id", "source_row", "fold", "target", "prediction_raw", "prediction"]:
                    if not np.allclose(oof[column], original[column], rtol=1e-12, atol=1e-12):
                        raise ValueError(f"Replay differs from saved {column}")
                metadata["replay_verified"] = True
            # No raw input should change while an experiment is running.
            if any(file_hash(root / "data" / "raw" / name) != value for name, value in hashes.items()):
                raise ValueError("A training input changed during the experiment")
            write_json(folder / "metrics.json", metrics)
            write_json(folder / "hyperparameters.json", hyperparameters)
            metadata.update({"status": "complete", "elapsed_seconds": metadata.get("elapsed_seconds", 0.0) + time.perf_counter() - start,
                             "hyperparameters": hyperparameters,
                             "pipeline": repr(build_pipeline(config["model"]))})
            write_json(folder / "metadata.json", metadata)
            row = {"experiment_id": metadata["experiment_id"], "model_key": config["model"]["key"],
                   "model_name": config["model"]["name"], "model_type": config["model"]["type"],
                   "created_at_utc": metadata["created_at_utc"], "features": config["model"]["features"],
                   "preprocessing": config["model"]["preprocessing"],
                   "hyperparameters": json.dumps(hyperparameters, sort_keys=True),
                   "random_seed": config["cv"]["random_state"],
                   "cv_settings": json.dumps({"outer": config["cv"], "inner": (config["xgboost_search"]["inner_cv"] if config["model"]["type"] == "xgboost" else config["inner_cv"]) if searches else None}, sort_keys=True)}
            row.update({f"fold_{int(fold.fold)}_rmse": fold.rmse for fold in folds.itertuples()})
            row.update({name: metrics[name] for name in ["mean_cv_rmse", "std_cv_rmse", "overall_oof_rmse",
                                                        "training_rmse", "raw_oof_rmse", "n_clipped"]})
            row.update({"cv_id": cv_id, "code_hash": metadata["code_hash"],
                        "reproduction_of": reproduction_of or ""})
            append_experiment(root, row)
        except Exception as error:
            metadata.update({"status": "failed", "error": str(error)})
            write_json(folder / "metadata.json", metadata)
            raise
    return metadata["experiment_id"]


def reproduce_experiment(root: Path, experiment_id: str):
    """Replay the archived source and config, then append a newly identified run."""
    if Path(experiment_id).name != experiment_id:
        raise ValueError("Pass an experiment ID from the ledger, not a path")
    folder = root / "outputs" / "experiments" / experiment_id
    metadata = json.loads((folder / "metadata.json").read_text())
    if metadata["status"] != "complete":
        raise ValueError("Only completed experiments can be reproduced")
    if file_hash(folder / "config.json") != metadata["config_hash"]:
        raise ValueError("Saved experiment configuration changed")
    current = environment_info()
    matches = current["python"] == metadata["environment"]["python"]
    matches &= all(current["packages"].get(name) == version
                   for name, version in metadata["environment"]["packages"].items())
    if not matches:
        raise ValueError("Environment differs: restore the saved requirements_lock.txt and Python version first")
    for name, digest in metadata["data_hashes"].items():
        if file_hash(root / "data" / "raw" / name) != digest:
            raise ValueError(f"Input changed: {name}")
    with tempfile.TemporaryDirectory(prefix="competition-replay-") as temporary:
        snapshot = Path(temporary)
        with zipfile.ZipFile(folder / "source_snapshot.zip") as archive:
            if any(Path(name).is_absolute() or ".." in Path(name).parts for name in archive.namelist()):
                raise ValueError("Invalid path in source snapshot")
            archive.extractall(snapshot)
        for name, digest in metadata["source_hashes"].items():
            if file_hash(snapshot / name) != digest:
                raise ValueError("Source snapshot checksum mismatch")
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(snapshot / "src")
        # Historical code may use an older ledger schema. Replay in an isolated output
        # directory, then append its completed record with today's schema adapter.
        replay_root = snapshot / "run"
        (replay_root / "data").mkdir(parents=True)
        (replay_root / "data/raw").symlink_to(root / "data/raw", target_is_directory=True)
        replay_outputs = replay_root / "outputs/experiments"
        replay_outputs.mkdir(parents=True)
        (replay_outputs / experiment_id).symlink_to(folder, target_is_directory=True)
        replay_module = "competition.train"
        if metadata.get("model", {}).get("type") == "oof_blend":
            # Derived OOF runs replay averages only. Link their frozen parents into
            # the isolated output root; no estimator or hyperparameter search runs.
            replay_module = "competition.blending"
            saved_config = json.loads((folder / "config.json").read_text())
            for parent in saved_config["parents"].values():
                parent_id = parent["experiment_id"]
                if Path(parent_id).name != parent_id:
                    raise ValueError("Invalid parent experiment ID")
                (replay_outputs / parent_id).symlink_to(
                    root / "outputs/experiments" / parent_id, target_is_directory=True)
        # Comparison pilots validate frozen controls but never refit those controls.
        # Make their archived artifacts available inside the isolated replay root.
        replay_config = json.loads((folder / "config.json").read_text())
        for reference_id in replay_config.get("comparison_experiments", {}).values():
            if Path(reference_id).name != reference_id:
                raise ValueError("Invalid comparison experiment ID")
            reference_path = replay_outputs / reference_id
            if not reference_path.exists():
                reference_path.symlink_to(
                    root / "outputs/experiments" / reference_id, target_is_directory=True
                )
        subprocess.run([sys.executable, "-m", replay_module, "--root", str(replay_root),
                        "--config", str(folder / "config.json"),
                        "--reproduction-of", experiment_id], env=environment, check=True)
        with (replay_outputs / "experiment_log.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != 1:
            raise ValueError("Replay must produce exactly one completed experiment")
        replay_id = rows[0]["experiment_id"]
        destination = root / "outputs/experiments" / replay_id
        if destination.exists():
            raise ValueError("Replay ID already exists")
        shutil.move(str(replay_outputs / replay_id), destination)
        append_experiment(root, rows[0])
        print(f"Replay verified and registered: {replay_id}", flush=True)


def resume_experiment(root, experiment_id):
    """Resume using the saved code, rather than a possibly edited working tree."""
    if Path(experiment_id).name != experiment_id:
        raise ValueError("Pass an experiment ID, not a path")
    folder = root / "outputs/experiments" / experiment_id
    metadata = json.loads((folder / "metadata.json").read_text())
    current = environment_info()
    if current["python"] != metadata["environment"]["python"] or any(
            current["packages"].get(name) != version
            for name, version in metadata["environment"]["packages"].items()):
        raise ValueError("Restore the recorded environment before resuming")
    if file_hash(folder / "config.json") != metadata["config_hash"]:
        raise ValueError("Saved configuration changed")
    with tempfile.TemporaryDirectory(prefix="competition-resume-") as temporary:
        source = Path(temporary)
        with zipfile.ZipFile(folder / "source_snapshot.zip") as archive:
            if any(Path(name).is_absolute() or ".." in Path(name).parts for name in archive.namelist()):
                raise ValueError("Invalid archive path")
            archive.extractall(source)
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(source / "src")
        subprocess.run([sys.executable, "-m", "competition.train", "--root", str(root),
                        "--resume-local", experiment_id], env=environment, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--config", type=Path, default=Path("configs/xgboost_baseline.json"))
    parser.add_argument("--model", help="Run one configured model key")
    parser.add_argument("--pilot-only", action="store_true", help="Save fold 1 of a TabPFN run, then pause for a resource review")
    parser.add_argument("--resume", help="Resume incomplete outer folds using archived source")
    parser.add_argument("--resume-local", help=argparse.SUPPRESS)
    parser.add_argument("--reproduce", help="Replay an experiment using its archived code and settings")
    parser.add_argument("--reproduction-of", help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.resume:
        resume_experiment(root, args.resume)
        return
    if args.resume_local:
        folder = root / "outputs/experiments" / args.resume_local
        config = json.loads((folder / "config.json").read_text())
        if config.get("mode") == "nested_cf_ensemble":
            from competition.research_ensemble import ensemble_round
            ensemble_round(root, config, resume_id=args.resume_local)
        elif config.get("mode") == "feature_decision":
            from competition.feature_decision import run_round
            run_round(root, config, resume_id=args.resume_local)
        else:
            run_experiment(root, config, resume_id=args.resume_local)
        return
    if args.reproduce:
        reproduce_experiment(root, args.reproduce)
        return
    config_path = args.config if args.config.is_absolute() else root / args.config
    config = json.loads(config_path.read_text())
    if args.pilot_only and config.get("model", {}).get("type") != "tabpfn":
        parser.error("--pilot-only expects a single TabPFN model configuration")
    if config.get("mode") in {"neighbor_residual", "session_blend", "proxy_errors"}:
        from competition.ensemble_followup import run_round
        print("Saved experiment:", run_round(root, config, args.reproduction_of))
        return
    if config.get("mode") == "nested_cf_ensemble":
        from competition.research_ensemble import ensemble_round
        print("Saved experiment:", ensemble_round(root, config, reproduction_of=args.reproduction_of))
        return
    if config.get("mode") == "feature_decision":
        from competition.feature_decision import run_round
        run_round(root, config, args.model, args.reproduction_of)
        return
    if config.get("mode") == "temporal_pilot":
        from competition.temporal_pilot import run_round
        run_round(root, config, args.model, args.reproduction_of)
        return
    models = config.get("models", [config.get("model")])
    if args.model:
        models = [model for model in models if model["key"] == args.model]
    if not models or any(model is None for model in models):
        raise ValueError("No matching model in the configuration")
    experiment_ids = []
    for model in models:
        single_config = deepcopy(config)
        single_config.pop("models", None)
        single_config["model"] = model
        experiment_ids.append(run_experiment(root, single_config, args.reproduction_of, pilot_only=args.pilot_only))
    # Keep an immutable round manifest plus a convenience pointer for the reporting notebook.
    if "models" in config and not args.model and not args.reproduction_of:
        manifest = {"experiment_ids": experiment_ids}
        output = root / "outputs" / "experiments"
        write_json(output / f"round_{experiment_ids[0]}.json", manifest)
        write_json(output / config.get("round_manifest", "baseline_round.json"), manifest)
    print("Saved experiments: " + ", ".join(experiment_ids), flush=True)


if __name__ == "__main__":
    main()

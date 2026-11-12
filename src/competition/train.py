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
from competition.tracking import (append_experiment, environment_info, file_hash,
                                  start_experiment, write_json)
from competition.validation import clip_predictions, clipped_rmse, load_or_create_folds, rmse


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


def evaluate_model(features, target, missing_counts, assignments, config: dict):
    """Fill each original row once, using a model that did not train on that row."""
    if len(features) != len(target) or len(assignments) != len(target):
        raise ValueError("Features, target, and saved assignments must align")
    if (not np.array_equal(assignments["row_id"], np.arange(len(target)))
            or not np.array_equal(assignments["source_row"], np.arange(1, len(target) + 1))):
        raise ValueError("Saved assignments must retain original row order")
    if not np.array_equal(np.sort(assignments["fold"].unique()),
                          np.arange(1, config["cv"]["n_splits"] + 1)):
        raise ValueError("Unexpected validation fold labels")
    template = build_pipeline(config["model"])
    predictions = np.full(len(target), np.nan)
    write_count = np.zeros(len(target), dtype=int)
    fold_metrics, search_results, inner_assignments = [], [], []
    for fold in sorted(assignments["fold"].unique()):
        valid_rows = np.flatnonzero(assignments["fold"].to_numpy() == fold)
        train_rows = np.flatnonzero(assignments["fold"].to_numpy() != fold)
        x_train, x_valid = features.iloc[train_rows], features.iloc[valid_rows]
        y_train, y_valid = target[train_rows], target[valid_rows]
        alpha = None
        chosen_params = None
        if config["model"]["type"] == "ridge":
            fitted, alpha, search, inner_splits = tune_ridge(
                template, x_train, y_train, config["inner_cv"], config["ridge_search"])
            search.insert(0, "outer_fold", int(fold))
            search_results.append(search)
            for inner_fold, (_, inner_valid) in enumerate(inner_splits, start=1):
                inner_assignments.append(pd.DataFrame({
                    "outer_fold": int(fold), "inner_fold": inner_fold,
                    "row_id": train_rows[inner_valid], "source_row": train_rows[inner_valid] + 1}))
        elif config["model"]["type"] == "xgboost":
            from competition.xgb_tuning import tune_xgboost
            fitted, chosen_params, search, local_assignments = tune_xgboost(
                x_train, y_train, config["xgboost_search"])
            search.insert(0, "outer_fold", int(fold))
            search_results.append(search)
            local_assignments["row_id"] = train_rows[local_assignments["row_id"].to_numpy()]
            local_assignments["source_row"] = local_assignments["row_id"] + 1
            local_assignments.insert(0, "outer_fold", int(fold))
            inner_assignments.append(local_assignments)
        else:
            fitted = clone(template).fit(x_train, y_train)
        raw_valid = fitted.predict(x_valid)
        raw_train = fitted.predict(x_train)
        valid_prediction, train_prediction = clip_predictions(raw_valid), clip_predictions(raw_train)
        if np.any(write_count[valid_rows] != 0):
            raise ValueError("Attempted to overwrite OOF rows")
        predictions[valid_rows] = raw_valid
        write_count[valid_rows] += 1
        record = {"fold": int(fold), "n_train": len(train_rows), "n_valid": len(valid_rows),
                  "rmse": rmse(y_valid, valid_prediction), "raw_rmse": rmse(y_valid, raw_valid),
                  "training_rmse": rmse(y_train, train_prediction),
                  "raw_training_rmse": rmse(y_train, raw_train),
                  "n_clipped": int(np.count_nonzero(raw_valid != valid_prediction)), "alpha": alpha}
        if chosen_params is not None:
            record["hyperparameters_json"] = json.dumps(chosen_params, sort_keys=True)
        fold_metrics.append(record)
        print(f"{config['model']['key']}: fold {fold}, RMSE={record['rmse']:.6f}, alpha={alpha}", flush=True)
    if not np.all(write_count == 1):
        raise ValueError("Each user must receive exactly one OOF prediction")
    bounded = clip_predictions(predictions)
    oof = assignments.copy()
    oof["target"], oof["prediction_raw"], oof["prediction"] = target, predictions, bounded
    oof["n_missing"] = np.asarray(missing_counts)
    folds = pd.DataFrame(fold_metrics)
    metrics = {"mean_cv_rmse": float(folds["rmse"].mean()),
               "std_cv_rmse": float(folds["rmse"].std(ddof=1)),
               "overall_oof_rmse": rmse(target, bounded),
               "training_rmse": float(folds["training_rmse"].mean()),
               "raw_oof_rmse": rmse(target, predictions),
               "n_clipped": int(np.count_nonzero(predictions != bounded)),
               "n_rows": len(target), "std_ddof": 1}
    return oof, folds, metrics, search_results, inner_assignments


def run_experiment(root: Path, config: dict, reproduction_of=None) -> str:
    """Run one model and register it only after its artifacts are safely saved."""
    ratings, target, hashes = load_training_data(root)
    if (config["cv"].get("n_splits") not in (5, 10)
            or config["cv"].get("shuffle") is not True or config["cv"].get("random_state") != 42):
        raise ValueError("Use shuffled seed-42 folds: 10 for new work, 5 for historical runs")
    assignments, cv_id = load_or_create_folds(root, len(target), config["cv"], hashes)
    selected = select_features(ratings, config["model"]["features"])
    start = time.perf_counter()
    with threadpool_limits(limits=1):
        folder, metadata = start_experiment(root, config, cv_id, hashes, reproduction_of)
        try:
            oof, folds, metrics, searches, inner = evaluate_model(
                selected, target, ratings.isna().sum(axis=1), assignments, config)
            oof.to_csv(folder / "oof_predictions.csv", index=False, float_format="%.17g")
            folds.to_csv(folder / "fold_metrics.csv", index=False, float_format="%.17g")
            assignments.to_csv(folder / "outer_folds.csv", index=False)
            if searches:
                search_name = "xgboost_search.csv" if config["model"]["type"] == "xgboost" else "ridge_search.csv"
                pd.concat(searches, ignore_index=True).to_csv(folder / search_name, index=False)
                pd.concat(inner, ignore_index=True).to_csv(folder / "inner_folds.csv", index=False)
            hyperparameters = {"fit_intercept": True} if config["model"]["type"] != "dummy" else {"strategy": "mean"}
            if searches and config["model"]["type"] == "ridge":
                hyperparameters.update({"solver": "cholesky", "alpha_by_outer_fold": folds["alpha"].tolist(),
                                       "search": config["ridge_search"]})
            if config["model"]["type"] == "xgboost":
                hyperparameters = {"params_by_outer_fold": [json.loads(value) for value in folds["hyperparameters_json"]],
                                   "search": config["xgboost_search"]}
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
            metadata.update({"status": "complete", "elapsed_seconds": time.perf_counter() - start,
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
        subprocess.run([sys.executable, "-m", "competition.train", "--root", str(replay_root),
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--config", type=Path, default=Path("configs/xgboost_baseline.json"))
    parser.add_argument("--model", help="Run one configured model key")
    parser.add_argument("--reproduce", help="Replay an experiment using its archived code and settings")
    parser.add_argument("--reproduction-of", help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.reproduce:
        reproduce_experiment(root, args.reproduce)
        return
    config_path = args.config if args.config.is_absolute() else root / args.config
    config = json.loads(config_path.read_text())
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
        experiment_ids.append(run_experiment(root, single_config, args.reproduction_of))
    # Keep an immutable round manifest plus a convenience pointer for the reporting notebook.
    if "models" in config and not args.model and not args.reproduction_of:
        manifest = {"experiment_ids": experiment_ids}
        output = root / "outputs" / "experiments"
        write_json(output / f"round_{experiment_ids[0]}.json", manifest)
        write_json(output / config.get("round_manifest", "baseline_round.json"), manifest)
    print("Saved experiments: " + ", ".join(experiment_ids), flush=True)


if __name__ == "__main__":
    main()

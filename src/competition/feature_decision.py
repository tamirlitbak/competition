"""Focused feature-family comparison on a prespecified subset of shared outer folds."""

import csv
import hashlib
import json
import time
from copy import deepcopy
from pathlib import Path

from joblib import Parallel, delayed
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from competition.temporal_pilot import search_candidates
from competition.tracking import (
    append_experiment,
    file_hash,
    start_experiment,
    write_json,
)
from competition.validation import (
    clip_predictions,
    clipped_rmse,
    load_or_create_folds,
    rmse,
)


def subset_identity(base_cv_id, outer_folds):
    """Keep subset scores visibly distinct from full ten-fold results."""
    if len(set(outer_folds)) != len(outer_folds) or any(
        f not in range(1, 11) for f in outer_folds
    ):
        raise ValueError("Choose unique fold numbers between 1 and 10")
    if not 1 <= len(outer_folds) < 10:
        raise ValueError(
            "This runner is for a proper subset, not final ten-fold training"
        )
    return (
        "feature_subset_"
        + hashlib.sha256(json.dumps([base_cv_id, outer_folds]).encode()).hexdigest()[
            :16
        ]
    )


def fit_outer_fold(features, target, assignments, fold, config, checkpoint):
    """Tune strictly within 9,000 training users, then score the held-out 1,000."""
    from competition.train import build_pipeline

    training = np.flatnonzero(assignments.fold.to_numpy() != fold)
    validation = np.flatnonzero(assignments.fold.to_numpy() == fold)
    checkpoint.mkdir(parents=True, exist_ok=True)
    if (checkpoint / "complete.json").exists():
        checks = json.loads((checkpoint / "complete.json").read_text())
        if any(file_hash(checkpoint / name) != value for name, value in checks.items()):
            raise ValueError("Completed fold checkpoint changed")
        saved = pd.read_csv(checkpoint / "predictions.csv")
        np.testing.assert_array_equal(saved.row_id, validation)
        print(
            f'{config["model"]["key"]}: reuse completed outer fold {fold}', flush=True
        )
        return
    # Local positions index only the outer-training frame; original positions are archived.
    local_features, local_target = features.iloc[training], target[training]
    splits = list(KFold(**config["xgboost_search"]["inner_cv"]).split(training))
    inner = pd.concat(
        [
            pd.DataFrame(
                {
                    "outer_fold": fold,
                    "inner_fold": number,
                    "row_id": training[valid],
                    "source_row": training[valid] + 1,
                }
            )
            for number, (_, valid) in enumerate(splits, 1)
        ],
        ignore_index=True,
    )
    inner.to_csv(checkpoint / "inner_folds.csv", index=False)
    cache = checkpoint / "search_checkpoint.csv"
    previous = pd.read_csv(cache) if cache.exists() else None
    started = time.monotonic()
    with threadpool_limits(limits=1):
        parameters, search = search_candidates(
            local_features,
            local_target,
            splits,
            config["resolved_candidates"],
            config["xgboost_search"],
            float("inf"),
            cache,
            resume_history=previous,
        )
        # No eval_set or outer labels enter this refit; tree count is already frozen.
        pipeline = build_pipeline(dict(config["model"], type="xgboost"))
        pipeline.set_params(
            **{"model__" + name: value for name, value in parameters.items()}
        )
        pipeline.fit(local_features, local_target)
        raw = pipeline.predict(features.iloc[validation])
        train_raw = pipeline.predict(local_features)
    bounded = clip_predictions(raw)
    predictions = pd.DataFrame(
        {
            "row_id": validation,
            "source_row": validation + 1,
            "fold": fold,
            "target": target[validation],
            "prediction_raw": raw,
            "prediction": bounded,
        }
    )
    predictions.to_csv(
        checkpoint / "predictions.csv", index=False, float_format="%.17g"
    )
    search.to_csv(checkpoint / "inner_search.csv", index=False, float_format="%.17g")
    metrics = {
        "fold": fold,
        "n_train": len(training),
        "n_valid": len(validation),
        "rmse": rmse(target[validation], bounded),
        "raw_rmse": rmse(target[validation], raw),
        "training_rmse": clipped_rmse(local_target, train_raw),
        "n_clipped": int(np.count_nonzero(raw != bounded)),
        "selected_inner_rmse": float(search.loc[search.selected, "rmse"].mean()),
        "elapsed_seconds_this_session": time.monotonic() - started,
        "hyperparameters": parameters,
    }
    write_json(checkpoint / "metrics.json", metrics)
    write_json(
        checkpoint / "complete.json",
        {
            name: file_hash(checkpoint / name)
            for name in [
                "predictions.csv",
                "inner_search.csv",
                "inner_folds.csv",
                "metrics.json",
            ]
        },
    )
    print(
        f'{config["model"]["key"]}: outer fold {fold} complete, RMSE={metrics["rmse"]:.6f}',
        flush=True,
    )


def ledger_record(root, metadata, config, metrics, folds):
    """Register partial-CV scores without fabricating 10,000-row OOF metrics."""
    ledger = root / "outputs/experiments/experiment_log.csv"
    if ledger.exists():
        with ledger.open(newline="") as handle:
            fields = next(csv.reader(handle))
    else:
        fields = [
            "experiment_id",
            "model_key",
            "model_name",
            "model_type",
            "created_at_utc",
            "features",
            "preprocessing",
            "hyperparameters",
            "random_seed",
            "cv_settings",
            *[f"fold_{f}_rmse" for f in range(1, 11)],
            "mean_cv_rmse",
            "std_cv_rmse",
            "overall_oof_rmse",
            "training_rmse",
            "raw_oof_rmse",
            "n_clipped",
            "cv_id",
            "code_hash",
            "reproduction_of",
        ]
    row = dict.fromkeys(fields, "")
    row.update(
        experiment_id=metadata["experiment_id"],
        model_key=config["model"]["key"],
        model_name=config["model"]["name"],
        model_type="xgboost_feature_decision",
        created_at_utc=metadata["created_at_utc"],
        features=config["model"]["features"],
        preprocessing=config["model"]["preprocessing"],
        random_seed=config["cv"]["random_state"],
        cv_id=metadata["cv_id"],
        code_hash=metadata["code_hash"],
        reproduction_of=metadata.get("reproduction_of") or "",
        cv_settings=json.dumps(
            {
                "scope": "partial nested CV for feature selection, not full ten-fold OOF",
                "outer": config["cv"],
                "evaluated_folds": config["evaluation_folds"],
                "inner": config["xgboost_search"]["inner_cv"],
            },
            sort_keys=True,
        ),
        hyperparameters=json.dumps(
            {
                "parameters_by_fold": {
                    str(f["fold"]): f["hyperparameters"] for f in folds
                },
                "subset_metrics": metrics,
            },
            sort_keys=True,
        ),
        mean_cv_rmse=metrics["mean_cv_rmse"],
        std_cv_rmse=metrics["std_cv_rmse"],
        training_rmse=metrics["training_rmse"],
        n_clipped=metrics["n_clipped"],
    )
    row.update({f'fold_{f["fold"]}_rmse': f["rmse"] for f in folds})
    return row


def run_one(root, config, reproduction_of=None, resume_id=None):
    """Archive one representation and checkpoint its three independent outer fits."""
    from competition.train import load_training_data, load_training_features

    root = Path(root)
    started = time.monotonic()
    ratings, target, hashes = load_training_data(root)
    assignments, base_cv_id = load_or_create_folds(
        root, len(target), config["cv"], hashes
    )
    if base_cv_id != config["temporal_features"]["existing_cv_id"]:
        raise ValueError("Shared outer fold identity changed")
    features, extra = load_training_features(root, config, ratings)
    if any(name in hashes and hashes[name] != value for name, value in extra.items()):
        raise ValueError("Training files changed during loading")
    hashes.update(extra)
    # All variants record the same supplied training files, even rating-only controls.
    for name in ["train_dates_all.txt", "train_y_date.txt"]:
        hashes[name] = file_hash(root / "data/raw" / name)
    cv_id = subset_identity(base_cv_id, config["evaluation_folds"])
    if resume_id:
        folder = root / "outputs/experiments" / resume_id
        metadata = json.loads((folder / "metadata.json").read_text())
        if metadata["status"] == "complete":
            raise ValueError("Completed experiments must not be resumed")
        if (
            json.loads((folder / "config.json").read_text()) != config
            or metadata["data_hashes"] != hashes
        ):
            raise ValueError("Resume settings or data changed")
        source_root = Path(__file__).resolve().parents[2]
        if any(
            file_hash(source_root / name) != digest
            for name, digest in metadata["source_hashes"].items()
        ):
            raise ValueError("Resume must use archived source")
        metadata["status"] = "running"
        write_json(folder / "metadata.json", metadata)
    else:
        folder, metadata = start_experiment(
            root, config, cv_id, hashes, reproduction_of
        )
    write_json(folder / "feature_columns.json", list(features.columns))
    assignments.to_csv(folder / "outer_folds.csv", index=False)
    try:
        for fold in config["evaluation_folds"]:
            fit_outer_fold(
                features,
                target,
                assignments,
                fold,
                config,
                folder / "folds" / f"fold_{fold}",
            )
        frames = [
            pd.read_csv(folder / "folds" / f"fold_{f}" / "predictions.csv")
            for f in config["evaluation_folds"]
        ]
        predictions = (
            pd.concat(frames, ignore_index=True)
            .sort_values("row_id")
            .reset_index(drop=True)
        )
        expected = assignments.loc[
            assignments.fold.isin(config["evaluation_folds"]), "row_id"
        ]
        np.testing.assert_array_equal(predictions.row_id, expected)
        assert (
            predictions.row_id.is_unique and predictions.prediction.between(1, 5).all()
        )
        folds = [
            json.loads((folder / "folds" / f"fold_{f}" / "metrics.json").read_text())
            for f in config["evaluation_folds"]
        ]
        metrics = {
            "mean_cv_rmse": float(np.mean([f["rmse"] for f in folds])),
            "std_cv_rmse": float(np.std([f["rmse"] for f in folds], ddof=1)),
            "partial_validation_rmse": rmse(predictions.target, predictions.prediction),
            "training_rmse": float(np.mean([f["training_rmse"] for f in folds])),
            "n_clipped": sum(f["n_clipped"] for f in folds),
            "n_evaluated": len(predictions),
            "evaluated_folds": config["evaluation_folds"],
            "base_cv_id": base_cv_id,
            "evaluation_scope": "three-fold subset of persisted ten-fold partition; exploratory feature selection",
            "elapsed_seconds_this_session": time.monotonic() - started,
        }
        if reproduction_of:
            previous = root / "outputs/experiments" / reproduction_of
            old = pd.read_csv(previous / "partial_validation_predictions.csv")
            for name in predictions:
                np.testing.assert_allclose(
                    predictions[name], old[name], atol=1e-12, rtol=1e-12
                )
            write_json(
                folder / "reproduction_check.json",
                {
                    "verified": True,
                    "scope": "complete single-representation three-outer-fold search and predictions",
                    "reproduction_of": reproduction_of,
                },
            )
        if any(
            file_hash(root / "data/raw" / name) != value
            for name, value in hashes.items()
        ):
            raise ValueError("Training input changed during the experiment")
        predictions.to_csv(
            folder / "partial_validation_predictions.csv",
            index=False,
            float_format="%.17g",
        )
        records = [
            {k: v for k, v in f.items() if k != "hyperparameters"} for f in folds
        ]
        pd.DataFrame(records).to_csv(
            folder / "fold_metrics.csv", index=False, float_format="%.17g"
        )
        write_json(folder / "metrics.json", metrics)
        write_json(
            folder / "hyperparameters.json",
            {str(f["fold"]): f["hyperparameters"] for f in folds},
        )
        metadata.update(
            status="complete",
            base_cv_id=base_cv_id,
            evaluation_scope=metrics["evaluation_scope"],
            elapsed_seconds_this_session=metrics["elapsed_seconds_this_session"],
        )
        write_json(folder / "metadata.json", metadata)
        return metadata["experiment_id"], ledger_record(
            root, metadata, config, metrics, folds
        )
    except Exception as error:
        metadata.update(status="failed", error=str(error))
        write_json(folder / "metadata.json", metadata)
        raise


def run_round(
    root, configuration, model_key=None, reproduction_of=None, resume_id=None
):
    """Evaluate fixed combinations; serialize ledger appends in the parent process."""
    root = Path(root)
    config = deepcopy(configuration)
    models = config.get("models", [config.get("model")])
    if model_key:
        models = [m for m in models if m["key"] == model_key]
    if not models or any(m is None for m in models):
        raise ValueError("No matching feature-decision model")
    settings = []
    for model in models:
        single = deepcopy(config)
        single.pop("models", None)
        single["model"] = model
        settings.append(single)
    ids = []
    tasks = (
        delayed(run_one)(root, single, reproduction_of, resume_id)
        for single in settings
    )
    for eid, row in Parallel(
        n_jobs=min(config.get("workers", 1), len(models)),
        return_as="generator_unordered",
    )(tasks):
        append_experiment(root, row)
        ids.append(eid)
        print("Registered feature comparison: " + eid, flush=True)
        if len(models) > 1:
            write_json(
                root / "outputs/experiments/feature_decision_progress.json",
                {
                    "completed_experiment_ids": ids,
                    "planned_models": [m["key"] for m in models],
                },
            )
    if "models" in configuration and not model_key and not reproduction_of:
        manifest = {
            "experiment_ids": ids,
            "evaluation_folds": config["evaluation_folds"],
            "model_count": len(models),
            "candidate_count": len(config["resolved_candidates"]),
            "scope": "partial nested CV; feature decision only",
        }
        base = root / "outputs/experiments"
        write_json(base / f"round_{ids[0]}.json", manifest)
        write_json(base / "feature_decision_round.json", manifest)
    print("Saved feature-comparison experiments: " + ", ".join(ids), flush=True)
    return ids

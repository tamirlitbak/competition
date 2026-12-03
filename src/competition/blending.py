"""Create fixed-weight OOF blends without loading test data or fitting estimators."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from competition.tracking import (
    append_experiment,
    file_hash,
    start_experiment,
    write_json,
)
from competition.validation import clip_predictions, make_fold_assignments, rmse


def validate_pair(ridge, xgboost, assignments, target):
    """Reject positional, target, fold, missing-count or prediction inconsistencies."""
    for frame in [ridge, xgboost]:
        if len(frame) != len(target):
            raise ValueError("Every target must have one saved OOF prediction")
        for name in ["row_id", "source_row", "fold"]:
            if not np.array_equal(frame[name], assignments[name]):
                raise ValueError(
                    f"OOF {name} differs from prescribed original positions"
                )
        if not np.array_equal(frame.target, target):
            raise ValueError("OOF targets differ from the original training target")
        if not np.isfinite(frame[["prediction", "prediction_raw"]]).all().all():
            raise ValueError("Predictions must be finite")
        np.testing.assert_allclose(
            frame.prediction,
            clip_predictions(frame.prediction_raw),
            rtol=1e-12,
            atol=1e-12,
        )
    if not ridge.n_missing.equals(xgboost.n_missing):
        raise ValueError("Original missing counts differ between parents")


def merge_parent_hashes(first, second):
    """Require common rating/label inputs while allowing extra supplied date predictors."""
    core = {"train_ratings_all.txt", "train_y_rating.txt"}
    if not core.issubset(first) or not core.issubset(second):
        raise ValueError(
            "Both parents must fingerprint the original ratings and target"
        )
    if any(first[name] != second[name] for name in first.keys() & second.keys()):
        raise ValueError("Parents disagree about an input fingerprint")
    return {**first, **second}


def load_parents(root, config):
    """Verify frozen parent artifacts and the shared ten-fold/data contract."""
    roles = config.get("blend_roles", ["ridge", "xgboost"])
    if len(roles) != 2 or len(set(roles)) != 2 or set(roles) != set(config["parents"]):
        raise ValueError("A fixed blend requires two distinct named parents")
    return load_named_parents(root, config, roles)


def load_named_parents(root, config, roles):
    """Verify an ordered collection of saved predictions against the same users and folds."""
    frames, data_hashes, cv_id = {}, None, None
    target = np.loadtxt(root / "data/raw/train_y_rating.txt")
    if target.shape != (10000,) or not np.isin(target, [1, 2, 3, 4, 5]).all():
        raise ValueError("Expected 10,000 observed training targets")
    expected_cv = {"n_splits": 10, "shuffle": True, "random_state": 42}
    if config["cv"] != expected_cv:
        raise ValueError("Use the existing shuffled seed-42 ten-fold protocol")
    assignments = make_fold_assignments(len(target), config["cv"])
    for role in roles:
        parent = config["parents"][role]
        eid = parent["experiment_id"]
        if Path(eid).name != eid:
            raise ValueError("Use an experiment ID, not a path")
        folder = root / "outputs/experiments" / eid
        for name, digest in parent["artifact_hashes"].items():
            if file_hash(folder / name) != digest:
                raise ValueError(f"Parent artifact changed: {role}/{name}")
        metadata = json.loads((folder / "metadata.json").read_text())
        saved = json.loads((folder / "config.json").read_text())
        if metadata["status"] != "complete" or saved["cv"] != config["cv"]:
            raise ValueError("Require completed parents on the same ten folds")
        if file_hash(folder / "config.json") != metadata["config_hash"]:
            raise ValueError("Parent configuration changed")
        if data_hashes is None:
            data_hashes, cv_id = dict(metadata["data_hashes"]), metadata["cv_id"]
        if metadata["cv_id"] != cv_id:
            raise ValueError("Parents must share the same ordered outer folds")
        data_hashes = merge_parent_hashes(data_hashes, metadata["data_hashes"])
        frame = pd.read_csv(folder / "oof_predictions.csv")
        metrics = json.loads((folder / "metrics.json").read_text())
        if not np.isclose(
            rmse(frame.target, frame.prediction),
            metrics["overall_oof_rmse"],
            rtol=1e-12,
        ):
            raise ValueError("Parent score disagrees with saved predictions")
        frames[role] = frame
    for name, digest in data_hashes.items():
        if file_hash(root / "data/raw" / name) != digest:
            raise ValueError("Original training input changed")
    for frame in frames.values():
        validate_pair(frames[roles[0]], frame, assignments, target)
    return frames, data_hashes, cv_id


def blend_predictions(ridge, xgboost, xgboost_weight):
    """Average already-clipped parent predictions; a weight is fixed, never fitted."""
    if not np.isfinite(xgboost_weight) or not 0 <= xgboost_weight <= 1:
        raise ValueError("A convex weight must be in [0,1]")
    ridge, xgboost = np.asarray(ridge), np.asarray(xgboost)
    if ridge.ndim != 1 or ridge.shape != xgboost.shape:
        raise ValueError("Parent prediction vectors must align")
    if (
        not np.isfinite([ridge, xgboost]).all()
        or ((ridge < 1) | (ridge > 5) | (xgboost < 1) | (xgboost > 5)).any()
    ):
        raise ValueError("Use finite, already-clipped parent predictions")
    return clip_predictions((1 - xgboost_weight) * ridge + xgboost_weight * xgboost)


def blend_scores(reference, prediction):
    """Calculate all held-out fold scores; no training score exists for this analysis."""
    folds = []
    for fold, group in reference.groupby("fold", sort=True):
        error = rmse(group.target, prediction[group.index])
        folds.append(
            {
                "fold": int(fold),
                "n_train": 0,
                "n_valid": len(group),
                "rmse": error,
                "raw_rmse": error,
                "training_rmse": None,
                "raw_training_rmse": None,
                "alpha": None,
                "n_clipped": 0,
            }
        )
    folds = pd.DataFrame(folds)
    metrics = {
        "mean_cv_rmse": float(folds.rmse.mean()),
        "std_cv_rmse": float(folds.rmse.std(ddof=1)),
        "overall_oof_rmse": rmse(reference.target, prediction),
        "training_rmse": None,
        "raw_oof_rmse": rmse(reference.target, prediction),
        "n_clipped": 0,
        "n_rows": len(reference),
        "std_ddof": 1,
    }
    return folds, metrics


def run_blend(root, config, reproduction_of=None):
    """Use the existing source snapshot and append-only ledger for a derived experiment."""
    started = time.perf_counter()
    if config.get("mode") == "component_bagging":
        from competition.component_bagging import prepare_bagged_ensemble
        reference, prediction, hashes, cv_id, parameters = prepare_bagged_ensemble(root, config)
    else:
        parents, hashes, cv_id = load_parents(root, config)
        reference_role, candidate_role = config.get("blend_roles", ["ridge", "xgboost"])
        weight = config["model"][f"{candidate_role}_weight"]
        if weight not in config[f"{candidate_role}_weights"] or weight in [0, 1]:
            raise ValueError(
                "Register only prespecified non-endpoint blends; reuse parent IDs"
            )
        reference = parents[reference_role]
        prediction = blend_predictions(
            reference.prediction, parents[candidate_role].prediction, weight
        )
        parameters = {
            f"{candidate_role}_weight": weight,
            f"{reference_role}_weight": 1 - weight,
            "parent_experiment_ids": {
                role: parent["experiment_id"]
                for role, parent in config["parents"].items()
            },
        }
    folds, metrics = blend_scores(reference, prediction)
    oof = reference.copy()
    # Here raw means before FINAL clipping of the bounded-parent blend, not a blend
    # of the parents' unbounded estimator outputs. Parents retain their raw outputs.
    oof["prediction_raw"], oof["prediction"] = prediction, prediction
    if reproduction_of:
        original = pd.read_csv(
            root / "outputs/experiments" / reproduction_of / "oof_predictions.csv"
        )
        for name in ["row_id", "source_row", "fold", "target", "n_missing"]:
            np.testing.assert_array_equal(oof[name], original[name])
        np.testing.assert_allclose(
            oof[["prediction_raw", "prediction"]],
            original[["prediction_raw", "prediction"]],
            rtol=1e-12,
            atol=1e-12,
        )
    folder, metadata = start_experiment(root, config, cv_id, hashes, reproduction_of)
    try:
        oof.to_csv(folder / "oof_predictions.csv", index=False, float_format="%.17g")
        folds.to_csv(folder / "fold_metrics.csv", index=False, float_format="%.17g")
        reference[["row_id", "source_row", "fold"]].to_csv(
            folder / "outer_folds.csv", index=False
        )
        write_json(folder / "metrics.json", metrics)
        write_json(folder / "hyperparameters.json", parameters)
        if reproduction_of:
            write_json(
                folder / "reproduction_check.json",
                {
                    "verified": True,
                    "reproduction_of": reproduction_of,
                    "scope": "archived-code blend replay; no parent models retrained",
                    "atol": 1e-12,
                    "rtol": 1e-12,
                },
            )
        metadata.update(
            status="complete",
            elapsed_seconds=time.perf_counter() - started,
            hyperparameters=parameters,
            pipeline=config["prediction_policy"],
            evaluation_scope=config["evaluation_scope"],
        )
        write_json(folder / "metadata.json", metadata)
        row = {
            "experiment_id": metadata["experiment_id"],
            "model_key": config["model"]["key"],
            "model_name": config["model"]["name"],
            "model_type": "oof_blend",
            "created_at_utc": metadata["created_at_utc"],
            "features": config["model"]["features"],
            "preprocessing": config["model"]["preprocessing"],
            "hyperparameters": json.dumps(parameters, sort_keys=True),
            "random_seed": 42,
            "cv_settings": json.dumps(
                {"outer": config["cv"], "inner": None}, sort_keys=True
            ),
            **{f"fold_{int(f.fold)}_rmse": f.rmse for f in folds.itertuples()},
            **{
                name: metrics[name]
                for name in [
                    "mean_cv_rmse",
                    "std_cv_rmse",
                    "overall_oof_rmse",
                    "training_rmse",
                    "raw_oof_rmse",
                    "n_clipped",
                ]
            },
            "cv_id": cv_id,
            "code_hash": metadata["code_hash"],
            "reproduction_of": reproduction_of or "",
        }
        append_experiment(root, row)
    except Exception as error:
        metadata.update(status="failed", error=str(error))
        write_json(folder / "metadata.json", metadata)
        raise
    return metadata["experiment_id"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--config", type=Path, default=Path("configs/oof_blending.json")
    )
    parser.add_argument("--reproduction-of", help=argparse.SUPPRESS)
    args = parser.parse_args()
    root = args.root.resolve()
    path = args.config if args.config.is_absolute() else root / args.config
    config = json.loads(path.read_text())
    if "model" in config:
        # A frozen single-blend configuration already specifies its labels and weight.
        with threadpool_limits(limits=1):
            experiment_id = run_blend(root, config, args.reproduction_of)
        print("Saved OOF-only experiment: " + experiment_id)
        return
    if config.get("mode") == "component_bagging":
        from competition.component_bagging import run_round
        print("Saved focused bagging comparison:", run_round(root, config))
        return
    ids = []
    with threadpool_limits(limits=1):
        weights = [w for w in config["xgboost_weights"] if w not in [0, 1]]
        for weight in weights:
            single = deepcopy(config)
            single["model"] = {
                "key": f"{config.get('model_key_prefix', 'oof_blend')}_xgb{int(100*weight)}",
                "type": "oof_blend",
                "name": f"{config.get('name_prefix', 'OOF blend')}: {100*(1-weight):.0f}% Ridge + {100*weight:.0f}% XGBoost",
                "features": "saved_parent_oof",
                "preprocessing": "average_clipped_parent_predictions",
                "xgboost_weight": weight,
            }
            ids.append(run_blend(root, single, args.reproduction_of))
    if "model" not in config:
        manifest = {
            "experiment_ids": ids,
            "comparison_experiment_ids": [
                config["parents"]["ridge"]["experiment_id"],
                *ids,
                config["parents"]["xgboost"]["experiment_id"],
            ],
        }
        output = root / "outputs/experiments"
        write_json(output / f"round_{ids[0]}.json", manifest)
        write_json(
            output / config.get("round_manifest", "oof_blending_round.json"), manifest
        )
    print("Saved OOF-only experiments: " + ", ".join(ids))


if __name__ == "__main__":
    main()

"""Calibrate a convex ensemble inside outer training users and export a local submission."""

import argparse
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import ShuffleSplit
from threadpoolctl import threadpool_limits

from competition.blending import blend_scores, validate_pair
from competition.collaborative import pack_inputs
from competition.recommenders import fit_recommender
from competition.features import select_features
from competition.predict import write_submission
from competition.temporal_features import load_temporal_inputs
from competition.tracking import (
    append_experiment,
    file_hash,
    start_experiment,
    write_json,
)
from competition.train import build_pipeline, load_training_data
from competition.validation import clip_predictions, load_or_create_folds, rmse


def read_json(path):
    return json.loads(path.read_text())


def parent_data(root, cfg, folds, target, cv_id):
    predictions, configs = {}, {}
    reference = None
    for key in [*cfg["members"], *cfg["fixed_weights"]]:
        folder = root / "outputs/experiments" / cfg["comparison_experiments"][key]
        for name, digest in cfg["parent_hashes"][key].items():
            if file_hash(folder / name) != digest:
                raise ValueError(f"Changed parent artifact: {key}/{name}")
        meta = read_json(folder / "metadata.json")
        if meta["status"] != "complete" or meta["cv_id"] != cv_id:
            raise ValueError(
                f"Different validation population or incomplete parent: {key}"
            )
        if any(
            file_hash(root / "data/raw" / name) != digest
            for name, digest in meta["data_hashes"].items()
        ):
            raise ValueError(f"Different training inputs: {key}")
        frame = pd.read_csv(
            folder / "oof_predictions.csv", float_precision="round_trip"
        )
        if reference is None:
            reference = frame
        validate_pair(reference, frame, folds, target)
        np.testing.assert_allclose(
            rmse(target, frame.prediction),
            read_json(folder / "metrics.json")["overall_oof_rmse"],
            atol=1e-12,
            rtol=0,
        )
        configs[key] = read_json(folder / "config.json")
        predictions[key] = frame.prediction.to_numpy()
    return pd.DataFrame(predictions), configs, reference


def fit_member(config, X, y):
    model = build_pipeline(config["model"]).named_steps["model"]
    fitted, _, _, _ = fit_recommender(model, X, y, config)
    return fitted


def weights_for(predictions, target, penalty):
    values = np.asarray(predictions)
    prior = np.full(values.shape[1], 1 / values.shape[1])
    errors = values - np.asarray(target)[:, None]
    gram = errors.T @ errors / len(errors)

    def objective(w):
        return float(w @ gram @ w + penalty * ((w - prior) @ (w - prior)))

    res = minimize(
        objective,
        prior,
        jac=lambda w: 2 * (gram @ w + penalty * (w - prior)),
        bounds=[(0, 1)] * len(prior),
        constraints=[dict(type="eq", fun=lambda w: w.sum() - 1)],
        method="SLSQP",
        tol=1e-12,
    )
    if not res.success:
        raise ValueError(f"Blend optimization failed: {res.message}")
    w = np.clip(res.x, 0, 1)
    return w / w.sum()


def calibrated_mix(matrix, weights, cfg):
    fixed = cfg["fixed_weights"]
    estimated = np.asarray(matrix[cfg["members"]]) @ weights
    mixed = (1 - sum(fixed.values())) * estimated
    for name, weight in fixed.items():
        mixed += weight * matrix[name].to_numpy()
    return clip_predictions(mixed)


def reuse_calibration(out, cfg, fold, calibration):
    """Load the incumbent's matching predictions from the same inner holdout."""
    cached = cfg.get("reuse_incumbent")
    if not cached:
        return {}
    parent = out / cfg["comparison_experiments"]["incumbent"]
    original = read_json(parent / "config.json")
    if original["cv"] != cfg["cv"] or original["calibration_split"] != cfg["calibration_split"]:
        raise ValueError("Incumbent calibration split differs")
    file = parent / "folds" / f"fold_{fold}" / "inner_predictions.csv"
    if file_hash(file) != cached["inner_hashes"][str(fold)]:
        raise ValueError("Changed incumbent calibration predictions")
    saved = pd.read_csv(file, float_precision="round_trip")
    np.testing.assert_array_equal(saved.row_id, calibration)
    np.testing.assert_array_equal(saved.source_row, calibration + 1)
    result = {}
    for key in original["members"]:
        if cfg["comparison_experiments"].get(key) == original["comparison_experiments"][key]:
            values = saved[key].to_numpy()
            if not np.all((values >= 1) & (values <= 5)):
                raise ValueError("Invalid incumbent predictions")
            result[key] = values
    return result


def reuse_test_components(root, cfg, test_hashes, train_hashes):
    """Reuse the verified full-data fits that produced the official submission."""
    if "reuse_incumbent" not in cfg:
        return {}, {}
    eid = cfg["reuse_incumbent"].get("submission_experiment_id", cfg["comparison_experiments"]["incumbent"])
    directory = root / "outputs/submissions" / eid
    if file_hash(directory / "manifest.json") != cfg["reuse_incumbent"]["submission_manifest_hash"]:
        raise ValueError("Incumbent submission manifest changed")
    manifest = read_json(directory / "manifest.json")
    if (manifest["test_hashes"] != test_hashes or manifest["train_hashes"] != train_hashes
            or manifest["experiment_id"] != eid
            or file_hash(directory / "components.csv") != manifest["components_sha256"]
            or file_hash(directory / "predictions.txt") != manifest["prediction_sha256"]):
        raise ValueError("Incumbent submission files or input fingerprints changed")
    table = pd.read_csv(directory / "components.csv", float_precision="round_trip")
    np.testing.assert_array_equal(table.source_row, np.arange(1, 2932))
    original = read_json(root / "outputs/experiments" / eid / "config.json")
    result, settings = {}, {}
    for key in [*cfg["members"], *cfg["fixed_weights"]]:
        if cfg["comparison_experiments"][key] == original["comparison_experiments"].get(key):
            values = table[key].to_numpy()
            if not np.all((values >= 1) & (values <= 5)):
                raise ValueError("Invalid saved test component")
            result[key] = values
            settings[key] = manifest["member_parameters"][key]
    return result, settings


def ensemble_round(root, cfg, resume_id=None, reproduction_of=None):
    _, y, core = load_training_data(root)
    ratings, dates, days, hashes = load_temporal_inputs(root)
    X = pack_inputs(ratings, dates, days)
    hashes = {**hashes, **core}
    folds, cv_id = load_or_create_folds(root, len(y), cfg["cv"], core)
    preds, members, reference = parent_data(root, cfg, folds, y, cv_id)
    out = root / "outputs/experiments"
    if resume_id:
        folder = out / resume_id
        meta = read_json(folder / "metadata.json")
        if (
            meta["status"] == "complete"
            or read_json(folder / "config.json") != cfg
            or meta["data_hashes"] != hashes
        ):
            raise ValueError("Completed or incompatible ensemble checkpoint")
        source = Path(__file__).resolve().parents[2]
        if any(file_hash(source / n) != h for n, h in meta["source_hashes"].items()):
            raise ValueError("Resume using archived source")
    else:
        folder, meta = start_experiment(root, cfg, cv_id, hashes, reproduction_of)
    begin = time.monotonic()
    prediction = np.full(len(y), np.nan)
    weight_records = []
    calibration_records = {}
    gate_records = {}
    raw_prediction = np.full(len(y), np.nan)
    try:
        for fold in sorted(folds.fold.unique()):
            outer = np.flatnonzero(folds.fold.to_numpy() != fold)
            valid = np.flatnonzero(folds.fold.to_numpy() == fold)
            fit, calib = next(ShuffleSplit(**cfg["calibration_split"]).split(outer))
            training, calibration = outer[fit], outer[calib]
            path = folder / "folds" / f"fold_{fold}"
            path.mkdir(parents=True, exist_ok=True)
            cached = path / "inner_predictions.csv"
            if (path / "complete.json").exists():
                if (
                    file_hash(cached)
                    != read_json(path / "complete.json")["inner_predictions.csv"]
                ):
                    raise ValueError("Changed calibration checkpoint")
                internal = pd.read_csv(cached, float_precision="round_trip")
            else:
                internal = pd.DataFrame(
                    {"row_id": calibration, "source_row": calibration + 1}
                )
                existing = reuse_calibration(out, cfg, fold, calibration)
                for key in cfg["members"]:
                    if key in existing:
                        internal[key] = existing[key]
                        continue
                    partial = path / f"{key}.csv"
                    marker = path / f"{key}.sha256"
                    if marker.exists() and marker.read_text() == file_hash(partial):
                        saved = pd.read_csv(partial, float_precision="round_trip")
                        np.testing.assert_array_equal(saved.row_id, calibration)
                        internal[key] = saved.prediction
                        continue
                    with threadpool_limits(limits=1):
                        fitted = fit_member(members[key], X.iloc[training], y[training])
                        internal[key] = clip_predictions(
                            fitted.predict(X.iloc[calibration])
                        )
                    internal[["row_id", key]].rename(
                        columns={key: "prediction"}
                    ).to_csv(partial, index=False, float_format="%.17g")
                    marker.write_text(file_hash(partial))
                internal.to_csv(cached, index=False, float_format="%.17g")
                write_json(
                    path / "complete.json", {"inner_predictions.csv": file_hash(cached)}
                )
            np.testing.assert_array_equal(internal.row_id, calibration)
            if (
                np.intersect1d(valid, calibration).size
                or np.intersect1d(training, calibration).size
            ):
                raise ValueError("Outer and inner row separation failed")
            weights = weights_for(
                internal[cfg["members"]], y[calibration], cfg["weight_penalty"]
            )
            raw_prediction[valid] = calibrated_mix(preds.iloc[valid], weights, cfg)
            if "rating_calibration" in cfg:
                from competition.rating_calibration import adjustment, fit_adjustment

                internal_mean = internal[cfg["members"]].to_numpy() @ weights
                model = fit_adjustment(X.iloc[calibration], internal_mean, y[calibration],
                                       **cfg["rating_calibration"])
                held_mean = preds.iloc[valid][cfg["members"]].to_numpy() @ weights
                share = 1 - sum(cfg["fixed_weights"].values())
                raw_prediction[valid] += share * adjustment(X.iloc[valid], held_mean, model)
                calibration_records[str(fold)] = model
            if "weight_gate" in cfg:
                from competition.ensemble_gate import fit_gate, personalized_mix

                keys = cfg["members"]
                gate = fit_gate(X.iloc[calibration], internal[keys], weights, y[calibration], **cfg["weight_gate"])
                held = preds.iloc[valid][keys].to_numpy()
                delta = personalized_mix(X.iloc[valid], held, weights, gate) - held @ weights
                raw_prediction[valid] += (1 - sum(cfg["fixed_weights"].values())) * delta
                gate_records[str(fold)] = gate
            prediction[valid] = clip_predictions(raw_prediction[valid])
            weight_records.append(
                dict(fold=int(fold), **dict(zip(cfg["members"], weights)))
            )
            print(
                f"Nested ensemble fold {fold}: {rmse(y[valid],prediction[valid]):.6f}",
                flush=True,
            )
        fold_metrics, metrics = blend_scores(reference, prediction)
        fold_metrics["n_train"] = len(y) - fold_metrics.n_valid
        result = reference.copy()
        result["prediction_raw"], result["prediction"] = raw_prediction, prediction
        if calibration_records:
            raw_scores, raw_metrics = blend_scores(reference, raw_prediction)
            fold_metrics["raw_rmse"] = raw_scores.rmse
            clipped = pd.Series(raw_prediction != prediction)
            fold_metrics["n_clipped"] = clipped.groupby(folds.fold).sum().to_numpy()
            metrics.update(raw_oof_rmse=raw_metrics["overall_oof_rmse"], n_clipped=int(clipped.sum()))
            write_json(folder / "rating_calibration.json", calibration_records)
        if gate_records:
            write_json(folder / "weight_gate.json", gate_records)
        if reproduction_of:
            previous = pd.read_csv(out / reproduction_of / "oof_predictions.csv")
            np.testing.assert_allclose(
                previous.prediction, prediction, atol=1e-12, rtol=1e-12
            )
        result.to_csv(folder / "oof_predictions.csv", index=False, float_format="%.17g")
        fold_metrics.to_csv(folder / "fold_metrics.csv", index=False)
        folds.to_csv(folder / "outer_folds.csv", index=False)
        pd.DataFrame(weight_records).to_csv(folder / "weights.csv", index=False)
        params = dict(
            fixed_weights=cfg["fixed_weights"],
            inner_weights=weight_records,
            shrinkage=cfg["weight_penalty"],
            members=cfg["members"],
        )
        write_json(folder / "metrics.json", metrics)
        if gate_records:
            params["weight_gate"] = cfg["weight_gate"]
        if calibration_records:
            params["rating_calibration"] = cfg["rating_calibration"]
        write_json(folder / "hyperparameters.json", params)
        meta.update(
            status="complete",
            elapsed_seconds=time.monotonic() - begin,
            hyperparameters=params,
        )
        write_json(folder / "metadata.json", meta)
        row = dict(
            experiment_id=meta["experiment_id"],
            model_key=cfg["model"]["key"],
            model_name=cfg["model"]["name"],
            model_type=cfg["model"]["type"],
            created_at_utc=meta["created_at_utc"],
            features=cfg["model"]["features"],
            preprocessing=cfg["model"]["preprocessing"],
            hyperparameters=json.dumps(params),
            random_seed=cfg["cv"]["random_state"],
            cv_settings=json.dumps(
                dict(outer=cfg["cv"], inner=cfg["calibration_split"])
            ),
            cv_id=cv_id,
            code_hash=meta["code_hash"],
            reproduction_of=reproduction_of or "",
        )
        row.update(
            {f"fold_{int(f.fold)}_rmse": f.rmse for f in fold_metrics.itertuples()}
        )
        row.update(
            {
                k: metrics[k]
                for k in [
                    "mean_cv_rmse",
                    "std_cv_rmse",
                    "overall_oof_rmse",
                    "training_rmse",
                    "raw_oof_rmse",
                    "n_clipped",
                ]
            }
        )
        append_experiment(root, row)
        if not reproduction_of:
            write_json(
                out / cfg.get("round_manifest", "research_ensemble_round.json"),
                {"experiment_ids": [meta["experiment_id"]]},
            )
    except Exception as error:
        meta.update(status="failed", error=str(error))
        write_json(folder / "metadata.json", meta)
        raise
    return meta["experiment_id"]


def export_submission(root, experiment_id):
    from xgboost import XGBRegressor

    out = root / "outputs/experiments"
    folder = out / experiment_id
    meta = read_json(folder / "metadata.json")
    cfg = read_json(folder / "config.json")
    if (
        meta["status"] != "complete"
        or file_hash(folder / "config.json") != meta["config_hash"]
    ):
        raise ValueError("Require a completed, intact ensemble")
    source = Path(__file__).resolve().parents[2]
    if any(
        not (source / name).is_file() or file_hash(source / name) != digest
        for name, digest in meta["source_hashes"].items()
    ):
        import subprocess
        import sys
        import zipfile

        with tempfile.TemporaryDirectory(prefix="competition-export-") as tmp:
            snapshot = Path(tmp)
            with zipfile.ZipFile(folder / "source_snapshot.zip") as archive:
                names = archive.namelist()
                if set(names) != set(meta["source_hashes"]) or any(
                    Path(n).is_absolute() or ".." in Path(n).parts for n in names
                ):
                    raise ValueError("Invalid archived export source")
                archive.extractall(snapshot)
            if any(
                file_hash(snapshot / n) != h for n, h in meta["source_hashes"].items()
            ):
                raise ValueError("Corrupt archived export source")
            env = {**os.environ, "PYTHONPATH": str(snapshot / "src")}
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "competition.research_ensemble",
                    "--root",
                    str(root),
                    "--export",
                    experiment_id,
                ],
                env=env,
                check=True,
            )
        return root / "outputs/submissions" / experiment_id / "predictions.txt"
    _, y, core = load_training_data(root)
    folds, cv_id = load_or_create_folds(root, len(y), cfg["cv"], core)
    parents, configs, _ = parent_data(root, cfg, folds, y, cv_id)
    weights = weights_for(parents[cfg["members"]], y, cfg["weight_penalty"])
    train_r, train_d, train_t, train_hashes = load_temporal_inputs(root)
    # The model list, weight rule and all tuning inputs are fixed before opening test.
    test_r, test_d, test_t, test_hashes = load_temporal_inputs(root, "test")
    train = pack_inputs(train_r, train_d, train_t)
    test = pack_inputs(test_r, test_d, test_t)
    destination = root / "outputs/submissions" / experiment_id
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        saved = read_json(destination / "manifest.json")
        if (
            saved["experiment_id"] != experiment_id
            or saved["test_hashes"] != test_hashes
            or file_hash(destination / "predictions.txt") != saved["prediction_sha256"]
        ):
            raise ValueError("Existing submission changed")
        return destination / "predictions.txt"
    components, settings = reuse_test_components(root, cfg, test_hashes, {**core, **train_hashes})
    with tempfile.TemporaryDirectory(
        dir=destination.parent
    ) as temporary, threadpool_limits(limits=1):
        stage = Path(temporary) / "result"
        stage.mkdir()
        for key in [
            *cfg["members"],
            *[k for k in cfg["fixed_weights"] if k != cfg["anchor"]],
        ]:
            if key in components:
                continue
            fitted = fit_member(configs[key], train, y)
            components[key] = clip_predictions(fitted.predict(test))
            settings[key] = fitted.get_params(deep=False)
            if hasattr(fitted, "penalty_"):
                settings[key]["selected_penalty"] = fitted.penalty_
        anchor = cfg["anchor"]
        anchor_cfg = configs[anchor]
        feature_set = anchor_cfg["model"]["features"]

        def xgb_features(ratings, dates, days):
            return select_features(
                ratings,
                feature_set,
                dates=dates,
                target_days=days,
                temporal_settings=anchor_cfg["temporal_features"],
            )

        if anchor not in components and anchor_cfg["model"]["type"] == "fixed_115_boost":
            fitted = fit_member(anchor_cfg, train, y)
            components[anchor] = clip_predictions(fitted.predict(test))
            settings[anchor] = fitted.get_params(deep=False)
        if anchor not in components:
            xa = xgb_features(train_r, train_d, train_t)
            xt = xgb_features(test_r, test_d, test_t)
            records = pd.read_csv(
                out / cfg["comparison_experiments"][anchor] / "fold_metrics.csv"
            ).sort_values("fold")
            settings[anchor] = [json.loads(s) for s in records.hyperparameters_json]
            # Each recipe was chosen solely inside training data. Average full-data refits.
            components[anchor] = np.mean(
                [
                    clip_predictions(XGBRegressor(**params).fit(xa, y).predict(xt))
                    for params in settings[anchor]
                ],
                axis=0,
            )
        table = pd.DataFrame(components)
        predictions = calibrated_mix(table, weights, cfg)
        calibration_info = {}
        if "rating_calibration" in cfg:
            from competition.rating_calibration import adjustment, fit_adjustment

            free_oof = parents[cfg["members"]].to_numpy() @ weights
            model = fit_adjustment(train, free_oof, y, **cfg["rating_calibration"])
            free_test = table[cfg["members"]].to_numpy() @ weights
            share = 1 - sum(cfg["fixed_weights"].values())
            table["calibration_delta"] = share * adjustment(test, free_test, model)
            predictions = clip_predictions(predictions + table["calibration_delta"].to_numpy())
            calibration_info["rating_calibration"] = model
        if "weight_gate" in cfg:
            from competition.ensemble_gate import fit_gate, personalized_mix

            keys = cfg["members"]
            gate = fit_gate(train, parents[keys], weights, y, **cfg["weight_gate"])
            held = table[keys].to_numpy()
            delta = personalized_mix(test, held, weights, gate) - held @ weights
            table["weight_gate_delta"] = (1 - sum(cfg["fixed_weights"].values())) * delta
            predictions = clip_predictions(predictions + table["weight_gate_delta"].to_numpy())
            calibration_info["weight_gate"] = gate
        table.insert(0, "source_row", np.arange(1, len(table) + 1))
        table.to_csv(stage / "components.csv", index=False, float_format="%.17g")
        path = write_submission(predictions, stage / "predictions.txt")
        np.testing.assert_allclose(np.loadtxt(path), predictions, rtol=0, atol=1e-15)
        assert len(path.read_text().splitlines()) == 2931 and np.all(
            (predictions >= 1) & (predictions <= 5)
        )
        effective = {
            k: float(w * (1 - sum(cfg["fixed_weights"].values())))
            for k, w in zip(cfg["members"], weights)
        }
        effective.update(cfg["fixed_weights"])
        write_json(
            stage / "manifest.json",
            dict(
                experiment_id=experiment_id,
                source_hash=meta["code_hash"],
                train_hashes={**core, **train_hashes},
                test_hashes=test_hashes,
                weights=effective,
                full_train_rows=len(y),
                member_parameters=settings,
                rows=len(table),
                minimum=float(predictions.min()),
                maximum=float(predictions.max()),
                prediction_sha256=file_hash(path),
                components_sha256=file_hash(stage / "components.csv"),
                test_rmse=None,
                submitted=False,
                **calibration_info,
            ),
        )
        os.rename(stage, destination)
    return destination / "predictions.txt"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", required=True, help="Completed nested ensemble ID")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    print(export_submission(args.root.resolve(), args.export))

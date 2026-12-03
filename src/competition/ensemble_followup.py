"""Compare a frozen ensemble with a correction calibrated inside each outer training fold."""

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import ShuffleSplit
from threadpoolctl import threadpool_limits

from competition.neighbor_residual import neighbor_signal
from competition.session_blend import group_weights, parent_components, session_groups
from competition.blending import blend_scores, validate_pair
from competition.research_ensemble import read_json
from competition.tracking import append_experiment, file_hash, start_experiment, write_json
from competition.train import load_training_data
from competition.validation import clip_predictions, load_or_create_folds, rmse


def run_round(root, config, reproduction_of=None):
    out = root / "outputs/experiments"
    parent = out / config["comparison_experiments"]["ensemble"]
    meta = read_json(parent / "metadata.json")
    for name, digest in config["parent_hashes"].items():
        if file_hash(parent / name) != digest:
            raise ValueError(f"Changed ensemble artifact: {name}")
    for name, digest in meta["data_hashes"].items():
        if file_hash(root / "data/raw" / name) != digest:
            raise ValueError(f"Changed training input: {name}")
    ratings, y, core = load_training_data(root)
    folds, cv_id = load_or_create_folds(root, len(y), config["cv"], core)
    if meta["status"] != "complete" or meta["cv_id"] != cv_id:
        raise ValueError("Incompatible parent ensemble")
    pd.testing.assert_frame_equal(folds, pd.read_csv(parent / "outer_folds.csv"))
    base = pd.read_csv(parent / "oof_predictions.csv", float_precision="round_trip")
    validate_pair(base, base, folds, y)
    parent_config = read_json(parent / "config.json")
    settings = config["parameters"]
    folder, record = start_experiment(root, config, cv_id, meta["data_hashes"], reproduction_of)
    try:
        by_session = config["mode"] == "session_blend"
        by_proxy = config["mode"] == "proxy_errors"
        if by_proxy:
            from competition.collaborative import pack_inputs
            from competition.proxy_errors import fold_correction
            from competition.temporal_features import load_temporal_inputs
            movies, dates, target_days, _ = load_temporal_inputs(root, "train")
            X = pack_inputs(movies, dates, target_days)
            if file_hash(root / "data/raw/movie_titles.txt") != config["titles_sha256"]:
                raise ValueError("Proxy title mapping changed")
        weight_rows = []
        if by_session:
            groups = session_groups(root, settings)
            members = parent_components(out, parent_config, config, base, folds, y)
        signal = np.full(len(y), np.nan)
        x = ratings.to_numpy()
        for number in sorted(folds.fold.unique()):
            valid = np.flatnonzero(folds.fold.to_numpy() == number)
            outer_train = np.flatnonzero(folds.fold.to_numpy() != number)
            splitter = ShuffleSplit(**parent_config["calibration_split"])
            fit_local, donor_local = next(splitter.split(outer_train))
            fit, donors = outer_train[fit_local], outer_train[donor_local]
            path = parent / "folds" / f"fold_{number}" / "inner_predictions.csv"
            if file_hash(path) != config["inner_prediction_hashes"][str(number)]:
                raise ValueError("Inner donor predictions changed")
            inner = pd.read_csv(path, float_precision="round_trip")
            np.testing.assert_array_equal(inner.row_id, donors)
            np.testing.assert_array_equal(inner.source_row, donors + 1)
            components = inner[parent_config["members"]].to_numpy()
            if not np.all((components >= 1) & (components <= 5)):
                raise ValueError("Invalid inner predictions")
            if by_proxy:
                with threadpool_limits(limits=1):
                    signal[valid] = fold_correction(root, config, int(number), X, y, fit, donors,
                        outer_train, valid, base.prediction.to_numpy()[valid], inner, parent_config,
                        folder / "folds" / f"fold_{number}")
            elif by_session:
                global_w, pooled_w = group_weights(
                    inner[parent_config["members"]], y[donors], groups[donors],
                    parent_config["weight_penalty"], settings,
                )
                # The initial submission keeps the two anchor shares fixed.
                # Only the remaining share can change relative to its global weights.
                free_share = 1 - sum(parent_config["fixed_weights"].values())
                weight_delta = pooled_w[groups[valid]] - global_w
                signal[valid] = free_share * (members.iloc[valid].to_numpy() * weight_delta).sum(axis=1)
                for group, weights in enumerate(pooled_w):
                    weight_rows.append(dict(fold=int(number), group=group,
                                            **dict(zip(parent_config["members"], weights))))
            else:
                # None of the five inner models trained on a donor or outer validation label.
                residual = y[donors] - components.mean(axis=1)
                with threadpool_limits(limits=1):
                    signal[valid] = neighbor_signal(
                        x[valid], x[donors], np.nanmean(x[fit], axis=0), residual,
                        settings["neighbors"], settings["overlap_shrinkage"],
                    )

        if by_proxy:
            raw = base.prediction.to_numpy() + signal
        elif by_session:
            raw = base.prediction.to_numpy() + signal
            pd.DataFrame(weight_rows).to_csv(folder / "group_weights.csv", index=False)
        else:
            raw = base.prediction.to_numpy() + settings["correction_weight"] * signal
        pred = clip_predictions(raw)
        result = base.assign(prediction_raw=raw, prediction=pred,
                             parent_prediction=base.prediction)
        signal_name = "proxy_correction" if by_proxy else ("session_delta" if by_session else "neighbor_signal")
        result[signal_name] = signal
        validate_pair(base, result, folds, y)
        if reproduction_of:
            old = pd.read_csv(out / reproduction_of / "oof_predictions.csv")
            np.testing.assert_allclose(old.prediction, pred, rtol=0, atol=1e-12)
        scores, metrics = blend_scores(base, pred)
        baseline, _ = blend_scores(base, base.prediction.to_numpy())
        raw_scores, raw_metrics = blend_scores(base, raw)
        scores["n_train"] = len(y) - scores.n_valid
        scores["raw_rmse"] = raw_scores.rmse
        scores["n_clipped"] = result.assign(clipped=raw != pred).groupby("fold").clipped.sum().to_numpy()
        scores["parent_rmse"] = baseline.rmse
        scores["gain"] = scores.parent_rmse - scores.rmse
        metrics.update(raw_oof_rmse=raw_metrics["overall_oof_rmse"], n_clipped=int((raw != pred).sum()),
                       parent_oof_rmse=rmse(y, base.prediction), folds_improved=int((scores.gain > 0).sum()),
                       signal_residual_correlation=float(np.corrcoef(signal, y - base.prediction)[0, 1]))
        result.to_csv(folder / "oof_predictions.csv", index=False, float_format="%.17g")
        scores.to_csv(folder / "fold_metrics.csv", index=False)
        folds.to_csv(folder / "outer_folds.csv", index=False)
        write_json(folder / "metrics.json", metrics)
        write_json(folder / "hyperparameters.json", settings)
        record.update(status="complete", hyperparameters=settings)
        write_json(folder / "metadata.json", record)
        model = config["model"]
        row = {name: record[name] for name in ["experiment_id", "created_at_utc", "cv_id", "code_hash"]}
        row.update(model_key=model["key"], model_type=model["type"], model_name=model["name"],
                   features=model["features"], preprocessing=model["preprocessing"],
                   random_seed=config["cv"]["random_state"], cv_settings=json.dumps(config["cv"]),
                   hyperparameters=json.dumps(settings), reproduction_of=reproduction_of or "")
        for key in ["mean_cv_rmse", "std_cv_rmse", "overall_oof_rmse", "training_rmse", "raw_oof_rmse", "n_clipped"]:
            row[key] = metrics[key]
        row.update({f"fold_{int(s.fold)}_rmse": s.rmse for s in scores.itertuples()})
        append_experiment(root, row)
    except Exception as exc:
        record.update(status="failed", error=str(exc))
        write_json(folder / "metadata.json", record)
        raise
    return record["experiment_id"]

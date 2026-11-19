"""Bounded temporal-feature pilot inside one outer training fold, not full OOF CV."""

from copy import deepcopy
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, train_test_split
from threadpoolctl import threadpool_limits

from competition.tracking import (
    start_experiment,
    append_experiment,
    file_hash,
    write_json,
)
from competition.validation import (
    load_or_create_folds,
    clip_predictions,
    clipped_rmse,
    rmse,
)
from competition.xgb_tuning import candidate_parameters, fit_inner_candidate


def pilot_partitions(assignments, settings, inner_cv):
    """Isolate outer fold 1, then split its training rows into development/confirmation."""
    unused = assignments.loc[
        assignments.fold.eq(settings["isolation_outer_fold"]), "row_id"
    ].to_numpy()
    eligible = assignments.loc[
        ~assignments.fold.eq(settings["isolation_outer_fold"]), "row_id"
    ].to_numpy()
    development, confirmation = train_test_split(
        eligible,
        test_size=settings["confirmation_fraction"],
        shuffle=True,
        random_state=settings["random_state"],
    )
    development, confirmation = np.sort(development), np.sort(confirmation)
    splits = list(KFold(**inner_cv).split(development))
    assert not set(development) & set(confirmation) and not set(eligible) & set(unused)
    assert set(development) | set(confirmation) == set(eligible)
    roles = assignments.copy()
    roles["pilot_role"] = "outer_unused"
    roles.loc[roles.row_id.isin(development), "pilot_role"] = "development"
    roles.loc[roles.row_id.isin(confirmation), "pilot_role"] = "confirmation"
    inner = pd.concat(
        [
            pd.DataFrame(
                {
                    "row_id": development[valid],
                    "source_row": development[valid] + 1,
                    "inner_fold": fold,
                }
            )
            for fold, (_, valid) in enumerate(splits, 1)
        ],
        ignore_index=True,
    )
    return development, confirmation, splits, roles, inner


def prepare_inputs(root, config):
    """Use the shared training loader/feature selector; never request test predictors."""
    from competition.train import load_training_data, load_training_features

    ratings, target, base_hashes = load_training_data(root)
    assignments, base_cv_id = load_or_create_folds(
        root, len(target), config["cv"], base_hashes
    )
    if base_cv_id != config["temporal_features"]["existing_cv_id"]:
        raise ValueError("Existing external fold identity changed")
    models = config.get("models", [config.get("model")])
    features = {}
    hashes = dict(base_hashes)
    for model in models:
        local = dict(config, model=model)
        selected, extra = load_training_features(root, local, ratings)
        if any(
            name in hashes and hashes[name] != digest for name, digest in extra.items()
        ):
            raise ValueError("Training inputs changed during loading")
        hashes.update(extra)
        features[model["key"]] = selected
    # The control also records date fingerprints as common round provenance.
    # A control-only archive replay reads/checks those files but never uses them as X.
    for name in ["train_dates_all.txt", "train_y_date.txt"]:
        hashes[name] = file_hash(root / "data/raw" / name)
    development, confirmation, splits, roles, inner = pilot_partitions(
        assignments, config["pilot"], config["xgboost_search"]["inner_cv"]
    )
    identity = {
        "base_cv_id": base_cv_id,
        "pilot": config["pilot"],
        "inner_cv": config["xgboost_search"]["inner_cv"],
        "development": development.tolist(),
        "confirmation": confirmation.tolist(),
    }
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[
        :16
    ]
    return {
        "features": features,
        "target": target,
        "missing": ratings.isna().sum(axis=1),
        "hashes": hashes,
        "base_cv_id": base_cv_id,
        "cv_id": "pilot_confirmation_" + digest,
        "development": development,
        "confirmation": confirmation,
        "splits": splits,
        "roles": roles,
        "inner": inner,
    }


def validate_comparison_references(root, config, context):
    """Reject incompatible saved controls before fitting a new combined variant."""
    for experiment_id in config.get("comparison_experiments", {}).values():
        if Path(experiment_id).name != experiment_id:
            raise ValueError("Comparison reference must be an experiment ID")
        folder = root / "outputs/experiments" / experiment_id
        for name, digest in config["comparison_parent_hashes"][experiment_id].items():
            if file_hash(folder / name) != digest:
                raise ValueError("Saved comparison artifact changed")
        previous = json.loads((folder / "config.json").read_text())
        metadata = json.loads((folder / "metadata.json").read_text())
        if (
            metadata["status"] != "complete"
            or metadata["base_cv_id"] != context["base_cv_id"]
        ):
            raise ValueError(
                "Comparison reference is incomplete or uses different outer folds"
            )
        if metadata["data_hashes"] != context["hashes"]:
            raise ValueError("Comparison inputs differ")
        for key in ["cv", "temporal_features", "xgboost_search", "resolved_candidates"]:
            if previous[key] != config[key]:
                raise ValueError(
                    "Comparison search or feature definitions differ: " + key
                )
        for key in ["isolation_outer_fold", "confirmation_fraction", "random_state"]:
            if previous["pilot"][key] != config["pilot"][key]:
                raise ValueError("Comparison partition settings differ")
        pd.testing.assert_frame_equal(
            pd.read_csv(folder / "pilot_partitions.csv"), context["roles"]
        )
        pd.testing.assert_frame_equal(
            pd.read_csv(folder / "inner_folds.csv"), context["inner"]
        )


def timed_inner_fit(features, target, training, validation, parameters, settings):
    """Reuse the established clipped-RMSE early-stopping implementation."""
    started = time.monotonic()
    result = fit_inner_candidate(
        features, target, training, validation, parameters, settings
    )
    return dict(result, fit_seconds=time.monotonic() - started)


def choose_candidate_count(benchmark_seconds, settings, model_count, inner_folds):
    """Adapt workload using elapsed time only, not scores, before comparing variants."""
    available = settings["training_budget_seconds"] - settings["budget_reserve_seconds"]
    admissible = [
        count
        for count in settings["candidate_counts"]
        if benchmark_seconds
        * settings["timing_safety_multiplier"]
        * count
        * model_count
        * inner_folds
        <= available
    ]
    if not admissible:
        raise TimeoutError(
            "Even the smallest balanced pilot exceeds the conservative time estimate"
        )
    return max(admissible)


def search_candidates(
    features,
    target,
    splits,
    candidates,
    settings,
    deadline,
    checkpoint=None,
    cached=None,
    resume_history=None,
):
    """Score the same candidates on every inner fold; confirmation is not accepted."""
    rows = []
    saved = {}
    if resume_history is not None and not resume_history.empty:
        if resume_history.duplicated(["candidate_id", "inner_fold"]).any():
            raise ValueError("Duplicate inner checkpoint rows")
        for record in resume_history.to_dict("records"):
            key = (int(record["candidate_id"]), int(record["inner_fold"]))
            if key[0] not in range(len(candidates)) or key[1] not in range(
                1, len(splits) + 1
            ):
                raise ValueError("Unexpected candidate or fold in inner checkpoint")
            if any(
                not np.isclose(record[name], value, rtol=1e-12, atol=1e-12)
                for name, value in candidates[key[0]].items()
            ):
                raise ValueError("Inner checkpoint parameters changed")
            saved[key] = record
    for candidate_id, parameters in enumerate(candidates):
        for inner_fold, (training, validation) in enumerate(splits, 1):
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    "Pilot wall-time budget exhausted before the next fit"
                )
            if (candidate_id, inner_fold) in saved:
                rows.append(saved[(candidate_id, inner_fold)])
                continue
            if (
                cached
                and cached["candidate_id"] == candidate_id
                and cached["inner_fold"] == inner_fold
            ):
                result = cached["result"]
            else:
                result = timed_inner_fit(
                    features, target, training, validation, parameters, settings
                )
            rows.append(
                {
                    "candidate_id": candidate_id,
                    "inner_fold": inner_fold,
                    **parameters,
                    **result,
                }
            )
        if checkpoint:
            pd.DataFrame(rows).to_csv(checkpoint, index=False)
        print(
            f"Completed candidate {candidate_id+1}/{len(candidates)} on all {len(splits)} inner folds",
            flush=True,
        )
    history = pd.DataFrame(rows)
    means = history.groupby("candidate_id").rmse.mean()
    chosen = int(means.idxmin())
    history["mean_inner_rmse"] = history.candidate_id.map(means)
    history["selected"] = history.candidate_id.eq(chosen)
    parameters = dict(
        candidates[chosen],
        n_estimators=int(
            np.rint(history.loc[history.selected, "best_n_estimators"].median())
        ),
        objective="reg:squarederror",
        tree_method="hist",
        device="cpu",
        n_jobs=1,
        random_state=settings["random_state"],
        verbosity=0,
    )
    return parameters, history


def register_pilot(root, config, context, deadline, cached=None, reproduction_of=None):
    """Save a completed pilot in the existing ledger with full-CV fields left empty."""
    from competition.train import build_pipeline

    model = config["model"]
    features = context["features"][model["key"]]
    dev, confirm = context["development"], context["confirmation"]
    target = context["target"]
    started = time.monotonic()
    folder, metadata = start_experiment(
        root, config, context["cv_id"], context["hashes"], reproduction_of
    )
    try:
        context["roles"].to_csv(folder / "pilot_partitions.csv", index=False)
        context["inner"].to_csv(folder / "inner_folds.csv", index=False)
        write_json(folder / "feature_columns.json", list(features.columns))
        parameters, history = search_candidates(
            features.iloc[dev],
            target[dev],
            context["splits"],
            config["resolved_candidates"],
            config["xgboost_search"],
            deadline,
            folder / "search_checkpoint.csv",
            cached,
        )
        if time.monotonic() >= deadline:
            raise TimeoutError("Budget exhausted before final development refit")
        # All settings and the tree count are frozen before the confirmation labels
        # are scored. No eval_set is used for this development-set refit.
        pipeline = build_pipeline(dict(model, type="xgboost"))
        pipeline.set_params(
            **{"model__" + name: value for name, value in parameters.items()}
        )
        pipeline.fit(features.iloc[dev], target[dev])
        raw = pipeline.predict(features.iloc[confirm])
        train_raw = pipeline.predict(features.iloc[dev])
        bounded = clip_predictions(raw)
        prediction = pd.DataFrame(
            {
                "row_id": confirm,
                "source_row": confirm + 1,
                "target": target[confirm],
                "prediction_raw": raw,
                "prediction": bounded,
                "n_missing": context["missing"].iloc[confirm].to_numpy(),
            }
        )
        chosen = history.loc[history.selected]
        metrics = {
            "evaluation_scope": config["pilot"]["evaluation_scope"],
            "pilot_confirmation_rmse": rmse(target[confirm], bounded),
            "pilot_confirmation_raw_rmse": rmse(target[confirm], raw),
            "n_confirmation": len(confirm),
            "n_development": len(dev),
            "n_outer_unused": int(context["roles"].pilot_role.eq("outer_unused").sum()),
            "selected_inner_mean_rmse": float(chosen.rmse.mean()),
            "selected_inner_std_rmse": float(chosen.rmse.std(ddof=1)),
            "development_training_rmse": clipped_rmse(target[dev], train_raw),
            "n_clipped": int(np.count_nonzero(raw != bounded)),
            "candidates": len(config["resolved_candidates"]),
            "inner_fits": len(history),
            "tree_cap_extensions": int(history.cap_extensions.sum()),
            "elapsed_seconds": time.monotonic() - started,
        }
        if reproduction_of:
            original = root / "outputs/experiments" / reproduction_of
            previous = pd.read_csv(original / "confirmation_predictions.csv")
            for name in prediction.columns:
                np.testing.assert_allclose(
                    prediction[name], previous[name], rtol=1e-12, atol=1e-12
                )
            old_search = pd.read_csv(original / "inner_search.csv")
            for name in [
                "candidate_id",
                "inner_fold",
                "rmse",
                "raw_rmse",
                "best_n_estimators",
                "selected",
            ]:
                np.testing.assert_allclose(
                    history[name], old_search[name], rtol=1e-12, atol=1e-12
                )
            write_json(
                folder / "reproduction_check.json",
                {
                    "verified": True,
                    "reproduction_of": reproduction_of,
                    "scope": "full single-variant pilot search, development refit and confirmation predictions",
                    "atol": 1e-12,
                    "rtol": 1e-12,
                },
            )
        if any(
            file_hash(root / "data/raw" / name) != value
            for name, value in context["hashes"].items()
        ):
            raise ValueError("Training inputs changed during the pilot")
        prediction.to_csv(
            folder / "confirmation_predictions.csv", index=False, float_format="%.17g"
        )
        history.to_csv(folder / "inner_search.csv", index=False, float_format="%.17g")
        write_json(folder / "metrics.json", metrics)
        write_json(folder / "hyperparameters.json", parameters)
        metadata.update(
            status="complete",
            elapsed_seconds=metrics["elapsed_seconds"],
            hyperparameters=parameters,
            pipeline=repr(pipeline),
            base_cv_id=context["base_cv_id"],
            evaluation_scope=metrics["evaluation_scope"],
        )
        write_json(folder / "metadata.json", metadata)
        # Do not put internal pilot scores into outer-fold/OOF columns. A central
        # row registers the experiment; its pilot metrics stay explicitly named.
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
                *[f"fold_{fold}_rmse" for fold in range(1, 11)],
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
        row = {name: "" for name in fields}
        row.update(
            experiment_id=metadata["experiment_id"],
            model_key=model["key"],
            model_name=model["name"],
            model_type="xgboost_pilot",
            created_at_utc=metadata["created_at_utc"],
            features=model["features"],
            preprocessing=model["preprocessing"],
            random_seed=42,
            cv_id=context["cv_id"],
            code_hash=metadata["code_hash"],
            reproduction_of=reproduction_of or "",
            hyperparameters=json.dumps(
                {"selected_parameters": parameters, "pilot_metrics": metrics},
                sort_keys=True,
            ),
            cv_settings=json.dumps(
                {
                    "scope": metrics["evaluation_scope"],
                    "outer_isolation": config["cv"],
                    "pilot": config["pilot"],
                    "inner": config["xgboost_search"]["inner_cv"],
                },
                sort_keys=True,
            ),
        )
        append_experiment(root, row)
    except Exception as error:
        metadata.update(status="failed", error=str(error))
        write_json(folder / "metadata.json", metadata)
        raise
    print("Completed pilot variant: " + model["key"], flush=True)
    return metadata["experiment_id"]


def run_round(root, configuration, model_key=None, reproduction_of=None):
    """Time one reusable fit, then run a balanced, bounded pilot; no outer evaluation."""
    root = Path(root)
    config = deepcopy(configuration)
    started = time.monotonic()
    deadline = started + config["pilot"]["training_budget_seconds"]
    models = config.get("models", [config.get("model")])
    if model_key:
        models = [model for model in models if model["key"] == model_key]
    if not models or any(model is None for model in models):
        raise ValueError("No matching pilot model")
    context = prepare_inputs(root, dict(config, models=models))
    validate_comparison_references(root, config, context)
    benchmark = None
    timing = None
    with threadpool_limits(limits=1):
        if "resolved_candidates" not in config:
            candidates = candidate_parameters(config["xgboost_search"])
            benchmark_key = max(
                context["features"], key=lambda key: context["features"][key].shape[1]
            )
            dev = context["development"]
            training, validation = context["splits"][0]
            result = timed_inner_fit(
                context["features"][benchmark_key].iloc[dev],
                context["target"][dev],
                training,
                validation,
                candidates[2],
                config["xgboost_search"],
            )
            count = choose_candidate_count(
                result["fit_seconds"],
                config["pilot"],
                len(models),
                len(context["splits"]),
            )
            config["resolved_candidates"] = candidates[:count]
            benchmark = {"candidate_id": 2, "inner_fold": 1, "result": result}
            timing = {
                "benchmark_variant": benchmark_key,
                "benchmark_seconds": result["fit_seconds"],
                "candidates_per_variant": count,
                "planned_inner_fits": count * len(models) * len(context["splits"]),
                "conservative_estimated_seconds": result["fit_seconds"]
                * config["pilot"]["timing_safety_multiplier"]
                * count
                * len(models)
                * len(context["splits"]),
                "benchmark_reused": True,
            }
            print("Timing plan: " + json.dumps(timing), flush=True)
        ids = []
        for model in models:
            single = deepcopy(config)
            single.pop("models", None)
            single["model"] = model
            cached = (
                benchmark
                if benchmark and model["key"] == timing["benchmark_variant"]
                else None
            )
            ids.append(
                register_pilot(root, single, context, deadline, cached, reproduction_of)
            )
    if "models" in configuration and not model_key and not reproduction_of:
        output = root / "outputs/experiments"
        manifest = {
            "experiment_ids": ids,
            "base_cv_id": context["base_cv_id"],
            "pilot_cv_id": context["cv_id"],
            "timing": timing,
            "total_elapsed_seconds": time.monotonic() - started,
            "evaluation_scope": config["pilot"]["evaluation_scope"],
        }
        write_json(output / f"round_{ids[0]}.json", manifest)
        write_json(output / "temporal_pilot_round.json", manifest)
    print("Saved pilot experiments: " + ", ".join(ids), flush=True)
    return ids

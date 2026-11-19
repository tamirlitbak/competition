"""Sequential, optionally checkpointed Optuna studies inside outer training data only."""

import hashlib
import json
from pathlib import Path
import pickle
import time

import numpy as np
import pandas as pd
import optuna
from optuna.trial import TrialState
from sklearn.model_selection import KFold
from xgboost import XGBRegressor

from competition.xgb_tuning import fit_inner_candidate


def suggest_parameters(trial, settings):
    """Explore depth, shrinkage, sampling and regularization, with exact-zero penalties."""
    ranges = settings["parameter_ranges"]
    parameters = {"max_depth": trial.suggest_int("max_depth", *ranges["max_depth"])}
    for name in ["learning_rate", "min_child_weight", "reg_lambda"]:
        parameters[name] = trial.suggest_float(name, *ranges[name], log=True)
    for name in ["subsample", "colsample_bytree"]:
        parameters[name] = trial.suggest_float(name, *ranges[name])
    for name in ["reg_alpha", "gamma"]:
        if settings.get("continuous_penalties", False):
            enabled = trial.suggest_categorical(name + "_enabled", [False, True])
            parameters[name] = (
                trial.suggest_float(name, *ranges[name], log=True) if enabled else 0.0
            )
        else:
            parameters[name] = trial.suggest_categorical(name, ranges[name])
    return parameters


def save_search_state(path, state):
    """Atomically save our own study/sampler state with a checksum; never load outside files."""
    payload = pickle.dumps(state, protocol=pickle.HIGHEST_PROTOCOL)
    encoded = hashlib.sha256(payload).hexdigest().encode() + b"\n" + payload
    temporary = path.with_suffix(".tmp")
    temporary.write_bytes(encoded)
    temporary.replace(path)


def load_search_state(path, identity):
    """Reject damaged checkpoints or different ordered inputs/settings before reuse."""
    digest, _, payload = path.read_bytes().partition(b"\n")
    if hashlib.sha256(payload).hexdigest().encode() != digest:
        raise ValueError("Optuna checkpoint checksum mismatch")
    state = pickle.loads(payload)
    if state["identity"] != identity:
        raise ValueError("Optuna checkpoint inputs or settings changed")
    return state


def search_identity(features, target, settings):
    """Fingerprint outer-training rows/labels only, including their exact order/schema."""
    digest = hashlib.sha256(
        pd.util.hash_pandas_object(features, index=True).to_numpy().tobytes()
    )
    digest.update(np.asarray(target, dtype=np.float64).tobytes())
    digest.update(
        json.dumps(
            {
                "columns": list(features.columns),
                "dtypes": list(map(str, features.dtypes)),
                "settings": settings,
            },
            sort_keys=True,
        ).encode()
    )
    return digest.hexdigest()


def tune_optuna(features, target, settings, checkpoint_dir=None):
    """Score all inner folds, extend by a fixed inner-only rule, then refit without eval_set.

    A saved in-memory study preserves the TPE sampler RNG, completed trials and rows.
    An interrupted trial is deterministically requested again and reuses saved inner fits.
    Historical configurations keep their original categorical penalty search behavior.
    """
    target = np.asarray(target, dtype=float)
    if len(features) != len(target) or np.isinf(features.to_numpy()).any():
        raise ValueError("Features/target must align and contain no infinite values")
    if (
        not 0 < settings["n_trials"] <= settings["max_trials"]
        or settings["extension_trials"] <= 0
        or (
            settings["max_trials"] > settings["n_trials"]
            and settings["extension_trials"] >= settings["n_trials"]
        )
    ):
        raise ValueError("Invalid Optuna trial/block counts")
    splits = list(KFold(**settings["inner_cv"]).split(features))
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    directory = Path(checkpoint_dir) if checkpoint_dir is not None else None
    identity = search_identity(features, target, settings)
    state_path = directory / "search_state.bin" if directory else None
    pending_path = directory / "in_progress.bin" if directory else None
    if directory:
        directory.mkdir(parents=True, exist_ok=True)
    if state_path and state_path.exists():
        state = load_search_state(state_path, identity)
        study, history, target_count = (
            state["study"],
            state["history"],
            state["target_trials"],
        )
        print(
            f"Restored Optuna study with {len(study.get_trials(states=[TrialState.COMPLETE]))} completed trials",
            flush=True,
        )
    else:
        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(
                seed=settings["random_state"],
                n_startup_trials=settings["n_startup_trials"],
            ),
        )
        common = {
            "learning_rate": 0.05,
            "min_child_weight": 10.0,
            "subsample": 0.85,
            "colsample_bytree": 0.8,
            "reg_lambda": 10.0,
            "reg_alpha": 0.0,
            "gamma": 0.0,
        }
        anchors = settings.get(
            "anchors", [dict(common, max_depth=depth) for depth in [1, 2, 3, 5]]
        )
        for anchor in anchors:
            queued = dict(anchor)
            if settings.get("continuous_penalties", False):
                for name in ["reg_alpha", "gamma"]:
                    queued[name + "_enabled"] = queued[name] > 0
                    if queued[name] == 0:
                        queued.pop(name)
            study.enqueue_trial(queued)
        history = []
        target_count = settings["n_trials"]

    def save_state(current_study):
        if state_path:
            save_search_state(
                state_path,
                {
                    "identity": identity,
                    "study": current_study,
                    "history": history,
                    "target_trials": target_count,
                },
            )

    def objective(trial):
        parameters = suggest_parameters(trial, settings)
        trial.set_user_attr("model_parameters", parameters)
        pending = (
            pd.DataFrame(load_search_state(pending_path, identity)["rows"])
            if pending_path and pending_path.exists()
            else pd.DataFrame()
        )
        cache = {}
        if not pending.empty:
            if (
                pending.candidate_id.nunique() != 1
                or pending.inner_fold.duplicated().any()
            ):
                raise ValueError("Invalid pending Optuna trial checkpoint")
            number = int(pending.candidate_id.iloc[0])
            if number > trial.number:
                raise ValueError("Pending trial is ahead of saved sampler state")
            if number == trial.number:
                for row in pending.to_dict("records"):
                    if int(row["inner_fold"]) not in range(1, len(splits) + 1) or any(
                        not np.isclose(row[name], value, atol=1e-12, rtol=1e-12)
                        for name, value in parameters.items()
                    ):
                        raise ValueError(
                            "Resampled trial differs from pending parameters"
                        )
                    cache[int(row["inner_fold"])] = row
        rows = []
        for inner_fold, (training, validation) in enumerate(splits, 1):
            if inner_fold in cache:
                rows.append(cache[inner_fold])
            else:
                started = time.monotonic()
                result = fit_inner_candidate(
                    features, target, training, validation, parameters, settings
                )
                rows.append(
                    {
                        "candidate_id": trial.number,
                        "inner_fold": inner_fold,
                        "stage": "optuna",
                        **parameters,
                        **result,
                        "fit_seconds": time.monotonic() - started,
                    }
                )
            if pending_path:
                save_search_state(pending_path, {"identity": identity, "rows": rows})
        score = float(np.mean([row["rmse"] for row in rows]))
        for row in rows:
            row["mean_inner_rmse"] = score
            row["std_inner_rmse"] = float(np.std([r["rmse"] for r in rows], ddof=1))
        history.extend(rows)
        return score

    def checkpoint_callback(current_study, trial):
        save_state(current_study)
        if pending_path:
            pending_path.unlink(missing_ok=True)
            progress = {
                "completed_trials": len(
                    current_study.get_trials(states=[TrialState.COMPLETE])
                ),
                "target_trials": target_count,
                "best_inner_rmse": current_study.best_value,
                "latest_trial": trial.number,
                "latest_inner_rmse": trial.value,
            }
            path = directory / "progress.json"
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(progress, indent=2) + "\n")
            temporary.replace(path)
        if (trial.number + 1) % 5 == 0:
            print(
                f"Optuna completed {trial.number+1} trials; best inner RMSE={current_study.best_value:.6f}",
                flush=True,
            )

    block = settings["extension_trials"]
    while True:
        completed = study.get_trials(states=[TrialState.COMPLETE])
        remaining = target_count - len(completed)
        if remaining > 0:
            study.optimize(
                objective, n_trials=remaining, n_jobs=1, callbacks=[checkpoint_callback]
            )
        values = [
            trial.value for trial in study.get_trials(states=[TrialState.COMPLETE])
        ]
        if len(values) >= settings["max_trials"]:
            break
        improvement = min(values[:-block]) - min(values[-block:])
        if improvement < settings["extension_min_improvement"]:
            break
        target_count = min(target_count + block, settings["max_trials"])
        save_state(study)
        print(
            f"Extending Optuna to {target_count} trials using INNER improvement {improvement:.6f}",
            flush=True,
        )
    history = pd.DataFrame(history)
    history["selected"] = history.candidate_id.eq(study.best_trial.number)
    history["evaluated_folds"] = len(splits)
    history["finalist"] = True
    selected = history.loc[history.selected]
    parameters = {
        **study.best_trial.user_attrs["model_parameters"],
        "n_estimators": int(np.rint(selected.best_n_estimators.median())),
        "objective": "reg:squarederror",
        "tree_method": "hist",
        "device": "cpu",
        "n_jobs": 1,
        "random_state": settings["random_state"],
        "verbosity": 0,
    }
    fitted = XGBRegressor(**parameters).fit(features, target)
    assignments = pd.concat(
        [
            pd.DataFrame({"inner_fold": fold, "row_id": valid, "role": "validation"})
            for fold, (_, valid) in enumerate(splits, 1)
        ],
        ignore_index=True,
    )
    print(
        f'Optuna: {len(study.get_trials(states=[TrialState.COMPLETE]))} trials, best={study.best_value:.6f}, depth={parameters["max_depth"]}, trees={parameters["n_estimators"]}',
        flush=True,
    )
    return fitted, parameters, history, assignments

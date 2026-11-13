"""Sequential Optuna studies inside outer training data only."""

import numpy as np
import pandas as pd
import optuna
from sklearn.model_selection import KFold
from xgboost import XGBRegressor

from competition.xgb_tuning import fit_inner_candidate


def suggest_parameters(trial, settings):
    """Explore shallow and deeper interactions with shrinkage and regularization."""
    ranges = settings["parameter_ranges"]
    parameters = {"max_depth": trial.suggest_int("max_depth", *ranges["max_depth"])}
    for name in ["learning_rate", "min_child_weight", "reg_lambda"]:
        parameters[name] = trial.suggest_float(name, *ranges[name], log=True)
    for name in ["subsample", "colsample_bytree"]:
        parameters[name] = trial.suggest_float(name, *ranges[name])
    for name in ["reg_alpha", "gamma"]:
        parameters[name] = trial.suggest_categorical(name, ranges[name])
    return parameters


def tune_optuna(features, target, settings):
    """Score every trial on all inner folds, then refit without an eval_set.

    There is no pruning or first-fold screening. TPE studies are sequential and
    seeded; independent outer folds may run in separate processes. A prespecified
    extra block is triggered only by continued improvement of INNER scores.
    """
    target = np.asarray(target, dtype=float)
    if len(features) != len(target) or np.isinf(features.to_numpy()).any():
        raise ValueError("Features/target must align and contain no infinite values")
    splits = list(KFold(**settings["inner_cv"]).split(features))
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(
            seed=settings["random_state"], n_startup_trials=settings["n_startup_trials"]
        ),
    )
    # Fixed anchors are shared across all feature configurations, not transferred
    # from a winner chosen using any outer-validation outcomes.
    common = {
        "learning_rate": 0.05,
        "min_child_weight": 10.0,
        "subsample": 0.85,
        "colsample_bytree": 0.8,
        "reg_lambda": 10.0,
        "reg_alpha": 0.0,
        "gamma": 0.0,
    }
    for depth in [1, 2, 3, 5]:
        study.enqueue_trial(dict(common, max_depth=depth))
    history = []

    def objective(trial):
        parameters = suggest_parameters(trial, settings)
        rows = []
        for inner_fold, (training, validation) in enumerate(splits, start=1):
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
                }
            )
        score = float(np.mean([row["rmse"] for row in rows]))
        for row in rows:
            row["mean_inner_rmse"] = score
            row["std_inner_rmse"] = float(np.std([r["rmse"] for r in rows], ddof=1))
        history.extend(rows)
        if (trial.number + 1) % 8 == 0:
            print(
                f"Optuna completed {trial.number + 1} trials; latest inner RMSE={score:.6f}",
                flush=True,
            )
        return score

    study.optimize(objective, n_trials=settings["n_trials"], n_jobs=1)
    # A plateau rule is specified before observing outer results, with a finite guard.
    block = settings["extension_trials"]
    while len(study.trials) < settings["max_trials"]:
        values = [trial.value for trial in study.trials]
        previous = min(values[:-block])
        improvement = previous - min(values[-block:])
        if improvement < settings["extension_min_improvement"]:
            break
        study.optimize(
            objective,
            n_trials=min(block, settings["max_trials"] - len(values)),
            n_jobs=1,
        )
    history = pd.DataFrame(history)
    history["selected"] = history.candidate_id.eq(study.best_trial.number)
    history["evaluated_folds"] = len(splits)
    history["finalist"] = True
    selected = history.loc[history.selected]
    parameters = {
        **study.best_params,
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
        f"Optuna: {len(study.trials)} trials, best={study.best_value:.6f}, "
        f"depth={parameters['max_depth']}, trees={parameters['n_estimators']}",
        flush=True,
    )
    return fitted, parameters, history, assignments

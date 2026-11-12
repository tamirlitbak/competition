"""Nested XGBoost search on the original rating columns, with native missing values."""

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from xgboost import XGBRegressor

from competition.validation import clipped_rmse, rmse


PARAMETER_NAMES = ["max_depth", "learning_rate", "min_child_weight", "subsample",
                   "colsample_bytree", "reg_lambda", "reg_alpha", "gamma"]


def candidate_parameters(settings: dict) -> list[dict]:
    """Combine interpretable anchors with reproducible log-uniform random candidates."""
    rng = np.random.default_rng(settings["random_state"])
    ranges = settings["parameter_ranges"]
    common = {"learning_rate": 0.05, "min_child_weight": 10.0, "subsample": 0.85,
              "colsample_bytree": 0.8, "reg_lambda": 10.0, "reg_alpha": 0.0, "gamma": 0.0}
    # Include an additive stump baseline and progressively more interaction flexibility.
    candidates = [dict(common, max_depth=depth) for depth in [1, 2, 3, 5]]
    for _ in range(settings["n_random_candidates"]):
        parameters = {"max_depth": int(rng.integers(ranges["max_depth"][0], ranges["max_depth"][1] + 1))}
        for name in ["learning_rate", "min_child_weight", "reg_lambda"]:
            low, high = ranges[name]
            parameters[name] = float(np.exp(rng.uniform(np.log(low), np.log(high))))
        for name in ["subsample", "colsample_bytree"]:
            parameters[name] = float(rng.uniform(*ranges[name]))
        # Exact zero is useful for L1/gamma; positive values cover several magnitudes.
        for name in ["reg_alpha", "gamma"]:
            low, high = ranges[name]
            parameters[name] = (0.0 if rng.random() < 0.35 else
                                float(np.exp(rng.uniform(np.log(low), np.log(high)))))
        candidates.append(parameters)
    return candidates


def fit_inner_candidate(features, target, training, validation, parameters, settings):
    """Choose tree count on an inner validation fold, extending a reached round cap."""
    round_cap = int(settings["max_rounds"])
    extensions = 0
    while True:
        estimator = XGBRegressor(
            **parameters, objective="reg:squarederror", tree_method="hist", device="cpu",
            n_jobs=1, random_state=settings["random_state"], n_estimators=round_cap,
            eval_metric=clipped_rmse, early_stopping_rounds=settings["early_stopping_rounds"],
            verbosity=0,
        )
        estimator.fit(features.iloc[training], target[training],
                      eval_set=[(features.iloc[validation], target[validation])], verbose=False)
        fitted_rounds = estimator.get_booster().num_boosted_rounds()
        cap_reached = fitted_rounds == round_cap
        if not cap_reached or round_cap >= settings["max_rounds_limit"]:
            break
        round_cap = min(round_cap * 2, settings["max_rounds_limit"])
        extensions += 1
    if cap_reached:
        raise RuntimeError("Inner early stopping reached the maximum round limit; expand settings before evaluation")
    # sklearn predict uses best_iteration automatically when early stopping was fitted.
    raw_prediction = estimator.predict(features.iloc[validation])
    return {
        "rmse": clipped_rmse(target[validation], raw_prediction),
        "raw_rmse": rmse(target[validation], raw_prediction),
        "best_n_estimators": int(estimator.best_iteration + 1),
        "fitted_n_estimators": int(fitted_rounds), "round_cap": round_cap,
        "cap_reached": bool(cap_reached), "cap_extensions": extensions,
        "n_train": len(training), "n_valid": len(validation),
    }


def tune_xgboost(features, target, settings: dict):
    """Screen candidates, confirm finalists on three folds, then refit outer training data.

    The caller passes only its outer training rows. Screening and early stopping use
    inner labels; their scores are tuning diagnostics rather than unbiased estimates.
    The outer validation set is not accepted by this function.
    """
    target = np.asarray(target, dtype=float)
    if features.shape[1] != 99 or len(features) != len(target):
        raise ValueError("XGBoost requires exactly the 99 original predictor columns")
    observed = features.to_numpy(dtype=float)
    if np.isinf(observed).any() or not np.isin(observed[np.isfinite(observed)], [1, 2, 3, 4, 5]).all():
        raise ValueError("Use original 1-5 ratings and NaN markers only")
    if not np.isfinite(target).all() or not np.isin(target, [1, 2, 3, 4, 5]).all():
        raise ValueError("Targets must be observed ratings from 1 to 5")
    splits = list(KFold(**settings["inner_cv"]).split(features))
    if len(splits) < 2:
        raise ValueError("Confirmation requires at least two inner folds")
    candidates = candidate_parameters(settings)
    n_finalists = min(int(settings["n_finalists"]), len(candidates))
    if n_finalists < 1:
        raise ValueError("At least one finalist is required")
    history = []

    def evaluate(candidate_id, inner_fold, stage):
        training, validation = splits[inner_fold - 1]
        result = fit_inner_candidate(features, target, training, validation,
                                     candidates[candidate_id], settings)
        history.append({"candidate_id": candidate_id, "stage": stage,
                        "candidate_source": "anchor" if candidate_id < 4 else "random",
                        "inner_fold": inner_fold, **candidates[candidate_id],
                        "random_state": settings["random_state"], **result})

    # Screening uses the same first inner fold for every candidate, never an outer fold.
    for candidate_id in range(len(candidates)):
        evaluate(candidate_id, 1, "screen")
        if (candidate_id + 1) % 8 == 0 or candidate_id + 1 == len(candidates):
            print(f"  XGBoost inner screening: {candidate_id + 1}/{len(candidates)} candidates", flush=True)
    screen = pd.DataFrame(history).sort_values(["rmse", "candidate_id"])
    finalists = screen.head(n_finalists)["candidate_id"].tolist()
    for candidate_id in finalists:
        for inner_fold in range(2, len(splits) + 1):
            evaluate(candidate_id, inner_fold, "confirmation")
    history = pd.DataFrame(history)
    summaries = history.groupby("candidate_id")["rmse"].agg(["mean", "std", "size"])
    history["mean_inner_rmse"] = history["candidate_id"].map(summaries["mean"])
    history["std_inner_rmse"] = history["candidate_id"].map(summaries["std"])
    history["evaluated_folds"] = history["candidate_id"].map(summaries["size"])
    history["finalist"] = history["candidate_id"].isin(finalists)
    # Compare only finalists with the complete common inner-CV evaluation.
    best_id = int(summaries.loc[finalists].sort_values("mean", kind="stable").index[0])
    history["selected"] = history["candidate_id"].eq(best_id)
    selected_rows = history.loc[history["selected"]]
    n_estimators = max(1, int(np.rint(selected_rows["best_n_estimators"].median())))
    chosen_parameters = {
        **candidates[best_id], "n_estimators": n_estimators,
        "objective": "reg:squarederror", "tree_method": "hist", "device": "cpu",
        "n_jobs": 1, "random_state": settings["random_state"], "verbosity": 0,
    }
    # Refit all outer training users, with a tree count fixed by the inner search.
    # There is no eval_set and no early stopping in this final outer-training fit.
    fitted = XGBRegressor(**chosen_parameters).fit(features, target)
    assignments = pd.concat([
        pd.DataFrame({"inner_fold": fold, "row_id": validation, "role": "validation"})
        for fold, (_, validation) in enumerate(splits, start=1)
    ], ignore_index=True).sort_values("row_id").reset_index(drop=True)
    print(f"  XGBoost selected candidate {best_id}; {n_estimators} trees; "
          f"mean inner RMSE={summaries.loc[best_id, 'mean']:.6f}", flush=True)
    return fitted, chosen_parameters, history, assignments

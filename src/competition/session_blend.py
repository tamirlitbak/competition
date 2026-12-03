"""Partial pooling of ensemble weights by the number of auxiliary same-day ratings."""

import numpy as np
import pandas as pd

from competition.blending import validate_pair
from competition.research_ensemble import weights_for
from competition.temporal_features import load_temporal_inputs
from competition.tracking import file_hash


def session_groups(root, parameters, split="train"):
    _, dates, days, _ = load_temporal_inputs(root, split)
    counts = dates.eq(days, axis="index").sum(axis=1).to_numpy()
    return np.digitize(counts, parameters["upper_bounds"], right=True)


def parent_components(out, ensemble_config, config, base, folds, target):
    columns = {}
    for key in ensemble_config["members"]:
        run = ensemble_config["comparison_experiments"][key]
        if config["comparison_experiments"][key] != run:
            raise ValueError("Different saved component")
        path = out / run / "oof_predictions.csv"
        if file_hash(path) != ensemble_config["parent_hashes"][key]["oof_predictions.csv"]:
            raise ValueError(f"Changed OOF component: {key}")
        frame = pd.read_csv(path, float_precision="round_trip")
        validate_pair(base, frame, folds, target)
        columns[key] = frame.prediction.to_numpy()
    return pd.DataFrame(columns)


def group_weights(calibration, target, groups, penalty, parameters):
    """Shrink each group's simplex weights toward the incumbent calibration weights."""
    global_weight = weights_for(calibration, target, penalty)
    rows = []
    for group in range(len(parameters["upper_bounds"]) + 1):
        inside = groups == group
        n = int(inside.sum())
        local = weights_for(calibration.loc[inside], target[inside], penalty) if n else global_weight
        share = n / (n + parameters["pooling_users"])
        rows.append(global_weight + share * (local - global_weight))
    return global_weight, np.array(rows)

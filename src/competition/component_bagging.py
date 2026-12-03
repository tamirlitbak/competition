"""Replace selected Ensemble 2 component forecasts with prespecified subsample averages."""

import numpy as np
import pandas as pd

from competition.blending import blend_predictions, load_named_parents
from competition.research_ensemble import read_json
from competition.tracking import file_hash
from competition.validation import clip_predictions, subsample_rows


def replacements(base, row_weights, original, draws, full_share):
    """Use the incumbent weight of each component for each held-out user."""
    result = np.asarray(base, dtype=float).copy()
    for key, repeats in draws.items():
        mean_draw = np.mean(repeats, axis=0)
        updated = blend_predictions(original[key], mean_draw, 1 - full_share)
        result += row_weights[key].to_numpy() * (updated - original[key])
    return clip_predictions(result)


def verify_draw(folder, assignments, seed, fraction, kernel):
    """Regenerate every training sample and verify separation from the outer holdout."""
    for fold in range(1, 11):
        checkpoint = folder / "folds" / f"fold_{fold}"
        marker = read_json(checkpoint / "complete.json")
        for name, digest in marker.items():
            if file_hash(checkpoint / name) != digest:
                raise ValueError(f"Changed fold artifact: {checkpoint}/{name}")
        train = np.flatnonzero(assignments != fold)
        valid = np.flatnonzero(assignments == fold)
        expected = subsample_rows(train, fold, fraction, seed)
        rows = pd.read_csv(checkpoint / "training_rows.csv")
        np.testing.assert_array_equal(rows.row_id, expected)
        np.testing.assert_array_equal(rows.source_row, expected + 1)
        np.testing.assert_array_equal(pd.read_csv(checkpoint / "predictions.csv").row_id, valid)
        metrics = read_json(checkpoint / "metrics.json")
        if len(expected) != metrics["n_train"] or np.intersect1d(expected, valid).size:
            raise ValueError("Training rows overlap evaluation rows or have the wrong size")
        if kernel:
            from sklearn.model_selection import ShuffleSplit

            # The existing kernel selects its penalty inside this subsample.
            cfg = read_json(folder / "config.json")
            inner = cfg["inner_cv"]
            _, held = next(ShuffleSplit(n_splits=1, test_size=inner["test_size"],
                                        random_state=inner["random_state"]).split(expected))
            np.testing.assert_array_equal(pd.read_csv(checkpoint / "inner.csv").row_id, expected[held])


def prepare_bagged_ensemble(root, config):
    out = root / "outputs/experiments"
    parents = config["parents"]
    reference_id = parents["ensemble"]["experiment_id"]
    plan = config["bagging_plan"]
    if reference_id != plan["baseline_id"]:
        raise ValueError("The reference must match the prespecified ensemble")
    roles = ["ensemble", *[k for k in parents if k != "ensemble"]]
    frames, hashes, cv_id = load_named_parents(root, config, roles)
    base = frames["ensemble"]
    ensemble = read_json(out / reference_id / "config.json")
    weights = pd.read_csv(out / reference_id / "weights.csv").set_index("fold")
    np.testing.assert_allclose(weights[ensemble["members"]].sum(axis=1), 1, rtol=0, atol=1e-10)
    if (weights[ensemble["members"]] < 0).any().any():
        raise ValueError("Invalid ensemble weights")
    free_share = 1 - sum(ensemble["fixed_weights"].values())
    row_weights = weights.loc[base.fold].reset_index(drop=True) * free_share
    originals, draws = {}, {}
    components = config["model"]["replace"]
    if not components or not set(components).issubset(plan["components"]) or len(components) != len(set(components)):
        raise ValueError("Unexpected component replacement")
    for key in components:
        parent_id = parents[key]["experiment_id"]
        if parent_id != ensemble["comparison_experiments"][key]:
            raise ValueError("Component does not belong to the frozen ensemble")
        parent = read_json(out / parent_id / "config.json")["model"]
        originals[key] = frames[key].prediction.to_numpy()
        draws[key] = []
        for repeat, seed in enumerate(plan["sampling_seeds"], start=1):
            role = f"{key}_bag{repeat}"
            folder = out / parents[role]["experiment_id"]
            cfg = read_json(folder / "config.json")
            model = cfg["model"]
            sampling = dict(seed=seed, fraction=plan["sampling_fraction"])
            if (cfg["bagging_plan"] != plan or model["training_subsample"] != sampling
                    or model["key"] != role or any(model[k] != parent[k] for k in
                                                   ("type", "features", "preprocessing", "parameters"))):
                raise ValueError(f"Subsample or estimator differs from its frozen recipe: {role}")
            verify_draw(folder, base.fold.to_numpy(), seed, sampling["fraction"], model["type"] == "session_kernel")
            draws[key].append(frames[role].prediction.to_numpy())
    pred = replacements(base.prediction, row_weights, originals, draws, plan["full_fit_share"])
    params = dict(replaced_components=components, full_fit_share=plan["full_fit_share"],
                  fraction=plan["sampling_fraction"], sampling_seeds=plan["sampling_seeds"],
                  parent_experiment_ids={k: p["experiment_id"] for k, p in parents.items()})
    return base, pred, hashes, cv_id, params


def run_round(root, config):
    """Register the two component ablations and the primary joint comparison."""
    from competition.blending import run_blend
    from competition.tracking import write_json

    records = {}
    for variant in config["comparisons"]:
        single = {k: v for k, v in config.items() if k != "comparisons"}
        single["model"] = dict(key=variant["key"], name=variant["name"], type="oof_blend",
                               features="saved_component_oof", preprocessing="frozen_fold_weights",
                               replace=variant["replace"])
        records[variant["key"]] = run_blend(root, single)
    output = root / "outputs/experiments"
    ids = list(records.values())
    manifest = dict(experiment_ids=ids, runs=records)
    write_json(output / f"round_{ids[0]}.json", manifest)
    write_json(output / config["round_manifest"], manifest)
    return records

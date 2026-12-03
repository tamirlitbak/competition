"""Export the evaluated proxy-only bagging recipe using the submitted Ensemble 2 weights."""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from competition.collaborative import pack_inputs
from competition.component_bagging import prepare_bagged_ensemble
from competition.predict import write_submission
from competition.proxy_boost import ProxyBoost
from competition.research_ensemble import read_json
from competition.temporal_features import load_temporal_inputs
from competition.tracking import file_hash, write_json
from competition.validation import clip_predictions, subsample_rows


def export(root):
    out = root / "outputs/experiments"
    submissions = root / "outputs/submissions"
    run_id = read_json(root / "reports/component_bagging_round.json")["runs"]["Proxy films only"]
    run = out / run_id
    config = read_json(run / "config.json")
    meta = read_json(run / "metadata.json")
    key = "cf_proxy_boost"
    if (config["model"]["replace"] != [key] or meta["status"] != "complete"
            or meta["config_hash"] != file_hash(run / "config.json")):
        raise ValueError("Expected the completed proxy-only experiment")

    # Rebuild the evaluated recipe from its OOF parents before opening test inputs.
    base, oof, _, _, _ = prepare_bagged_ensemble(root, config)
    saved = pd.read_csv(run / "oof_predictions.csv")
    np.testing.assert_array_equal(base.source_row, saved.source_row)
    np.testing.assert_allclose(oof, saved.prediction, rtol=0, atol=2e-12)
    plan = config["bagging_plan"]
    parent_id = plan["baseline_id"]
    parent = submissions / parent_id
    manifest = read_json(parent / "manifest.json")
    scores = read_json(root / "reports/submission_scores.json")
    official = next(entry for entry in scores if entry["experiment_id"] == parent_id)
    if (file_hash(parent / "predictions.txt") != official["prediction_sha256"]
            or manifest["prediction_sha256"] != official["prediction_sha256"]
            or file_hash(parent / "components.csv") != manifest["components_sha256"]):
        raise ValueError("The reference export differs from the scored submission")

    destination = submissions / run_id
    if destination.exists():
        previous = read_json(destination / "manifest.json")
        if (previous["experiment_id"] != run_id or previous["parent_sha256"] != official["prediction_sha256"]
                or previous["config_sha256"] != meta["config_hash"] or not previous["file_hashes"]
                or any(file_hash(destination / name) != digest for name, digest in previous["file_hashes"].items())):
            raise ValueError("An existing candidate failed its integrity check")
        return destination / "predictions.txt"

    tr, td, ty, train_hashes = load_temporal_inputs(root)
    te, ed, ey, test_hashes = load_temporal_inputs(root, "test")
    target_path = root / "data/raw/train_y_rating.txt"
    train_hashes[target_path.name] = file_hash(target_path)
    if train_hashes != manifest["train_hashes"] or test_hashes != manifest["test_hashes"]:
        raise ValueError("Inputs differ from the original Ensemble 2 export")
    train, test = pack_inputs(tr, td, ty), pack_inputs(te, ed, ey)
    y = np.loadtxt(target_path)
    reference = np.loadtxt(parent / "predictions.txt")
    table = pd.read_csv(parent / "components.csv", float_precision="round_trip")
    np.testing.assert_array_equal(table.source_row, test.index.to_numpy() + 1)
    weights = pd.Series(manifest["weights"])
    np.testing.assert_allclose(table[weights.index] @ weights, reference, rtol=0, atol=2e-12)
    original = table[key].to_numpy(copy=True)
    share = plan["full_fit_share"]
    draws, source_rows = {}, {}
    for repeat, seed in enumerate(plan["sampling_seeds"], start=1):
        draw_run = out / config["parents"][f"{key}_bag{repeat}"]["experiment_id"]
        draw_config = read_json(draw_run / "config.json")["model"]
        draw_meta = read_json(draw_run / "metadata.json")
        for name in ("proxy_boost", "collaborative", "temporal_features", "validation"):
            source = f"src/competition/{name}.py"
            if file_hash(root / source) != draw_meta["source_hashes"][source]:
                raise ValueError(f"Fitting code differs from the evaluated version: {source}")
        # Fold 0 denotes final training. Outer evaluation folds are numbered 1 through 10.
        rows = subsample_rows(np.arange(len(y)), 0, plan["sampling_fraction"], seed)
        with threadpool_limits(limits=1):
            model = ProxyBoost(**draw_config["parameters"]).fit(train.iloc[rows], y[rows])
            draws[str(seed)] = clip_predictions(model.predict(test))
        source_rows[str(seed)] = rows + 1

    table[key] = share * original + (1 - share) * pd.DataFrame(draws).mean(axis=1)
    prediction = clip_predictions(table[weights.index] @ weights)
    np.testing.assert_allclose(prediction, reference + weights[key] * (table[key] - original),
                               rtol=0, atol=2e-12)
    with tempfile.TemporaryDirectory(dir=submissions) as tmp:
        stage = Path(tmp) / "candidate"
        stage.mkdir()
        table.to_csv(stage / "components.csv", index=False, float_format="%.17g")
        pd.DataFrame(draws, index=table.source_row).to_csv(stage / "proxy_predictions.csv", float_format="%.17g")
        pd.DataFrame(source_rows).to_csv(stage / "training_source_rows.csv", index=False)
        path = write_submission(prediction, stage / "predictions.txt")
        np.testing.assert_array_equal(prediction, np.loadtxt(path))
        hashes = {item.name: file_hash(item) for item in stage.iterdir()}
        write_json(stage / "manifest.json", dict(
            experiment_id=run_id, config_sha256=meta["config_hash"], parent=parent_id,
            parent_sha256=official["prediction_sha256"], weights=manifest["weights"],
            sampling_seeds=plan["sampling_seeds"], sampling_fraction=plan["sampling_fraction"],
            full_fit_share=share, final_sampling_fold=0, train_hashes=train_hashes,
            test_hashes=test_hashes, prediction_sha256=hashes[path.name], file_hashes=hashes,
            rows=len(prediction), minimum=float(prediction.min()), maximum=float(prediction.max()),
            submitted=False, test_rmse=None))
        stage.rename(destination)
    return destination / "predictions.txt"


if __name__ == "__main__":
    print(export(Path(__file__).resolve().parents[2]))

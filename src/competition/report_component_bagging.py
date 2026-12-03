"""Rebuild the focused bagging comparison and verify all reported scores from saved OOF rows."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import ShuffleSplit

from competition.blending import validate_pair
from competition.report_pairwise import paired_gain
from competition.research_ensemble import parent_data, read_json
from competition.tracking import file_hash
from competition.validation import make_fold_assignments, rmse


def generate(root):
    index = read_json(root / "reports/component_bagging_round.json")
    ids = index["runs"]
    out = root / "outputs/experiments"
    config = read_json(out / ids["Both components"] / "config.json")
    plan = config["bagging_plan"]
    ref_folder = out / plan["baseline_id"]
    original = read_json(ref_folder / "config.json")
    y = np.loadtxt(root / "data/raw/train_y_rating.txt")
    folds = make_fold_assignments(len(y), config["cv"])
    cv_id = read_json(ref_folder / "metadata.json")["cv_id"]
    before, _, base = parent_data(root, original, folds, y, cv_id)
    for role, spec in config["parents"].items():
        for name, digest in spec["artifact_hashes"].items():
            if file_hash(out / spec["experiment_id"] / name) != digest:
                raise ValueError(f"Parent artifact changed: {role}/{name}")
    # Rebuild the incumbent directly from every member, including both fixed anchors.
    weights = pd.read_csv(ref_folder / "weights.csv").set_index("fold")
    weights = weights.loc[folds.fold].reset_index(drop=True) * (1 - sum(original["fixed_weights"].values()))
    for key, share in original["fixed_weights"].items():
        weights[key] = share
    weights = weights[before.columns]
    np.testing.assert_allclose(weights.sum(axis=1), 1, rtol=0, atol=1e-12)
    baseline = (weights * before).sum(axis=1).to_numpy()
    ref = pd.read_csv(ref_folder / "oof_predictions.csv")
    validate_pair(base, ref, folds, y)
    np.testing.assert_allclose(baseline, ref.prediction, atol=2e-12, rtol=0)
    updated, component_table = {}, []
    for key in plan["components"]:
        reps = []
        for repeat in range(1, 4):
            folder = out / config["parents"][f"{key}_bag{repeat}"]["experiment_id"]
            draw = pd.read_csv(folder / "oof_predictions.csv")
            validate_pair(ref, draw, folds, y)
            reps.append(draw.prediction.to_numpy())
        mean_draw = np.mean(reps, axis=0)
        updated[key] = 0.5 * before[key] + 0.5 * mean_draw
        component_table.append(f"| {key} | {rmse(y, before[key]):.6f} | {rmse(y, mean_draw):.6f} | "
                               f"{rmse(y, updated[key]):.6f} | {weights[key].mean():.1%} |")

    scores = {"Ensemble 2": ref.prediction.to_numpy()}
    ledger = pd.read_csv(out / "experiment_log.csv").set_index("experiment_id")
    assert ledger.index.is_unique
    for label, eid in ids.items():
        folder = out / eid
        cfg = read_json(folder / "config.json")
        meta = read_json(folder / "metadata.json")
        assert meta["status"] == "complete" and file_hash(folder / "config.json") == meta["config_hash"]
        members = before.copy()
        for key in cfg["model"]["replace"]:
            members[key] = updated[key]
        actual = pd.read_csv(folder / "oof_predictions.csv")
        validate_pair(ref, actual, folds, y)
        np.testing.assert_allclose(actual.prediction, np.clip((members * weights).sum(axis=1), 1, 5),
                                   rtol=0, atol=2e-12)
        scores[label] = actual.prediction.to_numpy()
        np.testing.assert_allclose(rmse(y, scores[label]), ledger.loc[eid, "overall_oof_rmse"], rtol=0, atol=1e-12)
    by_fold = pd.DataFrame({
        name: [rmse(y[folds.fold == f], pred[folds.fold == f]) for f in range(1, 11)]
        for name, pred in scores.items()
    }, index=range(1, 11))
    for name, eid in ids.items():
        np.testing.assert_allclose(by_fold[name], pd.read_csv(out / eid / "fold_metrics.csv").sort_values("fold").rmse)
    gain, low, high = paired_gain(y, scores["Ensemble 2"], scores["Both components"])
    wins = int((by_fold["Ensemble 2"] - by_fold["Both components"] > 5e-7).sum())
    verdict = "lowered" if gain > 0 else "raised"
    rows = ["# Focused subsample averaging in Ensemble 2", "",
            f"Averaging both components {verdict} pooled OOF RMSE by **{abs(gain):.6f}** over 10,000 users. "
            f"The joint candidate improved in **{wins}/10** folds. The approximate 95% paired interval for the gain "
            f"is **[{low:+.6f}, {high:+.6f}]**.", "", "## Matched comparisons", "",
            "| Frozen ensemble | OOF RMSE | Gain vs Ensemble 2 | Approximate paired 95% interval for gain | Folds improved |",
            "| --- | ---: | ---: | ---: | ---: |"]
    for label, pred in scores.items():
        delta = rmse(y, scores["Ensemble 2"]) - rmse(y, pred)
        wins_label = "—" if label == "Ensemble 2" else f"{(by_fold['Ensemble 2'] - by_fold[label] > 5e-7).sum()}/10"
        interval = "—"
        if label != "Ensemble 2":
            _, lower, upper = paired_gain(y, scores["Ensemble 2"], pred)
            interval = f"[{lower:+.6f}, {upper:+.6f}]"
        rows.append(f"| {label} | {rmse(y, pred):.6f} | {delta:+.6f} | {interval} | {wins_label} |")
    rows += ["", "Positive gain means lower RMSE. Differences below half a millionth count as ties for fold wins. "
             "The primary comparison was both components together. The other two isolate their contributions.", "",
             "| Component alone | Original 9,000-user fit | Mean of three 6,750-user fits | Half original + half mean | Mean ensemble weight |",
             "| --- | ---: | ---: | ---: | ---: |", *component_table, "", "## Results by outer fold", "",
             "| Fold | Ensemble 2 | Both components | Gain |", "| ---: | ---: | ---: | ---: |"]
    for f, data in by_fold.iterrows():
        rows.append(f"| {f} | {data['Ensemble 2']:.6f} | {data['Both components']:.6f} | "
                    f"{data['Ensemble 2'] - data['Both components']:+.6f} |")

    # Membership in the motivating diagnostic comes solely from historical calibration draws.
    counts = np.zeros(len(y), dtype=int)
    for f in range(1, 11):
        outer = np.flatnonzero(folds.fold != f)
        _, inside = next(ShuffleSplit(**original["calibration_split"]).split(outer))
        ids_inner = pd.read_csv(ref_folder / f"folds/fold_{f}/inner_predictions.csv", usecols=["row_id"]).row_id
        np.testing.assert_array_equal(ids_inner, outer[inside])
        counts[outer[inside]] += 1
    rows += ["", "## Relation to the motivating diagnostic", "",
             "The earlier exploratory calculation mixed eight adjustable members on users with at least two saved "
             "inner holdouts. This prespecified experiment changes only two members, with three fresh, fold-local draws for everyone.", "",
             "| Prior inner holdouts | Users | Ensemble 2 | Both components | Gain |", "| --- | ---: | ---: | ---: | ---: |"]
    for label, keep in [("At least two", counts >= 2), ("Zero or one", counts < 2)]:
        old = rmse(y[keep], scores["Ensemble 2"][keep])
        new = rmse(y[keep], scores["Both components"][keep])
        rows.append(f"| {label} | {keep.sum():,} | {old:.6f} | {new:.6f} | {old-new:+.6f} |")
    rows += ["", "## Decision before submission", "",
             "Keep the submitted ensembles as the official references. The primary gain spans both improvement "
             "and deterioration within its paired uncertainty interval. The proxy-only change is worth retaining "
             "as a candidate for a future ensemble. Extensive sampling of additional members or a new submission "
             "has little support from this experiment alone.", "", "## Procedure and reproducibility", "",
             "Each shuffled seed-42 outer fold contains 9,000 training users and 1,000 evaluation users. Three "
             "fixed seeds (817, 1613 and 2903), each combined with the fold number, generated samples of 75% "
             "without replacement. The same samples were used for both components. Each learner kept its original "
             "model seed and recipe. Each kernel fit reselected its penalty on an inner split of its 6,750 users. "
             "The proxy model learned its auxiliary movie selection and residual learner inside its sample.", "",
             "For each affected component, the original bounded forecast receives one half of the weight and "
             "each of the three bounded refits receives one sixth. The other eight components and all existing "
             "outer-fold weights enter the final forecast as in Ensemble 2. The report independently reconstructs "
             "the output as a ten-component convex sum. The paired interval treats the OOF predictions as fixed. "
             "Adaptive model development, training-set overlap and hidden-test sampling add uncertainty.", "",
             "Training row IDs, outer validation forecasts and sample-specific kernel searches are saved in the "
             "six fitting experiments. Each of the three ensemble comparisons has a separate ledger entry, "
             "original-order OOF file, source snapshot and checksummed parent configuration. No test inputs were needed.", "",
             "[Frozen comparison settings](../configs/focused_component_bagging.json) · [Run index](component_bagging_round.json) · "
             "[Experiment ledger](../outputs/experiments/experiment_log.csv)", "",
             "Run from the repository root to replay an individual fitting or ensemble experiment, or to rebuild this report:", "",
             "```sh", "PYTHONPATH=src .venv/bin/python -m competition.train --reproduce EXPERIMENT_ID",
             "PYTHONPATH=src .venv/bin/python -m competition.report_component_bagging", "```", ""]
    replay_id = index["joint_replay_id"]
    replay = pd.read_csv(out / replay_id / "oof_predictions.csv")
    validate_pair(ref, replay, folds, y)
    np.testing.assert_allclose(replay.prediction, scores["Both components"], rtol=0, atol=1e-12)
    rows += ["Verification included replaying the joint comparison from its archived configuration across all "
             f"{len(y):,} users (ledger ID `{replay_id}`). Archived first-draw fits for the first outer fold "
             "of each component were also repeated. The maximum absolute difference was zero in each set of "
             "1,000 held-out predictions. The run index records these two checks.", ""]
    official = {row["experiment_id"]: row for row in read_json(root / "reports/submission_scores.json")}
    proxy_result = official.get(ids["Proxy films only"])
    if proxy_result is not None:
        test_rmse = proxy_result["test_rmse"]
        parent_test_rmse = official[plan["baseline_id"]]["test_rmse"]
        rows += ["## Official submission result", "",
                 f"The team reported a test RMSE of **{test_rmse:.5f}** for Ensemble 3 "
                 f"on {proxy_result['reported_on']}. The submitted version averaged the proxy-film component only. "
                 f"Its OOF RMSE was {rmse(y, scores['Proxy films only']):.6f}. "
                 f"The test RMSE difference from Ensemble 2 was {test_rmse - parent_test_rmse:+.5f}. "
                 "[Official scores](submission_scores.json)", ""]
    return "\n".join(rows)


if __name__ == "__main__":
    root = Path.cwd()
    (root / "reports/COMPONENT_BAGGING_RESULTS.md").write_text(generate(root))

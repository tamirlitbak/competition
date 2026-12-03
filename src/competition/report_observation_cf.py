"""Register fixed OOF blends and report the contribution of modeling rating availability."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import ShuffleSplit

from competition.blending import run_blend, validate_pair
from competition.report_pairwise import paired_gain
from competition.research_ensemble import read_json
from competition.tracking import file_hash, write_json
from competition.validation import make_fold_assignments, rmse


STAGES = {"Fixed duration": "observation_cf", "Inner stopping": "observation_cf_stopping"}
ARMS = ("Control", "Joint")
ARTIFACTS = ("config.json", "metrics.json", "metadata.json", "oof_predictions.csv",
             "outer_folds.csv", "fold_metrics.csv")


def register_blends(root):
    out = root / "outputs/experiments"
    runs = {}
    for stage, stem in STAGES.items():
        recipe = read_json(root / "configs" / f"{stem}.json")
        settings = recipe["evaluation_plan"]
        reference = settings["reference"]
        weight = settings["candidate_weight"]
        ids = read_json(out / recipe["round_manifest"])["experiment_ids"]
        if len(ids) != 2:
            raise ValueError("Expected both fitted arms")
        runs[stage] = {}
        for arm, model, eid in zip(ARMS, recipe["models"], ids):
            if read_json(out / eid / "config.json")["model"] != model:
                raise ValueError("The fitting manifest does not match this recipe")
            parents = {}
            for role, source in {"ensemble": reference, "candidate": eid}.items():
                parents[role] = {"experiment_id": source, "artifact_hashes":
                                 {f: file_hash(out / source / f) for f in ARTIFACTS}}
            config = dict(cv=recipe["cv"], blend_roles=["ensemble", "candidate"],
                          candidate_weights=[weight], parents=parents, evaluation_plan=settings,
                          prediction_policy="Fixed convex average of bounded parent predictions",
                          evaluation_scope="Paired users in the ten historical outer folds",
                          model=dict(key=model["key"] + "_blend20", type="oof_blend",
                                     name="Ensemble 2 with 20% " + model["name"],
                                     features="saved_parent_oof", preprocessing="average_clipped_parent_predictions",
                                     candidate_weight=weight))
            runs[stage][arm] = {"standalone": eid, "blend": run_blend(root, config)}
    index = dict(reference=reference, stages=runs)
    first = runs["Fixed duration"]["Control"]["blend"]
    write_json(out / f"round_{first}.json", index)
    write_json(out / "observation_comparison_round.json", index)
    print(f"Saved four blends and the immutable round index round_{first}.json")


def check_search(folder, cfg, folds):
    table = pd.read_csv(folder / "epoch_search.csv")
    inner = pd.read_csv(folder / "inner_folds.csv")
    chosen = []
    for fold, rows in table.groupby("outer_fold", sort=True):
        outer_train = np.flatnonzero(folds.fold != fold)
        _, valid = next(ShuffleSplit(**cfg["inner_cv"]).split(outer_train))
        actual = inner.loc[inner.outer_fold == fold, "row_id"]
        np.testing.assert_array_equal(actual, outer_train[valid])
        np.testing.assert_array_equal(rows.epochs, cfg["epoch_grid"])
        best = int(rows.loc[rows.inner_rmse.idxmin(), "epochs"])
        selected = rows.loc[rows.selected, "epochs"].tolist()
        assert selected == [best]
        chosen.append(best)
    assert len(chosen) == 10
    fitted = read_json(folder / "hyperparameters.json")["params_by_outer_fold"]
    assert chosen == [params["epochs"] for params in fitted]
    return chosen


def generate(root):
    out = root / "outputs/experiments"
    index = read_json(root / "reports/observation_cf_round.json")
    reference = index["reference"]
    y = np.loadtxt(root / "data/raw/train_y_rating.txt")
    ref = pd.read_csv(out / reference / "oof_predictions.csv")
    folds = make_fold_assignments(len(y), read_json(out / reference / "config.json")["cv"])
    ledger = pd.read_csv(out / "experiment_log.csv").set_index("experiment_id")
    assert ledger.index.is_unique
    base = ref.prediction.to_numpy()
    fold_id = folds.fold.to_numpy()
    settings = read_json(out / index["stages"]["Fixed duration"]["Joint"]["standalone"] / "config.json")["evaluation_plan"]
    followup = np.isin(fold_id, settings["followup_folds"])
    coverage = 99 - ref.n_missing.to_numpy()
    np.testing.assert_array_equal(coverage, (np.loadtxt(root / "data/raw/train_ratings_all.txt") > 0).sum(axis=1))
    validate_pair(ref, ref, folds, y)
    preds, metrics, choices = {}, {}, {}
    for stage in STAGES:
        for arm in ARMS:
            info = index["stages"][stage][arm]
            for kind, eid in info.items():
                folder = out / eid
                cfg, meta = read_json(folder / "config.json"), read_json(folder / "metadata.json")
                assert meta["status"] == "complete" and meta["cv_id"] == ledger.loc[reference, "cv_id"]
                assert meta["config_hash"] == file_hash(folder / "config.json")
                assert all(file_hash(root / "data/raw" / k) == v for k, v in meta["data_hashes"].items())
                frame = pd.read_csv(folder / "oof_predictions.csv")
                validate_pair(ref, frame, folds, y)
                pred = frame.prediction.to_numpy()
                table = pd.read_csv(folder / "fold_metrics.csv").sort_values("fold")
                np.testing.assert_allclose([rmse(y[fold_id == f], pred[fold_id == f]) for f in range(1, 11)],
                                           table.rmse, atol=1e-12, rtol=0)
                np.testing.assert_allclose(rmse(y, pred), ledger.loc[eid, "overall_oof_rmse"], atol=1e-12, rtol=0)
                preds[stage, arm, kind] = pred
                if kind == "standalone":
                    metrics[stage, arm] = table
                    assert cfg["model"]["parameters"]["presence_weight"] == int(arm == "Joint")
                    assert cfg["evaluation_plan"]["reference"] == reference
                    if "epoch_grid" in cfg:
                        choices[arm] = check_search(folder, cfg, folds)
                else:
                    assert cfg["model"]["candidate_weight"] == settings["candidate_weight"]
                    assert cfg["parents"]["ensemble"]["experiment_id"] == reference
                    assert cfg["parents"]["candidate"]["experiment_id"] == info["standalone"]
                    for parent in cfg["parents"].values():
                        for name, digest in parent["artifact_hashes"].items():
                            assert file_hash(out / parent["experiment_id"] / name) == digest
            w = settings["candidate_weight"]
            np.testing.assert_allclose(preds[stage, arm, "blend"], (1-w)*base + w*preds[stage, arm, "standalone"],
                                       rtol=0, atol=1e-12)
        c = read_json(out / index["stages"][stage]["Control"]["standalone"] / "config.json")
        j = read_json(out / index["stages"][stage]["Joint"]["standalone"] / "config.json")
        for ignore in ("key", "name"):
            c["model"].pop(ignore)
            j["model"].pop(ignore)
        c["model"]["parameters"].pop("presence_weight")
        j["model"]["parameters"].pop("presence_weight")
        assert c == j
        d = ["fold", "query_count", "observed_count", "prevalence_logloss"]
        pd.testing.assert_frame_equal(metrics[stage, "Control"][d], metrics[stage, "Joint"][d])

    rows = ["# Does predicting rating availability improve target-star forecasts?", "",
            f"Ensemble 2 scored **{rmse(y, base):.6f}** on the 10,000 matched users. All blends use its "
            "original forecasts at 80% and one bounded candidate at 20%. Positive gain means lower RMSE.", "",
            "| Study | Arm | Mean training RMSE | Standalone OOF | Blend OOF | Blend gain vs Ensemble 2 | Folds won |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for stage in STAGES:
        for arm in ARMS:
            table = metrics[stage, arm]
            p = preds[stage, arm, "blend"]
            wins = sum(rmse(y[g], base[g]) > rmse(y[g], p[g]) + 5e-7 for g in (fold_id == f for f in range(1, 11)))
            rows.append(f"| {stage} | {arm} | {table.training_rmse.mean():.6f} | "
                        f"{rmse(y, preds[stage, arm, 'standalone']):.6f} | {rmse(y, p):.6f} | "
                        f"{rmse(y, base)-rmse(y, p):+.6f} | {wins}/10 |")
    rows += ["", "## Matched evidence and decision", ""]
    for stage in STAGES:
        joint, control = [preds[stage, arm, "blend"] for arm in ("Joint", "Control")]
        ref_gain, lo, hi = paired_gain(y, base, joint)
        aux_gain, low_aux, high_aux = paired_gain(y, control, joint)
        follow_gain = rmse(y[followup], base[followup]) - rmse(y[followup], joint[followup])
        follow_control = rmse(y[followup], control[followup]) - rmse(y[followup], joint[followup])
        wins = sum(rmse(y[g], base[g]) - rmse(y[g], joint[g]) > 5e-7
                   for g in (fold_id == f for f in settings["followup_folds"]))
        passed = ref_gain >= 0.0003 and aux_gain > 0 and follow_gain > 0 and follow_control > 0 and wins >= 4
        rows.append(f"- **{stage}.** The joint blend gained {ref_gain:+.6f} over Ensemble 2 "
                    f"(approximate paired 95% interval [{lo:+.6f}, {hi:+.6f}]) and {aux_gain:+.6f} "
                    f"over its matched control ([{low_aux:+.6f}, {high_aux:+.6f}]). On folds 5–10 the "
                    f"corresponding gains were {follow_gain:+.6f} and {follow_control:+.6f}, with {wins}/6 wins "
                    f"over Ensemble 2. The joint blend **{'passed' if passed else 'missed'}** the research threshold.")
    rows += ["", "Keep the scored ensembles. The fixed-duration joint model learned useful information for "
             "predicting availability and reduced the overfitting seen in its control. Selecting epochs inside the "
             "training fold reduced the target error in both arms. The two resulting blends have nearly identical "
             "errors, and both increase RMSE relative to Ensemble 2. This experiment gives little reason to invest "
             "further in this auxiliary loss for a submission.", "", settings["promotion"], "",
             "The paired intervals condition on the observed predictions. "
             "Prior use of these folds, overlap of training samples and repeated model choices limit inference about hidden users.", "",
             "## Checking what the observation head learned", "",
             "| Study | Queried user–movie positions | Movie prevalence log loss | Joint observation log loss |",
             "| --- | ---: | ---: | ---: |"]
    for stage in STAGES:
        t = metrics[stage, "Joint"]
        rows.append(f"| {stage} | {t.query_count.sum():,} | {t.prevalence_logloss.mean():.6f} | {t.presence_logloss.mean():.6f} |")
    rows += ["", "The baseline predicts each film's training prevalence. Log loss is measured on 16 uniformly sampled, "
             "hidden optional positions per validation user. Lower is better. Its scale differs from target-star RMSE.", "",
             "## Users grouped by available predictor ratings", "",
             "| Predictor movies rated | Users | Fixed joint gain vs Ensemble 2 | Inner-stopped joint gain vs Ensemble 2 | Inner-stopped joint gain vs matched control |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for name, mask in [("Up to 60", coverage <= 60), ("61–80", (coverage > 60) & (coverage <= 80)),
                       ("81–99", coverage > 80)]:
        gains = [rmse(y[mask], base[mask]) - rmse(y[mask], preds[stage, "Joint", "blend"][mask]) for stage in STAGES]
        contrast = (rmse(y[mask], preds["Inner stopping", "Control", "blend"][mask])
                    - rmse(y[mask], preds["Inner stopping", "Joint", "blend"][mask]))
        rows.append(f"| {name} | {mask.sum():,} | {gains[0]:+.6f} | {gains[1]:+.6f} | {contrast:+.6f} |")
    rows += ["", "## Model and verification", "",
             "Both arms start with the same date-aware collaborative ridge. A shared neural encoder learns a correction "
             "to its cross-fitted training residuals and reconstructs held-out stars. On each pass, the model hides 16 of "
             "the 85 optional movie positions drawn without consulting their labels. It removes all five channels at each "
             "position, including its presence flag and date information. A 64-unit hidden layer produces a 16-dimensional taste "
             "profile. The target head uses the full auxiliary history. Only the joint arm gives binary observation log loss "
             "a nonzero weight. A missing rating is a known observation label of zero and supplies no star target.", "",
             "Fixed-duration fits use 18 epochs. The secondary study followed inspection of the fixed-duration training gap. "
             "It compares 0, 1, 2, 4, 8, 12 and 18 epochs on 1,800 users inside each 9,000-user training fold by clipped "
             "target RMSE, then refits the selected duration. Epoch zero uses the ridge forecast alone. Both arms used "
             "identical inner partitions and initial seeds. Chosen epochs below are in outer-fold order.", "",
             f"- Control: {choices['Control']}.", f"- Joint: {choices['Joint']}.", "",
             "The report checks raw training fingerprints, shared outer rows, original source-row alignment, score agreement with "
             "the experiment ledger, inner holdouts, matched configurations and all four convex sums. Independent "
             "first-fold refits of each joint arm from its own source archive matched all 1,000 saved raw forecasts "
             "exactly, including reselecting four epochs in the inner-stopped arm. The test set was "
             "outside the research workflow.", "",
             "[Fixed-duration settings](../configs/observation_cf.json) · [Inner stopping](../configs/observation_cf_stopping.json) · "
             "[Pinned experiment IDs](observation_cf_round.json)", "",
             "From the repository root, rebuild this document or replay any indexed experiment using its archive.", "",
             "```bash", "PYTHONPATH=src .venv/bin/python -m competition.report_observation_cf",
             "PYTHONPATH=src .venv/bin/python -m competition.train --reproduce EXPERIMENT_ID", "```", ""]
    return "\n".join(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register-blends", action="store_true", help="Append four new runs using the latest fitted manifests")
    root = Path.cwd()
    if parser.parse_args().register_blends:
        register_blends(root)
    else:
        (root / "reports/OBSERVATION_MODEL_RESULTS.md").write_text(generate(root))

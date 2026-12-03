"""Register the fixed blends and rebuild the paired film-quarter study from saved forecasts."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import ShuffleSplit

from competition.blending import run_blend, validate_pair
from competition.period_features import QuarterMeans, movie_quarters
from competition.report_pairwise import paired_gain
from competition.research_ensemble import read_json
from competition.temporal_features import load_temporal_inputs
from competition.tracking import file_hash, write_json
from competition.validation import make_fold_assignments, rmse

NAMES = {"period_ridge_base115": "Ridge, existing", "period_ridge_quarter": "Ridge, with quarters",
         "tabm_base115": "TabM, existing", "tabm_quarter": "TabM, with quarters"}


def register(root):
    recipe = read_json(root / "configs/period_tabm.json")
    out = root / "outputs/experiments"
    ids = read_json(out / recipe["round_manifest"])["experiment_ids"]
    plan = recipe["evaluation_plan"]
    weight = plan["weight"]
    index = {"references": plan["references"], "models": {}}
    for model, eid in zip(recipe["models"], ids, strict=True):
        key = model["key"]
        fitted = read_json(out / eid / "config.json")
        if fitted["model"] != model or fitted["evaluation_plan"] != plan:
            raise ValueError("Saved model differs from the planned experiment")
        entry = {"standalone": eid}
        for ref, rid in plan["references"].items():
            parents = {}
            for role, pid in {"ensemble": rid, "candidate": eid}.items():
                checks = {n: file_hash(out / pid / n) for n in
                          ("config.json", "metrics.json", "metadata.json", "oof_predictions.csv", "outer_folds.csv", "fold_metrics.csv")}
                parents[role] = dict(experiment_id=pid, artifact_hashes=checks)
            cfg = dict(cv=recipe["cv"], blend_roles=["ensemble", "candidate"], candidate_weights=[weight],
                       parents=parents, prediction_policy="Fixed 80:20 mean of clipped OOF predictions",
                       evaluation_scope="Ten shared outer folds, scored against the specified reference",
                       model=dict(key=f"{key}_{ref}_20", type="oof_blend", name=f"{ref} with 20% {model['name']}",
                                  features="saved_parent_oof", preprocessing="average_clipped_parent_predictions",
                                  candidate_weight=weight))
            entry[ref] = run_blend(root, cfg)
        index["models"][key] = entry
    first = index["models"]["period_ridge_base115"]["ensemble_1"]
    write_json(out / f"round_{first}.json", index)
    write_json(out / "period_tabm_comparison.json", index)
    print(f"Registered eight fixed blends. Immutable round ID: {first}")


def drift_diagnostic(ratings, dates, folds, residual, prior):
    data = pd.concat([ratings, movie_quarters(dates)], axis=1)
    shift = np.empty(len(data))
    for fold in range(1, 11):
        valid = folds == fold
        means = QuarterMeans(prior).fit(data.loc[~valid])
        period, global_mean = means.references(data.loc[valid])
        shift[valid] = np.nanmean(np.where(ratings.loc[valid].notna(), period - global_mean, np.nan), axis=1)
    edges = np.quantile(shift[folds <= 4], [0.2, 0.4, 0.6, 0.8])
    group = np.digitize(shift, edges)
    rows = []
    for name, subset in [("Folds 1–4", folds <= 4), ("Folds 5–10", folds >= 5)]:
        corr = np.corrcoef(residual[subset], shift[subset])[0, 1]
        biases = [residual[subset & (group == g)].mean() for g in range(5)]
        rows.append(f"| {name} | {corr:+.4f} | " + " | ".join(f"{v:+.4f}" for v in biases) + " |")
    return rows


def generate(root):
    out = root / "outputs/experiments"
    index = read_json(root / "reports/period_tabm_round.json")
    recipe = read_json(out / index["models"]["tabm_quarter"]["standalone"] / "config.json")
    ratings, dates, _, _ = load_temporal_inputs(root, "train")
    y = np.loadtxt(root / "data/raw/train_y_rating.txt")
    assignments = make_fold_assignments(len(y), recipe["cv"])
    folds = assignments.fold.to_numpy()
    ledger = pd.read_csv(out / "experiment_log.csv").set_index("experiment_id")
    assert ledger.index.is_unique
    assert index["references"] == recipe["evaluation_plan"]["references"]
    ref1 = pd.read_csv(out / index["references"]["ensemble_1"] / "oof_predictions.csv")
    cv_id = ledger.loc[index["references"]["ensemble_1"], "cv_id"]

    def forecasts(eid):
        folder = out / eid
        meta = read_json(folder / "metadata.json")
        frame = pd.read_csv(folder / "oof_predictions.csv")
        validate_pair(ref1, frame, assignments, y)
        assert meta["status"] == "complete" and meta["cv_id"] == cv_id
        assert meta["config_hash"] == file_hash(folder / "config.json")
        for name, digest in meta["data_hashes"].items():
            assert file_hash(root / "data/raw" / name) == digest
        np.testing.assert_array_equal(frame.n_missing, ratings.isna().sum(axis=1))
        p = frame.prediction.to_numpy()
        np.testing.assert_allclose(rmse(y, p), ledger.loc[eid, "overall_oof_rmse"], atol=1e-12, rtol=0)
        table = pd.read_csv(folder / "fold_metrics.csv").sort_values("fold")
        np.testing.assert_allclose([rmse(y[folds == f], p[folds == f]) for f in range(1, 11)], table.rmse,
                                   atol=1e-12, rtol=0)
        return p

    refs = {key: forecasts(eid) for key, eid in index["references"].items()}
    base = refs["ensemble_1"]
    weight = recipe["evaluation_plan"]["weight"]
    preds, parameters = {}, {}
    for key, entry in index["models"].items():
        folder = out / entry["standalone"]
        cfg = read_json(folder / "config.json")
        assert cfg["evaluation_plan"] == recipe["evaluation_plan"] and cfg["model"]["key"] == key
        preds[key] = {kind: forecasts(eid) for kind, eid in entry.items()}
        for ref, ref_pred in refs.items():
            mix_cfg = read_json(out / entry[ref] / "config.json")
            assert mix_cfg["model"]["candidate_weight"] == weight
            assert mix_cfg["parents"]["candidate"]["experiment_id"] == entry["standalone"]
            assert mix_cfg["parents"]["ensemble"]["experiment_id"] == index["references"][ref]
            np.testing.assert_allclose(preds[key][ref], (1 - weight)*ref_pred + weight*preds[key]["standalone"],
                                       rtol=0, atol=1e-12)
        inner_ids = pd.read_csv(folder / "inner_folds.csv")
        is_ridge = cfg["model"]["type"] == "period_ridge"
        search = pd.read_csv(folder / ("ridge_search.csv" if is_ridge else "epoch_search.csv"))
        param = "penalty_per_user" if is_ridge else "epochs"
        selected = []
        archived = read_json(folder / "hyperparameters.json")["params_by_outer_fold"]
        for fold in range(1, 11):
            train = np.flatnonzero(folds != fold)
            _, val = next(ShuffleSplit(**cfg["inner_cv"]).split(train))
            np.testing.assert_array_equal(inner_ids.loc[inner_ids.outer_fold == fold, "row_id"], train[val])
            trials = search.loc[search.outer_fold == fold]
            best = trials.loc[trials.inner_rmse.idxmin(), param]
            assert trials.loc[trials.selected, param].tolist() == [best]
            np.testing.assert_allclose(archived[fold-1][param], best)
            selected.append(f"{best:g}")
        parameters[key] = ", ".join(selected)

    official = {row["experiment_id"]: row["test_rmse"] for row in read_json(root / "reports/submission_scores.json")}
    e1_test, e2_test = [official[index["references"][key]] for key in ("ensemble_1", "ensemble_2")]
    rows = ["# TabM, Ridge and movie-quarter ratings", "",
            "The primary reference is Ensemble 1, the best official submission. Ensemble 2 is the secondary reference. "
            f"Positive gains below mean lower pooled OOF RMSE. The official scores are {e1_test:.5f} and {e2_test:.5f}, respectively.", "",
            "| Candidate | Standalone OOF | 80% Ensemble 1 + 20% candidate | Gain vs E1 | 80% Ensemble 2 + 20% candidate | Gain vs E2 |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
            f"| Reference alone | — | {rmse(y, base):.6f} | — | {rmse(y, refs['ensemble_2']):.6f} | — |"]
    for key, name in NAMES.items():
        p = preds[key]
        e1, e2 = [rmse(y, p[r]) for r in refs]
        rows.append(f"| {name} | {rmse(y, p['standalone']):.6f} | {e1:.6f} | {rmse(y,base)-e1:+.6f} | "
                    f"{e2:.6f} | {rmse(y,refs['ensemble_2'])-e2:+.6f} |")
    rows += ["", "## Paired comparisons", "",
             "| Change | Standalone gain | Gain within Ensemble 1 blend | Gain within Ensemble 2 blend |",
             "| --- | ---: | ---: | ---: |"]
    for a, b in [("period_ridge_base115", "period_ridge_quarter"), ("tabm_base115", "tabm_quarter"),
                 ("period_ridge_base115", "tabm_base115"), ("period_ridge_quarter", "tabm_quarter")]:
        gains = [rmse(y, preds[a][s])-rmse(y, preds[b][s]) for s in ("standalone", "ensemble_1", "ensemble_2")]
        rows.append(f"| {NAMES[a]} → {NAMES[b]} | " + " | ".join(f"{g:+.6f}" for g in gains) + " |")
    rows += ["", "| Candidate blended into E1 | Folds improved | Pooled gain on folds 5–10 | Approx. paired 95% interval for pooled gain |",
             "| --- | ---: | ---: | --- |"]
    promoted = []
    for key, name in NAMES.items():
        pred = preds[key]["ensemble_1"]
        gain, low, high = paired_gain(y, base, pred)
        wins = sum(rmse(y[m], base[m])-rmse(y[m], pred[m]) > 0 for m in (folds == f for f in range(1, 11)))
        follow = folds >= 5
        later = rmse(y[follow], base[follow])-rmse(y[follow], pred[follow])
        if gain >= 0.0003 and wins >= 6 and later > 0:
            promoted.append(name)
        rows.append(f"| {name} | {wins}/10 | {later:+.6f} | [{low:+.6f}, {high:+.6f}] |")
    decision = "Candidates meeting the rule: " + ", ".join(promoted) if promoted else "Keep the existing submissions. No candidate met the rule."
    best_shares = []
    for ref_pred in refs.values():
        for key in NAMES:
            direction = preds[key]["standalone"] - ref_pred
            # Minimize sum((target - reference - w * direction)**2) for 0 <= w <= 1.
            weight_oracle = np.clip((y - ref_pred) @ direction / (direction @ direction), 0, 1)
            best_shares.append(weight_oracle)
    rows += ["", recipe["evaluation_plan"]["promotion"], "", decision,
             "TabM with the existing features was the strongest individual candidate. The quarter-relative features "
             "slightly improved standalone Ridge and increased standalone TabM error. Neither learner improved an ensemble.", "",
             "As a post-hoc diagnostic, we also minimized the pooled squared error over every fixed two-model convex weight "
             "directly on the same OOF labels. The optimal candidate shares across the eight pairs ranged from "
             f"{min(best_shares):.3%} to {max(best_shares):.3%}. This optimistic bound applies only to these saved "
             "forecasts and these users. The primary evaluation used the original 20% share.", "",
             "The intervals condition on fixed OOF predictions. The historical folds have been reused throughout the competition. "
             "The six follow-up folds offer a consistency check on this development sample.", "",
             "## Checking for a systematic Ensemble 1 error", "",
             "For each user, average the difference between the quarter-specific and movie-wide expected ratings of the movies they rated. "
             "Quintiles are defined on folds 1–4 and applied unchanged to folds 5–10. The cells below give mean observed target "
             "minus Ensemble 1 prediction. A positive value indicates underprediction.", "",
             "| Users | Correlation with signed error | Lowest fifth | 2 | 3 | 4 | Highest fifth |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
             *drift_diagnostic(ratings, dates, folds, y - base, recipe["model"]["parameters"]["prior"]),
             "", "## Ensemble 1 gains by number of rated predictor movies", "",
             "| Coverage | Users | Ridge | Ridge + quarters | TabM | TabM + quarters |","| --- | ---: | ---: | ---: | ---: | ---: |"]
    coverage = 99 - ref1.n_missing.to_numpy()
    for label, mask in [("≤60", coverage <= 60), ("61–80", (coverage > 60) & (coverage <= 80)), ("81–99", coverage > 80)]:
        gains = [rmse(y[mask], base[mask]) - rmse(y[mask], preds[k]["ensemble_1"][mask]) for k in NAMES]
        rows.append(f"| {label} | {mask.sum():,} | " + " | ".join(f"{g:+.6f}" for g in gains) + " |")
    rows += ["", "## Methods and reproduction", "",
             "Features come from the existing 115-column recipe (99 film ratings plus user and local-time summaries). "
             "The extended input adds 99 deviations from the expected rating of the same movie in its actual calendar quarter. "
             "Cell sums and counts are pooled toward the movie mean with 40 pseudo-ratings. Both reference means exclude "
             "the user when constructing fitting features. Held-out users use the frozen fitting-set means, and an unseen "
             "quarter uses the movie-wide mean. Missing values are mean-imputed and scaled within the fitting sample. "
             "Both arms receive the same indicators for original missing values. The raw quarter codes only index the lookup.", "",
             "Ridge selects its quadratic penalty per fitting user. TabM 0.0.3 uses eight members, two 96-unit layers, "
             "15% dropout and AdamW. The loss averages member-wise squared errors against standardized target stars. "
             "The prediction averages the members, returns to the star scale and is clipped to [1,5]. "
             "Both learners tune on the same 1,800 internal users relying only on 7,200 fitting users, then refit "
             "on all 9,000 outer training users. Period means, scalers, imputation and TabM target normalization "
             "are fitted again at each level. Each of the 10,000 training users has one outer prediction per candidate. "
             "Separate first-fold replays from the source archives reselected the same penalty and epoch count for the two "
             "quarter-enhanced models and exactly reproduced all 1,000 raw validation forecasts in each case.", "",
             "| Method | Selected penalty per user or epochs, folds 1 through 10 |", "| --- | --- |"]
    rows.extend(f"| {name} | {parameters[key]} |" for key, name in NAMES.items())
    rows += ["", "[Experiment settings](../configs/period_tabm.json) · [Frozen run IDs](period_tabm_round.json) · "
             "[Official TabM implementation](https://github.com/yandex-research/tabm)", "",
             "Rebuild the report or replay an individual run from the repository root.", "",
             "```bash", "PYTHONPATH=src .venv/bin/python -m competition.report_period_tabm",
             "PYTHONPATH=src .venv/bin/python -m competition.train --reproduce EXPERIMENT_ID", "```", ""]
    return "\n".join(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register-blends", action="store_true")
    root = Path.cwd()
    if parser.parse_args().register_blends:
        register(root)
    else:
        (root / "reports/PERIOD_TABM_RESULTS.md").write_text(generate(root))

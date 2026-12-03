"""Read the completed collaborative studies, the nested ensemble and its local export."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from competition.research_ensemble import read_json, weights_for, calibrated_mix
from competition.tracking import file_hash
from competition.validation import clip_predictions, rmse

REFERENCE = "xgb115_blend_xgb75"
FINAL = "cf_nested_portfolio"


def load_results(root):
    out = root / "outputs/experiments"
    eid = read_json(out / "research_ensemble_round.json")["experiment_ids"][0]
    cfg = read_json(out / eid / "config.json")
    runs = {**cfg["research_runs"], FINAL: eid}
    predictions, rows = {}, []
    folds = pd.read_csv(root / "data/processed/kfold_10_seed42_03f0072790fe1397.csv")
    y = np.loadtxt(root / "data/raw/train_y_rating.txt")
    for key, run in runs.items():
        folder = out / run
        frame = pd.read_csv(folder / "oof_predictions.csv")
        pd.testing.assert_frame_equal(frame[list(folds)], folds)
        np.testing.assert_array_equal(frame.target, y)
        np.testing.assert_allclose(
            frame.prediction, clip_predictions(frame.prediction_raw), atol=1e-12, rtol=0
        )
        metrics = read_json(folder / "metrics.json")
        np.testing.assert_allclose(
            rmse(y, frame.prediction), metrics["overall_oof_rmse"], atol=1e-12, rtol=0
        )
        saved = read_json(folder / "metadata.json")
        assert saved["status"] == "complete"
        predictions[key] = frame.prediction.to_numpy()
        rows.append(
            dict(
                key=key,
                method=saved["model"]["name"],
                OOF_RMSE=metrics["overall_oof_rmse"],
                mean_fold_RMSE=metrics["mean_cv_rmse"],
                fold_SD=metrics["std_cv_rmse"],
                train_RMSE=metrics["training_rmse"],
                experiment_id=run,
            )
        )
    scores = pd.DataFrame(rows).set_index("key").sort_values("OOF_RMSE")
    scores["gain_vs_previous"] = scores.loc[REFERENCE, "OOF_RMSE"] - scores.OOF_RMSE
    pred = pd.DataFrame(predictions)
    paired = []
    for fold, group in folds.groupby("fold"):
        ids = group.row_id.to_numpy()
        old = rmse(y[ids], pred[REFERENCE].to_numpy()[ids])
        new = rmse(y[ids], pred[FINAL].to_numpy()[ids])
        paired.append(
            dict(fold=fold, previous_RMSE=old, ensemble_RMSE=new, gain=old - new)
        )
    groups = []
    for level in range(1, 6):
        mask = y == level
        groups.append(
            dict(
                rating=level,
                users=mask.sum(),
                old_RMSE=rmse(y[mask], pred.loc[mask, REFERENCE]),
                ensemble_RMSE=rmse(y[mask], pred.loc[mask, FINAL]),
                signed_error=(pred.loc[mask, FINAL] - y[mask]).mean(),
            )
        )
    submitted = root / "outputs/submissions" / eid
    export = read_json(submitted / "manifest.json")
    daily = pd.read_csv(out / eid / "weights.csv").set_index("fold")
    daily *= 1 - sum(cfg["fixed_weights"].values())
    for key, w in cfg["fixed_weights"].items():
        daily[key] = w
    weights = pd.DataFrame(
        {
            "mean_outer_weight": daily.mean(),
            "min_outer_weight": daily.min(),
            "max_outer_weight": daily.max(),
            "submission_weight": pd.Series(export["weights"]),
        }
    )
    # Independently rebuild the submission from the saved components and training-only weights.
    internal_weights = weights_for(pred[cfg["members"]], y, cfg["weight_penalty"])
    components = pd.read_csv(submitted / "components.csv")
    np.testing.assert_array_equal(components.source_row, np.arange(1, 2932))
    deployed = np.loadtxt(submitted / "predictions.txt")
    np.testing.assert_allclose(
        calibrated_mix(components, internal_weights, cfg), deployed, atol=1e-13, rtol=0
    )
    assert len(deployed) == 2931 and np.all((deployed >= 1) & (deployed <= 5))
    assert file_hash(submitted / "predictions.txt") == export["prediction_sha256"]
    assert file_hash(submitted / "components.csv") == export["components_sha256"]
    return scores, pd.DataFrame(paired), pd.DataFrame(groups), weights, export, cfg


def session_comparison(root, cfg, eid):
    """Report gains separately for sparse and dense target-day contexts."""
    out = root / "outputs/experiments"
    old = pd.read_csv(out / cfg["research_runs"][REFERENCE] / "oof_predictions.csv")
    new = pd.read_csv(out / eid / "oof_predictions.csv")
    dates = np.loadtxt(root / "data/raw/train_dates_all.txt", dtype=int)
    target_days = np.loadtxt(root / "data/raw/train_y_date.txt", dtype=int)
    count = (dates == target_days[:, None]).sum(axis=1)
    result = []
    for label, lo, hi in [
        ("0", 0, 0),
        ("1 to 5", 1, 5),
        ("6 to 20", 6, 20),
        ("21 or more", 21, 99),
    ]:
        rows = (count >= lo) & (count <= hi)
        previous = rmse(old.target[rows], old.prediction[rows])
        current = rmse(new.target[rows], new.prediction[rows])
        result.append(
            dict(
                same_day_movies=label,
                users=int(rows.sum()),
                previous_RMSE=previous,
                ensemble_RMSE=current,
                gain=previous - current,
            )
        )
    return pd.DataFrame(result)


def markdown(frame):
    text = frame.copy()
    for col in text.select_dtypes(include="float"):
        text[col] = text[col].map(lambda v: "—" if pd.isna(v) else f"{v:.6f}")
    return "\n".join(
        [
            "| " + " | ".join(text.columns) + " |",
            "| " + " | ".join(["---"] * len(text.columns)) + " |",
        ]
        + [
            "| " + " | ".join(map(str, row)) + " |"
            for row in text.itertuples(index=False, name=None)
        ]
    )


def write_report(root):
    scores, paired, groups, weights, export, cfg = load_results(root)
    best = scores.loc[FINAL]
    previous = scores.loc[REFERENCE]
    winners = int((paired.gain > 0).sum())
    individual = scores.drop(index=[FINAL, REFERENCE, "xgb_115_nested"]).iloc[0]
    feedback = "The hidden test score is pending course evaluation."
    registry = root / "reports/submission_scores.json"
    if registry.exists():
        for receipt in read_json(registry):
            if receipt["experiment_id"] == export["experiment_id"]:
                if receipt["prediction_sha256"] != export["prediction_sha256"]:
                    raise ValueError("Course score refers to different predictions")
                score = receipt["test_rmse"]
                feedback = (
                    f"Official hidden-test RMSE: **{score:.5f}**. "
                    f"The team reported the course result on {receipt['reported_on']} "
                    f"for this exact prediction file. Signed difference from 0.74000 "
                    f"(test RMSE minus target): **{score - 0.74:+.5f}**. "
                    "[Submission score record](submission_scores.json)"
                )
                break
    content = f"""# Collaborative filtering and local submission

The nested ensemble reached **{best.OOF_RMSE:.6f} OOF RMSE**, improving on the previous {previous.OOF_RMSE:.6f} by {best.gain_vs_previous:.6f} on the same 10,000 users. It improved in **{winners}/10** matched folds. The strongest individual challenger was **{individual.method}** at **{individual.OOF_RMSE:.6f}**. The difference between the ensemble's OOF result and 0.740000 is {best.OOF_RMSE-.74:+.6f}. {feedback}

## Results on the shared outer folds

{markdown(scores.reset_index()[["method","OOF_RMSE","mean_fold_RMSE","fold_SD","train_RMSE","gain_vs_previous"]])}

Fold SD uses the sample convention. Training RMSE for a multi-stage model describes its final in-sample predictions. A derived ensemble has no single training RMSE.

## What changed the predictions

* **Time-local evidence.** The same factor-based regression moved from {scores.loc['cf_static','OOF_RMSE']:.6f} without timing to {scores.loc['cf_session','OOF_RMSE']:.6f} after adding session features. The latter allows each movie's influence to change when it was rated near the target. Similarity kernels and covariance adjustment provided smaller additional changes.
* **Collaborative structure.** Missing ratings were estimated from training-user movie factors. One alternative fitted persistent user tastes plus a separate latent profile for each user-day by alternating regularized least squares. Its OOF RMSE was {scores.loc['cf_session_mf','OOF_RMSE']:.6f}. For a new user both profiles are inferred from their supplied predictor ratings.
* **Supervised correction.** Direct CatBoost on empirical movie groups and target neighbors scored {scores.loc['cf_cat_direct','OOF_RMSE']:.6f}. Correcting a collaborative regression with CatBoost scored {scores.loc['cf_cat_resid','OOF_RMSE']:.6f}. Each correction target used a first-stage prediction made while that training user was withheld.
* **Sharing information across films.** A masked network trained on the target and auxiliary movies scored {scores.loc['cf_masked','OOF_RMSE']:.6f}. Freezing a representation learned from auxiliary ratings gave {scores.loc['cf_transfer','OOF_RMSE']:.6f}. A separate model that estimates a five-star distribution and attends to similar films within a rating session gave {scores.loc['cf_attention','OOF_RMSE']:.6f}. Multi-task learning alone did not guarantee a gain.
* **Other hypotheses.** User-specific ordinal cut points, pooled threshold logits and separate models of taste, timing and movie selection were tested. The table retains every completed challenger.

## Choosing ensemble weights

In each outer training set, 6,750 users fit the five adjustable members and a separate 2,250 users calibrated convex weights. The objective was squared error plus a penalty of {cfg['weight_penalty']} times squared distance from equal weights. Members with a tuned penalty selected it again inside their 6,750 fitting users. The fixed anchor shares were {cfg['fixed_weights']['xgb_115_nested']:.0%} for the previous XGBoost and {cfg['fixed_weights']['cf_attention']:.0%} for ordinal attention. Outer predictions reused the correctly matched parent OOF runs trained with 9,000 users. Every component was clipped to [1,5] before combination.

{markdown(weights.rename_axis("member").reset_index())}

For deployment, weights for the adjustable members were estimated using all 10,000 training OOF rows. The base procedures were refitted on all labeled users. The XGBoost anchor averages ten full-data fits, one for each training-only recipe from its historical nested search. This averaging is a deployment difference from scoring one XGBoost recipe per outer fold.

## Paired folds and extremes

{markdown(paired)}

{markdown(groups)}

Signed error is prediction minus observed rating. Conditioning on the true rating makes shrinkage toward the middle especially visible at the two ends. The extreme-group table cannot tell us which unlabelled test users have extreme ratings.

## Where the timing information applies

{markdown(session_comparison(root,cfg,export["experiment_id"]))}

The groups count only the 99 predictor movies rated on the supplied target date. Within-group differences compare the complete procedures; they do not isolate a causal effect of timing.

## Independence and competition rules

All comparisons use the saved shuffled seed-42 ten-fold split. Outer labels were excluded from estimation of that fold's factors, trees, epoch selection and adjustable blend weights. Researchers had already seen these folds while deciding which families and fixed anchor shares to investigate. The score thus assesses this procedure on a repeatedly used development sample. Fold SD is descriptive. Friend and instructor test scores refer to different predictions on a hidden set, and do not establish our test performance.

All numerical inputs came from the class files. The public peer report suggested low-rank completion and blending. No peer predictions, learned weights, Netflix records or external movie metadata entered any fit. Our session models draw on the distinction between long-term tastes and local rating behavior in collaborative filtering. [Peer methods](https://github.com/ran9154/Statistical-Learning/blob/97a5f4c16de326d6feac784c3b8999856940ba9c/netflix_competition/models/results_01.md) · [Koren, 2008](https://www.cs.cornell.edu/courses/cs6241/2020sp/readings/Koren-2008-Factorization.pdf) · [BellKor, 2009](https://www.asc.ohio-state.edu/statistics/dmsl/GrandPrize2009_BPC_BellKor.pdf) · [Sedhain et al., 2015](https://akmenon.github.io/papers/autorec/autorec-paper.pdf) · [Zheng et al., 2016](https://proceedings.mlr.press/v48/zheng16.html)

## Submission and reproduction

The local file is [predictions.txt](../outputs/submissions/{export['experiment_id']}/predictions.txt). It contains {export['rows']:,} finite predictions in original test order, one per line, with no header. Range {export['minimum']:.6f} to {export['maximum']:.6f}. SHA-256 is `{export['prediction_sha256']}`. The neighboring manifest records full-data parameters, file hashes and weights. Upload is manual.

Run from the project root with the project interpreter. Install the optional recommender dependencies with `.venv/bin/python -m pip install -e '.[recommender]'`. The round config freezes all parent IDs and artifact hashes. Local data and ignored experiment artifacts are required to replay historical parents.

```bash
PYTHONPATH=src .venv/bin/python -m competition.train --config configs/collaborative.json
PYTHONPATH=src .venv/bin/python -m competition.train --config configs/research_ensemble.json
PYTHONPATH=src .venv/bin/python -m competition.train --resume INCOMPLETE_ID
PYTHONPATH=src .venv/bin/python -m competition.train --reproduce COMPLETED_ID
PYTHONPATH=src .venv/bin/python -m competition.research_ensemble --export {export['experiment_id']}
PYTHONPATH=src .venv/bin/python -m competition.report_research
```

A new training command registers new IDs. The frozen ensemble still points to its original parents. To compare a new round, create a new config with its own parent IDs and hashes. The ensemble saves each internal member's calibration predictions and fold checksums. Reopening the results notebook reads saved predictions only. [Executed notebook](../notebooks/11_Collaborative_Filtering.ipynb)
"""
    (root / "reports/COLLABORATIVE_FILTERING_RESULTS.md").write_text(content)
    return root / "reports/COLLABORATIVE_FILTERING_RESULTS.md"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    print(write_report(parser.parse_args().root.resolve()))

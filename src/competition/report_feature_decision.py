"""Read the focused nested feature comparison and generate a decision report."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from competition.report import markdown_table
from competition.tracking import file_hash
from competition.validation import clip_predictions, rmse

SHARED = [
    "cv",
    "evaluation_folds",
    "resolved_candidates",
    "xgboost_search",
    "temporal_features",
]


def load_results(root):
    """Validate comparable protocols, nested row assignments and recomputed losses."""
    root = Path(root)
    base = root / "outputs/experiments"
    manifest = json.loads((base / "feature_decision_round.json").read_text())
    ledger = pd.read_csv(base / "experiment_log.csv")
    rows, frames, fold_rows, searches, parameters = [], [], [], [], []
    reference = None
    identity = None
    observed_models = set()
    inner_reference = {}
    actual_target = (
        pd.read_csv(root / "data/raw/train_y_rating.txt", sep="\t", header=None)
        .iloc[:, 0]
        .to_numpy()
    )
    for eid in manifest["experiment_ids"]:
        folder = base / eid
        metadata = json.loads((folder / "metadata.json").read_text())
        config = json.loads((folder / "config.json").read_text())
        if (
            metadata["status"] != "complete"
            or file_hash(folder / "config.json") != metadata["config_hash"]
        ):
            raise ValueError("Incomplete run or changed configuration")
        if config["model"]["key"] in observed_models:
            raise ValueError("Duplicate model in comparison")
        observed_models.add(config["model"]["key"])
        registered = ledger.loc[ledger.experiment_id.eq(eid)]
        if (
            len(registered) != 1
            or registered.model_type.iloc[0] != "xgboost_feature_decision"
        ):
            raise ValueError("Expected one registered subset comparison")
        if registered[["overall_oof_rmse", "raw_oof_rmse"]].notna().any().any():
            raise ValueError("A partial comparison must not claim full OOF RMSE")
        for name, digest in metadata["data_hashes"].items():
            if file_hash(root / "data/raw" / name) != digest:
                raise ValueError("Training file fingerprint changed")
        assignments = pd.read_csv(folder / "outer_folds.csv")
        if reference is None:
            reference = (config, metadata, assignments)
        else:
            for key in SHARED:
                if config[key] != reference[0][key]:
                    raise ValueError("Comparison protocol differs: " + key)
            if (
                metadata["data_hashes"] != reference[1]["data_hashes"]
                or metadata["cv_id"] != reference[1]["cv_id"]
            ):
                raise ValueError("Data or evaluated fold identity differs")
            pd.testing.assert_frame_equal(assignments, reference[2])
        predictions = pd.read_csv(folder / "partial_validation_predictions.csv")
        expected = assignments.loc[assignments.fold.isin(config["evaluation_folds"])]
        np.testing.assert_array_equal(predictions.row_id, expected.row_id)
        np.testing.assert_array_equal(predictions.fold, expected.fold)
        np.testing.assert_array_equal(predictions.source_row, predictions.row_id + 1)
        np.testing.assert_array_equal(
            predictions.target, actual_target[predictions.row_id.to_numpy()]
        )
        if len(predictions) != 3000 or not predictions.row_id.is_unique:
            raise ValueError("Expected exactly 3,000 unique held-out rows")
        np.testing.assert_allclose(
            predictions.prediction,
            clip_predictions(predictions.prediction_raw),
            atol=1e-12,
            rtol=1e-12,
        )
        basic = predictions[["row_id", "source_row", "fold", "target"]]
        if identity is None:
            identity = basic
        else:
            pd.testing.assert_frame_equal(basic, identity)
        metrics = json.loads((folder / "metrics.json").read_text())
        np.testing.assert_allclose(
            rmse(predictions.target, predictions.prediction),
            metrics["partial_validation_rmse"],
            atol=1e-12,
            rtol=1e-12,
        )
        folds = pd.read_csv(folder / "fold_metrics.csv")
        name = config["model"]["name"]
        key = config["model"]["key"]
        for fold in config["evaluation_folds"]:
            checkpoint = folder / "folds" / f"fold_{fold}"
            checks = json.loads((checkpoint / "complete.json").read_text())
            if any(
                file_hash(checkpoint / file) != digest
                for file, digest in checks.items()
            ):
                raise ValueError("Completed fold artifact changed")
            inner = pd.read_csv(checkpoint / "inner_folds.csv")
            training = set(assignments.loc[assignments.fold.ne(fold), "row_id"])
            if set(inner.row_id) != training or not inner.row_id.is_unique:
                raise ValueError(
                    "Inner CV must partition only the outer training users"
                )
            if fold in inner_reference:
                pd.testing.assert_frame_equal(inner, inner_reference[fold])
            else:
                inner_reference[fold] = inner
            search = pd.read_csv(checkpoint / "inner_search.csv")
            if (
                len(search) != len(config["resolved_candidates"]) * 3
                or not search.groupby("candidate_id").size().eq(3).all()
            ):
                raise ValueError("Unbalanced candidate search")
            chosen = search.loc[search.selected]
            params = json.loads((folder / "hyperparameters.json").read_text())[
                str(fold)
            ]
            assert len(chosen) == 3 and chosen.candidate_id.nunique() == 1
            np.testing.assert_allclose(
                chosen.rmse.mean(),
                search.groupby("candidate_id").rmse.mean().min(),
                atol=1e-12,
                rtol=1e-12,
            )
            assert params["n_estimators"] == int(
                np.rint(chosen.best_n_estimators.median())
            )
            selected_parameters = config["resolved_candidates"][
                int(chosen.candidate_id.iloc[0])
            ]
            for parameter, value in selected_parameters.items():
                np.testing.assert_allclose(
                    params[parameter], value, atol=1e-12, rtol=1e-12
                )
            for candidate_id, group in search.groupby("candidate_id"):
                for parameter, value in config["resolved_candidates"][
                    int(candidate_id)
                ].items():
                    np.testing.assert_allclose(
                        group[parameter], value, atol=1e-12, rtol=1e-12
                    )
            data = predictions.loc[predictions.fold.eq(fold)]
            score = folds.loc[folds.fold.eq(fold)].iloc[0]
            np.testing.assert_allclose(
                rmse(data.target, data.prediction), score.rmse, atol=1e-12, rtol=1e-12
            )
            np.testing.assert_allclose(
                registered[f"fold_{fold}_rmse"].iloc[0],
                score.rmse,
                atol=1e-12,
                rtol=1e-12,
            )
            parameters.append({"model": name, "fold": fold, **params})
            search["model"] = name
            search["fold"] = fold
            searches.append(search)
        np.testing.assert_allclose(
            folds.rmse.mean(), metrics["mean_cv_rmse"], atol=1e-12, rtol=1e-12
        )
        np.testing.assert_allclose(
            folds.rmse.std(ddof=1), metrics["std_cv_rmse"], atol=1e-12, rtol=1e-12
        )
        columns = json.loads((folder / "feature_columns.json").read_text())
        assert len(columns) == len(set(columns)) and not {
            "row_id",
            "source_row",
            "target",
        } & set(columns)
        rows.append(
            {
                "model": name,
                "model_key": key,
                "experiment_id": eid,
                "features": len(columns),
                **metrics,
            }
        )
        predictions["model"] = name
        frames.append(predictions)
        folds["model"] = name
        fold_rows.append(folds)
    summary = pd.DataFrame(rows)
    expected_models = {"decision_control", "decision_user_a"} | {
        "decision_" + context + suffix
        for context in ["l", "l_activity", "l_calendar", "l_activity_calendar"]
        for suffix in ["", "_a"]
    }
    if observed_models != expected_models:
        raise ValueError("The report requires all ten prespecified variants")
    folds = pd.concat(fold_rows, ignore_index=True)
    table = folds.pivot(index="model", columns="fold", values="rmse")
    baseline = summary.loc[summary.model_key.eq("decision_control")].iloc[0]
    current = summary.loc[summary.model_key.eq("decision_l_a")].iloc[0]
    summary["gain_vs_99"] = (
        baseline.partial_validation_rmse - summary.partial_validation_rmse
    )
    summary["gain_vs_115"] = (
        current.partial_validation_rmse - summary.partial_validation_rmse
    )
    summary["training_gap"] = summary.mean_cv_rmse - summary.training_rmse
    summary["wins_vs_115"] = [
        int((table.loc[name] < table.loc[current.model]).sum())
        for name in summary.model
    ]
    for fold in reference[0]["evaluation_folds"]:
        summary[f"fold_{fold}_rmse"] = summary.model.map(table[fold])
    summary = summary.sort_values("partial_validation_rmse").reset_index(drop=True)
    predictions = pd.concat(frames, ignore_index=True)
    predictions["squared_error"] = (predictions.target - predictions.prediction) ** 2
    selected = list(
        dict.fromkeys(
            [
                summary.iloc[0].model,
                summary.iloc[1].model,
                current.model,
                baseline.model,
            ]
        )
    )
    rating = (
        predictions.loc[predictions.model.isin(selected)]
        .groupby(["target", "model"])
        .squared_error.mean()
        .unstack("model")
        .reindex(columns=selected)
        .pow(0.5)
    )
    rating["n_users"] = (
        predictions.loc[predictions.model.eq(baseline.model)].groupby("target").size()
    )
    return {
        "summary": summary,
        "folds": folds,
        "fold_table": table,
        "predictions": predictions,
        "rating_errors": rating.reset_index(),
        "parameters": pd.DataFrame(parameters),
        "search": pd.concat(searches, ignore_index=True),
        "config": reference[0],
        "manifest": manifest,
        "current_115": current,
    }


def matched_contrasts(results):
    """Describe factorial increments conditional on other groups, without causal claims."""
    summary = results["summary"].set_index("model_key")
    pairs = []
    contexts = ["l", "l_activity", "l_calendar", "l_activity_calendar"]
    for context in contexts:
        low, high = "decision_" + context, "decision_" + context + "_a"
        pairs.append(("User A", context, low, high))
    for user in ["", "_a"]:
        for calendar in [False, True]:
            context = "l" + ("_calendar" if calendar else "")
            high = "l_activity" + ("_calendar" if calendar else "")
            pairs.append(
                (
                    "Activity",
                    context + user,
                    "decision_" + context + user,
                    "decision_" + high + user,
                )
            )
        for activity in [False, True]:
            context = "l" + ("_activity" if activity else "")
            pairs.append(
                (
                    "Calendar",
                    context + user,
                    "decision_" + context + user,
                    "decision_" + context + "_calendar" + user,
                )
            )
    rows = []
    for addition, context, low, high in pairs:
        a, b = summary.loc[low], summary.loc[high]
        differences = (
            results["fold_table"].loc[a.model] - results["fold_table"].loc[b.model]
        )
        rows.append(
            {
                "addition": addition,
                "context": context,
                "without": a.model,
                "with": b.model,
                "partial_rmse_gain": a.partial_validation_rmse
                - b.partial_validation_rmse,
                "folds_improved": int(differences.gt(0).sum()),
                "smallest_fold_gain": float(differences.min()),
                "largest_fold_gain": float(differences.max()),
            }
        )
    return pd.DataFrame(rows)


def interpretation(results):
    """Name measured leaders while retaining uncertainty about small differences."""
    table = results["summary"]
    first, second = table.iloc[0], table.iloc[1]
    comparison = (
        "The previous 115-feature candidate remains the measured leader; none of "
        "the tested extensions improves its pooled score. "
        if first.model_key == "decision_l_a"
        else f"The leader changes RMSE by {first.gain_vs_115:+.6f} relative to the "
             f"previous 115-feature candidate and beats it in {int(first.wins_vs_115)}/3 folds. "
    )
    return (
        f"The measured leader is {first.model} ({int(first.features)} predictors), "
        f"with partial held-out RMSE {first.partial_validation_rmse:.6f}. "
        f"The runner-up is {second.model} ({second.partial_validation_rmse:.6f}); "
        f"their gap is {second.partial_validation_rmse-first.partial_validation_rmse:.6f}. "
        + comparison
        + "These are candidates for the next full nested ten-fold study, not a "
          "definitive population ranking or a final fitted model."
    )


def comparison_figure(results):
    """Plot held-out accuracy and paired gains against the 115-feature candidate."""
    table = results["summary"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 7), layout="constrained")
    y = np.arange(len(table))
    axes[0].plot(
        table.partial_validation_rmse,
        y,
        "o",
        color="tab:blue",
        label="Pooled 3,000 users",
    )
    axes[0].set(
        yticks=y,
        yticklabels=table.model,
        xlabel="Clipped partial held-out RMSE",
        ylabel="Representation",
        title="Three shared outer folds; lower is better",
    )
    axes[0].invert_yaxis()
    axes[0].margins(x=0.25, y=0.1)
    for position, value in zip(y, table.partial_validation_rmse):
        axes[0].annotate(
            f"{value:.5f}",
            (value, position),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=8,
        )
    paired = results["fold_table"].loc[results["current_115"].model] - results[
        "fold_table"
    ].reindex(table.model)
    limit = max(float(np.abs(paired.to_numpy()).max()), 0.0001)
    heat = axes[1].imshow(
        paired.to_numpy(), aspect="auto", cmap="RdBu", vmin=-limit, vmax=limit
    )
    axes[1].set(
        yticks=y,
        yticklabels=table.model,
        xticks=np.arange(3),
        xticklabels=[f"Fold {f}" for f in paired.columns],
        xlabel="Shared outer fold",
        ylabel="Representation",
        title="RMSE gain over 115 features; positive favors row",
    )
    for row in range(len(table)):
        for column in range(3):
            axes[1].text(
                column,
                row,
                f"{paired.iloc[row,column]:+.4f}",
                ha="center",
                va="center",
                fontsize=8,
                color=(
                    "black" if abs(paired.iloc[row, column]) < 0.6 * limit else "white"
                ),
            )
    fig.colorbar(heat, ax=axes[1], label="Reference RMSE minus row RMSE", shrink=0.75)
    return fig


def generate_report(root):
    root = Path(root)
    results = load_results(root)
    digest = hashlib.sha256(
        json.dumps(sorted(results["manifest"]["experiment_ids"])).encode()
    ).hexdigest()[:12]
    output = root / "outputs/experiments/reports" / ("feature_decision_" + digest)
    output.mkdir(parents=True, exist_ok=True)
    for name in ["summary", "folds", "parameters", "rating_errors"]:
        results[name].to_csv(output / (name + ".csv"), index=False)
    contrasts = matched_contrasts(results)
    contrasts.to_csv(output / "matched_contrasts.csv", index=False)
    figure = comparison_figure(results)
    figure.savefig(output / "comparison.png", dpi=160, bbox_inches="tight")
    plt.close(figure)
    columns = [
        "model",
        "features",
        "fold_2_rmse",
        "fold_5_rmse",
        "fold_8_rmse",
        "mean_cv_rmse",
        "std_cv_rmse",
        "partial_validation_rmse",
        "gain_vs_115",
        "wins_vs_115",
    ]
    gap = (
        results["summary"][["model", "selected_inner_rmse"]]
        if "selected_inner_rmse" in results["summary"]
        else results["folds"]
        .groupby("model", sort=False)[["selected_inner_rmse", "training_rmse"]]
        .mean()
        .reset_index()
    )
    params = results["parameters"][
        [
            "model",
            "fold",
            "max_depth",
            "learning_rate",
            "n_estimators",
            "min_child_weight",
            "reg_lambda",
            "reg_alpha",
            "colsample_bytree",
        ]
    ]
    table = results["summary"]
    primary, runner_up = table.iloc[0], table.iloc[1]
    fold_scores = results["fold_table"]
    wins_over_runner = int((fold_scores.loc[primary.model] < fold_scores.loc[runner_up.model]).sum())
    control_name = table.loc[table.model_key.eq("decision_control"), "model"].iloc[0]
    wins_over_control = int((fold_scores.loc[primary.model] < fold_scores.loc[control_name]).sum())
    text = f"""# Focused XGBoost feature-combination decision

## Purpose and interpretation

Compare existing feature groups before choosing the next full XGBoost training study.
This task does not fit a final full-data model, run full ten-fold assessment or make
competition predictions. L denotes the six local temporal rating summaries. User A
contains ten user rating summaries; Activity has seven temporal activity summaries;
Calendar has three supplied-target-date terms. Every variant retains all 99 ratings.

{interpretation(results)}

## Prespecified comparison

Two anchors (99 ratings; ratings plus user A) accompany the complete 2 x 2 x 2 design
built around L: User A present/absent, Activity present/absent, Calendar present/absent.
This yields ten representations and avoids assuming the 115-feature candidate is best.
User B's three affine-equivalent activity counts and user C's 198 centered ratings were
excluded from this focused round based on their previous weak full-CV results. This is
not an exhaustive search over all possible features; no new feature definitions,
window widths, half-lives, thresholds, external metadata or genres are introduced.

The persisted KFold(10, shuffle=True, random_state=42) assignments are unchanged.
Outer folds 2, 5 and 8 were fixed before this round's results, giving 3,000 unique
held-out users per representation. Each outer fit uses its other 9,000 users. Three
shuffled seed-42 inner folds select from the same 18 fixed parameter dictionaries:
the previous 12 candidates plus six prespecified shallow regularization alternatives.
Every candidate is scored on all three inner folds. Each feature family selects its
own parameters. Inner-only early stopping selects tree counts; their median is used
for a refit on all outer training users, without eval_set. Outer labels do not choose
parameters, tree counts or feature definitions. No outer-score-based pruning is used.

Ratings of zero become NaN before row-local transformations. Valid derived zeros are
retained; XGBoost uses native missing routing without mean imputation or scaling.
All tuning, early stopping, training diagnostics and held-out metrics use predictions
clipped to [1,5], never rounded. Raw predictions are also archived. Test files are not
loaded. The original control is refitted because this evaluation/search differs from
prior pilot protocols, not because old successful runs are missing.

## Results

{markdown_table(table[columns])}

The pooled partial RMSE uses all 3,000 held-out residuals. Mean and SD summarize only
these three folds (SD uses ddof=1). They are not full ten-fold results. Fold SD is not
a confidence interval, and the training sets overlap; no significance claim is made.

![Partial validation and fold consistency](../{output.relative_to(root)}/comparison.png)

## Matched feature additions

{markdown_table(contrasts[['addition','context','partial_rmse_gain','folds_improved','smallest_fold_gain','largest_fold_gain']])}

Positive gain favors adding that group while holding other groups fixed. User A,
Activity and Calendar can have context-dependent value; the smallest pooled score
alone does not prove an addition is reliably useful. These compare full tuning
procedures, including different column-sampling opportunities, not causal effects.

## Inner selection and training diagnostics

{markdown_table(gap)}

Selected inner minima are optimistic tuning scores. Training errors are in-sample;
their gaps are descriptive and do not alone prove harmful overfitting.

## Errors by target rating

{markdown_table(results['rating_errors'])}

The table shows the two measured leaders, the previous 115-feature representation and
the original control, deduplicated when these overlap. Extreme-rating cohort sizes
are shown. These are descriptive diagnostics, not target-dependent prediction rules.

## Selected parameters per outer fold

{markdown_table(params)}

Full parameter dictionaries and all 1,620 candidate/fold evaluations are archived.
The common list is a moderate feature-comparison search, not proof of maximal XGBoost
performance. Broader adaptive tuning belongs to the next approved training task.

## Decision limits and recommended next step

**Provisional recommendation:** prioritize {primary.model} ({int(primary.features)} predictors;
archived family key `{primary.model_key}`)
for the next approved stronger-tuning/full-ten-fold study. It beats the original-rating
control in {wins_over_control}/3 folds and the runner-up in {wins_over_runner}/3. The margin
over the runner-up is {runner_up.partial_validation_rmse-primary.partial_validation_rmse:.6f};
this small difference is not proof of a definitive ranking. No final model is trained here.

Retain the leading representation and inspect its runner-up and paired fold differences
before choosing the final feature set with the project owner. If the margin is small
or reverses across folds, retain a short list rather than claiming a definitive winner.
The next task can apply stronger inner tuning and full ten-fold evaluation to the
chosen feature set. This report does not automatically start that task.

Feature-family selection on these outer results makes the winning score optimistic
for that selection. Earlier EDA, full-CV experiments and pilot comparisons already
used these labels more broadly; this is not a newly untouched validation sample.
The later ten-fold result will still reflect adaptive project choices. It should not
be described as perfectly unbiased. No hidden-test score below 0.74 has been observed.
Do not directly compare these partial-CV scores to previous full-OOF or single-pilot scores.

## Tracking, checkpoints and reproduction

{markdown_table(table[['model','experiment_id']])}

The existing append-only ledger labels runs xgboost_feature_decision under a distinct
subset CV ID. Fold 2/5/8 values and their mean/SD are populated; other folds and full
OOF metric columns remain empty. partial_validation_predictions.csv holds the 3,000
rows. Source/config snapshots, environments, four training fingerprints, all original
outer assignments, inner training-only assignments, searches and selected parameters
are saved. Completed inner candidates and outer folds can be reused after interruption.

Run a new comparison round from the repository root:
```bash
PYTHONPATH=src .venv/bin/python -m competition.train --config configs/feature_decision.json
```
Run one configured family by adding --model MODEL_KEY. Resume an incomplete run with
its archived source, using --resume EXPERIMENT_ID. Replay a completed representation
with --reproduce EXPERIMENT_ID; replay creates a new registered experiment.

Refresh this report without training:
```bash
PYTHONPATH=src .venv/bin/python -m competition.report_feature_decision
```

Manifest: outputs/experiments/feature_decision_round.json. Verification scope is recorded
in outputs/experiments/feature_decision_verification.json. See the executed
[09_XGB_Feature_Comparison.ipynb](../notebooks/09_XGB_Feature_Comparison.ipynb).
"""
    (root / "reports/XGB_FEATURE_COMPARISON.md").write_text(text)
    return results, output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[2]
    )
    args = parser.parse_args()
    _, output = generate_report(args.root)
    print(output)


if __name__ == "__main__":
    main()

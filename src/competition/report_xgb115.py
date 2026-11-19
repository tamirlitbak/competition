"""Analyze the saved full nested 115-feature XGBoost run and fixed OOF blends."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from competition.report import load_results, result_tables, markdown_table
from competition.tracking import file_hash
from competition.validation import make_fold_assignments

PARAMETERS = [
    "max_depth",
    "learning_rate",
    "min_child_weight",
    "subsample",
    "colsample_bytree",
    "reg_lambda",
    "reg_alpha",
    "gamma",
]


def load_xgb115_results(root):
    """Reuse common OOF checks and additionally verify nested tuning and stopping rules."""
    root = Path(root)
    base = root / "outputs/experiments"
    round_manifest = json.loads((base / "xgb_115_round.json").read_text())
    if len(round_manifest["experiment_ids"]) != 1:
        raise ValueError("Require one fixed 115-feature model")
    eid = round_manifest["experiment_ids"][0]
    folder = base / eid
    config = json.loads((folder / "config.json").read_text())
    references = config["reference_experiments"]
    for reference_id, files in config["reference_artifact_hashes"].items():
        for name, digest in files.items():
            if file_hash(base / reference_id / name) != digest:
                raise ValueError("Frozen comparison artifact changed")
    blend_manifest = json.loads((base / "xgb_115_blending_round.json").read_text())
    blend_ids = blend_manifest["experiment_ids"]
    if len(blend_ids) != 3:
        raise ValueError("Require all three prespecified interior weights")
    ids = [
        references["ridge_99"],
        references["xgb_99"],
        eid,
        references["previous_blend_50"],
        *blend_ids,
    ]
    results = load_results(root, ids)
    labels = {
        references["ridge_99"]: "Ridge 99",
        references["xgb_99"]: "XGB 99",
        eid: "XGB 115",
        references["previous_blend_50"]: "Previous 50/50 blend",
    }
    weights = {references["ridge_99"]: 0.0, eid: 1.0}
    for blend_id in blend_ids:
        saved = json.loads((base / blend_id / "config.json").read_text())
        if (
            saved["parents"]["xgboost"]["experiment_id"] != eid
            or saved["parents"]["ridge"]["experiment_id"] != references["ridge_99"]
        ):
            raise ValueError("New blend uses a different parent")
        weight = saved["model"]["xgboost_weight"]
        if weight not in [0.25, 0.5, 0.75]:
            raise ValueError("Unexpected blend weight")
        labels[blend_id] = f"New blend: {100*weight:.0f}% XGB"
        weights[blend_id] = weight
    if set(weights.values()) != {0, 0.25, 0.5, 0.75, 1}:
        raise ValueError("Missing fixed weight")
    expected = make_fold_assignments(10000, config["cv"])
    for run_id in ids:
        meta = json.loads((base / run_id / "metadata.json").read_text())
        saved = json.loads((base / run_id / "config.json").read_text())
        if (
            meta["status"] != "complete"
            or file_hash(base / run_id / "config.json") != meta["config_hash"]
        ):
            raise ValueError("Incomplete run or changed configuration")
        for name, digest in meta["data_hashes"].items():
            if file_hash(root / "data/raw" / name) != digest:
                raise ValueError("Training input changed")
        frame = results["oof"].loc[results["oof"].experiment_id.eq(run_id)]
        pd.testing.assert_frame_equal(
            frame[["row_id", "source_row", "fold"]].reset_index(drop=True), expected
        )
    metrics = result_tables(results)
    summary = results["summary"].copy()
    summary["label"] = summary.experiment_id.map(labels)
    summary["training_gap"] = summary.mean_cv_rmse - summary.training_rmse
    summary = summary.sort_values("overall_oof_rmse").reset_index(drop=True)
    folds = results["folds"].copy()
    folds["label"] = folds.experiment_id.map(labels)
    fold_table = folds.pivot(index="fold", columns="label", values="rmse")
    predictions = results["oof"].copy()
    predictions["label"] = predictions.experiment_id.map(labels)
    search = pd.read_csv(folder / "xgboost_search.csv")
    inner = pd.read_csv(folder / "inner_folds.csv")
    selected = []
    effort = []
    settings = config["xgboost_search"]
    for fold in range(1, 11):
        checkpoint = folder / "folds" / f"fold_{fold}"
        checks = json.loads((checkpoint / "complete.json").read_text())
        if any(
            file_hash(checkpoint / name) != digest for name, digest in checks.items()
        ):
            raise ValueError("Fold checkpoint changed")
        assignments = inner.loc[inner.outer_fold.eq(fold)]
        training = set(expected.loc[expected.fold.ne(fold), "row_id"])
        if set(assignments.row_id) != training or not assignments.row_id.is_unique:
            raise ValueError(
                "Inner CV must partition outer training users exactly once"
            )
        np.testing.assert_array_equal(assignments.source_row, assignments.row_id + 1)
        part = search.loc[search.outer_fold.eq(fold)]
        if (
            not part.groupby("candidate_id").size().eq(3).all()
            or part.cap_reached.any()
        ):
            raise ValueError("Incomplete candidate evaluation or unhandled tree cap")
        means = part.groupby("candidate_id").rmse.mean().sort_index()
        n = len(means)
        assert n >= 60 and n <= 120 and (n - 60) % 20 == 0
        chosen = part.loc[part.selected]
        assert len(chosen) == 3 and chosen.candidate_id.nunique() == 1
        np.testing.assert_allclose(
            chosen.rmse.mean(), means.min(), atol=1e-12, rtol=1e-12
        )
        record = (
            results["folds"]
            .loc[
                results["folds"].experiment_id.eq(eid) & results["folds"].fold.eq(fold)
            ]
            .iloc[0]
        )
        params = json.loads(record.hyperparameters_json)
        assert params["n_estimators"] == int(np.rint(chosen.best_n_estimators.median()))
        for name in PARAMETERS:
            np.testing.assert_allclose(
                params[name], chosen[name].iloc[0], atol=1e-12, rtol=1e-12
            )
        for boundary in range(60, n, 20):
            assert (
                means.iloc[: boundary - 20].min()
                - means.iloc[boundary - 20 : boundary].min()
                >= settings["extension_min_improvement"] - 1e-12
            )
        last_gain = float(means.iloc[:-20].min() - means.iloc[-20:].min())
        if n < 120:
            assert last_gain < settings["extension_min_improvement"] + 1e-12
        selected.append(
            {
                "fold": fold,
                "trial_id": int(chosen.candidate_id.iloc[0]),
                "inner_rmse": float(chosen.rmse.mean()),
                **params,
            }
        )
        effort.append(
            {
                "fold": fold,
                "trials": n,
                "inner_evaluations": len(part),
                "anchor_best_rmse": float(means.iloc[:18].min()),
                "final_best_inner_rmse": float(means.min()),
                "gain_beyond_anchors": float(means.iloc[:18].min() - means.min()),
                "last_block_gain": last_gain,
                "tree_cap_extensions": int(part.cap_extensions.sum()),
                "guard_reached": n == 120,
            }
        )
    new_family = summary.loc[summary.experiment_id.isin(weights)]
    best_family = new_family.loc[new_family.overall_oof_rmse.idxmin()]
    selected_ids = [
        references["ridge_99"],
        references["xgb_99"],
        eid,
        best_family.experiment_id,
    ]
    error_tables = {}
    for key in ["rating_errors", "missing_errors", "diagnostics", "clipping"]:
        error_tables[key] = metrics[key].copy()
        frame = error_tables[key]
        identity = "model_key" if "model_key" in frame.columns else "model_name"
        error_tables[key]["label"] = frame[identity].map(
            summary.set_index(identity).label
        )
    new_model = summary.loc[summary.experiment_id.eq(eid)].iloc[0]
    old_model = summary.loc[summary.experiment_id.eq(references["xgb_99"])].iloc[0]
    # Gain is a training diagnostic, normalized within folds before averaging.
    gains = pd.read_csv(folder / "feature_gain.csv")
    gains["gain_share"] = gains.total_gain / gains.groupby(
        "outer_fold"
    ).total_gain.transform("sum")
    gains["group"] = np.where(
        gains.feature.str.startswith("movie_"),
        "Original ratings",
        np.where(
            gains.feature.str.startswith("user_"), "User A", "Local temporal ratings"
        ),
    )
    importance = (
        gains.groupby("feature")
        .gain_share.agg(["mean", "std"])
        .reset_index()
        .sort_values("mean", ascending=False)
    )
    titles = [
        line.split(",", 1)[1]
        for line in (root / "data/raw/movie_titles.txt").read_text().splitlines()
        if line.strip()
    ]
    names = {f"movie_{i:02d}": title for i, title in enumerate(titles[:99], 1)}
    importance["label"] = importance.feature.map(lambda name: names.get(name, name))
    group_gain = (
        gains.groupby(["outer_fold", "group"])
        .gain_share.sum()
        .groupby("group")
        .agg(["mean", "std"])
        .reset_index()
    )
    # Compare the prior screen only on its same 3,000 users, never its pooled
    # three-fold score against the new ten-fold score directly.
    blend_config = json.loads((base / blend_ids[0] / "config.json").read_text())
    reference = blend_config["matched_feature_screen"]
    screen_folder = base / reference["experiment_id"]
    for name, digest in reference["artifact_hashes"].items():
        if file_hash(screen_folder / name) != digest:
            raise ValueError("Matched feature-screen artifact changed")
    screen_config = json.loads((screen_folder / "config.json").read_text())
    screen_meta = json.loads((screen_folder / "metadata.json").read_text())
    new_meta = json.loads((folder / "metadata.json").read_text())
    if screen_config["model"]["features"] != config["model"]["features"] or screen_config["cv"] != config["cv"]:
        raise ValueError("Matched screen uses different features or folds")
    if screen_meta["data_hashes"] != new_meta["data_hashes"]:
        raise ValueError("Matched screen inputs differ")
    if screen_config["temporal_features"] != config["temporal_features"]:
        raise ValueError("Matched screen temporal definitions changed")
    np.testing.assert_array_equal(
        json.loads((screen_folder / "feature_columns.json").read_text()),
        json.loads((folder / "feature_columns.json").read_text()),
    )
    for module in ["user_features.py", "temporal_features.py"]:
        name = "src/competition/" + module
        if screen_meta["source_hashes"][name] != new_meta["source_hashes"][name]:
            raise ValueError("Matched screen row-local definitions changed")
    old_predictions = pd.read_csv(screen_folder / "partial_validation_predictions.csv")
    current_predictions = predictions.loc[predictions.experiment_id.eq(eid)]
    matched = current_predictions.loc[current_predictions.row_id.isin(old_predictions.row_id)]
    for name in ["row_id", "source_row", "fold", "target"]:
        np.testing.assert_array_equal(matched[name], old_predictions[name])
    assert len(matched) == 3000 and matched.row_id.is_unique
    screen_rows = []
    for fold in [*screen_config["evaluation_folds"], "Pooled matched subset"]:
        a = old_predictions if isinstance(fold, str) else old_predictions.loc[old_predictions.fold.eq(fold)]
        b = matched if isinstance(fold, str) else matched.loc[matched.fold.eq(fold)]
        old_score = float(np.sqrt(np.mean((a.target - a.prediction) ** 2)))
        new_score = float(np.sqrt(np.mean((b.target - b.prediction) ** 2)))
        screen_rows.append({"fold": fold, "n_users": len(a), "previous_115_screen_rmse": old_score,
                           "new_115_rmse": new_score, "gain": old_score - new_score})
    matched_screen = pd.DataFrame(screen_rows)
    return {
        **results,
        "summary": summary,
        "fold_table": fold_table,
        "predictions": predictions,
        "labels": labels,
        "weights": weights,
        "new_id": eid,
        "config": config,
        "new_model": new_model,
        "old_model": old_model,
        "best_family": best_family,
        "search": search,
        "selected": pd.DataFrame(selected),
        "effort": pd.DataFrame(effort),
        "error_tables": error_tables,
        "importance": importance,
        "group_gain": group_gain,
        "selected_error_ids": set(selected_ids),
        "matched_screen": matched_screen,
    }


def notes(results):
    """State observed signed gains and limitations directly from saved metrics."""
    new, old, best = results["new_model"], results["old_model"], results["best_family"]
    folds = results["fold_table"]
    gain = old.overall_oof_rmse - new.overall_oof_rmse
    matched = results["matched_screen"]
    pooled = matched.iloc[-1]
    direction = "improves" if pooled.gain > 0 else "worsens" if pooled.gain < 0 else "matches"
    matched_note = (
        f"On the same 3,000 feature-screen users, the upgraded procedure {direction} "
        f"RMSE from {pooled.previous_115_screen_rmse:.6f} to {pooled.new_115_rmse:.6f} "
        f"(signed gain {pooled.gain:+.6f}); {int(matched.iloc[:-1].gain.gt(0).sum())}/3 folds improve. "
        "Additional inner optimization does not guarantee better external predictions. "
        "The search and early-stopping settings changed together, and these cohorts previously informed family selection."
    )
    return [
        f"XGB 115 OOF RMSE is {new.overall_oof_rmse:.6f}, versus {old.overall_oof_rmse:.6f} for the original-99 control: signed gain {gain:+.6f}. It wins in {int((folds[old.label]>folds[new.label]).sum())}/10 matched folds. These compare complete feature+tuning procedures; tuning budgets differ.",
        f"The best measured member of the five fixed new-family weights is {best.label}, OOF RMSE {best.overall_oof_rmse:.6f}. Selecting this minimum reuses OOF labels; it is exploratory, not an unbiased optimized-ensemble score.",
        f"The new model has mean in-sample training RMSE {new.training_rmse:.6f} and mean external RMSE {new.mean_cv_rmse:.6f}, a gap of {new.training_gap:.6f}. A gap alone does not prove harmful overfitting.",
        f'The inner studies used {int(results["effort"].trials.sum())} trials and {int(results["effort"].inner_evaluations.sum())} candidate/fold evaluations. Median inner improvement beyond the 18 anchors is {results["effort"].gain_beyond_anchors.median():.6f}. {int(results["effort"].guard_reached.sum())}/10 studies reached the 120-trial guard. Inner improvements are selection diagnostics, not outer effect estimates.',
        matched_note,
    ]


def figures(results):
    """Provide focused performance, error and tuning diagnostics without model fitting."""
    summary = results["summary"]
    folds = results["fold_table"]
    new, old, best = results["new_model"], results["old_model"], results["best_family"]
    output = {}
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    positions = np.arange(len(summary))
    axes[0].plot(summary.overall_oof_rmse, positions, "o")
    axes[0].set(
        yticks=positions,
        yticklabels=summary.label,
        xlabel="Clipped overall OOF RMSE",
        ylabel="Model or fixed blend",
        title="10,000 users on shared outer folds",
    )
    axes[0].invert_yaxis()
    axes[0].margins(x=0.25, y=0.15)
    for i, value in zip(positions, summary.overall_oof_rmse):
        axes[0].annotate(
            f"{value:.6f}",
            (value, i),
            xytext=(5, 7),
            textcoords="offset points",
            fontsize=8,
        )
    x = np.arange(10)
    axes[1].bar(
        x - 0.18,
        folds[old.label] - folds[new.label],
        width=0.36,
        label="XGB 115 vs XGB 99",
    )
    axes[1].bar(
        x + 0.18,
        folds[new.label] - folds[best.label],
        width=0.36,
        label="Best fixed new-family weight vs XGB 115",
    )
    axes[1].axhline(0, color="black", linewidth=0.8)
    axes[1].set(
        xticks=x,
        xticklabels=np.arange(1, 11),
        xlabel="Outer fold",
        ylabel="RMSE reduction; positive favors candidate",
        title="Paired fold consistency",
    )
    axes[1].legend(fontsize=8)
    output["performance"] = fig
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    labels = list(dict.fromkeys(["Ridge 99", "XGB 99", "XGB 115", best.label]))
    for label in labels:
        for key, axis, column in [
            ("rating_errors", axes[0], "target"),
            ("missing_errors", axes[1], "missing_group"),
        ]:
            frame = (
                results["error_tables"][key]
                .loc[results["error_tables"][key].label.eq(label)]
                .sort_values(column)
            )
            axis.plot(frame[column].astype(str), frame.rmse, "o-", label=label)
    axes[0].set(
        xlabel="Observed target rating",
        ylabel="Clipped OOF RMSE",
        title="Errors at extreme ratings",
    )
    axes[1].set(
        xlabel="Number of missing original ratings",
        ylabel="Clipped OOF RMSE",
        title="Errors by missingness",
    )
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=8)
    output["errors"] = fig
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for fold, part in results["search"].groupby("outer_fold"):
        means = part.groupby("candidate_id").rmse.mean().sort_index()
        running = means.cummin()
        axes[0].plot(
            np.arange(18, len(means) + 1),
            running.iloc[17] - running.iloc[17:],
            label=f"Fold {fold}",
            linewidth=1,
        )
    axes[0].set(
        xlabel="Completed inner trials",
        ylabel="Inner RMSE gain beyond best of 18 anchors",
        title="Actual search progress; no outer labels",
    )
    axes[0].legend(ncol=2, fontsize=7)
    depth = results["selected"].max_depth.value_counts().sort_index()
    axes[1].bar(depth.index, depth.values)
    axes[1].set(
        xticks=np.arange(1, 7),
        xlabel="Selected tree depth",
        ylabel="Number of outer folds",
        title="Selected model complexity",
    )
    output["tuning"] = fig
    return output


def write_report(root):
    root = Path(root)
    results = load_xgb115_results(root)
    tables = result_tables(results)
    digest = hashlib.sha256("\n".join(results["experiment_ids"]).encode()).hexdigest()[
        :12
    ]
    destination = root / "outputs/experiments/reports" / ("xgb115_" + digest)
    destination.mkdir(parents=True, exist_ok=True)
    summary = results["summary"]
    for name in ["summary", "selected", "effort", "importance", "group_gain", "matched_screen"]:
        results[name].to_csv(destination / (name + ".csv"), index=False)
    results["fold_table"].to_csv(destination / "fold_comparison.csv")
    for name, frame in results["error_tables"].items():
        frame.to_csv(destination / (name + ".csv"), index=False)
    for name, figure in figures(results).items():
        figure.savefig(destination / (name + ".png"), dpi=160, bbox_inches="tight")
        plt.close(figure)
    statements = notes(results)
    score_columns = [
        "label",
        "mean_cv_rmse",
        "std_cv_rmse",
        "overall_oof_rmse",
        "training_rmse",
        "training_gap",
    ]
    parameter_columns = [
        "fold",
        "trial_id",
        "inner_rmse",
        "max_depth",
        "learning_rate",
        "n_estimators",
        "min_child_weight",
        "reg_lambda",
        "reg_alpha",
        "gamma",
        "subsample",
        "colsample_bytree",
    ]
    rel = destination.relative_to(root)
    text = f"""# XGBoost 115: full nested ten-fold assessment

## Observed results

{statements[0]}

{statements[1]}

{markdown_table(summary[score_columns])}

![Performance and paired folds](../{rel}/performance.png)

## Fixed representation and validation

The fixed 115 predictors are 99 original ratings, ten user-A rating summaries and six
local temporal rating summaries. The feature decision round chose this family; no
new features, genres, date windows or thresholds are introduced here. Zero original
ratings become NaN; valid engineered zeros remain numeric. All summaries are row-local,
label-free and reuse supplied training predictor dates. XGBoost handles NaNs natively.
No mean imputation, scaling or test predictors enter the procedure.

All ten persisted KFold(n_splits=10, shuffle=True, random_state=42) outer assignments
are retained. Within each outer sample of 9,000 users, three shuffled seed-42 folds
choose parameters and early stopping, using only those users. After selection, the
median of the three best tree counts is refitted on all 9,000 users without eval_set.
Every user has exactly one external OOF prediction in original order. Predictions
are continuous and clipped to [1,5] for tuning, early stopping and all reported errors;
raw predictions are retained for diagnostics. No all-10,000-user final fit, test
predictions or submission is created.

## Tuning procedure and results

The existing Optuna mechanism was extended with atomically saved study/sampler state
and in-progress inner fits. Eighteen fixed candidates from the feature comparison are
queued, followed by six random startup trials and TPE. The base is 60 trials per outer
fold. Additional blocks of 20 are requested only if the latest block improves the
previous inner best by at least 0.0002, up to a 120-trial guard. This is a practical
inner-search stopping rule, not a significance test. No external fold result changes
parameters, bounds, early stopping or the extension rule. Independent outer folds
use two workers; trials within a study and individual XGBoost fits are single-threaded.

The depth range is 1-6, learning rate 0.015-0.12, min_child_weight 1-128, subsample
0.65-1, colsample_bytree 0.55-1 and reg_lambda 0.05-500. L1 and gamma each allow exact
zero or log-scaled positive values (0.0001-20 and 0.0001-2 respectively). Initial tree
caps are 2,400 and extend up to 9,600 if needed for inner early stopping; patience is
100 rounds. Enabled/disabled penalty sampler fields never enter XGBoost parameters.

{statements[3]}

{markdown_table(results['effort'])}

![Inner search and selected depth](../{rel}/tuning.png)

{markdown_table(results['selected'][parameter_columns])}

Inner minima participate in selection and early stopping and are optimistic diagnostics.
A guard reached while still improving, or a repeatedly selected range boundary, remains
an open tuning question; this report does not claim mathematical exhaustion of XGBoost.

## Fold comparison and error analysis

{markdown_table(results['fold_table'].reset_index())}

**Matched upgrade comparison:** the earlier 115-feature screen is compared below
only on its original folds/users, using the new model's corresponding OOF subset.
Training sets and feature family match; the search and early-stopping protocol were
strengthened, so this assesses their combined upgrade rather than trial count alone.
The old family was selected using those outcomes; this remains descriptive.

{markdown_table(results['matched_screen'])}

{statements[4]}

{statements[2]}

![Rating and missingness errors](../{rel}/errors.png)

{markdown_table(results['error_tables']['diagnostics'][['label','target_sd','prediction_sd','mean_error','missing_abs_error_spearman']])}

Target-cohort and missingness counts accompany RMSE in the saved rating_errors.csv and
missing_errors.csv tables. Cohorts describe residual difficulties and do not support
prediction rules requiring the unknown target. Prediction SD below target SD can
reflect conditional-mean prediction under squared loss, not necessarily a defect.

## Clipping and training importance

{markdown_table(results['error_tables']['clipping'][['label','raw_oof_rmse','overall_oof_rmse','n_clipped','rmse_reduction']])}

The model is fitted with squared error; clipping is applied to prediction-based scores.
Mean normalized training gain is averaged after normalization within each outer fit:

{markdown_table(results['importance'][['label','mean','std']].head(15))}

{markdown_table(results['group_gain'])}

Gain is a training diagnostic, not a causal effect or proof of incremental predictive
value. Correlated variables share credit, and continuous/high-cardinality inputs can
receive biased importance. The supplied movie-title file is used only for readable
labels. No external movie information is added.

## Fixed blends and interpretation limits

Five XGBoost weights (0,0.25,0.5,0.75,1) were fixed before training and average already
clipped parent OOF predictions. Endpoints reuse Ridge/new-XGB IDs; the three interior
weights are registered as separate derived experiments. Neither parents nor weights
are refitted for this comparison. Selecting the minimum weight or model uses OOF
outcomes, so the measured winner is exploratory. Learning weights for an unbiased
stacking assessment would require a properly nested procedure, not arbitrary re-splits
of globally generated OOF data.

These full ten-fold scores are comparable across the listed shared-fold experiments.
They are not directly comparable to the earlier three-fold feature screen, the
1,800-user confirmation pilot or a hidden competition test score. Fold SD is not a
confidence interval; training sets overlap. Prior EDA, feature-family selection and
previous experiments already exposed these labels. Nested CV isolates the current
parameter search, not all adaptive project decisions. The best listed model is a
candidate, and no test RMSE below 0.74 has been measured.

## Reproduction and next decision

{markdown_table(summary[['label','experiment_id']])}

All runs append to the existing ledger. Configs, source snapshots, input fingerprints,
environments, selected parameters, every inner score, row assignments, raw/clipped
OOF predictions and fold/trial checkpoints remain in the existing experiment folders.
Original data and historical results are preserved. The study checkpoint preserves
sampler RNG and in-progress evaluations; interrupted studies resume without discarding
completed work. Completed fold checksums include the nested study files.

Run a new model experiment from the repository root:
```bash
PYTHONPATH=src .venv/bin/python -m competition.train --config configs/xgb_115_nested.json
```
Resume an incomplete experiment with `--resume EXPERIMENT_ID`, or replay a completed
archived experiment with `--reproduce EXPERIMENT_ID`. The latter runs the full search
again and creates a new ledger row. It is not needed simply to read results.
Refresh this report without training:
```bash
PYTHONPATH=src .venv/bin/python -m competition.report_xgb115
```

See [10_XGBoost_115_Nested_CV.ipynb](../notebooks/10_XGBoost_115_Nested_CV.ipynb).
Verification scope is recorded in outputs/experiments/xgb_115_verification.json.
A completed-study restore plus selected-parameter refit is distinct from a fresh full
search replay; the verification record identifies which checks were actually run.
Further feature engineering, model families, all-data fitting and submissions remain
separate decisions after reviewing these results.
"""
    (root / "reports/XGB_115_RESULTS.md").write_text(text)
    return results, destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[2]
    )
    args = parser.parse_args()
    _, destination = write_report(args.root)
    print(destination)


if __name__ == "__main__":
    main()

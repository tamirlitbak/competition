"""Read saved baseline experiments and create tables, figures, and a report.

Reporting never trains a model. The notebook calls these same small functions,
so its conclusions and the Markdown report use the same persisted predictions.
"""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


FEATURE_LABELS = {
    "none": "No predictors (training-fold target mean)",
    "first_14": "First 14 movie ratings",
    "all_99": "All 99 original movie ratings",
}
PREPROCESSING_LABELS = {
    "none": "None",
    "native_missing": "Native NaN routing; no imputation or scaling",
    "mean_imputation_indicators_standard_scaling": "Fold-fitted movie means + missing indicators + standard scaling",
}


def load_results(root, experiment_ids=None):
    """Load a named round and verify that saved OOF rows and scores agree."""
    root = Path(root)
    experiment_dir = root / "outputs" / "experiments"
    if experiment_ids is None:
        manifest = json.loads((experiment_dir / "baseline_round.json").read_text())
        experiment_ids = manifest["experiment_ids"]
    if len(set(experiment_ids)) != len(experiment_ids):
        raise ValueError("Experiment IDs must be unique.")

    registry = pd.read_csv(experiment_dir / "experiment_log.csv")
    if registry["experiment_id"].duplicated().any():
        raise ValueError("The registry contains duplicate experiment IDs.")
    summary = registry.set_index("experiment_id").loc[experiment_ids].reset_index()
    if summary["cv_id"].nunique() != 1:
        raise ValueError("Only experiments with the same outer CV splits can be compared.")
    if summary["model_key"].duplicated().any():
        raise ValueError("Select one experiment per model for this baseline report.")

    fold_tables, oof_tables, search_tables = [], [], []
    configurations = {}
    reference_rows = None
    for record in summary.to_dict("records"):
        run_dir = experiment_dir / record["experiment_id"]
        configurations[record["model_key"]] = json.loads((run_dir / "config.json").read_text())
        n_splits = configurations[record["model_key"]]["cv"]["n_splits"]
        folds = pd.read_csv(run_dir / "fold_metrics.csv")
        oof = pd.read_csv(run_dir / "oof_predictions.csv")
        if len(oof) != 10000:
            raise ValueError("Each competition experiment must contain exactly 10,000 OOF users.")
        if not np.array_equal(np.sort(oof["fold"].unique()), np.arange(1, n_splits + 1)):
            raise ValueError("OOF assignments must contain the configured outer folds.")
        if not np.array_equal(np.sort(folds["fold"]), np.arange(1, n_splits + 1)):
            raise ValueError("Fold metrics must contain exactly one record for each outer fold.")
        if not oof.groupby("fold").size().eq(10000 // n_splits).all():
            raise ValueError("Each outer validation fold must contain the expected number of users.")
        expected_rows = np.arange(len(oof))
        if not np.array_equal(oof["row_id"], expected_rows):
            raise ValueError("OOF predictions must preserve original, unique row order.")
        if not np.array_equal(oof["source_row"], expected_rows + 1):
            raise ValueError("One-based source rows disagree with zero-based row IDs.")
        if not np.isfinite(oof[["target", "prediction", "prediction_raw"]]).all().all():
            raise ValueError("OOF predictions and targets must be finite.")
        if not oof["prediction"].between(1, 5).all():
            raise ValueError("Evaluation predictions must be clipped to [1, 5].")
        if not np.allclose(oof["prediction"], oof["prediction_raw"].clip(1, 5), atol=1e-12):
            raise ValueError("Saved raw and clipped predictions disagree.")
        alignment = oof[["row_id", "source_row", "fold", "target", "n_missing"]]
        if reference_rows is None:
            reference_rows = alignment
        elif not alignment.equals(reference_rows):
            raise ValueError("Models do not share identical row, target, and fold alignment.")
        calculated_rmse = np.sqrt(np.mean((oof["prediction"] - oof["target"]) ** 2))
        if not np.isclose(calculated_rmse, record["overall_oof_rmse"], rtol=1e-10, atol=1e-12):
            raise ValueError("The central OOF score differs from the saved predictions.")
        for fold in folds.itertuples():
            held_out = oof.loc[oof["fold"].eq(fold.fold)]
            calculated = np.sqrt(np.mean((held_out["prediction"] - held_out["target"]) ** 2))
            if len(held_out) != fold.n_valid or not np.isclose(calculated, fold.rmse, atol=1e-12):
                raise ValueError("Saved fold scores disagree with OOF predictions.")
        for table in (folds, oof):
            table["model_key"] = record["model_key"]
            table["model_name"] = record["model_name"]
            table["experiment_id"] = record["experiment_id"]
        fold_tables.append(folds)
        oof_tables.append(oof)
        if (run_dir / "ridge_search.csv").exists():
            search = pd.read_csv(run_dir / "ridge_search.csv")
            search["model_key"] = record["model_key"]
            search_tables.append(search)

    return {
        "summary": summary,
        "folds": pd.concat(fold_tables, ignore_index=True),
        "oof": pd.concat(oof_tables, ignore_index=True),
        "search": pd.concat(search_tables, ignore_index=True) if search_tables else pd.DataFrame(),
        "configs": configurations,
        "experiment_ids": list(experiment_ids),
    }


def result_tables(results):
    """Compute compact comparisons and error summaries from persisted results."""
    summary = results["summary"].copy()
    folds = results["folds"]
    oof = results["oof"].copy()
    oof["error"] = oof["prediction"] - oof["target"]
    oof["squared_error"] = oof["error"] ** 2
    oof["absolute_error"] = oof["error"].abs()

    # Keep method details separate from numeric scores so both tables remain readable.
    details = summary[["model_name", "features", "preprocessing", "hyperparameters"]].copy()
    # Keep the full JSON in the registry; show only the fitted parameters here.
    def compact_parameters(value):
        parameters = json.loads(value)
        if "alpha_by_outer_fold" in parameters:
            alphas = ", ".join(f"{alpha:.6g}" for alpha in parameters["alpha_by_outer_fold"])
            return f"Intercept; Cholesky solver; alpha by fold: [{alphas}]"
        if "params_by_outer_fold" in parameters:
            return "See saved per-fold XGBoost hyperparameters"
        if "strategy" in parameters:
            return f"strategy={parameters['strategy']}"
        return "fit_intercept=True"
    details["hyperparameters"] = details["hyperparameters"].map(compact_parameters)
    details["features"] = details["features"].replace(FEATURE_LABELS)
    details["preprocessing"] = details["preprocessing"].replace(PREPROCESSING_LABELS)
    scores = summary[["model_name", *[f"fold_{i}_rmse" for i in range(1, int(folds["fold"].max()) + 1)],
                      "mean_cv_rmse", "std_cv_rmse", "overall_oof_rmse", "training_rmse"]].copy()
    scores["validation_minus_training"] = scores["mean_cv_rmse"] - scores["training_rmse"]
    clipping = summary[["model_name", "raw_oof_rmse", "overall_oof_rmse", "n_clipped"]].copy()
    clipping["rmse_reduction"] = clipping["raw_oof_rmse"] - clipping["overall_oof_rmse"]

    rating_errors = oof.groupby(["model_key", "model_name", "target"], sort=False).agg(
        n=("target", "size"), mse=("squared_error", "mean"), mae=("absolute_error", "mean"),
        mean_prediction=("prediction", "mean"), bias=("error", "mean"),
    ).reset_index()
    rating_errors["rmse"] = np.sqrt(rating_errors.pop("mse"))

    # Fixed interpretable bins avoid choosing thresholds after examining errors.
    oof["missing_group"] = pd.cut(oof["n_missing"], [-0.5, 9.5, 19.5, 29.5, 99.5],
                                   labels=["0-9", "10-19", "20-29", "30-99"])
    missing_errors = oof.groupby(["model_key", "model_name", "missing_group"],
                                 observed=True, sort=False).agg(
        n=("target", "size"), mse=("squared_error", "mean"),
        mean_target=("target", "mean"), mean_prediction=("prediction", "mean"),
    ).reset_index()
    missing_errors["rmse"] = np.sqrt(missing_errors.pop("mse"))
    diagnostics = []
    for model_key, group in oof.groupby("model_key", sort=False):
        diagnostics.append({
            "model_key": model_key, "model_name": group["model_name"].iloc[0],
            "target_sd": group["target"].std(ddof=1),
            "prediction_sd": group["prediction"].std(ddof=1),
            "mean_error": group["error"].mean(),
            "missing_abs_error_spearman": group["n_missing"].corr(group["absolute_error"], method="spearman"),
        })

    # Paired fold comparisons hold the validation users fixed for each difference.
    comparison_rows = []
    wide_folds = folds.pivot(index="fold", columns="model_key", values="rmse")
    for previous, candidate in [("dummy", "linear_14"), ("linear_14", "linear_99"), ("linear_99", "ridge_99"), ("ridge_99", "xgboost_99")]:
        if previous in wide_folds and candidate in wide_folds:
            improvement = wide_folds[previous] - wide_folds[candidate]
            row = {"comparison": f"{candidate} versus {previous}", "folds_improved": int((improvement > 0).sum()),
                   "mean_rmse_reduction": improvement.mean(), "min_reduction": improvement.min(),
                   "max_reduction": improvement.max()}
            row.update({f"fold_{int(fold)}_reduction": value for fold, value in improvement.items()})
            comparison_rows.append(row)
    alphas = folds.loc[folds["alpha"].notna(), ["model_name", "fold", "alpha"]].copy()
    return {"details": details, "scores": scores, "clipping": clipping, "rating_errors": rating_errors,
            "missing_errors": missing_errors, "diagnostics": pd.DataFrame(diagnostics),
            "paired_comparisons": pd.DataFrame(comparison_rows), "alphas": alphas}


def plot_performance(results):
    """Show uncertainty descriptively and retain the paired fold trajectories."""
    summary = results["summary"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    names = summary["model_name"].tolist()
    positions = np.arange(len(names))
    axes[0].errorbar(summary["mean_cv_rmse"], positions, xerr=summary["std_cv_rmse"],
                     fmt="o", capsize=4, label="Mean CV RMSE +/- fold SD")
    axes[0].scatter(summary["training_rmse"], positions, marker="x", label="Mean training RMSE")
    axes[0].set_yticks(positions, names)
    axes[0].invert_yaxis()
    axes[0].set(title="Training and validation error", xlabel="RMSE (lower is better)", ylabel="Model")
    axes[0].legend(fontsize=8)
    for record in summary.to_dict("records"):
        fold_rows = results["folds"].loc[results["folds"]["model_key"].eq(record["model_key"])].sort_values("fold")
        axes[1].plot(fold_rows["fold"], fold_rows["rmse"], marker="o", label=record["model_name"])
    axes[1].set(title="Performance on the same held-out folds", xlabel="Outer fold", ylabel="Clipped validation RMSE", xticks=sorted(results["folds"]["fold"].unique()))
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_rating_errors(tables):
    """Inspect target-conditional errors and compression of predicted ratings."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for name, group in tables["rating_errors"].groupby("model_name", sort=False):
        group = group.sort_values("target")
        axes[0].plot(group["target"], group["rmse"], marker="o", label=name)
        axes[1].plot(group["target"], group["mean_prediction"], marker="o", label=name)
    axes[0].set(title="OOF error by actual target rating", xlabel="Actual target rating", ylabel="RMSE", xticks=range(1, 6))
    axes[1].plot([1, 5], [1, 5], linestyle="--", color="black", label="Mean prediction equals rating")
    axes[1].set(title="Conditional mean predictions", xlabel="Actual target rating", ylabel="Mean OOF prediction", xticks=range(1, 6), ylim=(0.9, 5.1))
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_missingness_errors(tables):
    """Compare errors by the number of missing movie ratings, with group sizes."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for name, group in tables["missing_errors"].groupby("model_name", sort=False):
        group = group.sort_values("missing_group")
        axes[0].plot(group["missing_group"].astype(str), group["rmse"], marker="o", label=name)
    axes[0].set(title="OOF error by missingness", xlabel="Missing ratings among 99 movies", ylabel="RMSE")
    axes[0].legend(fontsize=8)
    group_sizes = tables["missing_errors"].drop_duplicates("missing_group").sort_values("missing_group")
    bars = axes[1].bar(group_sizes["missing_group"].astype(str), group_sizes["n"], color="slateblue")
    axes[1].bar_label(bars, padding=3)
    axes[1].set(title="Users in each missingness group", xlabel="Missing ratings among 99 movies", ylabel="Number of users")
    axes[1].margins(y=0.15)
    fig.tight_layout()
    return fig


def plot_ridge_search(results):
    """Show inner-CV curves only; outer-fold scores never choose alpha."""
    search = results["search"]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for fold, group in search.groupby("outer_fold", sort=True):
        group = group.sort_values("alpha").drop_duplicates("alpha")
        ax.plot(group["alpha"], group["mean_inner_rmse"], marker=".", label=f"Outer fold {fold}")
        chosen = results["folds"].loc[results["folds"]["fold"].eq(fold) & results["folds"]["alpha"].notna(), "alpha"]
        if len(chosen):
            nearest = (group["alpha"] - chosen.iloc[0]).abs().idxmin()
            ax.scatter(group.loc[nearest, "alpha"], group.loc[nearest, "mean_inner_rmse"], s=65, facecolors="none", edgecolors="black")
    ax.set_xscale("log")
    ax.set(title="Ridge alpha selection inside each outer training fold", xlabel="Alpha (log scale)", ylabel="Mean inner-CV clipped RMSE")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def interpretations(results, tables):
    """Write observations using saved numbers, separating them from hypotheses."""
    summary = results["summary"].sort_values("overall_oof_rmse")
    best = summary.iloc[0]
    best_key = best["model_key"]
    runner_up = summary.iloc[1] if len(summary) > 1 else best
    best_rating = tables["rating_errors"].loc[tables["rating_errors"]["model_key"].eq(best_key)]
    worst = best_rating.loc[best_rating["rmse"].idxmax()]
    low = best_rating.loc[best_rating["target"].eq(1)].iloc[0]
    high = best_rating.loc[best_rating["target"].eq(5)].iloc[0]
    diagnostic = tables["diagnostics"].set_index("model_key").loc[best_key]
    best_missing = tables["missing_errors"].loc[tables["missing_errors"]["model_key"].eq(best_key)]
    high_missing = best_missing.loc[best_missing["rmse"].idxmax()]
    train_gap = best["mean_cv_rmse"] - best["training_rmse"]
    clipping = tables["clipping"]
    max_clipping = clipping.loc[clipping["rmse_reduction"].idxmax()]
    alpha_values = tables["alphas"]["alpha"].tolist()
    paired = tables["paired_comparisons"]
    pair_text = " ".join(
        f"{r.comparison}: lower RMSE in {r.folds_improved}/5 folds; mean reduction {r.mean_rmse_reduction:.6f}."
        for r in paired.itertuples()
    )
    return {
        "performance": (
            f"**Observed:** {best['model_name']} has the lowest overall OOF RMSE, **{best['overall_oof_rmse']:.6f}**. "
            f"Its advantage over the next model is {runner_up['overall_oof_rmse'] - best['overall_oof_rmse']:.6f} RMSE. "
            "These are held-out predictions from the specified outer splits, not a score on the competition test set. "
            "Choosing the winner among these results adds model-selection uncertainty."
        ),
        "folds": (
            f"**Observed:** {pair_text}\n\n"
            "**Interpretation:** positive reductions favor the candidate. Fold errors share training data, so the fold SD "
            "is descriptive variation, not a confidence interval; five paired results do not justify a strong significance claim. "
            "The first-14 to all-99 comparison changes both movie coverage and missingness indicators. An ablation is needed "
            "to isolate the value of the indicators."
        ),
        "clipping": (
            f"**Observed:** clipping changed {int(clipping['n_clipped'].sum()):,} predictions across the selected experiments. "
            f"The largest OOF RMSE reduction was {max_clipping['rmse_reduction']:.6f}, for {max_clipping['model_name']}. "
            "Because all true ratings lie in [1, 5], projecting predictions into that interval cannot increase squared error "
            "for any observation. Raw predictions remain saved for diagnosis; no rounding to integer ratings is performed."
        ),
        "ratings": (
            f"**Observed:** for {best['model_name']}, actual rating {int(worst['target'])} has the largest subgroup RMSE "
            f"({worst['rmse']:.4f}; n={int(worst['n']):,}). Users with actual rating 1 receive a mean prediction "
            f"of {low['mean_prediction']:.3f} (n={int(low['n']):,}), while those with rating 5 receive "
            f"{high['mean_prediction']:.3f} (n={int(high['n']):,}). Its OOF prediction SD is "
            f"{diagnostic['prediction_sd']:.3f}, compared with target SD {diagnostic['target_sd']:.3f}.\n\n"
            "**Interpretation:** predictions have less spread than observed outcomes, with residual error at the extremes. "
            "Squared-error regression estimates a conditional mean, which can have smaller variance than the outcome. "
            "This target-conditioned view is not a calibration test conditional on predicted values, and it does not justify "
            "stretching predictions or balancing target classes without new validation."
        ),
        "missingness": (
            f"**Observed:** for {best['model_name']}, the Spearman correlation between missing-rating count and absolute "
            f"OOF error is {diagnostic['missing_abs_error_spearman']:.3f}. The highest-error missingness bin is "
            f"{high_missing['missing_group']} missing movies (RMSE {high_missing['rmse']:.4f}; "
            f"n={int(high_missing['n']):,}).\n\n"
            "**Limitation:** group sizes and target composition differ. This association cannot establish that missingness "
            "causes error or that a new missingness feature will improve the model. The existing indicators already encode "
            "which movies are missing, while these bins summarize only how many."
        ),
        "training": (
            f"**Observed:** the leading model's mean validation-minus-training RMSE is {train_gap:.6f}. "
            "Training RMSE averages predictions on the five outer training sets after fitting (and, for Ridge, tuning); "
            "it is an optimistic in-sample diagnostic, not a generalization estimate or a full-data model score. "
            "A gap reflects fitting flexibility and sample size; its presence alone does not prove harmful overfitting."
        ),
        "ridge": (
            "**Observed:** Ridge selected outer-fold alpha values "
            + ", ".join(f"{value:.6g}" for value in alpha_values)
            + ". Each alpha was selected using only the corresponding outer training users. "
            "The curves show mean inner-fold clipped RMSE; they are not additional outer performance estimates. "
            "The saved inner-search SD follows scikit-learn's population convention (ddof=0), while the reported outer-fold SD uses ddof=1. "
            "The five selected values describe a tuning procedure, not a single final alpha for deployment. "
            "A later full-data fit should repeat the same inner search on all training users."
        ),
        "next_steps": (
            "**Next hypotheses to test:** retain these splits and use the strongest baseline as the comparison point. "
            "First isolate missingness indicators with an all-99 ablation, then compare permitted user summaries and date "
            "features one group at a time. Only subsequent experiments can establish incremental value. "
            "Keep transformations and any feature selection within training folds. If many choices are made using these "
            "same CV results, add an independent confirmation procedure. No test predictions or submission files were created."
        ),
    }


def markdown_table(frame, digits=6):
    """Create a small Markdown table without an extra formatting dependency."""
    frame = frame.copy()
    for column in frame:
        if pd.api.types.is_float_dtype(frame[column]):
            frame[column] = frame[column].map(lambda value: "" if pd.isna(value) else f"{value:.{digits}f}")
    def safe(value):
        return str(value).replace("|", "\\|").replace("\n", " ")
    lines = ["| " + " | ".join(map(safe, frame.columns)) + " |", "| " + " | ".join(["---"] * len(frame.columns)) + " |"]
    lines += ["| " + " | ".join(map(safe, row)) + " |" for row in frame.itertuples(index=False, name=None)]
    return "\n".join(lines)


def write_report(root, experiment_ids=None):
    """Generate the report and supporting artifacts from completed experiments."""
    # File generation needs no graphical desktop; the notebook uses inline plotting separately.
    plt.switch_backend("Agg")
    root = Path(root)
    results = load_results(root, experiment_ids)
    tables = result_tables(results)
    notes = interpretations(results, tables)
    round_id = hashlib.sha256("\n".join(results["experiment_ids"]).encode()).hexdigest()[:12]
    report_dir = root / "outputs" / "experiments" / "reports" / round_id
    report_dir.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(report_dir / f"{name}.csv", index=False)
    figures = {"performance": plot_performance(results), "rating_errors": plot_rating_errors(tables),
               "missingness_errors": plot_missingness_errors(tables), "ridge_search": plot_ridge_search(results)}
    for name, figure in figures.items():
        figure.savefig(report_dir / f"{name}.png", dpi=160, bbox_inches="tight")
        plt.close(figure)
    relative_dir = report_dir.relative_to(root).as_posix()
    config = next(iter(results["configs"].values()))
    earliest = results["summary"]["created_at_utc"].min()
    text = [
        "# Baseline results and experiment infrastructure",
        f"Generated from the saved experiments listed below (first run: {earliest}). "
        "All numeric observations are computed from persisted results; rerun `PYTHONPATH=src .venv/bin/python -m competition.report` to refresh.",
        "## Data and evaluation",
        "Predict each user's 1-5 rating of *Miss Congeniality* from supplied movie ratings. The 10,000 labeled rows "
        "remain in their original order. The first 14 predictor movies are complete; zero in the other movie columns "
        "means missing. Dates and genres are not used in this baseline round. Test targets are unavailable, and the "
        "test set is not predicted or used to fit preprocessing.",
        f"Outer CV: `{json.dumps(config['cv'], sort_keys=True)}`. Every model uses the same saved fold assignment. "
        "Each user has exactly one OOF prediction. Mean CV RMSE is the arithmetic mean of five fold RMSEs; fold SD "
        "uses `ddof=1`. Overall OOF RMSE pools all squared errors before taking the square root. With equal fold sizes "
        "it is the square root of the mean fold MSE, so it need not equal mean CV RMSE.",
        "All learned preprocessing is fitted within the training fold. Both all-99 models use movie-wise mean "
        "imputation, missingness indicators, and standard scaling. Indicators are created from missingness seen in "
        "the fitting sample. Standardization gives Ridge a comparable penalty across columns; the intercept is unpenalized. "
        "The 14-movie linear model needs no imputation. Dummy predicts its training-fold target mean.",
        f"Ridge inner CV: `{json.dumps(config['inner_cv'], sort_keys=True)}`. "
        f"Saved search settings: `{json.dumps(config['ridge_search'], sort_keys=True)}`. "
        "The broad logarithmic grid is refined around the best region; boundary expansion depends only on inner scores. "
        "Imputation and scaling are fitted again inside every inner training fold. Selection and evaluation use clipped "
        "RMSE. All predictions are clipped to [1, 5], with raw values retained.",
        "## Model specifications", markdown_table(tables["details"]),
        "## Performance", markdown_table(tables["scores"]), notes["performance"],
        f"![Model comparison](../{relative_dir}/performance.png)", notes["training"],
        "## Ridge tuning", markdown_table(tables["alphas"]), notes["ridge"],
        f"![Inner Ridge search](../{relative_dir}/ridge_search.png)",
        "## Clipping", markdown_table(tables["clipping"]), notes["clipping"],
        "## Paired fold improvements", markdown_table(tables["paired_comparisons"]), notes["folds"],
        "## Initial error analysis", notes["ratings"],
        f"![Errors by rating](../{relative_dir}/rating_errors.png)",
        notes["missingness"], f"![Errors by missingness](../{relative_dir}/missingness_errors.png)",
        "## Limitations and next steps",
        "The instructor's **0.7769** is a competition **test-set** RMSE and is not directly comparable to these CV "
        "scores. No claim about beating that test benchmark is supported here. The earlier target-aware EDA used all "
        "labeled observations: nested CV prevents alpha-tuning leakage but cannot undo prior exploratory exposure. "
        "These results do not estimate the improvement from each feature group separately.",
        notes["next_steps"],
        "## Saved experiments and reproducibility",
        markdown_table(results["summary"][["experiment_id", "model_name", "cv_id", "code_hash"]]),
        "The central `outputs/experiments/experiment_log.csv` records completed experiments without replacing prior "
        "rows. Each run directory contains its configuration, metadata, code snapshot, environment record, fold scores, "
        "and raw/clipped OOF predictions; Ridge also stores all inner-search results. `row_id` is zero-based and "
        "`source_row` is the one-based line in the original training files. Do not use either as a feature. "
        "See README for run and replay commands. Numerical result tables and figures for this report are stored in "
        f"`{relative_dir}/`. The manifest `outputs/experiments/baseline_round.json` fixes the experiments shown here; "
        "subsequent replay runs can append to the registry without changing this comparison.",
        "## Method references",
        "The implementation follows scikit-learn's [Pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html), "
        "[SimpleImputer](https://scikit-learn.org/stable/modules/generated/sklearn.impute.SimpleImputer.html), and "
        "[nested cross-validation](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html) documentation.",
    ]
    destination = root / "reports" / "BASELINE_RESULTS.md"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n\n".join(text) + "\n")
    return destination, report_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Project root (run from the repository root by default).")
    parser.add_argument("--experiments", nargs="+", help="Explicit experiment IDs; otherwise use baseline_round.json.")
    arguments = parser.parse_args()
    destination, report_dir = write_report(arguments.root, arguments.experiments)
    print(f"Report written to {destination}")
    print(f"Supporting tables and figures written to {report_dir}")


if __name__ == "__main__":
    main()

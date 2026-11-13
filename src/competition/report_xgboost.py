"""Compare the saved 10-fold Ridge and XGBoost experiments without fitting models."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from competition.report import (
    load_results, result_tables, markdown_table, plot_performance,
    plot_rating_errors, plot_missingness_errors,
)


TUNABLE_COLUMNS = ["max_depth", "learning_rate", "min_child_weight", "subsample",
                   "colsample_bytree", "reg_lambda", "reg_alpha", "gamma"]


def load_phase3_results(root, experiment_ids=None):
    """Use the fixed round manifest and the shared OOF consistency checks."""
    root = Path(root)
    if experiment_ids is None:
        manifest = json.loads((root / "outputs/experiments/xgboost_round.json").read_text())
        experiment_ids = manifest["experiment_ids"]
    results = load_results(root, experiment_ids)
    if set(results["summary"]["model_key"]) != {"ridge_99", "xgboost_99"}:
        raise ValueError("Select one Ridge and one XGBoost experiment for this report")
    if any(config["cv"] != {"n_splits": 10, "shuffle": True, "random_state": 42}
           for config in results["configs"].values()):
        raise ValueError("Phase 3 requires the shared shuffled seed-42 ten-fold protocol")
    record = results["summary"].set_index("model_key").loc["xgboost_99"]
    directory = root / "outputs/experiments" / record["experiment_id"]
    results["xgb_search"] = pd.read_csv(directory / "xgboost_search.csv")
    results["xgb_hyperparameters"] = json.loads((directory / "hyperparameters.json").read_text())
    return results


def phase3_tables(results):
    """Summarize paired predictions, tuning choices, and subgroup errors."""
    tables = result_tables(results)
    folds = results["folds"]
    paired = folds.pivot(index="fold", columns="model_key", values="rmse")
    paired["ridge_minus_xgboost"] = paired["ridge_99"] - paired["xgboost_99"]
    tables["fold_comparison"] = paired.reset_index()
    tables["aggregate_scores"] = results["summary"][[
        "model_name", "mean_cv_rmse", "std_cv_rmse", "overall_oof_rmse", "training_rmse"
    ]].copy()
    tables["aggregate_scores"]["validation_minus_training"] = (
        tables["aggregate_scores"]["mean_cv_rmse"] - tables["aggregate_scores"]["training_rmse"])

    # Keep one record per candidate, while retaining all individual inner-fold scores on disk.
    search = results["xgb_search"]
    candidate_columns = ["outer_fold", "candidate_id", "stage", "mean_inner_rmse",
                         "std_inner_rmse", "evaluated_folds", "finalist", "selected", *TUNABLE_COLUMNS]
    candidates = search[candidate_columns].drop_duplicates(["outer_fold", "candidate_id"])
    tables["search_candidates"] = candidates
    selected = []
    for outer_fold, group in search.loc[search["selected"]].groupby("outer_fold", sort=True):
        if group["candidate_id"].nunique() != 1:
            raise ValueError("Each outer fold must select exactly one XGBoost candidate")
        row = group.iloc[0]
        record = {"fold": int(outer_fold), "candidate_id": int(row["candidate_id"]),
                  "mean_inner_rmse": row["mean_inner_rmse"],
                  "n_estimators": int(np.median(group["best_n_estimators"]))}
        record.update({column: row[column] for column in TUNABLE_COLUMNS})
        # Prefer the actual refit record if the experiment writer includes it.
        fold_record = folds.loc[folds["model_key"].eq("xgboost_99") & folds["fold"].eq(outer_fold)].iloc[0]
        if "hyperparameters_json" in fold_record and pd.notna(fold_record["hyperparameters_json"]):
            parameters = json.loads(fold_record["hyperparameters_json"])
            record.update({name: parameters[name] for name in ["n_estimators", *TUNABLE_COLUMNS]})
        selected.append(record)
    tables["selected_xgb_parameters"] = pd.DataFrame(selected)
    settings = results["configs"]["xgboost_99"]["xgboost_search"]
    space_rows = []
    for name, bounds in settings["parameter_ranges"].items():
        distribution = "Log-uniform"
        if name == "max_depth":
            distribution = "Discrete uniform"
        elif name in {"subsample", "colsample_bytree"}:
            distribution = "Uniform"
        elif name in {"reg_alpha", "gamma"}:
            distribution = "Zero with probability 0.35; otherwise log-uniform"
        space_rows.append({"parameter": name, "lower": bounds[0], "upper": bounds[1],
                           "random_sampling": distribution})
    tables["search_space"] = pd.DataFrame(space_rows)
    tables["anchor_candidates"] = search.loc[
        search["candidate_source"].eq("anchor"), ["candidate_id", *TUNABLE_COLUMNS]
    ].drop_duplicates("candidate_id")
    tables["search_effort"] = search.groupby("outer_fold").agg(
        candidates=("candidate_id", "nunique"), inner_fits=("candidate_id", "size"),
        cap_reached_fits=("cap_reached", "sum"),
        cap_extensions=("cap_extensions", "sum"),
        smallest_best_tree_count=("best_n_estimators", "min"),
        largest_best_tree_count=("best_n_estimators", "max"),
    ).reset_index()
    rating = tables["rating_errors"]
    rating_comparison = rating.pivot(index="target", columns="model_key", values="rmse")
    rating_comparison["ridge_minus_xgboost"] = rating_comparison["ridge_99"] - rating_comparison["xgboost_99"]
    rating_comparison["n_users"] = rating.drop_duplicates("target").set_index("target")["n"]
    tables["rating_comparison"] = rating_comparison.reset_index()
    return tables


def phase3_interpretations(results, tables):
    """Derive the text from measured results; improvement is never assumed."""
    summary = results["summary"].set_index("model_key")
    ridge, xgb = summary.loc["ridge_99"], summary.loc["xgboost_99"]
    difference = ridge["overall_oof_rmse"] - xgb["overall_oof_rmse"]
    improved = int((tables["fold_comparison"]["ridge_minus_xgboost"] > 0).sum())
    direction = "lower" if difference > 0 else "higher" if difference < 0 else "equal"
    winner = xgb if difference > 0 else ridge
    percent = 100 * difference / ridge["overall_oof_rmse"]
    ridge_gap = ridge["mean_cv_rmse"] - ridge["training_rmse"]
    xgb_gap = xgb["mean_cv_rmse"] - xgb["training_rmse"]
    xgb_rating = tables["rating_errors"].loc[tables["rating_errors"]["model_key"].eq("xgboost_99")].set_index("target")
    worst_rating = xgb_rating["rmse"].idxmax()
    low, high = xgb_rating.loc[1], xgb_rating.loc[5]
    diagnostic = tables["diagnostics"].set_index("model_key").loc["xgboost_99"]
    missing = tables["missing_errors"].loc[tables["missing_errors"]["model_key"].eq("xgboost_99")]
    worst_missing = missing.loc[missing["rmse"].idxmax()]
    chosen = tables["selected_xgb_parameters"]
    effort = tables["search_effort"]
    clipping = tables["clipping"].set_index("model_name").loc[xgb["model_name"]]
    return {
        "performance": (
            f"**Observed:** XGBoost's OOF RMSE is **{xgb['overall_oof_rmse']:.6f}**, compared with "
            f"**{ridge['overall_oof_rmse']:.6f}** for Ridge. XGBoost is {direction} by "
            f"{abs(difference):.6f} RMSE; the signed relative reduction is {percent:.2f}%. "
            f"It improves in **{improved}/10** paired outer folds. The measured leader is **{winner['model_name']}**.\n\n"
            "**Interpretation:** each fold compares exactly the same held-out users. Fold variation is descriptive; "
            "the overlapping training samples make these ten differences dependent. These results assess the "
            "specified search procedures, rather than proving that one model family always wins."
        ),
        "tuning": (
            f"**Observed:** the search performed {int(effort['candidates'].sum())} candidate evaluations "
            f"across ten outer folds, using {int(effort['inner_fits'].sum())} candidate-fold evaluations. Selected depths range "
            f"from {int(chosen['max_depth'].min())} to {int(chosen['max_depth'].max())}; the final refit uses "
            f"{int(chosen['n_estimators'].min())}-{int(chosen['n_estimators'].max())} trees. "
            f"The recorded final tree-cap flag occurs in {int(effort['cap_reached_fits'].sum())} inner fits; "
            f"there were {int(effort['cap_extensions'].sum())} cap extensions. "
            "Inspect the saved search table for the complete trial history and settings.\n\n"
            "**Interpretation:** early-stopping scores also participate in selecting candidates, so their minima "
            "are optimistic selection diagnostics. The outer folds provide the held-out performance estimate. "
            "The selected tree count is transferred to a refit on all outer training users without an outer eval_set. "
            "No tree count or hyperparameter is chosen using outer validation errors."
        ),
        "overfitting": (
            f"**Observed:** XGBoost has mean training RMSE {xgb['training_rmse']:.6f} and mean validation "
            f"RMSE {xgb['mean_cv_rmse']:.6f}, a gap of {xgb_gap:.6f}. Ridge's corresponding gap is "
            f"{ridge_gap:.6f}.\n\n"
            "**Interpretation:** a flexible tree ensemble can fit training data more closely. Training error is "
            "optimistic and its gap alone does not establish harmful overfitting. Judge whether that flexibility "
            "helps using the paired outer errors, together with the regularization and early-stopping results."
        ),
        "extremes": (
            f"**Observed:** XGBoost's largest target-group RMSE occurs at actual rating {int(worst_rating)} "
            f"({xgb_rating.loc[worst_rating, 'rmse']:.4f}; n={int(xgb_rating.loc[worst_rating, 'n']):,}). "
            f"For actual rating 1, mean prediction is {low['mean_prediction']:.3f} and RMSE is {low['rmse']:.4f} "
            f"(n={int(low['n']):,}); for actual rating 5, mean prediction is {high['mean_prediction']:.3f} "
            f"and RMSE is {high['rmse']:.4f} (n={int(high['n']):,}). Prediction SD is "
            f"{diagnostic['prediction_sd']:.3f}, versus target SD {diagnostic['target_sd']:.3f}.\n\n"
            "**Interpretation:** target-conditioned errors expose rare extremes and remaining compression. "
            "A conditional-mean predictor can naturally have less variation than the outcome. These plots "
            "are not calibration tests conditional on predicted values and do not justify stretching predictions "
            "without an independently validated experiment."
        ),
        "missingness": (
            f"**Observed:** XGBoost's Spearman correlation between missing count and absolute OOF error is "
            f"{diagnostic['missing_abs_error_spearman']:.3f}. Its highest-error missingness group is "
            f"{worst_missing['missing_group']} missing ratings (RMSE {worst_missing['rmse']:.4f}; "
            f"n={int(worst_missing['n']):,}).\n\n"
            "**Limitation:** groups also differ in target composition. This diagnostic does not isolate a causal "
            "effect of missingness. Missing count is used only for analysis here; XGBoost receives exactly the "
            "99 original movie columns and learns a default missing-value direction at tree splits."
        ),
        "clipping": (
            f"**Observed:** XGBoost clipped {int(clipping['n_clipped'])} OOF predictions. Raw RMSE "
            f"{clipping['raw_oof_rmse']:.6f} becomes {clipping['overall_oof_rmse']:.6f} after clipping. "
            "Clipping to [1,5] cannot increase squared error when observed ratings lie in that interval; "
            "predictions remain continuous rather than rounded."
        ),
        "next": (
            "**Hypotheses for the next phase:** test predictor-only user mean, spread, and history size; "
            "ratings relative to a user's common-14 mean; and supplied date summaries such as relative lags, "
            "activity span, and before/same/after-target counts. Compare feature groups incrementally against "
            "this fixed ten-fold reference, keeping learned transformations inside training folds. "
            "No proposed feature has been implemented or shown to improve performance in this phase. "
            "The reported instructor permission for genre features can be considered separately later."
        ),
    }


def plot_tuning(results, tables):
    """Display internal search progress and the selected refit complexity."""
    candidates = tables["search_candidates"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    # Screening scores share the same first inner fold; never mix them with three-fold averages.
    screening = results["xgb_search"].loc[results["xgb_search"]["inner_fold"].eq(1)]
    for fold, group in screening.groupby("outer_fold", sort=True):
        group = group.sort_values("candidate_id")
        axes[0].plot(np.arange(1, len(group) + 1), group["rmse"].cummin(),
                     label=f"Fold {int(fold)}", alpha=0.8)
    axes[0].set(title="Screening progress on the first inner fold",
                xlabel="Candidate evaluation order", ylabel="Best screening clipped RMSE")
    axes[0].legend(fontsize=7, ncol=2)
    selected = tables["selected_xgb_parameters"]
    axes[1].bar(selected["fold"], selected["n_estimators"], color="steelblue")
    axes[1].set(title="Trees used in each outer-training refit", xlabel="Outer fold",
                ylabel="Number of trees", xticks=range(1, 11))
    fig.tight_layout()
    return fig


def write_phase3_report(root, experiment_ids=None):
    """Generate the Markdown report, plots, and tables from the selected saved runs."""
    plt.switch_backend("Agg")
    root = Path(root)
    results = load_phase3_results(root, experiment_ids)
    tables = phase3_tables(results)
    notes = phase3_interpretations(results, tables)
    identifier = hashlib.sha256("\n".join(results["experiment_ids"]).encode()).hexdigest()[:12]
    destination = root / "outputs/experiments/reports" / f"xgboost_{identifier}"
    destination.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(destination / f"{name}.csv", index=False)
    figures = {"performance": plot_performance(results), "rating_errors": plot_rating_errors(tables),
               "missingness": plot_missingness_errors(tables), "tuning": plot_tuning(results, tables)}
    for name, figure in figures.items():
        figure.savefig(destination / f"{name}.png", dpi=160, bbox_inches="tight")
        plt.close(figure)
    relative = destination.relative_to(root).as_posix()
    xgb_config = results["configs"]["xgboost_99"]
    ridge_config = results["configs"]["ridge_99"]
    sections = [
        "# Phase 3: XGBoost baseline on the original movie ratings",
        "This report is generated from persisted experiment artifacts. The notebook uses the same analysis "
        "functions. Run `PYTHONPATH=src .venv/bin/python -m competition.report_xgboost` from the project root to refresh it.",
        "## Methods and validation",
        "The task is numerical prediction of each user's 1-5 rating of *Miss Congeniality*. All 10,000 training "
        "users retain their original row positions. The new evaluation protocol is "
        "`KFold(n_splits=10, shuffle=True, random_state=42)`: each outer fit uses 9,000 users and predicts the "
        "other 1,000. Both models share exactly these persisted splits. Every user has one OOF prediction.",
        "XGBoost receives exactly the 99 original movie ratings. Zero becomes NaN through a deterministic "
        "marker conversion; native missing-value handling learns split directions during fitting. No mean "
        "imputation, scaling, missingness indicators, dates, genres, user summaries, or other new predictors "
        "are added to XGBoost. Ridge retains the earlier pipeline: fold-fitted mean imputation, missingness "
        "indicators, standardization, and a tuned L2 penalty. The comparison concerns these two complete "
        "procedures; it does not isolate the estimator from its missing-data representation.",
        f"Ridge reuses its existing tuning implementation with inner CV `{json.dumps(ridge_config['inner_cv'], sort_keys=True)}` "
        f"and search settings `{json.dumps(ridge_config['ridge_search'], sort_keys=True)}`.",
        "XGBoost uses a prespecified two-stage anchor/random search within outer-training users only. "
        "The first inner fold screens every candidate; the top candidates complete the other two inner "
        "folds. Final selection compares three-fold mean clipped RMSE only among these finalists. "
        "Each inner fit applies early stopping with clipped RMSE. The selected candidate's median best "
        "tree count is used in a refit on all "
        "9,000 outer-training users. The outer validation set never serves as an eval_set. "
        "The same seeded candidate set is reused across outer folds. Shallow anchor trees provide "
        "a low-interaction reference, while random candidates explore stronger interactions, shrinkage, "
        "row/column sampling, and coefficient/split regularization. "
        "The saved search settings below define the seeds, candidate counts, parameter ranges, "
        "and stopping rules for exact reproduction.",
        "```json\n" + json.dumps(xgb_config["xgboost_search"], indent=2, sort_keys=True) + "\n```",
        "All evaluation and selection predictions are clipped to [1,5]. Mean CV RMSE averages the ten "
        "fold RMSEs; SD uses ddof=1. Overall OOF RMSE pools squared errors before taking the square root. "
        "Training RMSE averages the ten in-sample outer-training RMSEs. Earlier five-fold results remain "
        "in the ledger and their original run folders; the cv_id and saved settings distinguish protocols. "
        "A five-to-ten-fold score difference also changes training-set size and is not a controlled model comparison.",
        "## Paired ten-fold performance", markdown_table(tables["aggregate_scores"]),
        markdown_table(tables["fold_comparison"]), notes["performance"],
        f"![Performance comparison](../{relative}/performance.png)", notes["overfitting"],
        "## Tuning results", notes["tuning"], markdown_table(tables["search_effort"]),
        "### Random-search parameter space", markdown_table(tables["search_space"]),
        "Anchor depths: " + ", ".join(str(int(value)) for value in tables["anchor_candidates"]["max_depth"]) +
        ". The complete anchor settings are included in the saved search table and report CSV artifacts.",
        "### Ridge alpha by outer fold", markdown_table(tables["alphas"]),
        "### XGBoost selected tree settings", markdown_table(tables["selected_xgb_parameters"][[
            "fold", "candidate_id", "max_depth", "learning_rate", "n_estimators", "mean_inner_rmse"]]),
        "### XGBoost selected regularization and sampling", markdown_table(tables["selected_xgb_parameters"][[
            "fold", "min_child_weight", "subsample", "colsample_bytree", "reg_lambda", "reg_alpha", "gamma"]]),
        f"![Tuning diagnostics](../{relative}/tuning.png)",
        "## Error analysis", markdown_table(tables["rating_comparison"]), notes["extremes"],
        f"![Errors by actual rating](../{relative}/rating_errors.png)", notes["missingness"],
        f"![Errors by missingness](../{relative}/missingness.png)",
        "## Clipping", markdown_table(tables["clipping"]), notes["clipping"],
        "## Limitations and next experiments",
        "These are outer-CV results, not competition test scores. The instructor's 0.7769 test RMSE is not "
        "directly comparable. Early target-aware EDA has informed hypotheses, and choosing between model "
        "families adds selection uncertainty. Repeated future experimentation on the same folds can "
        "gradually adapt to validation; further independent confirmation may eventually be needed. "
        "Search coverage is finite and does not establish a globally optimal XGBoost configuration. "
        "First-fold screening saves computation but can discard a candidate that would perform better "
        "on the three-fold average; this limitation is part of the evaluated training procedure.",
        notes["next"],
        "## Artifacts and reproduction", markdown_table(results["summary"][[
            "experiment_id", "model_name", "cv_id", "code_hash"]]),
        "The central ledger is `outputs/experiments/experiment_log.csv`. The selected comparison is fixed "
        "by `outputs/experiments/xgboost_round.json`; historical baseline manifests remain separate. "
        "Each experiment stores configuration, environment/source snapshots, fold scores, and raw/clipped "
        "OOF predictions. XGBoost also stores its candidate search and internal assignments. "
        "Row identifiers are positional labels, never features. Full tables and figures for this report are in "
        f"`{relative}/`. No test predictions or submission files are produced by this analysis.",
        "```bash\nPYTHONPATH=src .venv/bin/python -m competition.train --reproduce "
        + results["summary"].set_index("model_key").loc["xgboost_99", "experiment_id"] + "\n```",
        "## Method references",
        "[XGBoost missing-value handling](https://xgboost.readthedocs.io/en/stable/faq.html) and "
        "[Python estimator and early-stopping API](https://xgboost.readthedocs.io/en/stable/python/python_api.html).",
    ]
    report_path = root / "reports" / "XGBOOST_RESULTS.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n\n".join(sections) + "\n")
    return report_path, destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--experiments", nargs="+")
    arguments = parser.parse_args()
    report_path, artifact_path = write_phase3_report(arguments.root, arguments.experiments)
    print(f"Report written to {report_path}")
    print(f"Report artifacts written to {artifact_path}")


if __name__ == "__main__":
    main()

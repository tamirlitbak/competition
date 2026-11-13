"""Report fixed-weight Ridge/XGBoost OOF diagnostics; never fits a model."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from competition.blending import load_parents
from competition.report import load_results, markdown_table


def load_blend_results(root):
    """Use the fixed comparison manifest and the shared saved-result validator."""
    root = Path(root)
    manifest = json.loads(
        (root / "outputs/experiments/oof_blending_round.json").read_text()
    )
    results = load_results(root, manifest["comparison_experiment_ids"])
    config = results["configs"]["oof_blend_xgb25"]
    parents, _, _ = load_parents(root, config)
    results["parents"] = parents
    results["blend_config"] = config
    return results


def blend_tables(results):
    """Describe paired errors and every prespecified weight without fitting weights."""
    summary = results["summary"].copy()
    weight_map = {
        "ridge_99": 0.0,
        "xgb_user_control": 1.0,
        **{f"oof_blend_xgb{w}": w / 100 for w in [25, 50, 75]},
    }
    summary["xgboost_weight"] = summary.model_key.map(weight_map)
    summary = summary.sort_values("xgboost_weight")
    control = summary.loc[summary.xgboost_weight.eq(1)].iloc[0]
    folds = (
        results["folds"]
        .pivot(index="fold", columns="model_key", values="rmse")
        .reindex(columns=summary.model_key)
    )
    summary["gain_vs_xgboost"] = control.overall_oof_rmse - summary.overall_oof_rmse
    summary["folds_better_than_xgboost"] = summary.model_key.map(
        lambda key: int((folds[key] < folds["xgb_user_control"]).sum())
    )
    comparison = summary[
        [
            "model_key",
            "model_name",
            "xgboost_weight",
            "mean_cv_rmse",
            "std_cv_rmse",
            "overall_oof_rmse",
            "gain_vs_xgboost",
            "folds_better_than_xgboost",
        ]
    ]
    ridge, xgb = results["parents"]["ridge"], results["parents"]["xgboost"]
    er = ridge.prediction - ridge.target
    ex = xgb.prediction - xgb.target
    diagnostics = pd.DataFrame(
        [
            {
                "users": len(ridge),
                "residual_pearson": er.corr(ex),
                "residual_spearman": er.corr(ex, method="spearman"),
                "prediction_pearson": ridge.prediction.corr(xgb.prediction),
                "mean_absolute_prediction_difference": (
                    ridge.prediction - xgb.prediction
                )
                .abs()
                .mean(),
                "ridge_closer_share": (er.abs() < ex.abs()).mean(),
                "xgboost_closer_share": (ex.abs() < er.abs()).mean(),
                "tie_share": (er.abs() == ex.abs()).mean(),
                "opposite_error_sign_share": (er * ex < 0).mean(),
            }
        ]
    )
    oof = results["oof"].copy()
    oof["squared_error"] = (oof.prediction - oof.target) ** 2

    def grouped_errors(column):
        grouped = oof.groupby([column, "model_key"], observed=True).agg(
            n=("target", "size"), mse=("squared_error", "mean")
        )
        grouped["rmse"] = np.sqrt(grouped.mse)
        table = grouped.rmse.unstack("model_key").reindex(columns=summary.model_key)
        table["n_users"] = grouped["n"].unstack("model_key").iloc[:, 0]
        return table.reset_index()

    oof["missing_group"] = pd.cut(
        oof.n_missing,
        [-0.5, 9.5, 19.5, 29.5, 99.5],
        labels=["0-9", "10-19", "20-29", "30-99"],
    )
    rating = grouped_errors("target")
    missing = grouped_errors("missing_group")
    disagreement = pd.DataFrame(
        {
            "absolute_prediction_difference": (ridge.prediction - xgb.prediction).abs(),
            "ridge_squared_error": er**2,
            "xgboost_squared_error": ex**2,
        }
    )
    disagreement["group"] = pd.qcut(
        disagreement.absolute_prediction_difference,
        4,
        labels=["Q1: most similar", "Q2", "Q3", "Q4: most different"],
    )
    disagreement = (
        disagreement.groupby("group", observed=True)
        .agg(
            n=("ridge_squared_error", "size"),
            mean_prediction_difference=("absolute_prediction_difference", "mean"),
            ridge_mse=("ridge_squared_error", "mean"),
            xgboost_mse=("xgboost_squared_error", "mean"),
        )
        .reset_index()
    )
    disagreement["ridge_rmse"] = np.sqrt(disagreement.pop("ridge_mse"))
    disagreement["xgboost_rmse"] = np.sqrt(disagreement.pop("xgboost_mse"))
    # The convex-combination identity uses the uncentered error cross-product,
    # not correlation alone. This is an arithmetic check, not a fitted model.
    decomposition = []
    for row in comparison.itertuples():
        w = row.xgboost_weight
        mse = (
            (1 - w) ** 2 * np.mean(er**2)
            + w**2 * np.mean(ex**2)
            + 2 * w * (1 - w) * np.mean(er * ex)
        )
        np.testing.assert_allclose(mse, row.overall_oof_rmse**2, rtol=1e-12, atol=1e-12)
        decomposition.append(
            {
                "xgboost_weight": w,
                "mse_from_cross_products": mse,
                "diversity_reduction_vs_weighted_parent_mse": w
                * (1 - w)
                * np.mean((er - ex) ** 2),
            }
        )
    return {
        "comparison": comparison,
        "fold_rmse": folds.reset_index(),
        "paired_gain": folds.apply(
            lambda column: folds.xgb_user_control - column
        ).reset_index(),
        "diagnostics": diagnostics,
        "rating_errors": rating,
        "missing_errors": missing,
        "disagreement": disagreement,
        "mse_identity": pd.DataFrame(decomposition),
    }


def blend_notes(tables):
    """Generate all numeric findings from saved OOF results."""
    scores = tables["comparison"]
    best = scores.loc[scores.overall_oof_rmse.idxmin()]
    d = tables["diagnostics"].iloc[0]
    notes = {
        "performance": f"**Observed exploratory minimum:** {best.model_name}, OOF RMSE **{best.overall_oof_rmse:.6f}**, "
        f"a reduction of {best.gain_vs_xgboost:.6f} against the retuned XGBoost control; "
        f"{int(best.folds_better_than_xgboost)}/10 paired folds improve. All five weights were specified "
        "before this analysis. Selecting the minimum among them still uses the evaluation labels, "
        "so its score is exploratory rather than an unbiased estimate of an optimized blending procedure.",
        "errors": f"**Observed:** signed residual Pearson correlation is {d.residual_pearson:.6f}. "
        f"Ridge is closer for {100*d.ridge_closer_share:.2f}% of users, XGBoost for "
        f"{100*d.xgboost_closer_share:.2f}%, and ties occur for {100*d.tie_share:.2f}%. "
        f"The errors have opposite signs for {100*d.opposite_error_sign_share:.2f}%. "
        "High correlation limits diversity but does not prevent a modest averaging gain. "
        "Closer-model labels require the target and cannot be used as a prediction-time rule.",
        "groups": "**Interpretation:** actual-rating and missingness groups describe where the same models "
        "differ. They do not establish causal effects or justify target-dependent blend weights. "
        "Prediction-disagreement quartiles use predictors of disagreement only, but any rule learned "
        "from their observed errors still needs separate validation.",
        "limits": "The parents share the exact seed-42 ten-fold assignments, with inner tuning already "
        "completed inside their training folds. This step learns no weights or estimator parameters. "
        "The parent pair was chosen using previous CV results, and the best of five weights is reported "
        "after seeing these OOF scores. Earlier EDA and repeated reuse of the same folds add selection "
        "optimism. Fold training sets overlap; fold SD and win counts are descriptive, not confidence "
        "intervals or significance tests. No test inputs, test targets, full-data fit, submission, "
        "temporal features, CatBoost or matrix completion are used here.",
        "next": "**Recommendation:** retain fixed averaging as a candidate for the later ensemble stage. "
        "Confirmation should evaluate fixed choices on an additional protocol, or learn blend weights "
        "using inner OOF predictions generated entirely within each outer training set. Splitting this "
        "existing global OOF table again does not recreate that fully nested procedure: some parent "
        "models trained on targets belonging to the new held-out subset. This step is complete; "
        "temporal feature design is the next separate task, not executed here.",
    }
    runner_up = scores.sort_values("overall_oof_rmse").iloc[1]
    notes["performance"] += (
        f" The next lowest score is {runner_up.overall_oof_rmse:.6f} at XGBoost weight "
        f"{runner_up.xgboost_weight:.2f}, only {runner_up.overall_oof_rmse-best.overall_oof_rmse:.6f} higher; "
        f"it improves {int(runner_up.folds_better_than_xgboost)}/10 folds. Both are provisional candidates."
    )
    rating = tables["rating_errors"].set_index("target")
    missing = tables["missing_errors"].set_index("missing_group")
    notes["groups"] += (
        f" For the observed candidate, target-3 RMSE is {rating.loc[3,best.model_key]:.4f} versus "
        f"{rating.loc[3,'xgb_user_control']:.4f} for XGBoost, while target-1 RMSE is "
        f"{rating.loc[1,best.model_key]:.4f} versus {rating.loc[1,'xgb_user_control']:.4f}. "
        f"With 30 or more missing ratings, the candidate has RMSE {missing.loc['30-99',best.model_key]:.4f} "
        f"versus {missing.loc['30-99','xgb_user_control']:.4f}. The overall gain is not uniform across cohorts."
    )
    return notes


def blend_figures(results, tables):
    """Use two readable figures for diversity, aggregate scores and paired gains."""
    ridge, xgb = results["parents"]["ridge"], results["parents"]["xgboost"]
    er, ex = ridge.prediction - ridge.target, xgb.prediction - xgb.target
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    hb = axes[0].hexbin(er, ex, gridsize=45, mincnt=1, bins="log", cmap="viridis")
    bounds = [min(er.min(), ex.min()), max(er.max(), ex.max())]
    axes[0].plot(bounds, bounds, "--", color="gray", linewidth=1)
    axes[0].set(
        xlabel="Ridge prediction minus target",
        ylabel="XGBoost prediction minus target",
        title="OOF residual similarity",
    )
    fig.colorbar(hb, ax=axes[0], label="Users per hexagon (log scale)")
    scores = tables["comparison"]
    axes[1].plot(scores.xgboost_weight, scores.overall_oof_rmse, marker="o")
    for row in scores.itertuples():
        axes[1].annotate(
            f"{row.overall_oof_rmse:.6f}",
            (row.xgboost_weight, row.overall_oof_rmse),
            xytext=(0, 8),
            textcoords="offset points",
            ha="center",
            fontsize=9,
        )
    axes[1].set(
        xlabel="XGBoost weight (remaining weight: Ridge)",
        ylabel="Overall OOF RMSE",
        title="Five fixed weights: exploratory comparison",
        xticks=scores.xgboost_weight,
    )
    axes[1].margins(x=0.12, y=0.25)
    paired = (
        tables["paired_gain"]
        .set_index("fold")[["oof_blend_xgb25", "oof_blend_xgb50", "oof_blend_xgb75"]]
        .T
    )
    paired.index = ["25% XGBoost", "50% XGBoost", "75% XGBoost"]
    fig2, ax = plt.subplots(figsize=(11, 3.5), layout="constrained")
    sns.heatmap(
        paired,
        annot=True,
        fmt=".4f",
        center=0,
        cmap="RdBu",
        ax=ax,
        cbar_kws={"label": "XGBoost RMSE minus blend RMSE"},
    )
    ax.tick_params(axis="y", labelrotation=0)
    ax.set(
        title="Paired held-out gains: positive favors the blend",
        xlabel="Outer fold",
        ylabel="Fixed blend",
    )
    return {"diversity_and_scores": fig, "paired_folds": fig2}


def write_report(root):
    plt.switch_backend("Agg")
    root = Path(root)
    results = load_blend_results(root)
    tables = blend_tables(results)
    notes = blend_notes(tables)
    digest = hashlib.sha256("\n".join(results["experiment_ids"]).encode()).hexdigest()[
        :12
    ]
    destination = root / "outputs/experiments/reports" / f"blend_{digest}"
    destination.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(destination / f"{name}.csv", index=False)
    for name, fig in blend_figures(results, tables).items():
        fig.savefig(destination / f"{name}.png", dpi=160, bbox_inches="tight")
        plt.close(fig)
    rel = destination.relative_to(root).as_posix()
    comparison = tables["comparison"].drop(columns=["model_key"])
    pieces = [
        "# Step 1: Ridge / XGBoost OOF blending diagnostics",
        "Predicting the 1–5 Miss Congeniality rating. This step reuses 10,000 saved training-user OOF predictions; no estimator is trained.",
        "## Results",
        markdown_table(comparison),
        notes["performance"],
        f"![Diversity and fixed weights](../{rel}/diversity_and_scores.png)",
        "## Question and method",
        "Can different errors make a fixed average useful? We compare the existing ten-fold Ridge with the retuned Phase 4A original-99 XGBoost control. Weights for XGBoost are fixed at 0, 0.25, 0.50, 0.75 and 1. Parents are clipped first; their weighted average is clipped again to [1,5] and never rounded. Thus the blend's prediction_raw column is the bounded-parent average before final clipping, not a blend of unbounded estimator outputs. Training RMSE is not applicable; no blend is fitted.",
        "Parent artifacts, ordered rows, targets, missing counts and exact KFold(10, shuffle=True, random_state=42) assignments are verified. Parent OOF/configuration/metrics hashes are frozen in configs/oof_blending.json. Endpoints reuse existing parent IDs; only the three new interior blends enter the central append-only ledger.",
        "## Error complementarity",
        markdown_table(
            tables["diagnostics"]
            .T.reset_index()
            .rename(columns={"index": "diagnostic", 0: "value"})
        ),
        notes["errors"],
        "## Paired folds",
        markdown_table(tables["fold_rmse"]),
        f"![Paired gains](../{rel}/paired_folds.png)",
        "## Where models differ",
        markdown_table(tables["rating_errors"]),
        markdown_table(tables["missing_errors"]),
        markdown_table(tables["disagreement"]),
        notes["groups"],
        "## Arithmetic check",
        "For fixed weight w, MSE(blend) = (1−w)^2 MSE(Ridge) + w^2 MSE(XGBoost) + 2w(1−w) mean(error_Ridge × error_XGBoost). The cross-product includes bias; correlation alone does not determine the optimal average. The identity was checked against all five saved scores to 1e-12.",
        markdown_table(tables["mse_identity"]),
        "## Limitations",
        notes["limits"],
        "## Decision and next task",
        notes["next"],
        "## Artifacts and reproduction",
        markdown_table(results["summary"][["experiment_id", "model_name", "cv_id"]]),
        f"Tables and figures: `{rel}/`. Fixed manifest: `outputs/experiments/oof_blending_round.json`. Each derived run stores parent fingerprints, source/environment snapshots, weights, fold scores and OOF predictions. Historical models and data remain unchanged.",
        "Refresh without creating experiments:\n```bash\nPYTHONPATH=src .venv/bin/python -m competition.report_blending\n```",
        "Create a new set of fixed-weight derived runs (no training):\n```bash\nPYTHONPATH=src .venv/bin/python -m competition.blending --config configs/oof_blending.json\n```",
        "Replay one derived experiment from its exact archive, with a new ID and 1e-12 OOF agreement checks:\n```bash\nPYTHONPATH=src .venv/bin/python -m competition.train --reproduce EXPERIMENT_ID\n```",
        "A replay regenerates the weighted averages only; it does not refit either parent. The source data and generated experiment folders remain local and Git-ignored, as in previous phases.",
    ]
    proof_path = root / "outputs/experiments/oof_blending_verification.json"
    if proof_path.exists():
        proof = json.loads(proof_path.read_text())
        if proof["comparison_experiment_ids"] != results["experiment_ids"]:
            raise ValueError("Verification proof belongs to another comparison")
        pieces += [
            "## Verification",
            f"Archived-code blend replay verified: {proof['replay_verified']}. "
            f"Maximum OOF prediction difference: {proof['maximum_prediction_difference']:.3g}. "
            f"Scope: {proof['replay_scope']}. Original model/data artifacts and the historical ledger prefix "
            f"were preserved ({proof['historical_files_checked']} file fingerprints checked). "
            "Evidence: outputs/experiments/oof_blending_verification.json.",
        ]
    report_path = root / "reports" / "BLENDING_RESULTS.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n\n".join(pieces) + "\n")
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    print(write_report(args.root))


if __name__ == "__main__":
    main()

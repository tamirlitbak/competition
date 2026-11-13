"""Saved-result analysis for the full user-feature ablation; no model fitting."""

import argparse
import hashlib
import itertools
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from competition.report import load_results, result_tables, markdown_table

BASELINE_KEY = "xgboost_99"
CONTROL_KEY = "xgb_user_control"
PARAMETERS = [
    "max_depth",
    "learning_rate",
    "min_child_weight",
    "subsample",
    "colsample_bytree",
    "reg_lambda",
    "reg_alpha",
    "gamma",
    "n_estimators",
]


def load_user_results(root):
    """Load the fixed completed round plus its historical, untouched reference."""
    root = Path(root)
    manifest = json.loads(
        (root / "outputs/experiments/user_features_round.json").read_text()
    )
    ids = manifest["experiment_ids"]
    first_config = json.loads(
        (root / "outputs/experiments" / ids[0] / "config.json").read_text()
    )
    baseline = first_config["comparison_baseline"]
    results = load_results(root, [baseline, *ids])
    expected = {
        CONTROL_KEY,
        *["xgb_user_" + g for g in ["a", "b", "c", "ab", "ac", "bc", "abc"]],
    }
    if set(results["configs"]) != expected | {BASELINE_KEY}:
        raise ValueError("Require the complete prespecified ablation round")
    searches, gains, columns = [], [], {}
    for record in results["summary"].itertuples():
        folder = root / "outputs/experiments" / record.experiment_id
        if record.model_key != BASELINE_KEY:
            search = pd.read_csv(folder / "xgboost_search.csv")
            search["model_key"] = record.model_key
            searches.append(search)
            gain = pd.read_csv(folder / "feature_gain.csv")
            gain["model_key"] = record.model_key
            gains.append(gain)
            columns[record.model_key] = json.loads(
                (folder / "feature_columns.json").read_text()
            )
        else:
            columns[record.model_key] = [f"movie_{i:02d}" for i in range(1, 100)]
    # Describe the new inputs from TRAIN predictors only; do not fit any estimator.
    from competition.train import load_training_data
    from competition.features import select_features

    ratings, _, hashes = load_training_data(root)
    reference_metadata = json.loads(
        (root / "outputs/experiments" / baseline / "metadata.json").read_text()
    )
    if hashes != reference_metadata["data_hashes"]:
        raise ValueError("Training files differ from the saved comparison")
    engineered = select_features(ratings, "user_abc")
    feature_summary = engineered.filter(regex="^user_").describe().T
    feature_summary.index.name = "feature"
    title_records = [
        line.split(",", 1)[1]
        for line in (root / "data/raw/movie_titles.txt").read_text().splitlines()
        if line.strip()
    ]
    if len(title_records) != 99:
        raise ValueError("Expected 99 supplied movie-title records")
    results["movie_titles"] = {
        f"movie_{i:02d}": title for i, title in enumerate(title_records, 1)
    }
    results["feature_summary"] = feature_summary.reset_index()
    verification_path = root / "outputs/experiments/user_features_verification.json"
    results["verification"] = None
    if verification_path.exists():
        proof = json.loads(verification_path.read_text())
        if proof["experiment_ids"] == ids:
            results["verification"] = proof
    integrity_path = root / "outputs/experiments/user_features_integrity.json"
    results["integrity"] = None
    if integrity_path.exists():
        evidence = json.loads(integrity_path.read_text())
        if evidence["experiment_ids"] == ids and evidence["verified"]:
            results["integrity"] = evidence
    results["feature_context"] = {
        "zero_std": int(engineered.user_std.eq(0).sum()),
        "median_four_share": float(engineered.user_median.eq(4).mean()),
        "missing_relative": int(ratings.isna().sum().sum()),
    }
    results.update(
        searches=pd.concat(searches, ignore_index=True),
        gains=pd.concat(gains, ignore_index=True),
        feature_columns=columns,
    )
    return results


def user_tables(results):
    """Pair fold errors and calculate representation-by-representation comparisons."""
    tables = result_tables(results)
    if "feature_summary" in results:
        tables["feature_summary"] = results["feature_summary"]
    summary = results["summary"].copy()
    wide = results["folds"].pivot(index="fold", columns="model_key", values="rmse")
    wide = wide.reindex(columns=summary.model_key.tolist())
    index = summary.set_index("model_key")
    summary["feature_groups"] = summary.model_key.map(
        lambda key: (
            key.removeprefix("xgb_user_").upper()
            if key not in [BASELINE_KEY, CONTROL_KEY]
            else "None"
        )
    )
    summary["n_features"] = summary.model_key.map(
        lambda key: len(results["feature_columns"][key])
    )
    summary["gain_vs_original"] = (
        index.loc[BASELINE_KEY, "overall_oof_rmse"] - summary.overall_oof_rmse
    )
    summary["gain_vs_retuned"] = (
        index.loc[CONTROL_KEY, "overall_oof_rmse"] - summary.overall_oof_rmse
    )
    summary["wins_vs_original"] = summary.model_key.map(
        lambda key: int((wide[key] < wide[BASELINE_KEY]).sum())
    )
    summary["wins_vs_retuned"] = summary.model_key.map(
        lambda key: int((wide[key] < wide[CONTROL_KEY]).sum())
    )
    summary["training_gap"] = summary.mean_cv_rmse - summary.training_rmse
    tables["comparison"] = summary[
        [
            "model_key",
            "model_name",
            "feature_groups",
            "n_features",
            "mean_cv_rmse",
            "std_cv_rmse",
            "overall_oof_rmse",
            "training_rmse",
            "training_gap",
            "gain_vs_original",
            "gain_vs_retuned",
            "wins_vs_original",
            "wins_vs_retuned",
        ]
    ]
    tables["fold_rmse"] = wide.reset_index()
    tables["paired_gain"] = wide.apply(
        lambda column: wide[CONTROL_KEY] - column
    ).reset_index()
    search = results["searches"]
    candidates = search.drop_duplicates(["model_key", "outer_fold", "candidate_id"])
    tables["search_candidates"] = candidates
    tables["search_effort"] = (
        search.groupby(["model_key", "outer_fold"])
        .agg(
            trials=("candidate_id", "nunique"),
            inner_fits=("candidate_id", "size"),
            cap_extensions=("cap_extensions", "sum"),
            cap_reached=("cap_reached", "sum"),
        )
        .reset_index()
    )
    parameters = []
    for row in results["folds"].itertuples():
        params = json.loads(row.hyperparameters_json)
        parameters.append(
            {
                "model_key": row.model_key,
                "fold": row.fold,
                **{p: params[p] for p in PARAMETERS},
            }
        )
    tables["selected_parameters"] = pd.DataFrame(parameters)
    # MSE is additive across users; define interaction contrasts on that scale.
    # Positive means a pair's joint MSE reduction exceeds its separate reductions.
    interactions = []
    for left, right in itertools.combinations("abc", 2):
        remaining = next(g for g in "abc" if g not in [left, right])
        for context in ["", remaining]:

            def key(groups):
                return "xgb_user_" + ("".join(sorted(groups)) or "control")

            contrast = (
                wide[key(context + left)] ** 2
                + wide[key(context + right)] ** 2
                - wide[key(context + left + right)] ** 2
                - wide[key(context)] ** 2
            )
            interactions.append(
                {
                    "pair": left.upper() + right.upper(),
                    "context": context.upper() or "None",
                    "mean_mse_interaction": contrast.mean(),
                    "positive_folds": int((contrast > 0).sum()),
                    **{f"fold_{i}": contrast.loc[i] for i in range(1, 11)},
                }
            )
    tables["interactions"] = pd.DataFrame(interactions)
    # Normalize gains WITHIN each outer fitted model before averaging across folds.
    gain = results["gains"].copy()
    denominator = gain.groupby(["model_key", "outer_fold"]).total_gain.transform("sum")
    gain["gain_share"] = gain.total_gain / denominator

    def feature_group(name):
        if name.startswith("movie_"):
            return "Original ratings"
        if name.startswith("relative_"):
            return "C: relative ratings"
        if name in ["user_n_rated", "user_n_missing", "user_missing_proportion"]:
            return "B: activity"
        return "A: rating statistics"

    gain["group"] = gain.feature.map(feature_group)
    tables["gain_by_group"] = (
        gain.groupby(["model_key", "outer_fold", "group"])
        .gain_share.sum()
        .groupby(["model_key", "group"])
        .mean()
        .reset_index()
    )
    tables["gain_by_feature"] = (
        gain.groupby(["model_key", "feature"]).gain_share.mean().reset_index()
    )

    def supplied_title(feature):
        match = re.search(r"movie_\d+$", feature)
        return results.get("movie_titles", {}).get(match.group(0), "") if match else ""

    tables["gain_by_feature"]["movie_title"] = tables["gain_by_feature"].feature.map(
        supplied_title
    )
    return tables


def user_notes(results, tables):
    """Keep every reported gain and recommendation tied to persisted measurements."""
    scores = tables["comparison"].set_index("model_key")
    candidates = scores.drop(index=[BASELINE_KEY, CONTROL_KEY])
    best_key = candidates.overall_oof_rmse.idxmin()
    best = candidates.loc[best_key]
    original = scores.loc[BASELINE_KEY]
    control = scores.loc[CONTROL_KEY]
    notes = {}
    context = results.get("feature_context")
    if context:
        notes["features"] = (
            f"**Observed input behavior:** {100*context['median_four_share']:.2f}% of users "
            f"have median predictor rating 4, so the median alone has limited resolution. "
            f"There are {context['zero_std']:,} zero-spread user histories. Centering stays defined for "
            f"these users; no division by their SD is performed. Each relative representation retains "
            f"all {context['missing_relative']:,} original missing entries. These facts explain the "
            "representation choices, not their predictive value. In the summary table, the std column "
            "describes variation between users; the user_std row describes each user's within-history spread."
        )
    overall = scores.loc[scores.overall_oof_rmse.idxmin()]
    notes["performance"] = (
        f"**Observed:** the overall measured leader is {overall['model_name']} "
        f"(OOF {overall.overall_oof_rmse:.6f}). The strongest engineered configuration is {best['model_name']} "
        f"(groups {best.feature_groups}, {int(best.n_features)} columns), with OOF RMSE **{best.overall_oof_rmse:.6f}**. "
        f"Its signed reduction is {best.gain_vs_original:+.6f} versus the original Phase 3 reference "
        f"and {best.gain_vs_retuned:+.6f} versus the equally retuned original-ratings control. "
        f"It improves {int(best.wins_vs_retuned)}/10 paired folds against that control. "
        f"The retuned control has OOF RMSE {control.overall_oof_rmse:.6f}, versus "
        f"{original.overall_oof_rmse:.6f} for the original reference. Positive reductions favor the candidate; "
        "negative values represent deterioration. A measured minimum is not proof of superiority."
    )
    standalone = []
    for g in "abc":
        row = scores.loc["xgb_user_" + g]
        standalone.append(
            f"{g.upper()}: OOF {row.overall_oof_rmse:.6f}, "
            f"signed gain {row.gain_vs_retuned:+.6f}, {int(row.wins_vs_retuned)}/10 improved folds"
        )
    notes["groups"] = (
        "**Observed standalone groups:** "
        + "; ".join(standalone)
        + ". "
        + "A strong marginal association or frequent tree use does not establish incremental value: "
        + "the original ratings already contain the inputs to these summaries."
    )
    notes["overfit"] = (
        f"**Observed:** the strongest engineered configuration has mean training RMSE "
        f"{best.training_rmse:.6f} and mean validation RMSE {best.mean_cv_rmse:.6f}, a gap "
        f"of {best.training_gap:.6f}; the control gap is {control.training_gap:.6f}. "
        "Training errors are optimistic, including selection by inner validation. A larger gap alone "
        "does not prove harmful overfitting; paired held-out errors determine the observed benefit."
    )
    effort = tables["search_effort"]
    notes["tuning"] = (
        f"**Observed:** {int(effort.trials.sum()):,} complete trials and "
        f"{int(effort.inner_fits.sum()):,} trial/fold evaluations were recorded across 80 outer searches. "
        f"Trial counts range from {int(effort.trials.min())} to {int(effort.trials.max())}. "
        f"There were {int(effort.cap_extensions.sum())} tree-cap extensions, each requiring an additional fit. "
        "Every trial is evaluated on all three inner folds; no trial is selected from a single-fold screen. "
        "Cumulative inner minima are optimization diagnostics, not unbiased generalization scores."
    )
    selected = tables["selected_parameters"]
    control_parameters = selected.loc[selected.model_key.eq(CONTROL_KEY)]
    best_parameters = selected.loc[selected.model_key.eq(best_key)]
    notes["tuning"] += (
        f" The control selected depths {int(control_parameters.max_depth.min())}–"
        f"{int(control_parameters.max_depth.max())} and "
        f"{int(control_parameters.n_estimators.min())}–{int(control_parameters.n_estimators.max())} trees; "
        f"the strongest engineered configuration selected depths {int(best_parameters.max_depth.min())}–"
        f"{int(best_parameters.max_depth.max())} and "
        f"{int(best_parameters.n_estimators.min())}–{int(best_parameters.n_estimators.max())} trees. "
        f"Control learning rates ranged from {control_parameters.learning_rate.min():.5f} to "
        f"{control_parameters.learning_rate.max():.5f}."
    )
    ranges = (
        results.get("configs", {})
        .get(CONTROL_KEY, {})
        .get("xgboost_search", {})
        .get("parameter_ranges", {})
    )
    lower_rate = ranges.get("learning_rate", [None])[0]
    if (
        lower_rate is not None
        and control_parameters.learning_rate.min() <= 1.1 * lower_rate
    ):
        notes["tuning"] += (
            " Some control rates are close to the search's lower limit; smaller rates with more trees "
            "remain an untested tuning direction, not an established improvement."
        )
    relevant = tables["rating_errors"].loc[
        tables["rating_errors"].model_key.eq(best_key)
    ]
    worst = relevant.loc[relevant.rmse.idxmax()]
    notes["errors"] = (
        f"**Observed:** for the strongest engineered configuration, actual rating "
        f"{int(worst.target)} has the largest target-group RMSE ({worst.rmse:.4f}; n={int(worst['n']):,}). "
        "Target-conditioned errors describe remaining compression and rare groups; they do not justify "
        "stretching predictions or changing class weights without a separate validated experiment."
    )
    missing = (
        tables["missing_errors"]
        .loc[tables["missing_errors"].model_key.eq(best_key)]
        .set_index("missing_group")
    )
    missing = missing.sort_index()
    dense, sparse = missing.iloc[0], missing.iloc[-1]
    dense_label, sparse_label = str(missing.index[0]), str(missing.index[-1])
    diagnostics = tables["diagnostics"].set_index("model_key").loc[best_key]
    notes["missingness"] = (
        f"**Observed:** {best['model_name']} has OOF RMSE {dense.rmse:.4f} with {dense_label} missing ratings "
        f"(n={int(dense['n']):,}), versus {sparse.rmse:.4f} with {sparse_label} missing ratings "
        f"(n={int(sparse['n']):,}). The rank correlation between missing count and absolute error is "
        f"only {diagnostics.missing_abs_error_spearman:.3f}; this is a weak individual-level association. "
        f"Mean targets also differ ({dense.mean_target:.3f} versus {sparse.mean_target:.3f}), "
        "so cohort RMSE differences are not a causal effect of missingness. The activity-only model's "
        f"signed gain against the control is {scores.loc['xgb_user_b', 'gain_vs_retuned']:+.6f}."
    )
    engineered_gains = (
        tables["gain_by_feature"]
        .loc[
            tables["gain_by_feature"].model_key.eq(best_key)
            & ~tables["gain_by_feature"].feature.str.startswith("movie_")
        ]
        .sort_values("gain_share", ascending=False)
    )
    if engineered_gains.empty:
        notes["feature_use"] = (
            "No engineered-feature training gains were recorded; inspect the ablation scores."
        )
    else:
        engineered_gain = engineered_gains.iloc[0]
        notes["feature_use"] = (
            f"**Observed fitted use:** {engineered_gain.feature} is the strongest engineered input by "
            f"mean normalized training gain ({100 * engineered_gain.gain_share:.2f}%) in {best['model_name']}. "
            "A model can use a summary frequently without outperforming the original-ratings control. "
            "Correlated substitutes make this split-gain attribution non-unique."
        )
    interactions = tables["interactions"]
    notes["interactions"] = (
        f"**Observed:** factorial MSE contrasts range from {interactions.mean_mse_interaction.min():+.6f} "
        f"to {interactions.mean_mse_interaction.max():+.6f}; "
        f"{int(interactions.mean_mse_interaction.gt(0).sum())}/{len(interactions)} have a positive mean. "
        "**Interpretation:** the factorial contrasts use MSE, not RMSE: "
        "positive `MSE(A)+MSE(B)-MSE(AB)-MSE(control)` means a joint gain beyond the sum of the "
        "two standalone gains. A positive contrast can occur even when the joint model is worse "
        "than the control; inspect its absolute OOF gain as well. Conditional contrasts repeat the calculation with the third group present. "
        "These describe complete tuned procedures, not causal effects or fixed-parameter structural interactions. "
        "The ten overlapping training samples make fold contrasts dependent; counts and dispersion are descriptive."
    )
    proof = results.get("verification")
    if proof:
        count = sum(
            row["outer_refits"]
            for row in proof["refit_verifications"]
            if row["verified"]
        )
        inner = proof.get("inner_search_replay")
        notes["verification"] = (
            f"**Verified reproduction scope:** {count} outer refits across all eight "
            "new procedures were repeated from their exact archived source using the stored selected "
            "parameters. All 10,000 raw and clipped OOF values per procedure matched within rtol/atol "
            "1e-12. Raw inputs and source/configuration hashes were checked for these refits. "
            + (
                "The saved integrity audit also verified preserved historical artifacts, identical training "
                "source/search policies across feature groups, exact inner/outer assignments, OOF alignment "
                "and trial selections. "
                if results.get("integrity")
                else ""
            )
            + (
                f"In addition, one complete {inner['trials']}-trial inner search and its outer refit "
                f"were replayed for outer fold {inner['outer_fold']} of the retuned control, including "
                "agreement of every trial row and selected parameter. "
                if inner
                else ""
            )
            + "The full hyperparameter searches of all eight experiments were not repeated. "
            "Use --reproduce for a full archived experiment replay. Notebook execution and unit tests "
            "are separate checks; the reproducibility claims above "
            "refer to saved verification artifacts."
        )
    else:
        notes["verification"] = (
            "No additional refit/search replay proof is stored for this round. "
            "Use competition.verification for selected-parameter refit checks or "
            "competition.train --reproduce for a full archived experiment replay."
        )
    recommendation = (
        "Retain the engineered leader as a provisional candidate and seek independent confirmation. "
        if best.gain_vs_retuned > 0
        else "Retain the retuned original-ratings control as the current reference: none of the tested "
        "engineered configurations improved its OOF score. "
    )
    notes["next"] = (
        "**Recommendation:** "
        + recommendation
        + "**Next hypotheses:** investigate supplied relative-date and activity-span features "
        "in the next phase. Matrix completion and ensembles remain later phases. Before adopting many small "
        "CV-selected changes, add independent confirmation and eventually compare authorized competition "
        "submissions. The ultimate project target is test RMSE below 0.74; these are local OOF scores."
    )
    return notes


def user_figures(results, tables):
    """Create a small set of complementary diagnostics with readable labels."""
    scores = tables["comparison"]
    figs = {}
    labels = scores.model_name
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=True, layout="constrained")
    position = np.arange(len(scores))
    colors = ["#777777", "#222222"] + ["#367ca5"] * 7
    axes[0].scatter(scores.overall_oof_rmse, position, c=colors, s=45)
    axes[0].set(
        yticks=position,
        yticklabels=labels,
        ylabel="Model",
        xlabel="Overall OOF RMSE (lower is better)",
        title="OOF point estimates: zoomed scale",
    )
    for i, value in enumerate(scores.overall_oof_rmse):
        axes[0].annotate(
            f"{value:.5f}",
            (value, i),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
        )
    axes[0].set_xlim(
        float(scores.overall_oof_rmse.min()) - 0.001,
        float(scores.overall_oof_rmse.max()) + 0.0015,
    )
    axes[0].invert_yaxis()
    reference = scores.loc[scores.model_key.eq(CONTROL_KEY), "overall_oof_rmse"].iloc[0]
    axes[0].axvline(reference, color="#222222", ls=":", lw=1, label="Retuned control")
    axes[0].legend(fontsize=9, loc="lower left")
    axes[1].barh(position, scores.training_gap, color=colors)
    axes[1].set(
        xlabel="Mean validation minus training RMSE",
        title="In-sample optimism diagnostic",
    )
    figs["performance"] = fig
    paired = (
        tables["paired_gain"]
        .set_index("fold")
        .drop(columns=[BASELINE_KEY, CONTROL_KEY])
        .T
    )
    paired = paired.reindex(
        ["xgb_user_" + g for g in ["a", "b", "c", "ab", "ac", "bc", "abc"]]
    )
    paired.index = paired.index.str.removeprefix("xgb_user_").str.upper()
    fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")
    sns.heatmap(
        paired,
        center=0,
        cmap="RdBu",
        annot=True,
        fmt=".4f",
        ax=ax,
        cbar_kws={"label": "Control RMSE minus candidate RMSE"},
    )
    ax.set(
        xlabel="Outer fold",
        ylabel="Feature groups",
        title="Paired gains against the equally retuned control",
    )
    figs["paired_folds"] = fig
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    common_trials = int(
        tables["search_candidates"].groupby(["model_key", "outer_fold"]).size().min()
    )
    for key, group in tables["search_candidates"].groupby("model_key", sort=False):
        group = group.loc[group.candidate_id < common_trials]
        group = group.sort_values(["outer_fold", "candidate_id"]).copy()
        group["best_so_far"] = group.groupby("outer_fold").mean_inner_rmse.cummin()
        curve = group.groupby("candidate_id").best_so_far.mean()
        ax.plot(curve.index + 1, curve, label=key.removeprefix("xgb_user_").upper())
    ax.set(
        xlabel="Completed trial",
        ylabel="Mean cumulative best inner RMSE",
        title=f"First {common_trials} trials: the same ten outer-training samples",
    )
    ax.legend(title="Groups", ncol=2)
    figs["tuning_progress"] = fig
    best = (
        scores.loc[~scores.model_key.isin([BASELINE_KEY, CONTROL_KEY])]
        .sort_values("overall_oof_rmse")
        .iloc[0]
        .model_key
    )
    selected = [BASELINE_KEY, CONTROL_KEY, best]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), layout="constrained")
    for key in selected:
        group = (
            tables["rating_errors"]
            .loc[tables["rating_errors"].model_key.eq(key)]
            .sort_values("target")
        )
        axes[0].plot(
            group.target, group.rmse, marker="o", label=group.model_name.iloc[0]
        )
        group = (
            tables["missing_errors"]
            .loc[tables["missing_errors"].model_key.eq(key)]
            .sort_values("missing_group")
        )
        axes[1].plot(
            group.missing_group.astype(str),
            group.rmse,
            marker="o",
            label=group.model_name.iloc[0],
        )
    axes[0].set(
        xlabel="Actual target rating",
        ylabel="OOF RMSE",
        title="Errors by actual rating",
        xticks=[1, 2, 3, 4, 5],
    )
    axes[1].set(
        xlabel="Missing original movie ratings",
        ylabel="OOF RMSE",
        title="Errors by available history",
    )
    axes[0].legend(fontsize=9)
    axes[1].legend(fontsize=9)
    figs["subgroup_errors"] = fig
    gain = (
        tables["gain_by_group"]
        .pivot(index="model_key", columns="group", values="gain_share")
        .fillna(0)
    )
    fig, ax = plt.subplots(figsize=(11, 5), layout="constrained")
    gain = gain.reindex(scores.loc[~scores.model_key.eq(BASELINE_KEY), "model_key"])
    gain.index = gain.index.map(scores.set_index("model_key").model_name)
    gain.plot.barh(stacked=True, ax=ax)
    ax.invert_yaxis()
    ax.set(
        xlabel="Mean normalized training total gain",
        ylabel="Configuration",
        title="Where fitted trees use the representations",
    )
    ax.legend(fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2)
    figs["gain_groups"] = fig
    return figs


FEATURE_METHODS = """Zero rating markers become NaN before feature construction. Every configuration uses
XGBoost native missing-value routing, with no mean imputation or scaling.

A adds ten summaries: observed-history mean, median, sample SD, 25th/75th quantiles,
common-first-14 mean and sample SD, and proportions rated <=2, >=4, and exactly 5.
Proportions divide by the number observed, excluding missing ratings. B adds observed count,
missing count, and missing proportion. These are affine equivalents and represent only one
underlying activity quantity; they are retained explicitly for transparency. C appends 198
relative ratings: 99 centered on observed-history mean and 99 on common-first-14 mean.
A missing original rating remains NaN in both relative versions. All configurations retain
the 99 original ratings. Totals are 109 (A), 102 (B), 297 (C), 112 (AB), 307 (AC),
300 (BC), and 310 (ABC).

These are deterministic functions of one user's predictors. They neither add external
information nor learn statistics from other users, so computing them before splitting is
safe. They change the representation and ease of learning useful relationships. For trees,
an explicit average or centered difference can expose a relationship that would require
many axis-aligned splits on the original columns. Some summaries and representations overlap;
individual feature gains are not independent contributions or causal effects. Redundant B columns
can also change their exposure under column subsampling, without adding independent information."""

VALIDATION_METHODS = """All runs share the persisted KFold(n_splits=10, shuffle=True, random_state=42)
assignments. Each outer training sample contains 9,000 users; its 1,000 held-out users are
excluded from all tuning and early stopping. Optuna TPE uses seed 42, sequential trials and
three shuffled seed-42 inner folds. Four fixed depth anchors (1,2,3,5) precede the adaptive
search. Start with 48 complete trials, including 16 startup trials. If the last block of 16
improves the earlier best inner RMSE by at least 0.001, add 16 trials, up to 80. All choices
and the extension rule are specified before outer results; there is no single-fold screening
or trial pruning. Every trial fits all three inner folds using clipped RMSE for early stopping
(patience 100), starting at 2,400 rounds and extending a reached cap up to 9,600. Refit all
outer training users with the selected settings and median inner best tree count, without
an eval_set or early stopping. Each XGBoost fit uses one CPU thread. Independent outer folds
may execute in separate processes without changing each sequential study's trial order.

The original Phase 3 baseline is reused without retraining. A new no-engineering control
receives the same Optuna procedure as every engineered configuration. Comparing features
against this control helps distinguish representation effects from changed tuning. These
are comparisons of tuned procedures, not identical fitted hyperparameters. All OOF values
are clipped to [1,5], never rounded. Fold SD uses ddof=1; training RMSE is the average of
in-sample outer-training errors, not an independent score."""

LIMITATIONS = """The feature groups and combinations were specified in advance, but earlier target-aware
EDA informed their design and many experiments now reuse the same folds. The minimum among
these scores is subject to selection optimism. Fold scores are dependent because training
sets overlap; no significance claim is made from win counts or fold SD. Finite TPE search
has no guarantee of finding a global optimum, and adaptive study lengths may differ by
configuration. Early-stopping scores used for selection are optimistic; only outer scores
assess the entire procedure. Factorial comparisons include retuning and do not isolate a
fixed-parameter causal effect. Group-level ablations do not isolate individual A summaries
or distinguish the two centering choices inside C; those require targeted later ablations.
Training gain is biased by available splits, feature count,
and correlated substitutes; it is a diagnostic, not held-out permutation importance.
No test inputs are used by training or selection, no dates or genres are engineered, and
no test predictions or competition submissions are generated."""


def write_user_report(root):
    """Generate report and supporting tables/figures from immutable run artifacts."""
    plt.switch_backend("Agg")
    root = Path(root)
    results = load_user_results(root)
    tables = user_tables(results)
    notes = user_notes(results, tables)
    identifier = hashlib.sha256(
        "\n".join(results["experiment_ids"]).encode()
    ).hexdigest()[:12]
    destination = root / "outputs/experiments/reports" / ("user_" + identifier)
    destination.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(destination / (name + ".csv"), index=False)
    for name, fig in user_figures(results, tables).items():
        fig.savefig(destination / (name + ".png"), dpi=160, bbox_inches="tight")
        plt.close(fig)
    relative = destination.relative_to(root).as_posix()
    settings = results["configs"][CONTROL_KEY]["xgboost_search"]
    best_key = (
        tables["comparison"]
        .loc[~tables["comparison"].model_key.isin([BASELINE_KEY, CONTROL_KEY])]
        .sort_values("overall_oof_rmse")
        .iloc[0]
        .model_key
    )
    top_gain = (
        tables["gain_by_feature"]
        .loc[tables["gain_by_feature"].model_key.eq(best_key)]
        .nlargest(15, "gain_share")
    )
    score = tables["comparison"][
        [
            "model_name",
            "mean_cv_rmse",
            "std_cv_rmse",
            "overall_oof_rmse",
            "training_rmse",
        ]
    ]
    gains = tables["comparison"][
        [
            "model_name",
            "feature_groups",
            "n_features",
            "gain_vs_original",
            "gain_vs_retuned",
            "wins_vs_retuned",
        ]
    ]
    sections = [
        "# Phase 4A: User feature engineering",
        "Generated from the fixed saved user-feature round. "
        "Refresh with `PYTHONPATH=src .venv/bin/python -m competition.report_user_features`.",
        "## Results",
        markdown_table(score),
        markdown_table(gains),
        notes["performance"],
        notes["groups"],
        f"![Performance](../{relative}/performance.png)",
        notes["overfit"],
        "## Feature definitions and statistical rationale",
        FEATURE_METHODS,
        "### Observed training-user summaries",
        markdown_table(tables["feature_summary"]),
        notes["features"],
        "## Prespecified experiment and validation design",
        VALIDATION_METHODS,
        "### Recorded search settings",
        "```json\n" + json.dumps(settings, indent=2) + "\n```",
        "## Paired outer-fold comparison",
        markdown_table(tables["fold_rmse"]),
        f"![Paired differences](../{relative}/paired_folds.png)",
        "## Joint effects of feature groups",
        markdown_table(tables["interactions"].iloc[:, :4]),
        notes["interactions"],
        "## Tuning",
        notes["tuning"],
        f"![Tuning](../{relative}/tuning_progress.png)",
        "### Selected hyperparameters for every configuration and fold",
        markdown_table(tables["selected_parameters"]),
        "## Error analysis",
        notes["errors"],
        notes["missingness"],
        f"![Subgroup errors](../{relative}/subgroup_errors.png)",
        markdown_table(
            tables["rating_errors"][
                ["model_name", "target", "n", "rmse", "mean_prediction"]
            ]
        ),
        "### Errors by rating availability",
        markdown_table(
            tables["missing_errors"]
            .loc[
                tables["missing_errors"].model_key.isin(
                    [BASELINE_KEY, CONTROL_KEY, best_key]
                ),
                ["model_name", "missing_group", "n", "mean_target", "rmse"],
            ]
            .sort_values(["model_name", "missing_group"])
        ),
        "## How the fitted trees use the features",
        f"![Training gains](../{relative}/gain_groups.png)",
        "### Most-used features in the strongest engineered configuration",
        markdown_table(top_gain[["feature", "movie_title", "gain_share"]]),
        notes["feature_use"],
        "Training gain is normalized within each fitted outer model before averaging. "
        "Correlated substitutes and many C columns make individual/group attribution non-unique; "
        "the ablation scores provide the held-out evidence.",
        "## Clipping",
        markdown_table(tables["clipping"]),
        "## Limitations",
        LIMITATIONS,
        "## Next steps",
        notes["next"],
        "## Verification",
        notes["verification"],
        "## Artifacts and reproduction",
        markdown_table(
            results["summary"][["experiment_id", "model_name", "cv_id", "code_hash"]]
        ),
        f"Complete tables and five figures: `{relative}/`. The fixed manifest is "
        "`outputs/experiments/user_features_round.json`. Per-run folders contain full configs, "
        "ordered feature columns, source/environment snapshots, all inner trials, selected parameters, "
        "raw/clipped OOF predictions, training gain, and hashed completed-fold checkpoints.",
        "```bash\nPYTHONPATH=src .venv/bin/python -m competition.train --config configs/user_features.json\n"
        "PYTHONPATH=src .venv/bin/python -m competition.train --reproduce EXPERIMENT_ID\n"
        "PYTHONPATH=src .venv/bin/python -m competition.train --resume INCOMPLETE_EXPERIMENT_ID\n```",
        "A new run/replay creates a new ID. Resume reuses the original ID and exact archived code, "
        "checks saved inputs/config/environment, skips completed hashed outer folds and only retries "
        "unfinished folds. Confirm that its previous process has stopped before resuming. A partial "
        "inner study in an unfinished fold is repeated. Original folds and historical artifacts remain intact.",
        "## Method reference",
        "[Optuna reproducibility guidance](https://optuna.readthedocs.io/en/v4.2.0/faq.html#how-can-i-obtain-reproducible-optimization-results) "
        "supports seeded sequential studies; independent outer-fold processes do not share study state.",
    ]
    report_path = root / "reports" / "USER_FEATURE_RESULTS.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n\n".join(sections) + "\n")
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    print(write_user_report(args.root))


if __name__ == "__main__":
    main()

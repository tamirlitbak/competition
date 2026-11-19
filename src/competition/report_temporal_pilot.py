"""Analyze a four-variant internal pilot, clearly separated from full ten-fold OOF."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from competition.report import markdown_table
from competition.tracking import file_hash
from competition.validation import rmse, clip_predictions

PARAMETERS = [
    "max_depth",
    "learning_rate",
    "n_estimators",
    "min_child_weight",
    "subsample",
    "colsample_bytree",
    "reg_lambda",
    "reg_alpha",
    "gamma",
]


def load_pilot_results(root):
    """Validate saved confirmation predictions, selected trials and shared partitions."""
    root = Path(root)
    base = root / "outputs/experiments"
    manifest = json.loads((base / "temporal_pilot_round.json").read_text())
    registry = pd.read_csv(base / "experiment_log.csv")
    if registry.experiment_id.duplicated().any():
        raise ValueError("Experiment IDs must be unique")
    rows = []
    predictions = []
    searches = []
    parameters = []
    reference = None
    roles_reference = None
    for eid in manifest["experiment_ids"]:
        folder = base / eid
        meta = json.loads((folder / "metadata.json").read_text())
        config = json.loads((folder / "config.json").read_text())
        if meta["status"] != "complete" or meta["cv_id"] != manifest["pilot_cv_id"]:
            raise ValueError("Incomplete or incompatible pilot")
        row = registry.loc[registry.experiment_id.eq(eid)]
        if len(row) != 1 or row.model_type.iloc[0] != "xgboost_pilot":
            raise ValueError("Pilot is not registered correctly")
        if (
            row[
                [
                    "mean_cv_rmse",
                    "std_cv_rmse",
                    "overall_oof_rmse",
                    *[f"fold_{f}_rmse" for f in range(1, 11)],
                ]
            ]
            .notna()
            .any()
            .any()
        ):
            raise ValueError(
                "Internal pilot scores must not populate external-CV/OOF fields"
            )
        if file_hash(folder / "config.json") != meta["config_hash"]:
            raise ValueError("Saved config changed")
        for name, digest in meta["data_hashes"].items():
            if file_hash(root / "data/raw" / name) != digest:
                raise ValueError("Training input changed")
        scores = json.loads((folder / "metrics.json").read_text())
        params = json.loads((folder / "hyperparameters.json").read_text())
        frame = pd.read_csv(folder / "confirmation_predictions.csv")
        roles = pd.read_csv(folder / "pilot_partitions.csv")
        expected = roles.loc[roles.pilot_role.eq("confirmation"), "row_id"].to_numpy()
        if (
            len(frame) != 1800
            or not frame.row_id.is_unique
            or not np.array_equal(frame.row_id, expected)
        ):
            raise ValueError("Confirmation rows changed")
        np.testing.assert_array_equal(frame.source_row, frame.row_id + 1)
        np.testing.assert_allclose(
            frame.prediction,
            clip_predictions(frame.prediction_raw),
            rtol=1e-12,
            atol=1e-12,
        )
        np.testing.assert_allclose(
            rmse(frame.target, frame.prediction),
            scores["pilot_confirmation_rmse"],
            rtol=1e-12,
            atol=1e-12,
        )
        identity = frame[["row_id", "source_row", "target", "n_missing"]]
        if reference is None:
            reference = identity
            roles_reference = roles
        else:
            pd.testing.assert_frame_equal(identity, reference)
            pd.testing.assert_frame_equal(roles, roles_reference)
        search = pd.read_csv(folder / "inner_search.csv")
        assert search.groupby("candidate_id").size().eq(3).all()
        chosen = search.loc[search.selected]
        assert chosen.candidate_id.nunique() == 1 and len(chosen) == 3
        assert np.isclose(
            chosen.rmse.mean(), search.groupby("candidate_id").rmse.mean().min()
        )
        assert params["n_estimators"] == int(np.rint(chosen.best_n_estimators.median()))
        name = config["model"]["name"]
        key = config["model"]["key"]
        rows.append(
            {
                "experiment_id": eid,
                "model_key": key,
                "model_name": name,
                "features": len(
                    json.loads((folder / "feature_columns.json").read_text())
                ),
                **scores,
            }
        )
        parameters.append(
            {"model_key": key, "model_name": name, **{p: params[p] for p in PARAMETERS}}
        )
        frame["model_key"] = key
        frame["model_name"] = name
        predictions.append(frame)
        search["model_key"] = key
        search["model_name"] = name
        searches.append(search)
    summary = pd.DataFrame(rows)
    if set(summary.model_key) != {
        "temporal_pilot_control",
        "temporal_pilot_calendar",
        "temporal_pilot_activity",
        "temporal_pilot_local_ratings",
    }:
        raise ValueError(
            "Require the four prespecified variants, not a selected subset"
        )
    control = summary.loc[summary.model_key.eq("temporal_pilot_control")].iloc[0]
    summary["gain_vs_control"] = (
        control.pilot_confirmation_rmse - summary.pilot_confirmation_rmse
    )
    summary["training_gap"] = (
        summary.pilot_confirmation_rmse - summary.development_training_rmse
    )
    oof = pd.concat(predictions, ignore_index=True)
    oof["squared_error"] = (oof.prediction - oof.target) ** 2
    rating = oof.groupby(["target", "model_key"]).agg(
        n=("target", "size"), mse=("squared_error", "mean")
    )
    rating["rmse"] = np.sqrt(rating.mse)
    rating = rating.rmse.unstack("model_key").reindex(columns=summary.model_key)
    rating["n_users"] = oof.groupby("target").size() / len(summary)
    return {
        "summary": summary,
        "predictions": oof,
        "search": pd.concat(searches, ignore_index=True),
        "parameters": pd.DataFrame(parameters),
        "rating_errors": rating.reset_index(),
        "roles": roles_reference,
        "manifest": manifest,
    }


def pilot_notes(results):
    """Describe candidates without presenting the pilot score as competition/general CV."""
    scores = results["summary"]
    control = scores.loc[scores.model_key.eq("temporal_pilot_control")].iloc[0]
    candidates = scores.loc[~scores.model_key.eq("temporal_pilot_control")]
    best = candidates.loc[candidates.pilot_confirmation_rmse.idxmin()]
    promoted = (
        candidates.loc[candidates.gain_vs_control.gt(0)]
        .sort_values("gain_vs_control", ascending=False)
        .head(2)
        .model_name.tolist()
    )
    notes = {
        "results": f"**Observed pilot:** control confirmation RMSE is {control.pilot_confirmation_rmse:.6f}. "
        f"The strongest temporal candidate is {best.model_name}, RMSE {best.pilot_confirmation_rmse:.6f}, "
        f"with signed gain {best.gain_vs_control:+.6f}. Positive gains favor the candidate. "
        "All variants predict the same 1,800 confirmation users after parameters/tree counts have been selected on development data only.",
        "selection": "**Decision:** "
        + (
            "Priority candidates for a later full nested ten-fold evaluation (up to two largest positive gains): "
            + ", ".join(promoted)
            + ". "
            if promoted
            else "No temporal group beats the control on this confirmation sample. Do not launch a full sweep automatically. "
        )
        + "Promotion is exploratory model-family selection, not proof of improvement. No combination or full external-CV run is started in this step.",
        "tuning": f"**Observed:** each variant evaluated {int(control.candidates)} candidates on all three inner folds. "
        f"The round records {int(scores.inner_fits.sum())} candidate/fold evaluations. Inner minima are selected scores "
        "and use early stopping, so they are optimistic diagnostics. The confirmation set did not choose "
        "parameters, tree counts, window widths, half-lives or support thresholds.",
        "gap": f"**Observed:** the control's development-training RMSE is {control.development_training_rmse:.6f}, "
        f"giving a confirmation-minus-training gap of {control.training_gap:.6f}. "
        f"The strongest temporal candidate's gap is {best.training_gap:.6f}. These compare different user sets; "
        "a gap alone does not prove harmful overfitting. Target-conditioned errors also depend on small cohort counts.",
    }
    return notes


def pilot_figures(results):
    """Keep the figures focused on confirmation performance and internal search."""
    scores = results["summary"]
    position = np.arange(len(scores))
    colors = ["#333333"] + ["#377c9e"] * 3
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True, layout="constrained")
    axes[0].scatter(scores.pilot_confirmation_rmse, position, c=colors, s=45)
    for i, value in enumerate(scores.pilot_confirmation_rmse):
        axes[0].annotate(
            f"{value:.6f}",
            (value, i),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
        )
    axes[0].set(
        yticks=position,
        yticklabels=scores.model_name,
        xlabel="Internal confirmation RMSE",
        ylabel="Pilot variant",
        title="Same 1,800 confirmation users",
    )
    lo, hi = scores.pilot_confirmation_rmse.min(), scores.pilot_confirmation_rmse.max()
    padding = max(float(hi - lo) * 0.3, 0.001)
    axes[0].set_xlim(lo - padding, hi + padding * 2)
    axes[0].invert_yaxis()
    axes[1].barh(position, scores.training_gap, color=colors)
    axes[1].set(
        xlabel="Confirmation RMSE minus development-training RMSE",
        title="In-sample optimism diagnostic",
    )
    fig2, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
    for key, group in results["search"].groupby("model_key", sort=False):
        curve = group.groupby("candidate_id").rmse.mean().cummin()
        ax.plot(
            curve.index + 1,
            curve,
            marker=".",
            label=key.removeprefix("temporal_pilot_"),
        )
    ax.set(
        xlabel="Completed candidate (all three inner folds)",
        ylabel="Best mean inner clipped RMSE so far",
        title="Shared candidate order: tuning diagnostics only",
    )
    ax.legend(title="Feature group")
    return {"confirmation_comparison": fig, "inner_search": fig2}


METHODS = """This is a limited pilot, not a ten-fold external evaluation. The persisted seed-42 ten-fold
assignment isolates outer fold 1 (1,000 users), which is never scored. Its other 9,000 users
are randomly split with seed 42 into 7,200 development and 1,800 confirmation users.
Three shuffled seed-42 inner folds on development data choose parameters and early-stopping
round counts. Every candidate is evaluated on all three inner folds. All variants use the
same splits, candidate list and original 99 ratings; each temporal group is appended alone.

A timed depth-3 fit on the widest input representation sets only a balanced workload budget.
Its result is reused as that candidate's first inner-fold result. Timing, not RMSE, chooses
between the prespecified 4/8/12-candidate prefixes. The resolved candidate list is archived
and full replay uses that exact list, without selecting workload again. Candidate generation
reuses the established fixed depth anchors (1,2,3,5) and seeded random search implementation.

The established clipped-RMSE inner fitter handles native NaNs and early stopping. The chosen
settings are refitted on all 7,200 development users, with the median of the three inner best
tree counts and no eval_set. Confirmation predictions are clipped to [1,5], never rounded.
No test inputs are loaded. Calendar, activity and local-rating definitions/constants remain
exactly those fixed in Step 2. No interactions between feature groups are tested here.
"""

LIMITATIONS = """Confirmation scores are not comparable directly with earlier ten-fold OOF scores: user
sets, training sizes and tuning effort differ. The appropriate reference is the freshly
trained pilot control. Confirmation labels were excluded from tuning, but choosing a group
from their four scores still introduces model-selection optimism. This is one 1,800-user
confirmation sample. Earlier EDA and other experiments have exposed the data more broadly.
No full OOF RMSE, external-fold SD, significance claim or competition test score is reported.

The central ledger records these as xgboost_pilot under a separate pilot CV ID. Full external
fold/OOF score columns are intentionally blank. Pilot scores have explicit names in metrics.json
and the serialized pilot_metrics ledger field; the summary CSV and this report show them directly.
Source/configuration, four training-input fingerprints, feature columns, all candidates, inner
and confirmation row assignments, selected parameters and raw/clipped confirmation predictions
are saved in the existing experiment folders. Historical run folders and ledger rows are preserved.
"""


def write_report(root):
    plt.switch_backend("Agg")
    root = Path(root)
    results = load_pilot_results(root)
    notes = pilot_notes(results)
    digest = hashlib.sha256(
        "\n".join(results["manifest"]["experiment_ids"]).encode()
    ).hexdigest()[:12]
    destination = root / "outputs/experiments/reports" / f"temporal_pilot_{digest}"
    destination.mkdir(parents=True, exist_ok=True)
    for name in ["summary", "parameters", "rating_errors"]:
        results[name].to_csv(destination / f"{name}.csv", index=False)
    for name, fig in pilot_figures(results).items():
        fig.savefig(destination / f"{name}.png", dpi=160, bbox_inches="tight")
        plt.close(fig)
    rel = destination.relative_to(root).as_posix()
    columns = [
        "model_name",
        "features",
        "selected_inner_mean_rmse",
        "selected_inner_std_rmse",
        "pilot_confirmation_rmse",
        "gain_vs_control",
        "development_training_rmse",
        "elapsed_seconds",
    ]
    parts = [
        "# Step 3: Temporal feature pilot",
        "Four controlled pilot variants inside one outer training sample. This report is generated from saved artifacts; it does not train models.",
        "## Pilot results",
        markdown_table(results["summary"][columns]),
        notes["results"],
        notes["selection"],
        f"![Confirmation comparison](../{rel}/confirmation_comparison.png)",
        notes["gap"],
        "## Validation and budget",
        METHODS,
        "```json\n" + json.dumps(results["manifest"]["timing"], indent=2) + "\n```",
        f"The completed round took {results['manifest']['total_elapsed_seconds']:.1f} seconds including preparation and provenance recording. A 1,800-second external process timeout bounds the initial execution; the runner also checks its deadline between fits. No full ten-fold run follows automatically.",
        "## Tuning",
        notes["tuning"],
        markdown_table(results["parameters"]),
        f"![Inner search](../{rel}/inner_search.png)",
        "## Target-group diagnostics on confirmation users",
        markdown_table(results["rating_errors"]),
        "Target-conditioned errors describe remaining difficulties, not a permissible target-dependent weighting rule.",
        "## Limitations and tracking",
        LIMITATIONS,
        "## Next task",
        notes["selection"],
        "Full confirmation of a promoted configuration belongs to Step 4, using the same persisted outer assignments and fully internal tuning. Keep the pilot as exploratory evidence even if its ranking changes.",
        "## Reproduce",
        markdown_table(results["summary"][["experiment_id", "model_name"]]),
        "Create a new bounded pilot round from the repository root:\n```bash\nPYTHONPATH=src .venv/bin/python -m competition.train --config configs/temporal_pilot.json\n```",
        "Replay a single archived pilot variant, including its exact resolved search, development refit and confirmation predictions:\n```bash\nPYTHONPATH=src .venv/bin/python -m competition.train --reproduce EXPERIMENT_ID\n```",
        "Refresh this report without training:\n```bash\nPYTHONPATH=src .venv/bin/python -m competition.report_temporal_pilot\n```",
        f"Fixed manifest: outputs/experiments/temporal_pilot_round.json. Full summary tables and figures: `{rel}/`. See [07_Temporal_Feature_Pilot.ipynb](../notebooks/07_Temporal_Feature_Pilot.ipynb).",
    ]
    proof = root / "outputs/experiments/temporal_pilot_verification.json"
    if proof.exists():
        evidence = json.loads(proof.read_text())
        if evidence["experiment_ids"] == results["manifest"]["experiment_ids"]:
            parts += [
                "## Verification",
                f"Archived search/refit replay verified: {evidence['replay_verified']}. "
                f"Maximum confirmation prediction difference: {evidence['maximum_prediction_difference']:.3g}. "
                "Scope and integrity checks are recorded in outputs/experiments/temporal_pilot_verification.json.",
            ]
    (root / "reports/TEMPORAL_PILOT_RESULTS.md").write_text("\n\n".join(parts) + "\n")
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    print(write_report(args.root))


if __name__ == "__main__":
    main()

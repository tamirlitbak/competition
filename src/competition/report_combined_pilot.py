"""Compare one combined pilot with two frozen references; never fit estimators."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from competition.report import markdown_table
from competition.temporal_pilot import validate_comparison_references
from competition.tracking import file_hash, write_json
from competition.validation import clip_predictions, rmse


def load_results(root, experiment_id=None):
    """Check saved scores, original-row identities and identical tuning protocols."""
    root = Path(root)
    base = root / "outputs/experiments"
    if experiment_id is None:
        experiment_id = json.loads(
            (base / "combined_user_time_pilot_round.json").read_text()
        )["combined_experiment_id"]
    if Path(experiment_id).name != experiment_id:
        raise ValueError("Expected an experiment ID")
    folder = base / experiment_id
    config = json.loads((folder / "config.json").read_text())
    meta = json.loads((folder / "metadata.json").read_text())
    context = {
        "base_cv_id": meta["base_cv_id"],
        "hashes": meta["data_hashes"],
        "roles": pd.read_csv(folder / "pilot_partitions.csv"),
        "inner": pd.read_csv(folder / "inner_folds.csv"),
    }
    validate_comparison_references(root, config, context)
    for name, digest in meta["data_hashes"].items():
        if file_hash(root / "data/raw" / name) != digest:
            raise ValueError("Training data fingerprint changed")
    ids = [
        config["comparison_experiments"]["control"],
        config["comparison_experiments"]["local_ratings"],
        experiment_id,
    ]
    labels = [
        "Original 99 control",
        "Local temporal ratings",
        "Local temporal ratings + user A",
    ]
    registry = pd.read_csv(base / "experiment_log.csv")
    rows, frames, parameters = [], [], []
    reference = None
    for eid, label in zip(ids, labels):
        run = base / eid
        saved = json.loads((run / "config.json").read_text())
        metadata = json.loads((run / "metadata.json").read_text())
        if (
            metadata["status"] != "complete"
            or file_hash(run / "config.json") != metadata["config_hash"]
        ):
            raise ValueError("Run incomplete or saved configuration changed")
        registered = registry.loc[registry.experiment_id.eq(eid)]
        if len(registered) != 1 or registered.model_type.iloc[0] != "xgboost_pilot":
            raise ValueError("Expected one registered pilot")
        fields = [
            "mean_cv_rmse",
            "std_cv_rmse",
            "overall_oof_rmse",
            *[f"fold_{n}_rmse" for n in range(1, 11)],
        ]
        if registered[fields].notna().any().any():
            raise ValueError("Pilot incorrectly labelled as full outer CV")
        predictions = pd.read_csv(run / "confirmation_predictions.csv")
        expected = (
            context["roles"]
            .loc[context["roles"].pilot_role.eq("confirmation"), "row_id"]
            .to_numpy()
        )
        np.testing.assert_array_equal(predictions.row_id, expected)
        np.testing.assert_array_equal(predictions.source_row, predictions.row_id + 1)
        assert len(predictions) == 1800 and predictions.row_id.is_unique
        np.testing.assert_allclose(
            predictions.prediction,
            clip_predictions(predictions.prediction_raw),
            atol=1e-12,
            rtol=1e-12,
        )
        assert predictions.prediction.between(1, 5).all()
        identity = predictions[["row_id", "source_row", "target", "n_missing"]]
        if reference is None:
            reference = identity
        else:
            pd.testing.assert_frame_equal(identity, reference)
        scores = json.loads((run / "metrics.json").read_text())
        np.testing.assert_allclose(
            rmse(predictions.target, predictions.prediction),
            scores["pilot_confirmation_rmse"],
            atol=1e-12,
            rtol=1e-12,
        )
        search = pd.read_csv(run / "inner_search.csv")
        assert len(search) == 36 and search.groupby("candidate_id").size().eq(3).all()
        chosen = search.loc[search.selected]
        params = json.loads((run / "hyperparameters.json").read_text())
        assert len(chosen) == 3 and chosen.candidate_id.nunique() == 1
        assert params["n_estimators"] == int(np.rint(chosen.best_n_estimators.median()))
        np.testing.assert_allclose(
            chosen.rmse.mean(),
            search.groupby("candidate_id").rmse.mean().min(),
            atol=1e-12,
        )
        for key in ["xgboost_search", "resolved_candidates"]:
            assert saved[key] == config[key]
        columns = json.loads((run / "feature_columns.json").read_text())
        assert len(columns) == len(set(columns))
        rows.append(
            {"model": label, "experiment_id": eid, "features": len(columns), **scores}
        )
        parameters.append({"model": label, **params})
        predictions["model"] = label
        frames.append(predictions)
    summary = pd.DataFrame(rows)
    summary["gain_vs_control"] = (
        summary.iloc[0].pilot_confirmation_rmse - summary.pilot_confirmation_rmse
    )
    summary["gain_vs_time_only"] = (
        summary.iloc[1].pilot_confirmation_rmse - summary.pilot_confirmation_rmse
    )
    summary["training_gap"] = (
        summary.pilot_confirmation_rmse - summary.development_training_rmse
    )
    predictions = pd.concat(frames, ignore_index=True)
    predictions["squared_error"] = (predictions.prediction - predictions.target) ** 2
    errors = (
        predictions.groupby(["target", "model"])
        .squared_error.mean()
        .unstack("model")
        .reindex(columns=labels)
        .pow(0.5)
    )
    errors["n_users"] = frames[0].groupby("target").size()
    paired = pd.DataFrame(
        {
            "row_id": frames[-1].row_id,
            "target": frames[-1].target,
            "time_only_squared_error": (frames[1].prediction - frames[1].target) ** 2,
            "combined_squared_error": (frames[-1].prediction - frames[-1].target) ** 2,
        }
    )
    paired["squared_error_gain"] = (
        paired.time_only_squared_error - paired.combined_squared_error
    )
    return {
        "summary": summary,
        "parameters": pd.DataFrame(parameters),
        "errors": errors.reset_index(),
        "paired": paired,
        "config": config,
        "experiment_id": experiment_id,
    }


def interpretation(results):
    """State the observed direction from saved scores without a significance claim."""
    table = results["summary"]
    combined, temporal = table.iloc[2], table.iloc[1]
    gain = combined.gain_vs_time_only
    direction = "improves" if gain > 0 else "worsens" if gain < 0 else "matches"
    return (
        f"The combined representation {direction} confirmation RMSE by {abs(gain):.6f} relative to temporal features alone "
        f"({temporal.pilot_confirmation_rmse:.6f} to {combined.pilot_confirmation_rmse:.6f}). "
        f"Its selected inner RMSE is {combined.selected_inner_mean_rmse:.6f}, versus {temporal.selected_inner_mean_rmse:.6f}; "
        f"the confirmation-minus-training gap is {combined.training_gap:.6f}, versus {temporal.training_gap:.6f}. "
        "These are exploratory diagnostics, not evidence of a stable full-CV improvement."
    )


def comparison_figure(results):
    """Show confirmation accuracy and the in-sample/development generalization gap."""
    table = results["summary"]
    labels = ["99 ratings", "+ local time", "+ local time + user A"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    positions = np.arange(3)
    axes[0].plot(table.pilot_confirmation_rmse, positions, "o", color="tab:blue")
    axes[0].set(
        yticks=positions,
        yticklabels=labels,
        xlabel="Clipped confirmation RMSE (lower is better)",
        ylabel="Representation",
        title="Same 1,800 confirmation users",
    )
    axes[0].invert_yaxis()
    for position, value in zip(positions, table.pilot_confirmation_rmse):
        axes[0].annotate(
            f"{value:.6f}",
            (value, position),
            xytext=(5, 8),
            textcoords="offset points",
            fontsize=9,
        )
    axes[0].margins(x=0.28, y=0.35)
    axes[1].plot(
        positions, table.development_training_rmse, "o-", label="Development training"
    )
    axes[1].plot(positions, table.pilot_confirmation_rmse, "o-", label="Confirmation")
    axes[1].set(
        xticks=positions,
        xticklabels=["99", "99 + time", "99 + time + user"],
        xlabel="Representation",
        ylabel="Clipped RMSE",
        title="Training and confirmation error",
    )
    axes[1].legend()
    return fig


SUMMARY_COLUMNS = [
    "model",
    "features",
    "selected_inner_mean_rmse",
    "selected_inner_std_rmse",
    "pilot_confirmation_rmse",
    "gain_vs_control",
    "gain_vs_time_only",
    "development_training_rmse",
    "training_gap",
]


def generate_report(root, experiment_id=None):
    """Generate the report/manifest from immutable experiment artifacts only."""
    root = Path(root)
    results = load_results(root, experiment_id)
    eid = results["experiment_id"]
    base = root / "outputs/experiments"
    output = (
        base
        / "reports"
        / ("combined_pilot_" + hashlib.sha256(eid.encode()).hexdigest()[:12])
    )
    output.mkdir(parents=True, exist_ok=True)
    results["summary"].to_csv(output / "comparison.csv", index=False)
    results["errors"].to_csv(output / "rating_errors.csv", index=False)
    results["paired"].to_csv(output / "paired_errors.csv", index=False)
    results["parameters"].to_csv(output / "selected_parameters.csv", index=False)
    fig = comparison_figure(results)
    fig.savefig(output / "comparison.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    manifest = {
        "combined_experiment_id": eid,
        "reference_experiments": results["config"]["comparison_experiments"],
        "report_directory": str(output.relative_to(root)),
    }
    pointer = base / "combined_user_time_pilot_round.json"
    immutable_manifest = base / f"comparison_{eid}.json"
    if not immutable_manifest.exists():
        write_json(immutable_manifest, manifest)
    write_json(pointer, manifest)
    params = results["parameters"][
        [
            "model",
            "max_depth",
            "learning_rate",
            "n_estimators",
            "min_child_weight",
            "reg_lambda",
            "reg_alpha",
            "subsample",
            "colsample_bytree",
            "gamma",
        ]
    ]
    text = f"""# Combined user and temporal feature pilot

## Question and design

Does user rating behavior add predictive information to local temporal ratings? One new
XGBoost representation appends the existing user group A (10 variables) and local temporal
rating group (6) to all 99 original ratings: 115 predictors. Both sets are row-local,
label-free, and reused without changing definitions. Original missing ratings remain NaN;
valid zeros in derived features remain numeric. No generic imputation is performed.

The two references below are reused completed experiments, not new fits. Pre-fit guards
verify their saved artifact hashes, all four training-input hashes, exact candidate list,
feature constants, search settings, outer assignment, inner folds and original-row roles.
The historical source implementations differ only in the new selector/compatibility guard;
the XGBoost fitter, pipeline and score implementations are unchanged.

Outer fold 1's 1,000 users are unused. The remaining users retain exactly the same 7,200
training/development and 1,800 confirmation rows as the earlier pilot. Twelve fixed
candidates are each scored on three inner folds. Only inner training/validation labels
select parameters and early stopping. The median of the selected three tree counts is
used for a development-set refit without eval_set. Every RMSE and early-stopping score
uses predictions clipped to [1,5], without rounding. Raw predictions are also saved.
The new run has a 900-second external timeout and internal between-fit deadline checks.
Changing the budget changes its administrative pilot ID, but the actual partitions are
verified equal. No test inputs, full ten-fold evaluation, or submission predictions enter.

## Saved results

{markdown_table(results['summary'][SUMMARY_COLUMNS])}

{interpretation(results)}

![Confirmation and training error](../{output.relative_to(root)}/comparison.png)

## Selected hyperparameters

{markdown_table(params)}

Inner minima are selection scores and use early stopping; they are not unbiased errors.
Only the new combined model was searched in this task (36 candidate/fold evaluations).

## Errors by observed target rating

{markdown_table(results['errors'])}

These are descriptive cohorts, especially small for rating 1; they do not justify
rules that depend on the unavailable target at prediction time. Paired squared errors
for every confirmation user are saved in paired_errors.csv. Fold SD is not reported:
this is one reused confirmation sample, not full outer CV or OOF predictions.

## Interpretation and limitations

User summaries can express persistent rating generosity/spread; local temporal summaries
can express behavior near the supplied target date. Their information overlaps, including
the existing local-minus-history mean. A useful combination is possible through nonlinear
interactions, but cannot be assumed. Retuning with additional columns also changes feature
sampling; this experiment compares complete tuning procedures, not a causal feature effect.
User A alone was not rerun under this pilot protocol, so this is not a full interaction
ablation. Historical user-feature full-CV scores use a different protocol.

Confirmation labels have already informed earlier group comparisons. Reuse makes this an
exploratory follow-up, with possible selection optimism. Neither a tiny gain nor a loss
establishes a population effect. Do not subtract this pilot's improvement from historical
full-OOF scores or interpret it as progress measured on the hidden competition test set.
The target of test RMSE below 0.74 remains unverified. No further experiment starts here.

## Artifacts and reproduction

{markdown_table(results['summary'][['model','experiment_id']])}

The central append-only ledger registers the new run as xgboost_pilot. External-fold and
OOF columns remain blank. Config, source snapshot, environment, hashes, original row roles,
36 search scores, selected settings and 1,800 confirmation predictions live in its run folder.

Run one new combined experiment from the repository root:
```bash
PYTHONPATH=src .venv/bin/python -m competition.train --config configs/combined_user_time_pilot.json
```
Replay the archived search/refit through the existing mechanism (creates a new ledger row):
```bash
PYTHONPATH=src .venv/bin/python -m competition.train --reproduce {eid}
```
The replay requires the frozen comparison run folders as well as the raw training files.
A selected-parameter archived-source refit is checked in this task; a second complete search
replay is not performed. Verification is recorded in outputs/experiments/combined_user_time_verification.json.
Refresh this report without fitting:
```bash
PYTHONPATH=src .venv/bin/python -m competition.report_combined_pilot
```
For a different completed combined run, pass --experiment EXPERIMENT_ID to that report command.
See [08_Combined_User_Temporal_Pilot.ipynb](../notebooks/08_Combined_User_Temporal_Pilot.ipynb).
"""
    (root / "reports/COMBINED_USER_TEMPORAL_RESULTS.md").write_text(text)
    return results, output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[2]
    )
    parser.add_argument("--experiment")
    args = parser.parse_args()
    _, output = generate_report(args.root, args.experiment)
    print(output)


if __name__ == "__main__":
    main()

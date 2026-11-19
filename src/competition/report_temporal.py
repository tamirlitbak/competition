"""Target-free temporal feature audit and documentation; no model experiments."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from competition.report import markdown_table
from competition.temporal_features import (
    GROUP_COLUMNS,
    load_temporal_inputs,
    build_temporal_features,
    select_temporal_features,
    feature_definitions,
)
from competition.tracking import file_hash, write_json, environment_info


def analyze_temporal_inputs(root, config):
    """Inspect TRAIN predictors and check TEST compatibility without selecting on it."""
    root = Path(root)
    ratings, dates, reference, train_hashes = load_temporal_inputs(root, "train")
    features = build_temporal_features(ratings, dates, reference, config)
    combined = select_temporal_features(ratings, dates, reference, config)
    pd.testing.assert_frame_equal(combined.iloc[:, :99], ratings)
    assert len(features.columns) == 16 and combined.shape == (10000, 115)
    lag = dates.sub(reference, axis=0)
    observed = ratings.count(axis=1)
    before, same, after = (
        lag.lt(0).sum(axis=1),
        lag.eq(0).sum(axis=1),
        lag.gt(0).sum(axis=1),
    )
    np.testing.assert_array_equal(before + same + after, observed)
    window = lag.abs().le(config["near_window_days"])
    supported = before.ge(config["minimum_side_count"]) & after.ge(
        config["minimum_side_count"]
    )
    # Check exactly why each structural NaN appears; do not fill or drop it.
    assert features.time_same_day_mean.isna().equals(same.eq(0))
    for name in ["time_near_window_mean", "time_near_window_mean_delta"]:
        assert features[name].isna().equals(window.sum(axis=1).eq(0))
    assert features.time_before_after_mean_gap.isna().equals(~supported)
    for name in [
        "time_same_day_mean",
        "time_near_window_mean",
        "time_distance_weighted_mean",
    ]:
        assert features[name].dropna().between(1 - 1e-12, 5 + 1e-12).all()
    for name in GROUP_COLUMNS["activity"][3:]:
        assert features[name].between(0, 1).all()
    assert features.time_weight_effective_n.ge(1 - 1e-10).all()
    assert features.time_weight_effective_n.le(observed + 1e-10).all()
    # Subsetting and row permutation cannot change a row-local transformation.
    positions = [9999, 0, 152, 7]
    subset = build_temporal_features(
        ratings.iloc[positions],
        dates.iloc[positions],
        reference.iloc[positions],
        config,
    )
    pd.testing.assert_frame_equal(subset, features.iloc[positions])
    contract = [
        {
            "split": "train",
            "users": len(ratings),
            "original_rating_columns": 99,
            "temporal_columns": 16,
            "combined_columns": 115,
            "paired_missing_masks": True,
            "row_order_preserved": True,
        }
    ]
    hashes = dict(train_hashes)
    if config["validate_test_schema_only"]:
        test_ratings, test_dates, test_reference, test_hashes = load_temporal_inputs(
            root, "test"
        )
        test = build_temporal_features(test_ratings, test_dates, test_reference, config)
        assert list(test.columns) == list(features.columns) and test.shape == (2931, 16)
        assert np.isfinite(test.to_numpy()[~test.isna().to_numpy()]).all()
        assert test.index.equals(test_ratings.index)
        contract.append(
            {
                "split": "test: compatibility only",
                "users": len(test),
                "original_rating_columns": 99,
                "temporal_columns": 16,
                "combined_columns": 115,
                "paired_missing_masks": True,
                "row_order_preserved": True,
            }
        )
        hashes.update(test_hashes)
    definitions = feature_definitions(config)
    summary = features.describe().T
    summary["missing_count"] = features.isna().sum()
    summary["missing_fraction"] = features.isna().mean()
    summary.index.name = "feature"
    summary = summary.reset_index()
    context = {
        "observed_train_rating_cells": int(observed.sum()),
        "users_with_same_day_ratings": int(same.gt(0).sum()),
        "users_with_near_window_ratings": int(window.any(axis=1).sum()),
        "users_with_after_target_ratings": int(after.gt(0).sum()),
        "users_with_supported_before_after_gap": int(supported.sum()),
        "single_day_histories": int(features.time_history_span_days.eq(0).sum()),
        "target_outside_supplied_history": int(
            (reference.lt(dates.min(axis=1)) | reference.gt(dates.max(axis=1))).sum()
        ),
        "weighted_mean_absolute_change": float(
            (features.time_distance_weighted_mean - ratings.mean(axis=1)).abs().mean()
        ),
        "weighted_effective_fraction_median": float(
            (features.time_weight_effective_n / observed).median()
        ),
    }
    group_summary = pd.DataFrame(
        [
            {
                "group": g,
                "new_features": len(columns),
                "total_with_original_99": 99 + len(columns),
            }
            for g, columns in GROUP_COLUMNS.items()
        ]
    )
    group_summary.loc[len(group_summary)] = ["all_three", 16, 115]
    return {
        "ratings": ratings,
        "dates": dates,
        "target_days": reference,
        "features": features,
        "definitions": definitions,
        "summary": summary,
        "context": context,
        "contract": pd.DataFrame(contract),
        "group_summary": group_summary,
        "input_hashes": hashes,
        "config": config,
        "checks_passed": [
            "provider dimensions, ordered columns and row correspondence",
            "valid rating/date values and paired missing masks; complete first 14",
            "16 temporal columns; original 99 and NaNs preserved",
            "before + same + after counts equal observed count",
            "structural NaNs match empty windows and minimum-side support",
            "rating/proportion/effective-size bounds; no infinities",
            "row permutation and subsetting invariance",
            "test feature schema and row order only; no test-based choices",
        ],
    }


def temporal_notes(analysis):
    """Tie every empirical statement to target-free training summaries."""
    c = analysis["context"]
    config = analysis["config"]
    return {
        "availability": f"**Observed:** {c['users_with_same_day_ratings']:,}/10,000 training users have a same-day predictor rating; "
        f"{c['users_with_near_window_ratings']:,} have a rating within +/-{config['near_window_days']} days. "
        f"The before/after gap is defined for {c['users_with_supported_before_after_gap']:,} users under the fixed "
        f"minimum of {config['minimum_side_count']} ratings on each side. Empty local histories remain NaN; "
        "zero would be a false rating. Future native-missing trees can route these NaNs; linear pipelines "
        "will need fold-fitted imputation and possibly indicators.",
        "time": f"**Observed:** {c['users_with_after_target_ratings']:,} users have a supplied after-target predictor rating. "
        f"The target date is outside the observed predictor-history interval for {c['target_outside_supplied_history']:,} users; "
        f"{c['single_day_histories']:,} supplied histories occupy one day. Signed lags are retained, "
        "rather than assuming the target lies inside that history. These describe the supplied 99-movie subset, "
        "not the user's complete Netflix history.",
        "weighted": f"**Observed:** the distance-weighted mean differs from the all-history mean by "
        f"{c['weighted_mean_absolute_change']:.4f} rating points on average in absolute value. "
        f"Median effective-size / observed-count ratio is {c['weighted_effective_fraction_median']:.3f}. "
        "Effective size summarizes concentration of rating weights; ratings are not independent users. "
        "A representation difference does not establish predictive improvement.",
        "hypotheses": "**Hypotheses for Step 3:** target-day trends and cyclic months may capture calendar effects; "
        "activity features may capture rating-session structure; local means may describe preferences nearer "
        "the target date. Before/after contrasts can also reflect movie composition and selection. None of "
        "these hypotheses has been tested against target ratings in this step.",
    }


def temporal_figures(analysis):
    """Two compact training-predictor diagnostics; never plot target ratings."""
    f = analysis["features"]
    ratings = analysis["ratings"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    for ax, column, title in zip(
        axes[:2],
        [
            "time_history_span_days",
            "time_median_signed_lag_days",
        ],
        [
            "Supplied rating-history span",
            "Median rating lag relative to target",
        ],
    ):
        ax.hist(f[column], bins=40, color="#377c9e", edgecolor="white")
        ax.set(title=title, xlabel="Days", ylabel="Training users")
    axes[1].axvline(0, color="black", ls="--", lw=1, label="Target day")
    axes[1].legend(fontsize=9)
    bins = pd.cut(
        f.time_nearest_abs_lag_days,
        [-0.5, 0.5, 7.5, 30.5, 90.5, np.inf],
        labels=["0", "1–7", "8–30", "31–90", ">90"],
    )
    counts = bins.value_counts(sort=False)
    bars = axes[2].bar(counts.index.astype(str), counts.to_numpy(), color="#377c9e")
    axes[2].set_yscale("log")
    axes[2].bar_label(bars, labels=[str(int(n)) for n in counts], padding=3, fontsize=9)
    axes[2].set(
        title="Closest predictor rating to target",
        xlabel="Absolute lag (days)",
        ylabel="Training users (log scale)",
    )
    axes[2].margins(y=0.3)
    fig2, axes = plt.subplots(1, 2, figsize=(13, 4.5), layout="constrained")
    columns = GROUP_COLUMNS["local_ratings"]
    missing = f[columns].isna().mean().mul(100)
    axes[0].barh(columns, missing, color="#377c9e")
    axes[0].invert_yaxis()
    axes[0].set(
        xlabel="Training users with structural NaN (%)",
        ylabel="Local-rating feature",
        title="Availability of local rating summaries",
        xlim=(0, 105),
    )
    for i, value in enumerate(missing):
        axes[0].text(value + 1, i, f"{value:.1f}%", va="center", fontsize=9)
    chosen = f.sample(min(1000, len(f)), random_state=42).index
    axes[1].scatter(
        ratings.loc[chosen].mean(axis=1),
        f.loc[chosen, "time_distance_weighted_mean"],
        s=9,
        alpha=0.25,
    )
    axes[1].plot([1, 5], [1, 5], "--", color="gray", lw=1, label="Equal means")
    axes[1].set(
        xlabel="All-observed-history mean rating",
        ylabel="Distance-weighted mean rating",
        title="History mean and time-weighted mean",
        xlim=(0.95, 5.05),
        ylim=(0.95, 5.05),
    )
    axes[1].legend(fontsize=9)
    return {"timing_distributions": fig, "local_rating_availability": fig2}


METHODS = """All features are deterministic functions of one user's 99 predictor ratings, their supplied dates,
and the supplied date of the Miss Congeniality rating. The target rating is never loaded. The first 14
movies are complete and rating/date missing masks must match. Original 0/0000 markers become NaN.
A derived zero lag, zero share, zero span or zero mean difference is a valid value.

Lag = predictor-rating day minus target-rating day. Positive means after. The competition provides
both directions for train and test, so after-target information is available here; this representation
would require revision for real-time forecasting before those ratings exist. The supplied target DATE
is a predictor, whereas the target RATING is unavailable in test and prohibited as an input.

The calendar origin is 1997-01-01. Month is encoded by sine/cosine with period 12; no extra year/month
aliases are added. Activity shares divide by observed ratings rather than 99. After share is omitted
because it equals 1 - before share - same-day share. Windows include both endpoints and same-day
ratings. The near window, half-life and minimum-side count are fixed design constants, not tuned.

Distance weights are proportional to 2^(-abs(lag)/half_life). Subtracting the minimum row distance
before exponentiation rescales all row weights equally and prevents all-weight underflow; it leaves
the normalized mean and effective size unchanged. The before/after mean gap excludes same-day ratings
and remains NaN unless each side meets the fixed support threshold. No blanket imputation occurs.
"""

NEXT_STEPS = """Step 3 should begin with a timed pilot inside outer-training data, compare the three groups
separately against the original-99 XGBoost control, and promote only justified configurations to full
nested ten-fold evaluation. No full factorial sweep is prescribed. Keep the fixed ten-fold assignments
and CV ID. Their existing identity uses the original train-ratings/target-rating hashes: do not change
that fold identity just because dates are added. Record date/config/source fingerprints separately
as feature-input provenance. Continue to exclude outer validation from tuning and early stopping.

The entry point select_temporal_features preserves original ratings and appends requested groups;
it is intentionally not connected to train.py or features.py yet. A future training integration must
load only training predictors for fitting, retain all required input fingerprints, and keep every
learned imputation/scaling step inside the appropriate training fold. Test has only been checked for
schema/transform compatibility and must not guide parameter, window or feature choices.
"""


def write_report(root, config_path=None):
    """Save target-free feature audit artifacts without adding experiment-ledger rows."""
    plt.switch_backend("Agg")
    root = Path(root)
    path = (
        root / "configs/temporal_features.json"
        if config_path is None
        else Path(config_path)
    )
    config = json.loads(path.read_text())
    analysis = analyze_temporal_inputs(root, config)
    notes = temporal_notes(analysis)
    identity = {
        "input_hashes": analysis["input_hashes"],
        "config": config,
        "feature_source_sha256": file_hash(
            Path(__file__).with_name("temporal_features.py")
        ),
        "report_source_sha256": file_hash(Path(__file__)),
    }
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[
        :12
    ]
    output = root / "outputs/experiments/reports" / f"temporal_design_{digest}"
    output.mkdir(parents=True, exist_ok=True)
    for name in ["definitions", "summary", "contract", "group_summary"]:
        analysis[name].to_csv(output / f"{name}.csv", index=False)
    analysis["features"].to_csv(
        output / "train_temporal_features.csv",
        index=True,
        index_label="source_index",
        float_format="%.17g",
    )
    write_json(
        output / "audit.json",
        {
            "stage": "feature validation only; no model experiment",
            "identity": identity,
            "checks_passed": analysis["checks_passed"],
            "train_context": analysis["context"],
            "environment": environment_info(),
            "training_target_ratings_loaded": False,
            "models_trained": 0,
            "test_use": "schema and transform compatibility only",
        },
    )
    for name, fig in temporal_figures(analysis).items():
        fig.savefig(output / f"{name}.png", dpi=160, bbox_inches="tight")
        plt.close(fig)
    rel = output.relative_to(root).as_posix()
    parts = [
        "# Step 2: Temporal feature design and integrity",
        "Predictor-only feature engineering for Miss Congeniality. No model training, target-rating analysis, RMSE, OOF predictions or submissions are produced in this step.",
        "## Scope and fixed settings",
        "```json\n" + json.dumps(config, indent=2) + "\n```",
        METHODS,
        "## Three candidate groups",
        markdown_table(analysis["group_summary"]),
        "Every later modeling configuration retains the original 99 ratings. New columns total 16; all groups together give 115 columns. No predictive benefit is established.",
        "## Feature dictionary",
        markdown_table(analysis["definitions"]),
        "## Data contract checks",
        markdown_table(analysis["contract"]),
        "Cross-file user identity follows the provider's positional contract. Matching indices, dimensions and missing masks are structural checks, not independent proof of user identity. No row number becomes a feature.",
        "Passed checks:\n"
        + "\n".join("- " + check for check in analysis["checks_passed"]),
        "## Target-free observations from training predictors",
        markdown_table(
            analysis["summary"][
                [
                    "feature",
                    "count",
                    "mean",
                    "std",
                    "min",
                    "50%",
                    "max",
                    "missing_count",
                    "missing_fraction",
                ]
            ]
        ),
        notes["time"],
        f"![Timing](../{rel}/timing_distributions.png)",
        notes["availability"],
        f"![Local rating availability](../{rel}/local_rating_availability.png)",
        notes["weighted"],
        "## Interpretation and limitations",
        notes["hypotheses"],
        "These summaries describe a selected subset of movies. Local means and before/after gaps can change because different movies were rated, even without a change in preferences. The minimum of three ratings per side limits unsupported contrasts but does not guarantee precision. Window and half-life choices are hypotheses; they were not selected using target ratings or test distributions. Cyclic months are an optional representation, not evidence of seasonality.",
        "## Next step and integration contract",
        NEXT_STEPS,
        "## Reproduce",
        "From the repository root:\n```bash\nPYTHONPATH=src .venv/bin/python -m competition.report_temporal\n```",
        f"Artifacts: `{rel}/` (local and Git-ignored). The feature CSV contains training predictors only; its source_index is bookkeeping, not a model input. Definitions, fixed configuration and raw predictor fingerprints are in audit.json. The experiment ledger is unchanged because no model was evaluated.",
        "The executed notebook is [06_Temporal_Feature_Design.ipynb](../notebooks/06_Temporal_Feature_Design.ipynb). Original data and all earlier models, folds and experiment artifacts are preserved.",
    ]
    destination = root / "reports/TEMPORAL_FEATURE_DESIGN.md"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n\n".join(parts) + "\n")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    print(write_report(args.root))


if __name__ == "__main__":
    main()

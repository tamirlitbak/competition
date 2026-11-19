"""Small, row-local temporal representations; no target ratings or learned parameters."""

from pathlib import Path

import numpy as np
import pandas as pd

from competition.data import read_numeric_table, ratings_to_missing, dates_to_missing
from competition.features import MOVIE_COLUMNS
from competition.tracking import file_hash

GROUP_COLUMNS = {
    "calendar": ["time_target_day", "time_target_month_sin", "time_target_month_cos"],
    "activity": [
        "time_history_span_days",
        "time_median_signed_lag_days",
        "time_nearest_abs_lag_days",
        "time_before_share",
        "time_same_day_share",
        "time_near_window_share",
        "time_unique_date_share",
    ],
    "local_ratings": [
        "time_same_day_mean",
        "time_near_window_mean",
        "time_near_window_mean_delta",
        "time_distance_weighted_mean",
        "time_weight_effective_n",
        "time_before_after_mean_gap",
    ],
}


def load_temporal_inputs(root, split="train"):
    """Load three supplied predictor files, preserving the provider's row contract.

    *_y_date is a supplied predictor. *_y_rating is deliberately never read here.
    Test loading is for schema/transform compatibility only, not model selection.
    """
    if split not in ["train", "test"]:
        raise ValueError("Use train or test")
    root = Path(root)
    filenames = [
        f"{split}_ratings_all.txt",
        f"{split}_dates_all.txt",
        f"{split}_y_date.txt",
    ]
    paths = [root / "data/raw" / name for name in filenames]
    tables = [read_numeric_table(path) for path in paths]
    n_rows = 10000 if split == "train" else 2931
    if [table.shape for table in tables] != [(n_rows, 99), (n_rows, 99), (n_rows, 1)]:
        raise ValueError(
            "Supplied predictor dimensions differ from the competition contract"
        )
    ratings, dates, target_dates = tables
    ratings = ratings_to_missing(ratings)
    dates = dates_to_missing(dates)
    ratings.columns = dates.columns = MOVIE_COLUMNS
    target_days = dates_to_missing(target_dates).iloc[:, 0].rename("target_rating_day")
    validate_temporal_inputs(ratings, dates, target_days)
    hashes = {path.name: file_hash(path) for path in paths}
    return ratings, dates, target_days, hashes


def validate_temporal_inputs(ratings, dates, target_days):
    """Check matching positions/missing masks without claiming observable user IDs."""
    if list(ratings.columns) != MOVIE_COLUMNS or list(dates.columns) != MOVIE_COLUMNS:
        raise ValueError("Expected the 99 original movies in the supplied order")
    if (
        ratings.empty
        or not ratings.index.is_unique
        or not ratings.index.equals(dates.index)
        or not ratings.index.equals(target_days.index)
    ):
        raise ValueError(
            "Rating rows, date rows and target-date rows must align uniquely"
        )
    if ratings.shape != dates.shape or not ratings.isna().equals(dates.isna()):
        raise ValueError(
            "Ratings and dates must have identical dimensions and missing masks"
        )
    values = ratings.to_numpy(dtype=float)
    if (
        np.isinf(values).any()
        or not np.isin(values[np.isfinite(values)], [1, 2, 3, 4, 5]).all()
    ):
        raise ValueError(
            "Convert zero rating markers to NaN; observed ratings must be 1–5"
        )
    if ratings.iloc[:, :14].isna().any().any():
        raise ValueError("The first 14 movies must be fully observed")
    days = dates.to_numpy(dtype=float)
    observed = days[np.isfinite(days)]
    reference = target_days.to_numpy(dtype=float)
    if (
        np.isinf(days).any()
        or (observed <= 0).any()
        or not np.equal(observed, np.floor(observed)).all()
    ):
        raise ValueError(
            "Convert zero date markers to NaN; observed offsets must be positive integer days"
        )
    if (
        not np.isfinite(reference).all()
        or (reference <= 0).any()
        or not np.equal(reference, np.floor(reference)).all()
    ):
        raise ValueError(
            "Every supplied target date must be an observed positive integer offset"
        )


def _weighted_summary(ratings, absolute_lags, half_life):
    """Return a distance-weighted mean and effective sample size, stably.

    Subtracting each row's minimum distance rescales all its weights equally.
    Normalized means and effective sizes are unchanged, and a far-away history
    cannot lose every weight to exponential underflow. This is not imputation.
    """
    shifted = absolute_lags.sub(absolute_lags.min(axis=1), axis=0)
    weights = np.exp2(-shifted / half_life).where(ratings.notna())
    total = weights.sum(axis=1)
    mean = (ratings * weights).sum(axis=1) / total
    effective_n = total.pow(2) / weights.pow(2).sum(axis=1)
    return mean, effective_n


def build_temporal_features(ratings, dates, target_days, settings):
    """Compute 16 fixed representations using only each user's provided predictors.

    Positive lag means the other movie was rated AFTER the target day. Both
    directions are provided in this competition, so both are used. No target
    rating, population statistic, test distribution or CV fit is involved.
    """
    validate_temporal_inputs(ratings, dates, target_days)
    window = settings["near_window_days"]
    half_life = settings["weight_half_life_days"]
    minimum = settings["minimum_side_count"]
    if (
        not np.isfinite([window, half_life, minimum]).all()
        or window < 0
        or window != int(window)
        or half_life <= 0
        or minimum < 1
        or minimum != int(minimum)
    ):
        raise ValueError(
            "Use a nonnegative integer window, positive half-life and positive integer side count"
        )
    if settings["date_origin"] != "1997-01-01":
        raise ValueError("The competition date origin is 1997-01-01")
    calendar = pd.to_datetime(target_days, unit="D", origin=settings["date_origin"])
    angle = 2 * np.pi * (calendar.dt.month - 1) / 12
    lag = dates.sub(target_days, axis=0)
    distance = lag.abs()
    observed = ratings.count(axis=1)
    before, same, after = lag.lt(0), lag.eq(0), lag.gt(0)
    near = distance.le(window)
    same_mean = ratings.where(same).mean(axis=1)
    near_mean = ratings.where(near).mean(axis=1)
    weighted_mean, effective_n = _weighted_summary(ratings, distance, half_life)
    supported = before.sum(axis=1).ge(minimum) & after.sum(axis=1).ge(minimum)
    # No mean is fabricated for an empty window or an insufficient before/after side.
    gap = (
        ratings.where(after).mean(axis=1) - ratings.where(before).mean(axis=1)
    ).where(supported)
    features = pd.DataFrame(
        {
            "time_target_day": target_days,
            "time_target_month_sin": np.sin(angle),
            "time_target_month_cos": np.cos(angle),
            "time_history_span_days": dates.max(axis=1) - dates.min(axis=1),
            "time_median_signed_lag_days": lag.median(axis=1),
            "time_nearest_abs_lag_days": distance.min(axis=1),
            "time_before_share": before.sum(axis=1) / observed,
            "time_same_day_share": same.sum(axis=1) / observed,
            "time_near_window_share": near.sum(axis=1) / observed,
            "time_unique_date_share": dates.nunique(axis=1) / observed,
            "time_same_day_mean": same_mean,
            "time_near_window_mean": near_mean,
            "time_near_window_mean_delta": near_mean - ratings.mean(axis=1),
            "time_distance_weighted_mean": weighted_mean,
            "time_weight_effective_n": effective_n,
            "time_before_after_mean_gap": gap,
        },
        index=ratings.index,
    )
    if np.isinf(features.to_numpy(dtype=float)).any():
        raise ValueError("Derived features must never contain infinities")
    return features


def select_temporal_features(ratings, dates, target_days, settings, groups=None):
    """Preserve the original 99 ratings and append only explicitly selected groups.

    This is an integration entry point for Step 3, not an automatic change to the
    existing trainer. Existing rating-only and user-feature experiments are intact.
    """
    groups = settings["groups"] if groups is None else list(groups)
    if (
        not groups
        or len(set(groups)) != len(groups)
        or set(groups) - set(GROUP_COLUMNS)
    ):
        raise ValueError("Choose distinct known temporal groups")
    features = build_temporal_features(ratings, dates, target_days, settings)
    selected = [column for group in groups for column in GROUP_COLUMNS[group]]
    return pd.concat([ratings.copy(), features[selected]], axis=1)


def feature_definitions(settings):
    """Describe every feature, including units and structural missingness."""
    window = settings["near_window_days"]
    half = settings["weight_half_life_days"]
    minimum = settings["minimum_side_count"]
    descriptions = {
        "time_target_day": (
            "days since 1997-01-01",
            "Supplied date of the target rating; allows a calendar trend",
            "None",
        ),
        "time_target_month_sin": (
            "unitless",
            "sin(2*pi*(target month-1)/12); cyclic month representation",
            "None",
        ),
        "time_target_month_cos": (
            "unitless",
            "cos(2*pi*(target month-1)/12); paired with sine",
            "None",
        ),
        "time_history_span_days": (
            "days",
            "Last minus first observed predictor-rating day; activity duration",
            "None; zero is a valid single-day history",
        ),
        "time_median_signed_lag_days": (
            "days",
            "Median predictor day minus target day; positive means after",
            "None",
        ),
        "time_nearest_abs_lag_days": (
            "days",
            "Closest observed predictor rating to the target day in either direction",
            "None; zero means same day",
        ),
        "time_before_share": (
            "proportion",
            "Strictly before-target rating count / observed rating count",
            "None; zero is valid",
        ),
        "time_same_day_share": (
            "proportion",
            "Same-day rating count / observed rating count",
            "None; zero is valid",
        ),
        "time_near_window_share": (
            "proportion",
            f"Rating count within +/-{window} days inclusive / observed rating count",
            "None; zero is valid",
        ),
        "time_unique_date_share": (
            "proportion",
            "Distinct observed rating days / observed rating count; session dispersion",
            "None",
        ),
        "time_same_day_mean": (
            "rating points",
            "Mean of predictor ratings on the target day",
            "No same-day predictor ratings",
        ),
        "time_near_window_mean": (
            "rating points",
            f"Mean of predictor ratings within +/-{window} days inclusive",
            "No ratings in the window",
        ),
        "time_near_window_mean_delta": (
            "rating points",
            "Near-window mean minus all-observed-history mean",
            "No ratings in the window",
        ),
        "time_distance_weighted_mean": (
            "rating points",
            f"Mean with weights proportional to 2^(-abs(lag)/{half}); uses both directions",
            "None",
        ),
        "time_weight_effective_n": (
            "effective rating count",
            "(sum weights)^2 / sum(weights^2); concentration, not an independent-user sample size",
            "None",
        ),
        "time_before_after_mean_gap": (
            "rating points",
            f"After-target mean minus before-target mean; requires >= {minimum} ratings on EACH side; excludes same-day ratings",
            f"Either side has fewer than {minimum} ratings",
        ),
    }
    return pd.DataFrame(
        [
            {
                "group": group,
                "feature": column,
                "units": descriptions[column][0],
                "definition_and_motivation": descriptions[column][1],
                "missing_when": descriptions[column][2],
            }
            for group, columns in GROUP_COLUMNS.items()
            for column in columns
        ]
    )

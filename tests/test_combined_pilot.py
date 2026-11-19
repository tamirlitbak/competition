"""Verify combined row-local features and compatibility guards for reused controls."""

import json
from copy import deepcopy

import numpy as np
import pandas as pd
import pytest

from competition.features import MOVIE_COLUMNS, select_features
from competition.temporal_features import select_temporal_features
from competition.temporal_pilot import validate_comparison_references
from competition.user_features import add_user_features
from competition.tracking import file_hash


def test_combined_features_reuse_exact_definitions_without_mutating_inputs():
    ratings = pd.DataFrame(
        np.full((3, 99), 4.0), columns=MOVIE_COLUMNS, index=[7, 3, 9]
    )
    ratings.iloc[1, 20:] = np.nan
    ratings.iloc[2, :14] = 2.0
    dates = ratings.notna().astype(float).replace(0, np.nan) * 100
    target_days = pd.Series([100.0, 110.0, 200.0], index=ratings.index)
    settings = {
        "near_window_days": 30,
        "weight_half_life_days": 90,
        "minimum_side_count": 3,
        "date_origin": "1997-01-01",
    }
    original = ratings.copy(deep=True)
    result = select_features(
        ratings,
        "temporal_local_ratings_user_a",
        dates=dates,
        target_days=target_days,
        temporal_settings=settings,
    )
    temporal = select_temporal_features(
        ratings, dates, target_days, settings, ["local_ratings"]
    )
    summaries = add_user_features(ratings, "a").iloc[:, 99:]
    assert result.shape == (3, 115) and result.columns.is_unique
    pd.testing.assert_frame_equal(result.iloc[:, :105], temporal)
    pd.testing.assert_frame_equal(result.iloc[:, 105:], summaries)
    pd.testing.assert_frame_equal(ratings, original)
    assert result.time_near_window_mean_delta.iloc[0] == 0
    assert np.isnan(result.time_near_window_mean.iloc[2])
    # A batch calculation must equal independently transforming each user.
    for label in ratings.index:
        single = select_features(
            ratings.loc[[label]],
            "temporal_local_ratings_user_a",
            dates=dates.loc[[label]],
            target_days=target_days.loc[[label]],
            temporal_settings=settings,
        )
        pd.testing.assert_frame_equal(single, result.loc[[label]])


def test_reused_control_requires_identical_partitions_search_and_unchanged_artifacts(
    tmp_path,
):
    folder = tmp_path / "outputs/experiments/reference"
    folder.mkdir(parents=True)
    roles = pd.DataFrame(
        {"row_id": [0, 1], "pilot_role": ["development", "confirmation"]}
    )
    inner = pd.DataFrame({"row_id": [0], "inner_fold": [1]})
    roles.to_csv(folder / "pilot_partitions.csv", index=False)
    inner.to_csv(folder / "inner_folds.csv", index=False)
    config = {
        "cv": {"random_state": 42},
        "temporal_features": {},
        "xgboost_search": {"inner_cv": 3},
        "resolved_candidates": [{"max_depth": 2}],
        "pilot": {
            "isolation_outer_fold": 1,
            "confirmation_fraction": 0.2,
            "random_state": 42,
        },
    }
    (folder / "config.json").write_text(json.dumps(config))
    (folder / "metadata.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "base_cv_id": "fixed",
                "data_hashes": {"ratings": "same"},
            }
        )
    )
    context = {
        "base_cv_id": "fixed",
        "hashes": {"ratings": "same"},
        "roles": roles,
        "inner": inner,
    }
    config["comparison_experiments"] = {"control": "reference"}
    config["comparison_parent_hashes"] = {
        "reference": {p.name: file_hash(p) for p in folder.iterdir()}
    }
    validate_comparison_references(tmp_path, config, context)
    changed = deepcopy(config)
    changed["resolved_candidates"][0]["max_depth"] = 3
    with pytest.raises(ValueError, match="search or feature"):
        validate_comparison_references(tmp_path, changed, context)
    changed_context = dict(context, roles=roles.iloc[::-1].reset_index(drop=True))
    with pytest.raises(AssertionError):
        validate_comparison_references(tmp_path, config, changed_context)
    (folder / "inner_folds.csv").write_text("changed")
    with pytest.raises(ValueError, match="artifact changed"):
        validate_comparison_references(tmp_path, config, context)

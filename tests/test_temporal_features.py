"""Validate temporal arithmetic, missingness, row locality and predictor-only loading."""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from competition.features import MOVIE_COLUMNS
from competition.temporal_features import (
    GROUP_COLUMNS,
    build_temporal_features,
    select_temporal_features,
    load_temporal_inputs,
    _weighted_summary,
)

SETTINGS = {
    "groups": ["calendar", "activity", "local_ratings"],
    "near_window_days": 30,
    "weight_half_life_days": 90,
    "minimum_side_count": 3,
    "date_origin": "1997-01-01",
}


def example_inputs():
    ratings = pd.DataFrame(np.nan, index=[10, 20], columns=MOVIE_COLUMNS)
    dates = ratings.copy()
    ratings.iloc[0, :14] = [1, 2, 3, 4, 5, 5, 4, 3, 2, 1, 2, 3, 4, 5]
    dates.iloc[0, :14] = [
        50,
        70,
        99,
        100,
        100,
        101,
        130,
        131,
        160,
        90,
        110,
        100,
        60,
        140,
    ]
    ratings.iloc[1, :14] = 4
    dates.iloc[1, :14] = 100
    return ratings, dates, pd.Series([100, 100], index=ratings.index)


def test_temporal_definitions_boundaries_and_weight_formula():
    ratings, dates, reference = example_inputs()
    result = build_temporal_features(ratings, dates, reference, SETTINGS)
    assert list(result.columns) == sum(GROUP_COLUMNS.values(), [])
    assert result.loc[10, "time_target_month_sin"] == pytest.approx(1)
    assert result.loc[10, "time_target_month_cos"] == pytest.approx(0, abs=1e-12)
    assert result.loc[10, "time_history_span_days"] == 110
    assert result.loc[10, "time_median_signed_lag_days"] == 0
    assert result.loc[10, "time_nearest_abs_lag_days"] == 0
    assert result.loc[10, "time_before_share"] == pytest.approx(5 / 14)
    assert result.loc[10, "time_same_day_share"] == pytest.approx(3 / 14)
    assert result.loc[10, "time_near_window_share"] == pytest.approx(9 / 14)
    assert result.loc[10, "time_unique_date_share"] == pytest.approx(12 / 14)
    assert result.loc[10, "time_same_day_mean"] == 4
    assert result.loc[10, "time_near_window_mean"] == pytest.approx(29 / 9)
    assert result.loc[10, "time_before_after_mean_gap"] == pytest.approx(3.5 - 2.2)
    values = ratings.iloc[0, :14].to_numpy()
    weights = 2.0 ** (-np.abs(dates.iloc[0, :14].to_numpy() - 100) / 90)
    assert result.loc[10, "time_distance_weighted_mean"] == pytest.approx(
        np.average(values, weights=weights)
    )
    assert result.loc[10, "time_weight_effective_n"] == pytest.approx(
        weights.sum() ** 2 / (weights**2).sum()
    )
    assert result.loc[10, "time_near_window_mean_delta"] == pytest.approx(
        29 / 9 - values.mean()
    )


def test_derived_zero_and_single_day_histories_remain_valid():
    ratings, dates, reference = example_inputs()
    result = build_temporal_features(ratings, dates, reference, SETTINGS)
    assert result.loc[20, "time_history_span_days"] == 0
    assert result.loc[20, "time_same_day_share"] == 1
    assert result.loc[20, "time_unique_date_share"] == pytest.approx(1 / 14)
    assert result.loc[20, "time_near_window_mean_delta"] == 0
    assert result.loc[20, "time_weight_effective_n"] == pytest.approx(14)
    assert np.isnan(result.loc[20, "time_before_after_mean_gap"])
    assert not np.isinf(result.to_numpy()).any()


def test_empty_windows_and_minimum_side_support_preserve_nan():
    ratings, dates, reference = example_inputs()
    reference.loc[20] = 1000
    result = build_temporal_features(ratings, dates, reference, SETTINGS)
    assert (
        result.loc[
            20,
            [
                "time_same_day_mean",
                "time_near_window_mean",
                "time_near_window_mean_delta",
                "time_before_after_mean_gap",
            ],
        ]
        .isna()
        .all()
    )
    assert result.loc[20, "time_before_share"] == 1
    assert result.loc[20, "time_near_window_share"] == 0
    assert result.loc[20, "time_distance_weighted_mean"] == 4
    dates.iloc[0, :14] = [99] * 2 + [101] * 12
    assert np.isnan(
        build_temporal_features(ratings, dates, reference, SETTINGS).loc[
            10, "time_before_after_mean_gap"
        ]
    )
    dates.iloc[0, :14] = [99] * 3 + [101] * 11
    assert np.isfinite(
        build_temporal_features(ratings, dates, reference, SETTINGS).loc[
            10, "time_before_after_mean_gap"
        ]
    )


def test_row_locality_original_preservation_and_explicit_group_selection():
    ratings, dates, reference = example_inputs()
    copies = [ratings.copy(deep=True), dates.copy(deep=True), reference.copy(deep=True)]
    full = build_temporal_features(ratings, dates, reference, SETTINGS)
    order = [1, 0]
    pd.testing.assert_frame_equal(
        build_temporal_features(
            ratings.iloc[order], dates.iloc[order], reference.iloc[order], SETTINGS
        ),
        full.iloc[order],
    )
    pd.testing.assert_frame_equal(
        build_temporal_features(
            ratings.iloc[[0]], dates.iloc[[0]], reference.iloc[[0]], SETTINGS
        ),
        full.iloc[[0]],
    )
    combined = select_temporal_features(ratings, dates, reference, SETTINGS)
    assert combined.shape == (2, 115)
    pd.testing.assert_frame_equal(combined.iloc[:, :99], ratings)
    assert select_temporal_features(
        ratings, dates, reference, SETTINGS, ["calendar"]
    ).shape == (2, 102)
    pd.testing.assert_frame_equal(ratings, copies[0])
    pd.testing.assert_frame_equal(dates, copies[1])
    pd.testing.assert_series_equal(reference, copies[2])
    for groups in [[], ["unknown"], ["calendar", "calendar"]]:
        with pytest.raises(ValueError):
            select_temporal_features(ratings, dates, reference, SETTINGS, groups)


def test_weight_rescaling_prevents_far_history_underflow():
    ratings = pd.DataFrame([[1.0, 3.0, 5.0]])
    far = pd.DataFrame([[1000000.0, 1000001.0, 1000002.0]])
    close = pd.DataFrame([[0.0, 1.0, 2.0]])
    far_mean, far_n = _weighted_summary(ratings, far, 90)
    close_mean, close_n = _weighted_summary(ratings, close, 90)
    np.testing.assert_allclose(far_mean, close_mean)
    np.testing.assert_allclose(far_n, close_n)
    assert np.isfinite(far_mean).all() and far_n.between(1, 3).all()


@pytest.mark.parametrize(
    "problem",
    [
        "row_order",
        "missing_mask",
        "raw_zero_rating",
        "raw_zero_date",
        "missing_target_date",
        "extra_target_column",
        "infinite_day",
        "fractional_day",
    ],
)
def test_rejects_misalignment_invalid_markers_or_forbidden_columns(problem):
    ratings, dates, reference = example_inputs()
    if problem == "row_order":
        dates = dates.iloc[::-1]
    elif problem == "missing_mask":
        dates.iloc[0, 98] = 100
    elif problem == "raw_zero_rating":
        ratings.iloc[0, 0] = 0
    elif problem == "raw_zero_date":
        dates.iloc[0, 0] = 0
    elif problem == "missing_target_date":
        reference.loc[10] = np.nan
    elif problem == "extra_target_column":
        ratings["target_rating"] = 3
    elif problem == "infinite_day":
        dates.iloc[0, 0] = np.inf
    elif problem == "fractional_day":
        dates.iloc[0, 0] = 100.5
    with pytest.raises(ValueError):
        build_temporal_features(ratings, dates, reference, SETTINGS)


@pytest.mark.parametrize(
    "key,value",
    [
        ("near_window_days", -1),
        ("near_window_days", 2.5),
        ("weight_half_life_days", 0),
        ("minimum_side_count", 0),
        ("minimum_side_count", 2.5),
        ("date_origin", "2000-01-01"),
    ],
)
def test_invalid_fixed_settings_are_rejected(key, value):
    ratings, dates, reference = example_inputs()
    with pytest.raises(ValueError):
        build_temporal_features(
            ratings, dates, reference, dict(SETTINGS, **{key: value})
        )


def test_loader_reads_predictors_only_and_converts_markers(monkeypatch, tmp_path):
    import competition.temporal_features as temporal

    raw_ratings = pd.DataFrame(np.full((10000, 99), 4))
    raw_dates = pd.DataFrame(np.full((10000, 99), 100))
    raw_ratings.iloc[:, 98] = 0
    raw_dates.iloc[:, 98] = 0
    sources = {
        "train_ratings_all.txt": raw_ratings,
        "train_dates_all.txt": raw_dates,
        "train_y_date.txt": pd.DataFrame(np.full((10000, 1), 110)),
    }
    accessed = []

    def read_predictor(path):
        accessed.append(path.name)
        assert path.name in sources, "Target ratings must not be read"
        return sources[path.name]

    monkeypatch.setattr(temporal, "read_numeric_table", read_predictor)
    monkeypatch.setattr(temporal, "file_hash", lambda path: "test-fingerprint")
    ratings, dates, reference, hashes = load_temporal_inputs(tmp_path)
    assert accessed == list(sources)
    assert ratings.iloc[:, 98].isna().all() and dates.iloc[:, 98].isna().all()
    assert reference.eq(110).all() and set(hashes) == set(sources)
    assert raw_ratings.iloc[:, 98].eq(0).all()

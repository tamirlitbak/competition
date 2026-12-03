"""Checks for the two calibration designs and user-local star and genre features."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import check_grad

from competition.genre_preference import genre_views, verify_titles
from competition.personal_stars import PersonalStars, star_objective
from competition.rating_calibration import adjustment, fit_adjustment


ROOT = Path(__file__).resolve().parents[1]


def sample():
    rng = np.random.default_rng(15)
    rating = rng.integers(1, 6, (80, 99)).astype(float)
    lag = rng.integers(-5, 6, size=rating.shape).astype(float)
    missing = rng.random(rating.shape) < 0.22
    missing[:, :14] = False
    rating[missing] = lag[missing] = np.nan
    frame = pd.DataFrame(np.column_stack([rating, lag]))
    frame["target_day"] = rng.integers(1400, 3000, len(frame))
    return frame, rng.integers(1, 6, len(frame))


def test_star_gradient_and_normalized_probabilities():
    rng = np.random.default_rng(42)
    target = rng.integers(1, 6, 15)
    args = (rng.normal(size=(15, 8)), rng.normal(size=(15, 3)),
            rng.normal(size=(15, 5)), target, 0.13)
    vector = rng.normal(scale=0.1, size=16)
    assert check_grad(lambda v: star_objective(v, *args)[0],
                      lambda v: star_objective(v, *args)[1], vector) < 1e-5
    frame, target = sample()
    model = PersonalStars(rank=3, landmarks=8).fit(frame.iloc[5:], target[5:])
    probabilities = model.predict_proba(frame.iloc[:5])
    assert np.all(probabilities >= 0)
    np.testing.assert_allclose(probabilities.sum(1), 1)
    np.testing.assert_allclose(model.predict(frame.iloc[[2]]), probabilities[[2]] @ np.arange(1, 6))


def test_genre_anchors_and_single_user_transform():
    config = json.loads((ROOT / "configs/genre_preference.json").read_text())
    anchors = config["models"][0]["parameters"]["genre_anchors"]
    verify_titles(ROOT / "data/raw/movie_titles.txt", anchors)
    with pytest.raises(ValueError, match="titles"):
        verify_titles(ROOT / "data/raw/movie_titles.txt", [{"name": "invalid", "titles": [[1, "Wrong title"]]}])
    frame, _ = sample()
    view = genre_views(frame, anchors)
    assert np.isfinite(view).all()
    np.testing.assert_allclose(view[[4]], genre_views(frame.iloc[[4]], anchors))
    flat = frame.copy()
    flat.iloc[:, :99] = 3
    flat.iloc[:, 99:198] = 0
    # Equal access to identical ratings makes the genre comparison exactly neutral
    # when the two groups also have the same number of anchors.
    identical = [{"name": "romantic_comedy", "titles": [[1, ""], [2, ""]]},
                 {"name": "comparison", "titles": [[3, ""], [4, ""]]}]
    np.testing.assert_array_equal(view, genre_views(frame, json.loads(json.dumps(anchors, sort_keys=True))))
    np.testing.assert_allclose(genre_views(flat, identical)[:, [8, 17, 26]], 0, atol=1e-12)


def test_calendar_accepts_unseen_dates_and_preserves_legacy_calibration():
    frame, target = sample()
    forecast = np.full(len(frame), 3.4)
    legacy = fit_adjustment(frame, forecast, target, 250)
    assert "design" not in legacy
    np.testing.assert_allclose(adjustment(frame, forecast, legacy),
                               adjustment(frame, forecast, {**legacy, "design": "rating_scale"}))
    model = fit_adjustment(frame.iloc[4:], forecast[4:], target[4:], 250, "calendar_coverage")
    new = frame.iloc[:4].copy()
    new.loc[:, "target_day"] = 4001
    predicted = adjustment(new, forecast[:4], json.loads(json.dumps(model)))
    assert np.isfinite(predicted).all()
    np.testing.assert_allclose(predicted[[2]], adjustment(new.iloc[[2]], forecast[[2]], model))


def test_gate_is_convex_and_same_forecast_in_a_batch_or_alone():
    from competition.ensemble_gate import fit_gate, gate_weights, personalized_mix

    frame, target = sample()
    rng = np.random.default_rng(21)
    members = rng.uniform(1, 5, (len(frame), 4))
    base = np.array([0.4, 0.2, 0.4, 0])
    model = fit_gate(frame.iloc[4:], members[4:], base, target[4:], 0.0003)
    weights = gate_weights(np.zeros((4, 6)), base, np.asarray(model["coef"]))
    np.testing.assert_allclose(weights, np.tile(base, (4, 1)))
    output = personalized_mix(frame.iloc[:4], members[:4], base, model)
    assert np.all((output >= members[:4, :3].min(1)) & (output <= members[:4, :3].max(1)))
    np.testing.assert_allclose(output[[2]], personalized_mix(frame.iloc[[2]], members[[2]], base, model))


def test_fixed_boost_preserves_original_115_features():
    from competition.collaborative import pack_inputs
    from competition.features import MOVIE_COLUMNS, select_features
    from competition.fixed_boost import FixedBoost

    config = json.loads((ROOT / "configs/fixed_115_boost.json").read_text())
    params = config["models"][0]["parameters"]
    data, _ = sample()
    r = data.iloc[:, :99].set_axis(MOVIE_COLUMNS, axis=1)
    day = data.target_day
    dates = data.iloc[:, 99:198].set_axis(MOVIE_COLUMNS, axis=1).add(day, axis=0)
    expected = select_features(r, "temporal_local_ratings_user_a", dates=dates, target_days=day,
                               temporal_settings=params["temporal_settings"])
    actual = FixedBoost(**params).features(pack_inputs(r, dates, day))
    pd.testing.assert_frame_equal(actual, expected)
    assert actual.shape == (len(r), 115)

"""Regression checks for held-out proxy features and the post-hoc clipped error bound."""

import numpy as np
import pandas as pd

from competition.proxy_errors import calibration_forecast, oracle_sse, proxy_signals


def test_changing_a_held_out_proxy_star_does_not_change_its_forecast():
    rng = np.random.default_rng(42)
    n = 120
    ratings = rng.integers(1, 6, size=(n, 99)).astype(float)
    days = rng.integers(-50, 51, size=(n, 99))
    X = pd.DataFrame(np.column_stack([ratings, days, np.full(n, 2000)]))
    X.columns = [str(i) for i in range(198)] + ["target_day"]
    y = rng.integers(1, 6, n).astype(float)
    train, held = np.arange(100), np.arange(100, n)
    errors, _ = proxy_signals(X, y, train, held, [49])
    forecast = X.iloc[held, 48].to_numpy() - errors[:, 0]
    X.iloc[held, 48] = 6 - X.iloc[held, 48]
    y[held] = 1
    changed, _ = proxy_signals(X, y, train, held, [49])
    np.testing.assert_allclose(X.iloc[held, 48].to_numpy() - changed[:, 0], forecast, atol=1e-12)


def test_weight_calibration_does_not_see_the_scored_users_label():
    rng = np.random.default_rng(3)
    table = pd.DataFrame(rng.uniform(1, 5, (30, 4)), columns=["a", "b", "cf_attention", "cf_fixed_115_boost"])
    parent = dict(members=["a", "b"], fixed_weights=dict(cf_attention=0.08, xgb_115_nested=0.16), weight_penalty=0.002)
    y = rng.integers(1, 6, 30)
    pred = calibration_forecast(table, y, parent, 42)
    y[0] = 6 - y[0]
    np.testing.assert_equal(pred[0], calibration_forecast(table, y, parent, 42)[0])


def test_clipped_oracle_dominates_dense_grid_including_endpoints():
    base = np.array([1.0, 1.1, 4.9, 5.0, 3.5])
    signal = np.array([-3.0, 2.4, 1.2, -2.0, 0.0])
    target = np.array([1, 2, 5, 4, 3])
    _, sse = oracle_sse(target, base, signal, 1.0)
    grid = np.linspace(-1, 1, 20001)
    losses = np.sum((target - np.clip(base + grid[:, None]*signal, 1, 5))**2, axis=1)
    assert 0 <= losses.min() - sse < 1e-7

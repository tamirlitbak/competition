"""Regressions for masking a query and carrying frozen ensemble predictions forward."""

import numpy as np
import pandas as pd
import pytest
import torch

from competition.energy_cf import ConditionalEnergy
from competition.occasion_kernel import occasion_features
from competition.collaborative import MovieFactors
from competition.proxy_boost import MovieQueries
from competition.session_kernel import TasteGeometry, similarity
from competition.target_factor import JointMovieFactors
from competition.research_ensemble import reuse_calibration
from competition.tracking import file_hash, write_json


def sample(size=72):
    rng = np.random.default_rng(23)
    ratings = rng.integers(1, 6, (size, 99)).astype(float)
    missing = rng.random(ratings.shape) < 0.10
    missing[:, :14] = False
    ratings[missing] = np.nan
    lags = rng.integers(-4, 5, ratings.shape).astype(float)
    lags[missing] = np.nan
    frame = pd.DataFrame(np.column_stack([ratings, lags]))
    frame["target_day"] = rng.integers(1800, 2400, len(frame))
    return frame, rng.integers(1, 6, size)


def test_joint_factors_fold_in_uses_only_one_users_auxiliary_history():
    x, y = sample()
    mf = JointMovieFactors(4, 2, 2, 3).fit(x.iloc[10:], y[10:])
    assert mf.stable.shape == (100, 4)
    base, features = mf.features(x.iloc[:10])
    single, view = mf.features(x.iloc[[5]])
    np.testing.assert_allclose(single, base[[5]], atol=1e-11)
    np.testing.assert_allclose(view, features[[5]], atol=1e-11)
    reverse = JointMovieFactors(4, 2, 2, 3).fit(x.iloc[10:], y[10:][::-1])
    assert not np.allclose(single, reverse.features(x.iloc[[5]])[0])


def test_proxy_query_rating_is_invisible_in_every_feature():
    x, y = sample()
    geometry = MovieQueries().fit(x.iloc[10:], y[10:])
    left = x.iloc[:10].copy()
    right = left.copy()
    right.iloc[:, 3] = 6 - left.iloc[:, 3]
    for a, b in zip(geometry.views(left, 3), geometry.views(right, 3)):
        np.testing.assert_array_equal(a, b)


def test_kernel_features_use_fitting_users_and_give_symmetric_psd_kernel():
    x, y = sample()
    geometry = TasteGeometry().fit(x.iloc[10:], y[10:])
    rows = geometry.transform(x.iloc[:10])
    np.testing.assert_allclose(rows[4], geometry.transform(x.iloc[[4]])[0], atol=1e-6)
    gram = similarity(rows, rows)
    np.testing.assert_allclose(gram, gram.T, atol=1e-6)
    assert np.linalg.eigvalsh(gram).min() > -1e-5


def test_energy_model_hides_one_query_even_when_several_are_scored():
    x, y = sample()
    r = torch.tensor(np.nan_to_num(x.iloc[:, :99], nan=0), dtype=torch.long)
    days = torch.tensor(np.nan_to_num(x.iloc[:, 99:198], nan=0), dtype=torch.float32)
    model = ConditionalEnergy(r[10:], torch.tensor(y[10:]), width=7)
    query = torch.tensor([[3, 99]]).expand(10, -1)
    changed = r[:10].clone()
    changed[:, 3] = 6 - changed[:, 3]
    with torch.no_grad():
        logits = model(r[:10], days[:10], query)
        alone = model(r[:10], days[:10], query[:, :1])
        altered = model(changed, days[:10], query)
    torch.testing.assert_close(logits[:, 0], alone[:, 0])
    torch.testing.assert_close(logits[:, 0], altered[:, 0])


def test_cached_calibration_rejects_wrong_users_or_changed_files(tmp_path):
    folder = tmp_path / "old"
    path = folder / "folds/fold_1/inner_predictions.csv"
    path.parent.mkdir(parents=True)
    path.write_text("row_id,source_row,prior\n4,5,3.1\n7,8,3.8\n")
    original = dict(cv={"n_splits": 10}, calibration_split={"random_state": 711},
                    members=["prior"], comparison_experiments={"prior": "P"})
    write_json(folder / "config.json", original)
    cfg = {**original, "comparison_experiments": {"prior": "P", "incumbent": "old"},
           "reuse_incumbent": {"inner_hashes": {"1": file_hash(path)}}}
    np.testing.assert_allclose(reuse_calibration(tmp_path, cfg, 1, np.array([4, 7]))["prior"], [3.1, 3.8])
    with pytest.raises(AssertionError):
        reuse_calibration(tmp_path, cfg, 1, np.array([7, 4]))
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="Changed"):
        reuse_calibration(tmp_path, cfg, 1, np.array([4, 7]))


def test_occasion_percentile_excludes_self_and_pools_small_groups():
    x, _ = sample()
    factors = MovieFactors(4).fit(x.iloc[5:, :99].to_numpy())
    row = x.iloc[[0]].copy()
    seen = row.iloc[0, :99].notna().to_numpy()
    row.iloc[0, 99:198] = np.where(seen, np.arange(99) + 10., np.nan)
    row.iloc[0, 99:101] = 0
    row.iloc[0, :2] = [5, 1]
    blocks = occasion_features(row, factors, np.ones(99))
    np.testing.assert_allclose(blocks[3][0, :3], [0.1, -0.1, 0])
    assert all(np.isfinite(block).all() for block in blocks)


def test_rating_calibration_preserves_an_already_exact_forecast():
    from competition.rating_calibration import fit_adjustment, adjustment

    frame, y = sample()
    forecast = y.astype(float)
    fitted = fit_adjustment(frame, forecast, y, 1800)
    np.testing.assert_allclose(adjustment(frame, forecast, fitted), 0)

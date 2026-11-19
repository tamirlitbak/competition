import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import KFold

from competition.collaborative import MovieFactors, pack_inputs
from competition.features import MOVIE_COLUMNS
from competition.gaussian_cf import SessionCovariance
from competition.ordinal_cf import rating_scale, expected_stars
from competition.research_ensemble import calibrated_mix, weights_for
from competition.validation import clip_predictions


def sample_frame():
    rng = np.random.default_rng(17)
    raw = rng.integers(1, 6, size=(65, 99)).astype(float)
    raw[:, 14:][rng.uniform(size=(65, 85)) < 0.15] = np.nan
    ratings = pd.DataFrame(raw, columns=MOVIE_COLUMNS)
    dates = pd.DataFrame(
        rng.integers(10, 20, size=raw.shape), columns=MOVIE_COLUMNS
    ).where(ratings.notna())
    return pack_inputs(ratings, dates, pd.Series(np.full(len(raw), 15)))


def test_factor_fold_in_preserves_observations_and_batch_independence():
    frame = sample_frame()
    x = frame.iloc[:, :99].to_numpy()
    f = MovieFactors(6).fit(x[:50])
    filled, score, _ = f.transform(x[50:])
    obs = np.isfinite(x[50:])
    np.testing.assert_array_equal(filled[obs], x[50:][obs])
    np.testing.assert_allclose(f.transform(x[52:53])[1][0], score[2], atol=1e-12)
    assert np.isfinite(filled).all()


def test_same_day_and_missing_dates_remain_distinct():
    x = sample_frame()
    model = SessionCovariance().fit(x.iloc[:50])
    blocks = model.transform(x.iloc[50:53])
    single = model.transform(x.iloc[51:52])
    for (block, _), (one, _) in zip(blocks, single):
        np.testing.assert_allclose(block[1], one[0], atol=1e-12)
    assert (
        x.iloc[:, 99:198].isna().to_numpy().sum()
        == x.iloc[:, :99].isna().to_numpy().sum()
    )
    assert (x.iloc[:, 99:198] == 0).any().any()


def test_ordinal_mean_is_bounded_and_increasing():
    cuts, _ = rating_scale(sample_frame())
    assert (np.diff(cuts, axis=1) > 0).all()
    low = expected_stars(np.full(len(cuts), -0.5), cuts, 0.8)
    high = expected_stars(np.full(len(cuts), 0.5), cuts, 0.8)
    assert ((1 <= low) & (low < high) & (high <= 5)).all()


def test_withheld_auxiliary_answers_do_not_enter_network_context():
    torch = pytest.importorskip("torch")
    from competition.masked_cf import MaskedNetwork, sample_queries, tensors
    from competition.attentive_cf import ConditionalRatings

    ratings, lags = tensors(sample_frame())
    torch.manual_seed(45)
    visible, queries = sample_queries(ratings, 8)
    assert not visible.gather(1, queries[:, 1:]).any()
    assert (ratings.gather(1, queries[:, 1:]) > 0).all()
    alternative = ratings.clone()
    alternative.scatter_(1, queries[:, 1:], 1 + (ratings.gather(1, queries[:, 1:]) % 5))
    for net in [
        MaskedNetwork(torch.ones(100) * 3.5, torch.ones(99) * 0.8, 20),
        ConditionalRatings(ratings, torch.full((len(ratings),), 3.5)),
    ]:
        net.eval()
        with torch.no_grad():
            torch.testing.assert_close(
                net(ratings, lags, visible, queries),
                net(alternative, lags, visible, queries),
            )


def test_nested_weights_are_convex_and_row_aligned():
    y = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    data = pd.DataFrame({"left": y, "right": np.full(5, 3.0), "fixed": np.full(5, 3.0)})
    cfg = dict(members=["left", "right"], fixed_weights={"fixed": 0.2})
    w = weights_for(data[cfg["members"]], y, 0.01)
    assert w[0] > 0.9 and min(w) >= 0
    assert np.isclose(w.sum(), 1)
    expected = 0.8 * (data.left * w[0] + data.right * w[1]) + 0.2 * data.fixed
    np.testing.assert_allclose(calibrated_mix(data, w, cfg), clip_predictions(expected))

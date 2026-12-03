"""Regression tests for hiding both films and keeping pair supervision user-local."""

import numpy as np
import torch

from competition.collaborative import MovieFactors
from competition.pairwise_cf import PreferenceEncoder, UntiedPairs


def example():
    rng = np.random.default_rng(8)
    ratings = rng.integers(1, 6, (64, 99)).astype(float)
    ratings[rng.random(ratings.shape) < 0.08] = np.nan
    learned = MovieFactors(5).fit(ratings[8:])
    r = torch.tensor(np.nan_to_num(ratings[:8]), dtype=torch.long)
    days = torch.tensor(rng.integers(-20, 20, size=r.shape), dtype=torch.float32)
    return PreferenceEncoder(learned), r, days


def test_sampler_draws_untied_observed_pairs_uniformly_per_user():
    ratings = np.array([[1, 3, 3, 0, 5], [0, 4, 4, 0, 4], [1, 0, 5, 0, 1]])
    sampler = UntiedPairs(ratings)
    np.testing.assert_array_equal(sampler.users, [0, 2])
    left, right, label = sampler.draw(np.random.default_rng(11), 12000)
    a, b = ratings[sampler.users[:, None], left], ratings[sampler.users[:, None], right]
    assert (a != b).all() and (a > 0).all() and (b > 0).all()
    np.testing.assert_array_equal(a > b, label)
    # Row 0 has five eligible unordered movie pairs, each with probability 1/5.
    _, counts = np.unique(np.sort(np.stack([left[0], right[0]], axis=1), axis=1), axis=0, return_counts=True)
    np.testing.assert_allclose(counts / 12000, np.full(5, 0.2), atol=0.02)
    assert left.shape == (2, 12000)
    assert np.all(np.abs(label.mean(1) - 0.5) < 0.02)


def test_both_query_ratings_are_hidden_and_swapping_reverses_the_logit():
    encoder, r, days = example()
    users = torch.arange(len(r))[:, None]
    left = torch.tensor([2, 4]).expand(len(r), 2)
    right = torch.tensor([6, 3]).expand(len(r), 2)
    original = encoder.pair_logits(r, days, left, right)
    torch.testing.assert_close(original, -encoder.pair_logits(r, days, right, left))
    for j in range(2):
        for query in (left, right):
            changed = r.clone()
            changed[users, query[:, [j]]] = (changed[users, query[:, [j]]] % 5) + 1
            actual = encoder.pair_logits(changed, days, left, right)
            torch.testing.assert_close(actual[:, j], original[:, j], rtol=0, atol=0)
    for j in range(2):
        alone = encoder.pair_logits(r, days, left[:, [j]], right[:, [j]])
        torch.testing.assert_close(original[:, j], alone[:, 0], atol=2e-6, rtol=1e-5)


def test_target_features_are_row_local_and_each_utility_excludes_its_film():
    encoder, r, days = example()
    with torch.no_grad():
        all_features = encoder.target_features(r, days)
        np.testing.assert_allclose(all_features[1], encoder.target_features(r[1:2], days[1:2])[0],
                                   atol=2e-6, rtol=1e-5)
        changed = r.clone()
        changed[:, 4] = (r[:, 4] % 5) + 1
        position = 2 * encoder.slope.shape[1] + 4
        np.testing.assert_allclose(all_features[:, position], encoder.target_features(changed, days)[:, position],
                                   atol=2e-6, rtol=1e-5)

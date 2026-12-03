"""The auxiliary task must never see the rating, timestamp or availability of its query."""

import pytest

torch = pytest.importorskip("torch")
from competition.observation_cf import TasteEncoder, sample_optional_movies


def test_queries_hide_every_movie_channel():
    frequencies = torch.linspace(0.25, 0.99, 99)
    net = TasteEncoder(torch.full((99,), 3.0), frequencies, 12, 6).eval()
    ratings = torch.full((2, 99), 4.0)
    days = torch.full((2, 99), 20.0)
    queries = torch.tensor([[15, 97], [28, 52]])
    before = net.movie_inputs(ratings, days)
    ratings.scatter_(1, queries, torch.tensor([[0.0, 1.0], [5.0, 0.0]]))
    days.scatter_(1, queries, torch.tensor([[0.0, 950.0], [-500.0, 0.0]]))
    after = net.movie_inputs(ratings, days)
    assert not torch.equal(before, after)
    torch.testing.assert_close(net.context(before, queries), net.context(after, queries), rtol=0, atol=0)


def test_matched_optional_queries_ignore_the_labels():
    def draw():
        return sample_optional_movies(150, 16, torch.Generator().manual_seed(42))
    q = draw()
    assert torch.equal(q, draw())
    assert int(q.min()) >= 14 and int(q.max()) == 98
    assert torch.all(q.sort(dim=1).values.diff(dim=1) > 0)
    assert q.shape == (150, 16)

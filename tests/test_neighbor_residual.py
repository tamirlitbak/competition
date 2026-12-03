import numpy as np

from competition.neighbor_residual import neighbor_signal


def test_only_positive_shared_taste_contributes_and_flat_profiles_have_no_signal():
    query = np.array([[1, 3, 5, np.nan], [3, 3, 3, 3]])
    donors = np.array([[1, 3, 5, np.nan], [5, 3, 1, np.nan]])
    errors = np.array([0.8, -0.4])
    result = neighbor_signal(query, donors, np.full(4, 3.0), errors, 2, 12)
    np.testing.assert_allclose(result, [0.6, 0])
    np.testing.assert_allclose(
        neighbor_signal(query[:1], donors, np.full(4, 3.0), errors + 1, 2, 12),
        result[:1],
    )


def test_sparse_session_groups_shrink_to_the_global_weights():
    import pandas as pd
    from competition.session_blend import group_weights

    scores = pd.DataFrame({"a": [1.0, 1.0, 3.0, 3.0], "b": [3.0, 3.0, 1.0, 1.0]})
    global_w, local_w = group_weights(
        scores, np.ones(4), np.array([0, 0, 1, 1]), 0.002,
        {"upper_bounds": [5, 20], "pooling_users": 500},
    )
    np.testing.assert_allclose(local_w.sum(axis=1), 1)
    np.testing.assert_allclose(local_w[2], global_w)
    assert 0 < local_w[0, 0] - global_w[0] < 2 / 502

"""Deterministic, predictor-only summaries of each user's rating behavior."""

import numpy as np
import pandas as pd

GROUP_DESCRIPTIONS = {
    "a": "Rating location, spread, quantiles, extremes, and common-14 summaries",
    "b": "Observed count, missing count, and missing proportion",
    "c": "Each rating centered on the observed-history and common-14 means",
}


def add_user_features(ratings: pd.DataFrame, groups: str) -> pd.DataFrame:
    """Append selected groups without fitting population statistics or reading a target.

    All operations act within one row. They are safe before CV because no other
    user's predictors or labels enter the calculation. Original NaNs are retained.
    """
    if not groups or groups != "".join(sorted(set(groups))) or set(groups) - set("abc"):
        raise ValueError("Use a nonempty ordered subset of abc")
    if ratings.shape[1] != 99 or ratings.iloc[:, :14].isna().any().any():
        raise ValueError("Expected 99 ratings with the first 14 fully observed")
    values = ratings.to_numpy(dtype=float)
    if (
        np.isinf(values).any()
        or not np.isin(values[np.isfinite(values)], [1, 2, 3, 4, 5]).all()
    ):
        raise ValueError("Convert zero markers to NaN before engineering features")
    count = ratings.count(axis=1)
    history_mean = ratings.mean(axis=1)
    common_mean = ratings.iloc[:, :14].mean(axis=1)
    additions = {}
    if "a" in groups:
        additions.update(
            {
                "user_mean": history_mean,
                "user_median": ratings.median(axis=1),
                "user_std": ratings.std(axis=1, ddof=1),
                "user_q25": ratings.quantile(0.25, axis=1),
                "user_q75": ratings.quantile(0.75, axis=1),
                "user_common14_mean": common_mean,
                "user_common14_std": ratings.iloc[:, :14].std(axis=1, ddof=1),
                # Divide by the number observed, not by 99: missing is not a rating.
                "user_low_share": ratings.le(2).sum(axis=1) / count,
                "user_high_share": ratings.ge(4).sum(axis=1) / count,
                "user_five_share": ratings.eq(5).sum(axis=1) / count,
            }
        )
    if "b" in groups:
        # These three are affine equivalents; retain them for transparent tracking.
        # They represent one underlying quantity, not three independent signals.
        additions.update(
            {
                "user_n_rated": count,
                "user_n_missing": 99 - count,
                "user_missing_proportion": (99 - count) / 99,
            }
        )
    blocks = [ratings, pd.DataFrame(additions, index=ratings.index)]
    if "c" in groups:
        blocks.extend(
            [
                ratings.sub(history_mean, axis=0).add_prefix("relative_history_"),
                ratings.sub(common_mean, axis=0).add_prefix("relative_common14_"),
            ]
        )
    return pd.concat(blocks, axis=1)

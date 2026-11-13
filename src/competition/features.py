"""Select the predefined rating columns; do not learn anything from validation rows."""

import pandas as pd


MOVIE_COLUMNS = [f"movie_{position:02d}" for position in range(1, 100)]


def select_features(ratings: pd.DataFrame, feature_set: str) -> pd.DataFrame:
    """Select by the supplied movie order, never by association with the target."""
    if list(ratings.columns) != MOVIE_COLUMNS:
        raise ValueError("Expected exactly the 99 ordered predictor movie columns")
    if feature_set.startswith("user_"):
        from competition.user_features import add_user_features
        return add_user_features(ratings, feature_set.removeprefix("user_"))
    if feature_set == "first_14":
        selected = ratings.iloc[:, :14].copy()
        if selected.isna().any().any():
            raise ValueError("The mandatory first 14 movies must be complete")
        return selected
    if feature_set in {"all_99", "none"}:
        # DummyRegressor ignores X; passing rows preserves the same user bookkeeping.
        return ratings.copy()
    raise ValueError(f"Unknown feature set: {feature_set}")

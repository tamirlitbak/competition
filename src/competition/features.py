"""Select the predefined rating columns; do not learn anything from validation rows."""

import pandas as pd

MOVIE_COLUMNS = [f"movie_{position:02d}" for position in range(1, 100)]


def select_features(
    ratings: pd.DataFrame,
    feature_set: str,
    *,
    dates=None,
    target_days=None,
    temporal_settings=None,
) -> pd.DataFrame:
    """Select by the supplied movie order, never by association with the target."""
    if list(ratings.columns) != MOVIE_COLUMNS:
        raise ValueError("Expected exactly the 99 ordered predictor movie columns")
    if feature_set.startswith("temporal_"):
        from competition.temporal_features import select_temporal_features

        if dates is None or target_days is None or temporal_settings is None:
            raise ValueError(
                "Temporal selection requires dates, target dates and fixed settings"
            )
        temporal_name, separator, user_groups = feature_set.removeprefix(
            "temporal_"
        ).partition("_user_")
        temporal = select_temporal_features(
            ratings, dates, target_days, temporal_settings, temporal_name.split("+")
        )
        if separator:
            from competition.user_features import add_user_features

            # Preserve original ratings once; append existing row-local user groups.
            user_summaries = add_user_features(ratings, user_groups).iloc[:, 99:]
            return pd.concat([temporal, user_summaries], axis=1)
        return temporal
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

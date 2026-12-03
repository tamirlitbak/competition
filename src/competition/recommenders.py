"""Small adapter connecting collaborative estimators to the existing experiment runner."""

from importlib import import_module

ESTIMATORS = {
    "period_ridge": ("period_features", "PeriodRidge"),
    "tabm": ("period_tabm", "PeriodTabM"),
    "collaborative": ("collaborative", "CollaborativeRegressor"),
    "ordinal_cf": ("ordinal_cf", "OrdinalCF"),
    "masked_cf": ("masked_cf", "MaskedRegressor"),
    "attentive_cf": ("attentive_cf", "AttentiveCF"),
    "transfer_cf": ("transfer_cf", "TransferCF"),
    "observation_cf": ("observation_cf", "ObservationCF"),
    "pairwise_cf": ("pairwise_cf", "PairwisePreferenceBoost"),
    "personal_stars": ("personal_stars", "PersonalStars"),
    "threshold_cf": ("threshold_cf", "ThresholdCF"),
    "fixed_115_boost": ("fixed_boost", "FixedBoost"),
    "genre_preference": ("genre_preference", "GenrePreferenceBoost"),
    "neighbor_boost": ("neighborhood_boost", "NeighborhoodBoost"),
    "multiview_cf": ("multiview_cf", "MultiviewCF"),
    "occasion_kernel": ("occasion_kernel", "OccasionKernel"),
    "session_kernel": ("session_kernel", "SessionKernel"),
    "conditional_energy": ("energy_cf", "EnergyCF"),
    "proxy_boost": ("proxy_boost", "ProxyBoost"),
    "target_factor": ("target_factor", "TargetFactorRegressor"),
    "session_mf": ("session_mf", "SessionMF"),
}

SEARCH_FILES = {
    "period_ridge": "ridge_search.csv",
    "tabm": "epoch_search.csv",
    "observation_cf": "epoch_search.csv",
    "occasion_kernel": "occasion_kernel_search.csv",
    "session_kernel": "session_kernel_search.csv",
    "collaborative": "collaborative_search.csv",
    "ordinal_cf": "ordinal_search.csv",
    "masked_cf": "epoch_search.csv",
    "attentive_cf": "epoch_search.csv",
}


def make_recommender(model):
    module, name = ESTIMATORS[model["type"]]
    estimator = getattr(import_module("competition." + module), name)
    return estimator(**model["parameters"])


def fit_recommender(model, frame, target, config):
    """Return the fitted estimator, selected parameters, search table and inner splits."""
    name = config["model"]["type"]
    if name == "period_ridge":
        from competition.period_features import tune_period_ridge
        return tune_period_ridge(model, frame, target, config)
    if name in {"session_kernel", "occasion_kernel"}:
        import pandas as pd

        model.fit(frame, target)
        scores = pd.DataFrame(model.search_, columns=["penalty", "clipped_rmse"])
        return model, {"alpha": model.penalty_}, scores, [model.inner_split_]
    if name == "collaborative":
        from competition.collaborative import tune_collaborative

        fitted, alpha, table, splits = tune_collaborative(
            model, frame, target, config["inner_cv"], config["alpha_grid"]
        )
        return fitted, {"alpha": alpha}, table, splits
    if name == "ordinal_cf":
        from competition.ordinal_cf import tune_ordinal

        return tune_ordinal(model, frame, target, config)
    if name in {"masked_cf", "attentive_cf", "tabm"} or (name == "observation_cf" and "epoch_grid" in config):
        from competition.masked_cf import tune_masked

        fitted, epochs, table, splits = tune_masked(model, frame, target, config)
        return fitted, {"epochs": epochs}, table, splits
    return model.fit(frame, target), {}, None, []

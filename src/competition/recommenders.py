"""Small adapter connecting collaborative estimators to the existing experiment runner."""

from importlib import import_module

ESTIMATORS = {
    "collaborative": ("collaborative", "CollaborativeRegressor"),
    "ordinal_cf": ("ordinal_cf", "OrdinalCF"),
    "masked_cf": ("masked_cf", "MaskedRegressor"),
    "attentive_cf": ("attentive_cf", "AttentiveCF"),
    "transfer_cf": ("transfer_cf", "TransferCF"),
    "threshold_cf": ("threshold_cf", "ThresholdCF"),
    "neighbor_boost": ("neighborhood_boost", "NeighborhoodBoost"),
    "multiview_cf": ("multiview_cf", "MultiviewCF"),
    "session_mf": ("session_mf", "SessionMF"),
}

SEARCH_FILES = {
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
    if name == "collaborative":
        from competition.collaborative import tune_collaborative

        fitted, alpha, table, splits = tune_collaborative(
            model, frame, target, config["inner_cv"], config["alpha_grid"]
        )
        return fitted, {"alpha": alpha}, table, splits
    if name == "ordinal_cf":
        from competition.ordinal_cf import tune_ordinal

        return tune_ordinal(model, frame, target, config)
    if name in {"masked_cf", "attentive_cf"}:
        from competition.masked_cf import tune_masked

        fitted, epochs, table, splits = tune_masked(model, frame, target, config)
        return fitted, {"epochs": epochs}, table, splits
    return model.fit(frame, target), {}, None, []

"""Expose a fixed XGBoost recipe to the collaborative ensemble's inner fitting loop."""

from sklearn.base import BaseEstimator, RegressorMixin
from xgboost import XGBRegressor

from competition.features import select_features


class FixedBoost(RegressorMixin, BaseEstimator):
    def __init__(self, temporal_settings, tree_parameters):
        self.temporal_settings = temporal_settings
        self.tree_parameters = tree_parameters

    def features(self, frame):
        ratings = frame.iloc[:, :99]
        days = frame["target_day"]
        dates = frame.iloc[:, 99:198].set_axis(ratings.columns, axis=1).add(days, axis=0)
        return select_features(ratings, "temporal_local_ratings_user_a", dates=dates,
                               target_days=days, temporal_settings=self.temporal_settings)

    def fit(self, X, y):
        self.model_ = XGBRegressor(**self.tree_parameters).fit(self.features(X), y)
        return self

    def predict(self, X):
        return self.model_.predict(self.features(X))

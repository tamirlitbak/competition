"""Partially pooled logits for the four ordinal rating thresholds."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit, ndtr
from sklearn.base import BaseEstimator, RegressorMixin

from competition.collaborative import CollaborativeDesign
from competition.ordinal_cf import rating_scale


class ThresholdCF(RegressorMixin, BaseEstimator):
    def __init__(self, common_penalty=0.085, separate_penalty=0.9, seed=42):
        self.common_penalty = common_penalty
        self.separate_penalty = separate_penalty
        self.seed = seed

    def design(self, frame, fit=False):
        features = self.design_.transform(frame, fit=fit)
        cuts, _ = rating_scale(frame)
        # Each user's observed rating habits supply a soft baseline for all four logits.
        offset = 0.65 * logit(1 - ndtr(cuts))
        return np.column_stack([features, cuts]), offset

    def fit(self, X, y):
        self.design_ = CollaborativeDesign(10, True, 384, self.seed)
        features, offset = self.design(X, fit=True)
        binary = (np.asarray(y)[:, None] > np.arange(1, 5)).astype(float)
        n, p = features.shape

        def objective(vector):
            shared = vector[:p]
            specific = vector[p:-4].reshape(p, 4)
            intercept = vector[-4:]
            logits = offset + features @ (shared[:, None] + specific) + intercept
            loss = (np.logaddexp(0, logits) - binary * logits).sum() / n
            loss += 0.5 * (
                self.common_penalty * (shared @ shared)
                + self.separate_penalty * np.sum(specific**2)
            )
            error = (expit(logits) - binary) / n
            grad = features.T @ error
            gradient = np.concatenate(
                [
                    grad.sum(1) + self.common_penalty * shared,
                    (grad + self.separate_penalty * specific).ravel(),
                    error.sum(0),
                ]
            )
            return loss, gradient

        start = np.zeros(p * 5 + 4)
        start[-4:] = logit(np.clip(binary.mean(0), 0.001, 0.999)) - offset.mean(0)
        result = minimize(
            objective,
            start,
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=160, ftol=1e-8, gtol=1e-5),
        )
        if not np.isfinite(result.fun) or (not result.success and result.status != 1):
            raise ValueError(f"Threshold optimization failed: {result.message}")
        self.coef_ = result.x[:p, None] + result.x[p:-4].reshape(p, 4)
        self.intercept_ = result.x[-4:]
        return self

    def predict(self, X):
        features, offset = self.design(X)
        # Summed exceedance probabilities give the continuous expected rating.
        return 1 + expit(offset + features @ self.coef_ + self.intercept_).sum(1)

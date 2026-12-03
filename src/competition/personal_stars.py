"""Predict the five target-star probabilities relative to each user's rating habits."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, ndtri
from sklearn.base import BaseEstimator, RegressorMixin

from competition.collaborative import CollaborativeDesign


STARS = np.arange(1.0, 6.0)
LOCATION = STARS - 3
SHAPE = LOCATION**2 / 2


def personal_features(frame):
    ratings = frame.iloc[:, :99].to_numpy()
    gaps = np.abs(frame.iloc[:, 99:198].to_numpy())
    visible = np.isfinite(ratings)
    # Borrow the user's long-run frequencies when the target occasion is sparse.
    nearby = np.where(visible, np.exp(-gaps / 10), 0)
    counts = np.column_stack([(ratings == k).sum(1) for k in STARS])
    local = np.column_stack([(nearby * (ratings == k)).sum(1) for k in STARS])
    history = (counts + 1) / (counts.sum(1, keepdims=True) + 5)
    occasion = (local + 18 * history) / (local.sum(1, keepdims=True) + 18)

    # Express each observed star as a mid-rank on this person's own scale.
    percentiles = np.cumsum(history, axis=1) - 0.5 * history
    index = np.where(visible, ratings, 1).astype(int) - 1
    personal_rank = np.where(visible, ndtri(np.take_along_axis(percentiles, index, axis=1)), 0)
    spread = np.nanstd(ratings, axis=1)
    shape = np.column_stack([history, occasion, spread, np.log1p(nearby.sum(1)),
                             visible.mean(1), np.nanmean(ratings, axis=1)])
    return 0.75 * np.log(occasion), personal_rank, shape


def star_objective(vector, features, shape, offset, target, penalty):
    p, q = features.shape[1], shape.shape[1]
    location_coef, shape_coef = vector[:p], vector[p:p+q]
    logits = (offset + (features @ location_coef)[:, None] * LOCATION
              + (shape @ shape_coef)[:, None] * SHAPE + vector[p+q:])
    log_prob = logits - logsumexp(logits, axis=1, keepdims=True)
    prob = np.exp(log_prob)
    mean = prob @ STARS
    error = mean - target
    rows, labels = np.arange(len(target)), target.astype(int) - 1
    loss = (-log_prob[rows, labels] + 0.65 * error**2).mean()
    loss += 0.5 * penalty * (location_coef @ location_coef + shape_coef @ shape_coef)
    # The MSE term differentiates the expected star count through the softmax.
    grad = prob * (1 + 1.3 * error[:, None] * (STARS - mean[:, None]))
    grad[rows, labels] -= 1
    grad /= len(target)
    gradient = np.concatenate([features.T @ (grad @ LOCATION) + penalty * location_coef,
                               shape.T @ (grad @ SHAPE) + penalty * shape_coef, grad.sum(0)])
    return loss, gradient


class PersonalStars(RegressorMixin, BaseEstimator):
    def __init__(self, penalty=0.13, landmarks=384, rank=10, seed=42):
        self.penalty = penalty
        self.landmarks = landmarks
        self.rank = rank
        self.seed = seed

    def inputs(self, frame, fit=False):
        offset, ranks, shape = personal_features(frame)
        features = self.design_.transform(frame, fit=fit)
        if fit:
            self.shape_mean_ = shape.mean(0)
            self.shape_scale_ = np.maximum(shape.std(0), 0.12)
        return np.column_stack([features, 0.65 * ranks]), (shape - self.shape_mean_) / self.shape_scale_, offset

    def fit(self, X, y):
        self.design_ = CollaborativeDesign(self.rank, True, self.landmarks, self.seed)
        features, shape, offset = self.inputs(X, fit=True)
        start = np.zeros(features.shape[1] + shape.shape[1] + 5)
        result = minimize(star_objective, start, args=(features, shape, offset, np.asarray(y), self.penalty),
                          jac=True, method="L-BFGS-B", options=dict(maxiter=750, ftol=1e-7, gtol=3e-5))
        if not result.success:
            raise ValueError(f"Personal-star optimization failed: {result.message}")
        p = features.shape[1]
        self.location_, self.shape_, self.intercept_ = result.x[:p], result.x[p:-5], result.x[-5:]
        return self

    def predict_proba(self, X):
        features, shape, offset = self.inputs(X)
        logits = (offset + (features @ self.location_)[:, None] * LOCATION
                  + (shape @ self.shape_)[:, None] * SHAPE + self.intercept_)
        return np.exp(logits - logsumexp(logits, axis=1, keepdims=True))

    def predict(self, X):
        return self.predict_proba(X) @ STARS

"""Shrink a small rating-scale calibration toward the original ensemble forecast."""

import numpy as np


def calendar_coverage(frame):
    """Fixed, smooth calendar terms and mutually exclusive coverage groups."""
    day = frame["target_day"].to_numpy()
    ratings = frame.iloc[:, :99].to_numpy()
    lags = frame.iloc[:, 99:198].to_numpy()
    count = np.isfinite(ratings).sum(1)
    same = (lags == 0).sum(1)
    # Centers are fixed in days from the supplied origin; no evaluation users set the knots.
    centers = np.arange(0, 3601, 120)
    periods = np.exp(-0.5 * ((day[:, None] - centers) / 100)**2)
    phase = 2 * np.pi * day / 365.25
    weekday = np.eye(7)[day.astype(int) % 7]
    coverage = np.eye(7)[np.digitize(count, [41, 51, 61, 71, 81, 91])]
    same_day = np.eye(5)[np.digitize(same, [1, 6, 21, 41])]
    return np.column_stack([periods, np.sin(phase), np.cos(phase), weekday, coverage, same_day])


def predictors(frame, forecast, design="rating_scale"):
    if design == "calendar_coverage":
        return calendar_coverage(frame)
    if design != "rating_scale":
        raise ValueError(f"Unknown calibration design: {design}")
    ratings = frame.iloc[:, :99].to_numpy()
    lags = frame.iloc[:, 99:198].to_numpy()
    center = np.nanmean(ratings, axis=1)
    spread = np.nanstd(ratings, axis=1)
    same = lags == 0
    count = same.sum(1)
    shift = (np.where(same, ratings - center[:, None], 0)).sum(1) / (count + 6)
    deviation = forecast - center
    return np.column_stack([forecast, deviation, deviation * (spread - 1),
                            shift, np.log1p(count), deviation * (np.log1p(count) - 2.5)])


def fit_adjustment(frame, forecast, target, prior_users, design="rating_scale"):
    values = predictors(frame, forecast, design)
    mean = values.mean(0)
    # On their native 0-1 scale rare calendar and coverage groups shrink more.
    scale = np.ones_like(mean) if design == "calendar_coverage" else np.maximum(values.std(0), 0.12)
    x = (values - mean) / scale
    error = np.asarray(target) - forecast
    # The zero-centered coefficient prior favors retaining the unadjusted prediction.
    gram = x.T @ x + prior_users * np.eye(x.shape[1])
    model = dict(mean=mean.tolist(), scale=scale.tolist(),
                coef=np.linalg.solve(gram, x.T @ error).tolist(),
                intercept=float(error.sum() / (len(error) + prior_users)))
    if design != "rating_scale":
        model["design"] = design
    return model


def adjustment(frame, forecast, model):
    x = (predictors(frame, forecast, model.get("design", "rating_scale")) - model["mean"]) / model["scale"]
    return model["intercept"] + x @ model["coef"]

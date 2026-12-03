"""Estimate small user-dependent shifts in an ensemble's convex member weights."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax


def gate_features(frame, members, baseline):
    r = frame.iloc[:, :99].to_numpy()
    lag = frame.iloc[:, 99:198].to_numpy()
    forecast = members @ baseline
    return np.column_stack([np.nanstd(r, axis=1), np.isfinite(r).mean(1),
                            np.log1p((lag == 0).sum(1)), forecast - np.nanmean(r, axis=1),
                            np.abs(forecast - 3.5), members.std(1)])


def gate_weights(x, baseline, coef):
    # Only members with a positive global weight can receive a personalized weight.
    log_prior = np.log(np.maximum(baseline, 1e-300))
    log_prior[baseline == 0] = -np.inf
    return softmax(log_prior + x @ coef, axis=1)


def fit_gate(frame, members, baseline, target, penalty):
    members = np.asarray(members)
    values = gate_features(frame, members, baseline)
    mean, scale = values.mean(0), np.maximum(values.std(0), 0.025)
    x = np.clip((values - mean) / scale, -3, 3)
    shape = (x.shape[1], len(baseline))

    def objective(vector):
        coef = vector.reshape(shape)
        weights = gate_weights(x, baseline, coef)
        prediction = (members * weights).sum(1)
        error = prediction - target
        loss = np.mean(error**2) + penalty * np.sum(coef**2)
        # Increasing a member's log-weight moves the forecast toward that member.
        derivative = weights * (members - prediction[:, None])
        gradient = 2 * (x.T @ (error[:, None] * derivative)) / len(error) + 2 * penalty * coef
        return loss, gradient.ravel()

    result = minimize(objective, np.zeros(np.prod(shape)), method="L-BFGS-B", jac=True,
                      options={"maxiter": 200, "gtol": 1e-8, "ftol": 1e-11})
    if not result.success:
        raise ValueError(f"Ensemble weight optimization failed: {result.message}")
    return dict(mean=mean.tolist(), scale=scale.tolist(), coef=result.x.reshape(shape).tolist())


def personalized_mix(frame, members, baseline, model):
    members = np.asarray(members)
    values = gate_features(frame, members, baseline)
    x = np.clip((values - model["mean"]) / model["scale"], -3, 3)
    weights = gate_weights(x, baseline, np.asarray(model["coef"]))
    return (weights * members).sum(1)

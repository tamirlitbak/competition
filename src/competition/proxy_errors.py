"""Use withheld-film star errors to predict the signed residual of Ensemble 1."""

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from competition.proxy_boost import MovieQueries
from competition.research_ensemble import weights_for
from competition.tracking import file_hash, write_json
from competition.validation import clip_predictions


def proxy_signals(X, y, train, held, positions):
    """Fit each auxiliary ridge on other users. Its own rating is excluded from its predictors."""
    geometry = MovieQueries().fit(X.iloc[train], y[train])
    ratings = X.iloc[:, :99].to_numpy()
    errors = np.full((len(held), len(positions)), np.nan)
    for j, position in enumerate(positions):
        query = position - 1
        donors = train[np.isfinite(ratings[train, query])]
        known = np.isfinite(ratings[held, query])
        geometry.fit_query(X.iloc[donors], ratings[donors, query], query)
        # The supplied proxy date is known. MovieQueries excludes the proxy star column.
        forecast, _ = geometry.transform(X.iloc[held[known]], query)
        errors[known, j] = ratings[held[known], query] - forecast
    if not np.isfinite(errors).any(axis=1).all():
        raise ValueError("Every user must have at least one observed proxy film")
    return errors, np.nanmean(errors, axis=1)


def calibration_forecast(inner, target, parent, seed):
    """Learn weights on other calibration users so each scored user's target stays held out."""
    members = parent["members"]
    fixed = parent["fixed_weights"]
    # Only internal calibration uses the fixed-recipe 115-feature booster.
    forecast = (fixed["cf_attention"] * inner.cf_attention
                + fixed["xgb_115_nested"] * inner.cf_fixed_115_boost).to_numpy(copy=True)
    for tr, va in KFold(5, shuffle=True, random_state=seed).split(inner):
        weights = weights_for(inner.iloc[tr][members], target[tr], parent["weight_penalty"])
        forecast[va] += (1 - sum(fixed.values())) * (inner.iloc[va][members].to_numpy() @ weights)
    return clip_predictions(forecast)


def slope_for(signal, residual, penalty, limit):
    """Shrink toward zero. A symmetric bound allows corrections in either direction."""
    return float(np.clip(signal @ residual / (signal @ signal + penalty), -limit, limit))


def oracle_sse(y, base, signal, limit):
    """Exact lowest clipped SSE on these rows for any bounded slope. Diagnostic only."""
    active = signal != 0
    knots = np.concatenate([(boundary - base[active]) / signal[active] for boundary in (1, 5)])
    knots = np.unique(np.r_[-limit, knots[(knots > -limit) & (knots < limit)], limit])
    candidates = list(knots)
    for left, right in zip(knots[:-1], knots[1:]):
        mid = base + 0.5 * (left + right) * signal
        keep = (mid > 1) & (mid < 5)
        s = signal[keep]
        if s @ s > 0:
            candidates.append(np.clip(s @ (y[keep] - base[keep]) / (s @ s), left, right))
    losses = [np.sum((y - clip_predictions(base + b * signal))**2) for b in candidates]
    i = int(np.argmin(losses))
    return float(candidates[i]), float(losses[i])


def fold_correction(root, cfg, fold, X, y, fit, donors, outer, valid, original, inner, parent, checkpoint):
    settings = cfg["parameters"]
    checkpoint.mkdir(parents=True)
    cache = root / "outputs/experiments" / cfg["comparison_experiments"]["anchor_cache"]
    path = cache / "folds" / f"fold_{fold}" / "inner_predictions.csv"
    if file_hash(path) != cfg["anchor_inner_hashes"][str(fold)]:
        raise ValueError("Anchor calibration cache changed")
    cached = pd.read_csv(path)
    np.testing.assert_array_equal(cached.row_id, donors)
    np.testing.assert_array_equal(cached.source_row, donors + 1)
    np.testing.assert_allclose(inner[parent["members"]], cached[parent["members"]], atol=1e-12, rtol=0)
    if np.intersect1d(fit, donors).size or np.intersect1d(outer, valid).size:
        raise ValueError("Calibration and evaluation users must stay held out")
    fit_errors, fit_signal = proxy_signals(X, y, fit, donors, settings["positions"])
    valid_errors, valid_signal = proxy_signals(X, y, outer, valid, settings["positions"])
    base_internal = calibration_forecast(cached, y[donors], parent, settings["weight_seed"])
    slope = slope_for(fit_signal, y[donors] - base_internal, settings["penalty"], settings["max_abs_slope"])
    for name, rows, base, errors, signal in [
        ("calibration.csv", donors, base_internal, fit_errors, fit_signal),
        ("heldout.csv", valid, original, valid_errors, valid_signal),
    ]:
        frame = pd.DataFrame(dict(row_id=rows, source_row=rows+1, baseline=base, signal=signal))
        for j, pos in enumerate(settings["positions"]):
            frame[f"error_{pos}"] = errors[:, j]
        frame.to_csv(checkpoint / name, index=False, float_format="%.17g")
    write_json(checkpoint / "coefficient.json", dict(slope=slope, n_calibration=len(donors)))
    write_json(checkpoint / "complete.json", {name: file_hash(checkpoint / name)
               for name in ("calibration.csv", "heldout.csv", "coefficient.json")})
    return slope * valid_signal

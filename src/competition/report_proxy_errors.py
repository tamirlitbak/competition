"""Rebuild the matched three-film correction report and its post-hoc limits from saved OOF rows."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import ShuffleSplit

from competition.blending import validate_pair
from competition.proxy_errors import oracle_sse, slope_for
from competition.report_pairwise import paired_gain
from competition.research_ensemble import read_json
from competition.tracking import file_hash
from competition.validation import clip_predictions, make_fold_assignments, rmse


def generate(root):
    ids = read_json(root / "reports/proxy_errors_round.json")
    out = root / "outputs/experiments"
    folder = out / ids["candidate"]
    cfg = read_json(folder / "config.json")
    settings = cfg["parameters"]
    parent = out / cfg["comparison_experiments"]["ensemble"]
    old = pd.read_csv(parent / "oof_predictions.csv")
    new = pd.read_csv(folder / "oof_predictions.csv")
    y = np.loadtxt(root / "data/raw/train_y_rating.txt")
    assignments = make_fold_assignments(len(y), cfg["cv"])
    validate_pair(old, new, assignments, y)
    replay = out / ids["verified_replay"]
    assert read_json(replay / "metadata.json")["reproduction_of"] == ids["candidate"]
    reproduced = pd.read_csv(replay / "oof_predictions.csv")
    validate_pair(new, reproduced, assignments, y)
    np.testing.assert_allclose(new.prediction, reproduced.prediction, atol=1e-12, rtol=0)
    ledger = pd.read_csv(out / "experiment_log.csv").set_index("experiment_id")
    assert ledger.index.is_unique
    for run in (parent, folder):
        meta = read_json(run / "metadata.json")
        assert meta["status"] == "complete" and meta["config_hash"] == file_hash(run / "config.json")
        assert meta["cv_id"] == ledger.loc[ids["candidate"], "cv_id"]
        for name, digest in meta["data_hashes"].items():
            assert file_hash(root / "data/raw" / name) == digest
    titles_path = root / "data/raw/movie_titles.txt"
    assert file_hash(titles_path) == cfg["titles_sha256"]
    titles = titles_path.read_text(encoding="latin-1").splitlines()
    positions = settings["positions"]
    assert [titles[k-1].split(",", 1)[1] for k in positions] == settings["titles"]
    error_cols = [f"error_{k}" for k in positions]
    base, pred = old.prediction.to_numpy(), new.prediction.to_numpy()
    gain, low, high = paired_gain(y, base, pred)
    np.testing.assert_allclose(rmse(y, pred), ledger.loc[ids["candidate"], "overall_oof_rmse"], rtol=0, atol=1e-12)
    folds = assignments.fold.to_numpy()
    signals, errors = np.empty(len(y)), np.empty((len(y), len(positions)))
    limit = settings["max_abs_slope"]
    fold_sse, wins, fold_rows = 0.0, 0, []
    parent_cfg = read_json(parent / "config.json")
    for f in range(1, 11):
        cp = folder / "folds" / f"fold_{f}"
        for name, digest in read_json(cp / "complete.json").items():
            assert file_hash(cp / name) == digest
        cal = pd.read_csv(cp / "calibration.csv")
        val = pd.read_csv(cp / "heldout.csv")
        outer, held = np.flatnonzero(folds != f), np.flatnonzero(folds == f)
        _, donor = next(ShuffleSplit(**parent_cfg["calibration_split"]).split(outer))
        np.testing.assert_array_equal(cal.row_id, outer[donor])
        np.testing.assert_array_equal(val.row_id, held)
        for frame in (cal, val):
            np.testing.assert_array_equal(frame.source_row, frame.row_id + 1)
            np.testing.assert_allclose(frame.signal, np.nanmean(frame[error_cols], axis=1), atol=1e-12, rtol=0)
        b = slope_for(cal.signal.to_numpy(), y[cal.row_id] - cal.baseline.to_numpy(), settings["penalty"], limit)
        np.testing.assert_allclose(b, read_json(cp / "coefficient.json")["slope"], atol=1e-12, rtol=0)
        np.testing.assert_allclose(val.baseline, base[held], atol=1e-12, rtol=0)
        np.testing.assert_allclose(clip_predictions(base[held] + b*val.signal.to_numpy()), pred[held], atol=1e-12, rtol=0)
        signals[held], errors[held] = val.signal, val[error_cols]
        _, sse = oracle_sse(y[held], base[held], signals[held], limit)
        fold_sse += sse
        before, after = rmse(y[held], base[held]), rmse(y[held], pred[held])
        wins += int(after < before)
        fold_rows.append(f"| {f} | {b:+.4f} | {before:.6f} | {after:.6f} | {before-after:+.6f} |")
    one_b, one_sse = oracle_sse(y, base, signals, limit)
    best_shared = rmse(y, base) - np.sqrt(one_sse/len(y))
    best_separate = rmse(y, base) - np.sqrt(fold_sse/len(y))
    later = folds >= 5
    later_gain = rmse(y[later], base[later]) - rmse(y[later], pred[later])
    official = next(x["test_rmse"] for x in read_json(root / "reports/submission_scores.json")
                    if x["experiment_id"] == parent.name)
    rows = ["# Do personal proxy-film errors help Ensemble 1?", "",
            f"Ensemble 1 remains the best official submission at **{official:.5f}**. "
            "The signed gain below is incumbent RMSE minus corrected RMSE.", "",
            "| Matched OOF result | Ensemble 1 | Corrected | Gain | Wins |",
            "| --- | ---: | ---: | ---: | ---: |",
            f"| All 10,000 users | {rmse(y, base):.6f} | {rmse(y, pred):.6f} | {gain:+.6f} | {wins}/10 |",
            f"| Folds 5–10 | {rmse(y[later],base[later]):.6f} | {rmse(y[later],pred[later]):.6f} | {later_gain:+.6f} | "
            f"{sum(rmse(y[folds==f],pred[folds==f]) < rmse(y[folds==f],base[folds==f]) for f in range(5,11))}/6 |", "",
            f"The approximate paired 95% interval for the pooled gain is [{low:+.6f}, {high:+.6f}]. "
            "It conditions on the predictions and omits uncertainty from repeated research on these users. "
            "The point estimate misses the practical rule of a gain of 0.0003, wins in at least six folds and a positive follow-up gain. Keep Ensemble 1.", "",
            "## How the correction was learned", "",
            "Three titles were fixed from the historical EDA. Each movie is predicted by the existing query-specific ridge using "
            "the other 98 movie columns and dates, including proximity to the supplied proxy date. The masked movie's rating "
            "is used only to form the auxiliary response and, after prediction, the observed minus predicted star error. "
            "The signal is the unweighted mean across a user's available proxy errors. Sweet Home Alabama is complete.", "",
            f"Inside each outer split, 6,750 users fit the auxiliary regressions and 2,250 separate users calibrate one slope, "
            f"shrunk toward zero with penalty {settings['penalty']} and constrained to ±{limit:.2f}. No intercept is added. "
            "The auxiliary regressions are refitted on all 9,000 outer training users before scoring the 1,000 outer validation users.", "",
            "The internal reference uses the original five adjustable member recipes plus the original attention model. "
            "The cached fixed-recipe XGBoost on the same 115 features fills its 16% slot on calibration users. "
            "Adaptive weights are estimated on the other four fifths of the calibration group for each fifth scored. "
            "This approximation avoids redoing the historical nested XGBoost search. All final corrections are added to the "
            "actual archived seven-member Ensemble 1 forecast, clipped to [1,5], and compared user by user.", "",
            "| Auxiliary film | Users with rating | Proxy-star RMSE | Correlation of surprise with signed E1 residual |",
            "| --- | ---: | ---: | ---: |"]
    for j, title in enumerate(settings["titles"]):
        seen = np.isfinite(errors[:, j])
        correlation = np.corrcoef(errors[seen,j], (y-base)[seen])[0,1]
        rows.append(f"| {title} | {seen.sum():,} | {np.sqrt(np.mean(errors[seen,j]**2)):.4f} | {correlation:+.4f} |")
    rows += ["", "## Size of the remaining signal", "",
             f"Even choosing the common slope after observing all 10,000 true target ratings gave {one_b:+.5f} and a gain "
             f"of {best_shared:.6f}. Letting each outer fold pick its own slope after observing its answers gave an optimistic "
             f"gain of {best_separate:.6f}. These are in-sample optima for this fixed signal. Neither is a deployable validation score "
             "or a bound on the hidden-test result. The calculation minimizes the exact squared error between consecutive clipping breakpoints.", "",
             "| Outer fold | Learned slope | Ensemble 1 RMSE | Corrected RMSE | Gain |", "| ---: | ---: | ---: | ---: | ---: |", *fold_rows, "",
             "## Reproduction", "", "The original-order OOF file, individual film errors, calibration samples and coefficients "
             "are saved under the experiment ID. The archived-code replay reproduced all 10,000 forecasts.", "",
             "[Configuration](../configs/proxy_errors.json) · [Pinned experiment IDs](proxy_errors_round.json)", "",
             "```bash", f"PYTHONPATH=src .venv/bin/python -m competition.train --reproduce {ids['candidate']}",
             "PYTHONPATH=src .venv/bin/python -m competition.report_proxy_errors", "```", ""]
    return "\n".join(rows)


if __name__ == "__main__":
    root = Path.cwd()
    (root / "reports/PROXY_ERROR_RESULTS.md").write_text(generate(root))

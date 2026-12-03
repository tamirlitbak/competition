"""Regenerate the shared-error round report from row-aligned, frozen OOF predictions."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import ShuffleSplit

from competition.collaborative import pack_inputs

from competition.blending import validate_pair
from competition.temporal_features import load_temporal_inputs
from competition.tracking import file_hash
from competition.validation import make_fold_assignments, rmse


def verify_nested(out, folder, features, folds, saved):
    """Reconstruct every held-out prediction and check the inner calibration row IDs."""
    from competition.ensemble_gate import personalized_mix
    from competition.rating_calibration import adjustment

    cfg = json.loads((folder / "config.json").read_text())
    weights = pd.read_csv(folder / "weights.csv").set_index("fold")
    keys = cfg["members"]
    parent = {}
    for key in [*keys, *cfg["fixed_weights"]]:
        eid = cfg["comparison_experiments"][key]
        path = out / eid / "oof_predictions.csv"
        assert file_hash(path) == cfg["parent_hashes"][key]["oof_predictions.csv"]
        parent[key] = pd.read_csv(path).prediction
    matrix = pd.DataFrame(parent)
    for fold in range(1, 11):
        train = np.flatnonzero(folds.fold != fold)
        valid = np.flatnonzero(folds.fold == fold)
        _, inner = next(ShuffleSplit(**cfg["calibration_split"]).split(train))
        internal = pd.read_csv(folder / f"folds/fold_{fold}/inner_predictions.csv")
        np.testing.assert_array_equal(internal.row_id, train[inner])
        np.testing.assert_array_equal(internal.source_row, train[inner] + 1)
        assert len(internal) == 2250 and not np.intersect1d(valid, internal.row_id).size
        values = matrix.iloc[valid][keys].to_numpy()
        w = weights.loc[fold, keys].to_numpy()
        assert np.all(w >= 0)
        np.testing.assert_allclose(w.sum(), 1, atol=1e-10)
        free = values @ w
        if "rating_calibration" in cfg:
            fit = json.loads((folder / "rating_calibration.json").read_text())[str(fold)]
            free += adjustment(features.iloc[valid], free, fit)
        if "weight_gate" in cfg:
            fit = json.loads((folder / "weight_gate.json").read_text())[str(fold)]
            free = personalized_mix(features.iloc[valid], values, w, fit)
        final = (1 - sum(cfg["fixed_weights"].values())) * free
        for name, share in cfg["fixed_weights"].items():
            final += share * matrix.iloc[valid][name].to_numpy()
        np.testing.assert_allclose(np.clip(final, 1, 5), saved.prediction.iloc[valid], atol=2e-12, rtol=0)


def build_report(root):
    out = root / "outputs/experiments"
    index = json.loads((root / "reports/shared_error_round.json").read_text())
    official = json.loads((root / "reports/submission_scores.json").read_text())
    ids = index["runs"]
    ratings, dates, days, _ = load_temporal_inputs(root)
    features = pack_inputs(ratings, dates, days)
    target = np.loadtxt(root / "data/raw/train_y_rating.txt")
    folds = make_fold_assignments(len(target), dict(n_splits=10, shuffle=True, random_state=42))
    first = folds.fold.isin(index["discovery_folds"])
    follow = folds.fold.isin(index["followup_folds"])
    assert (first ^ follow).all() and follow.sum() == 6000
    ledger = pd.read_csv(out / "experiment_log.csv").set_index("experiment_id")
    assert ledger.index.is_unique
    frames = {name: pd.read_csv(out / eid / "oof_predictions.csv") for name, eid in ids.items()}
    ref = frames[index["reference"]]
    scores = {}
    fold_scores = {}
    for name, frame in frames.items():
        validate_pair(ref, frame, folds, target)
        np.testing.assert_array_equal(frame.n_missing, ratings.isna().sum(axis=1))
        folder = out / ids[name]
        meta = json.loads((folder / "metadata.json").read_text())
        assert meta["status"] == "complete" and file_hash(folder / "config.json") == meta["config_hash"]
        for filename, digest in meta["data_hashes"].items():
            assert file_hash(root / "data/raw" / filename) == digest
        if name not in {'Ensemble 1', 'Ensemble 2'} and meta['model']['type'] == 'nested_blend':
            verify_nested(out, folder, features, folds, frame)
        pred = frame.prediction.to_numpy()
        scores[name] = [rmse(target, pred), rmse(target[first], pred[first]), rmse(target[follow], pred[follow])]
        by_fold = np.array([rmse(target[folds.fold == f], pred[folds.fold == f]) for f in range(1, 11)])
        fold_scores[name] = by_fold
        np.testing.assert_allclose(by_fold, pd.read_csv(folder / "fold_metrics.csv").sort_values("fold").rmse)
        np.testing.assert_allclose(scores[name][0], ledger.loc[ids[name], "overall_oof_rmse"], atol=1e-12, rtol=0)

    ref_name = index["reference"]
    ref_all, _, ref_follow = scores[ref_name]
    def wins(name):
        return fold_scores[name] < fold_scores[ref_name]
    candidates = list(ids)[2:]
    eligible = [n for n in candidates if scores[n][0] < ref_all and scores[n][2] < ref_follow and wins(n)[4:].sum() >= 4]
    best = min(eligible, key=lambda n: scores[n][0]) if eligible else None
    closest = min(candidates, key=lambda n: scores[n][0])
    best_official = min((r for r in official if r["experiment_id"] in ids.values() and r["test_rmse"] is not None),
                        key=lambda r: r["test_rmse"])

    lines = ["# Shared errors, genre preferences and personalized ensemble weights", "",
             f"The lowest new pooled OOF RMSE was **{scores[closest][0]:.6f}** ({closest}). "
             f"Ensemble 2 scored **{ref_all:.6f}** on the same 10,000 people. "
             f"The best official score at this round was **{best_official['test_rmse']:.5f}**.",
             "", (f"**Local submission candidate:** {best}." if best else
                  "**Decision:** retain the two scored files. No challenger passed the promotion rule."), "",
             "## Matched 10-fold evaluation", "",
             "| Method | All users | Folds 1–4 | Folds 5–10 | Gain vs E2 | Folds won | Follow-up folds won |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for name, (pooled, discovery, followup) in scores.items():
        gain = ref_all - pooled
        visible_wins = fold_scores[ref_name] - fold_scores[name] > 0.0000005
        counts = ("—", "—") if name == ref_name else (f"{visible_wins.sum()}/10", f"{visible_wins[4:].sum()}/6")
        lines.append(f"| {name} | {pooled:.6f} | {discovery:.6f} | {followup:.6f} | {gain:+.6f} | {counts[0]} | {counts[1]} |")

    # Observation-level paired uncertainty is conditional on the stored forecasts.
    e_ref = target - ref.prediction.to_numpy()
    e_other = target - frames[closest].prediction.to_numpy()
    influence = (e_ref**2 - ref_all**2) / (2 * ref_all) - (e_other**2 - scores[closest][0]**2) / (2 * scores[closest][0])
    delta = ref_all - scores[closest][0]
    margin = 1.96 * influence.std(ddof=1) / np.sqrt(len(target))
    lines += ["", "Positive gain means lower RMSE. The displayed win counts treat differences below half a millionth as ties "
              "to avoid counting optimizer noise when the new member receives zero weight. The promotion rule required a gain on all users, "
              "a gain on folds 5–10, and wins in at least four of those six folds. "
              "Folds 1–4 informed the shared-error diagnosis. Folds 5–10 are a follow-up view of historical cross-validation "
              "with overlapping training sets. Previous research used all ten folds.",
              "", f"For {closest}, the descriptive paired 95% interval for the OOF gain is "
              f"[{delta-margin:+.6f}, {delta+margin:+.6f}]. It treats predictions as fixed and excludes "
              "uncertainty from refitting, model selection and the hidden test sample.",
              "", "## What the two official ensembles missed", ""]
    e1 = target - frames["Ensemble 1"].prediction.to_numpy()
    agreement = np.mean((e_ref[first] * e1[first]) > 0)
    corr = np.corrcoef(e_ref[first], e1[first])[0, 1]
    lines += [f"On the 4,000 discovery users, the signed residuals had correlation {corr:.5f} and the same "
              f"sign for {agreement:.2%} of users. A positive residual means that the model underestimated the rating.",
              "", "| Discovery group | Users | Mean target minus Ensemble 2 | Ensemble 2 RMSE |", "| --- | ---: | ---: | ---: |"]
    spread, count = ratings.std(axis=1), ratings.count(axis=1)
    for meaning, group in [("Rating SD above 0.5 through 0.7", (spread > 0.5) & (spread <= 0.7)),
                            ("Rating SD above 1.3", spread > 1.3), ("51–60 rated films", count.between(51, 60)),
                            ("81–99 rated films", count >= 81)]:
        chosen = first & group
        errors = e_ref[chosen]
        lines.append(f"| {meaning} | {chosen.sum()} | {errors.mean():+.4f} | {np.sqrt(np.mean(errors**2)):.4f} |")
    ctrl = json.loads((out / index["matched_genre_control"] / "metrics.json").read_text())["overall_oof_rmse"]
    weights = pd.read_csv(out / ids["Nested genre ensemble"] / "weights.csv").cf_genre_preference * 0.76
    free = pd.read_csv(out / ids["All weights learned"] / "weights.csv")
    controlled_gain = scores["Matched fixed shares"][0] - scores["All weights learned"][0]
    lines += ["", "Rating dispersion identified harder users. The two dispersion groups had little directional bias. "
              "A group with a large error variance can still have an accurately estimated conditional mean.",
              "", "## Methods and interpretation", "",
              "- **Personal stars.** Positive, smoothed frequencies of the user's five star values form a prior. "
              "Ratings near the target day borrow strength from the user's overall distribution. A multinomial model "
              "tilts the level and spread with collaborative, temporal and within-user rank features. L-BFGS fits a "
              "regularized combination of log loss and squared error. The forecast is the expected star value. "
              "The first optimizer hit its iteration limit before producing a complete run. The completed run used a longer iteration budget.",
              "- **Calendar and coverage.** A ridge correction estimated short calendar trends, annual seasonality, weekday, "
              "rating count and same-day count effects on the internally held-out errors of Ensemble 2's adjustable component. "
              "The prior strength was 250 users. Applying the same correction to held-out outer users increased pooled error.",
              "- **Genre preferences.** Nine fixed, hand-labeled groups use the supplied titles under the instructor's specific "
              "genre permission. The configuration lists each title and its one-based column. Unassigned movies remain in "
              "the original 99 predictors. Within each group the model compares star frequencies over the entire history, "
              "on the target day and within a smooth 30-day window. It also estimates how often a romantic comedy outranks "
              "a comparison genre, with half credit for ties. Four personal pseudo-ratings stabilize small groups. "
              f"Adding these views to the same residual CatBoost changed its OOF RMSE from {ctrl:.6f} to "
              f"{scores['Genre CatBoost'][0]:.6f}. This comparison isolates the new views within that pipeline.",
              f"- **Nested genre ensemble.** The existing 16% XGBoost and 8% attention shares stayed fixed. The new genre "
              f"member competed for the other 76% using the original convex weight procedure. Its effective weight "
              f"ranged from {weights.min():.1%} to {weights.max():.1%} across folds (mean {weights.mean():.1%}). "
              "The fixed 20% mixture provides a second, prespecified comparison.",
              "- **Personalized ensemble weights.** A softmax adjusts the original eight free member weights as a function "
              "of personal spread, coverage, same-day count, relative and extreme forecasts and member disagreement. "
              "The two anchor shares stay fixed. Coefficients shrink toward constant weights. For the calendar, nested genre "
              "and personalized ensembles, each fold uses 2,250 internal calibration users disjoint from its 1,000 outer "
              "evaluation users. Unchanged member forecasts were reused by fingerprint.",
              "- **Relaxing the two historical anchor shares.** A fixed 800-tree, depth-two XGBoost used the original "
              "115 features. Its recipe was set before any of its scores were inspected. The matched control kept the old "
              "16% and 8% shares with the new booster. The joint ensemble estimated all ten nonnegative weights on "
              "2,250 calibration users per fold. The attention model selected its epochs strictly inside the 6,750 fitting users. "
              f"Joint weighting changed RMSE by {-controlled_gain:+.6f} relative to this matched control. "
              f"Across folds, the mean learned shares were {free.cf_fixed_115_boost.mean():.1%} for XGBoost and "
              f"{free.cf_attention.mean():.1%} for attention. The old and new XGBoost recipes also differ when comparing directly with Ensemble 2.", "",
              "## Reproduction and artifacts", "",
              "The [round index](shared_error_round.json) names the completed experiments, the reference booster and the two "
              "implementation checks. Every scored run has an entry in the central ledger and 10,000 original-order OOF predictions. "
              "The two complete genre runs produced byte-identical OOF files. The final configuration explicitly orders genre groups "
              "so JSON serialization preserves the training feature order. Model selection used training users only. "
              "The report verifies exact inner row assignments and reconstructs all outer forecasts for each new nested ensemble "
              "from parent predictions, stored weights and any calibration coefficients.", "",
              "[Personal-star settings](../configs/personal_stars.json) · [Genre anchors by supplied title](../configs/genre_preference.json) · "
              "[Joint weight settings](../configs/all_weights_learned.json) · [Experiment ledger](../outputs/experiments/experiment_log.csv)", "",
              "```sh", "PYTHONPATH=src .venv/bin/python -m competition.train --reproduce EXPERIMENT_ID",
              "PYTHONPATH=src .venv/bin/python -m competition.report_shared_errors", "```", ""]
    if best:
        lines.append(f"[Local prediction file](../outputs/submissions/{ids[best]}/predictions.txt)")
    else:
        pairs = (count * (count - 1) // 2).sum()
        for star in range(1, 6):
            at_level = ratings.eq(star).sum(axis=1)
            pairs -= (at_level * (at_level - 1) // 2).sum()
        lines.extend(["", "## Next research question", ""])
        lines.append(f"The supplied training histories contain {pairs:,} pairs of auxiliary films rated differently "
                     "by the same person. One next experiment is to pretrain a preference model to order two held-out "
                     "films from the rest of that user's history and then calibrate its target star expectation inside "
                     "training. The existing proxy model predicts absolute ratings for a few related films. "
                     "Sample a fixed number of pairs per user and keep every pair from a held-out user out of training. "
                     "Pairs that share users or movies are dependent. This is an untested hypothesis.")
    assert file_hash(out / ids["Genre CatBoost"] / "oof_predictions.csv") == file_hash(out / index["genre_order_verification"] / "oof_predictions.csv")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    root = Path.cwd()
    (root / "reports/SHARED_ERROR_RESULTS.md").write_text(build_report(root))

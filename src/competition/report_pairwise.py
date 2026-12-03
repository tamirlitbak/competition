"""Verify the frozen preference experiments and generate the research report without fitting."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from competition.blending import validate_pair
from competition.collaborative import pack_inputs
from competition.pairwise_cf import UntiedPairs
from competition.report_shared_errors import verify_nested
from competition.temporal_features import load_temporal_inputs
from competition.tracking import file_hash
from competition.validation import make_fold_assignments, rmse


def read(path):
    return json.loads(path.read_text())


def paired_gain(target, baseline, candidate):
    """Approximate interval conditional on the two sets of predictions, paired by user."""
    a, b = target - baseline, target - candidate
    before, after = np.sqrt(np.mean(a**2)), np.sqrt(np.mean(b**2))
    influence = (a**2 - before**2) / (2 * before) - (b**2 - after**2) / (2 * after)
    gain = before - after
    width = 1.96 * np.std(influence, ddof=1) / np.sqrt(len(target))
    return gain, gain - width, gain + width


def generate(root):
    index = read(root / "reports/pairwise_round.json")
    runs = index["runs"]
    out = root / "outputs/experiments"
    reference = "Ensemble 2"
    ref = pd.read_csv(out / runs[reference] / "oof_predictions.csv")
    recipe = read(out / runs["Pair-pretrained"] / "config.json")
    settings = recipe["evaluation_plan"]
    assert settings["reference"] == runs[reference]
    assert settings["previous_residual_booster"] == runs["Existing residual CatBoost"]
    y = np.loadtxt(root / "data/raw/train_y_rating.txt")
    ratings, dates, days, _ = load_temporal_inputs(root)
    inputs = pack_inputs(ratings, dates, days)
    folds = make_fold_assignments(len(y), recipe["cv"])
    follow = folds.fold.isin(settings["followup_folds"])
    ledger = pd.read_csv(out / "experiment_log.csv").set_index("experiment_id")
    assert ledger.index.is_unique
    predictions, fold_scores, tables = {}, {}, {}
    for label, eid in runs.items():
        folder = out / eid
        meta, cfg = read(folder / "metadata.json"), read(folder / "config.json")
        assert meta["status"] == "complete" and file_hash(folder / "config.json") == meta["config_hash"]
        assert cfg["cv"] == recipe["cv"]
        for name, digest in meta["data_hashes"].items():
            assert file_hash(root / "data/raw" / name) == digest
        oof = pd.read_csv(folder / "oof_predictions.csv")
        validate_pair(ref, oof, folds, y)
        np.testing.assert_array_equal(oof.n_missing, ratings.isna().sum(axis=1))
        pred = oof.prediction.to_numpy()
        predictions[label] = pred
        tables[label] = pd.read_csv(folder / "fold_metrics.csv").sort_values("fold")
        fold_scores[label] = np.array([rmse(y[folds.fold == f], pred[folds.fold == f]) for f in range(1, 11)])
        np.testing.assert_allclose(fold_scores[label], tables[label].rmse, atol=1e-12, rtol=0)
        np.testing.assert_allclose(rmse(y, pred), ledger.loc[eid, "overall_oof_rmse"], atol=1e-12, rtol=0)
        if label.startswith("Nested"):
            verify_nested(out, folder, inputs, folds, oof)
    for arm, mix in [("No pair training", "20% control"), ("Pair-pretrained", "20% pretrained")]:
        weight = settings["blend_weight"]
        expected = (1 - weight) * predictions[reference] + weight * predictions[arm]
        np.testing.assert_allclose(predictions[mix], expected, atol=1e-12, rtol=0)

    control, pair = tables["No pair training"], tables["Pair-pretrained"]
    for field in ["fold", "pair_users", "pair_draws", "pair_hash", "movie_mean_accuracy"]:
        np.testing.assert_array_equal(control[field], pair[field])
    params = recipe["model"]["parameters"]
    eligible = ratings.nunique(axis=1) >= 2
    for rec in pair.itertuples():
        held = np.flatnonzero(folds.fold.to_numpy() == rec.fold)
        sampler = UntiedPairs(ratings.iloc[held].fillna(0).to_numpy(dtype=int))
        draws = sampler.draw(np.random.default_rng(params["seed"] + 1000 + rec.fold), params["diagnostic_pairs"])
        digest = hashlib.sha256()
        for array in (held[sampler.users], *draws):
            digest.update(np.ascontiguousarray(array, dtype="<i8").tobytes())
        assert digest.hexdigest() == rec.pair_hash
        assert rec.pair_users == eligible.iloc[held].sum()
        assert rec.pair_draws == rec.pair_users * params["diagnostic_pairs"]
        assert rec.training_pair_draws == (eligible.sum() - rec.pair_users) * params["epochs"] * params["pairs_per_user"]
    assert control.training_pair_draws.eq(0).all()
    avg = lambda table, col: np.average(table[col], weights=table.pair_draws)
    rank_accuracy = avg(pair, "pair_accuracy")
    base_accuracy = avg(control, "pair_accuracy")
    n_pairs, n_users = pair.pair_draws.sum(), pair.pair_users.sum()
    lines = ["# Learning within-user movie preferences", "",
             f"The pair-pretrained model identified the preferred auxiliary film on {rank_accuracy:.2%} of "
             f"{n_pairs:,} sampled untied comparisons from {n_users:,} held-out users. "
             f"The same encoder before pair training reached {base_accuracy:.2%}.", "",
             "## Target rating on the shared outer folds", "",
             "| Model | Pooled OOF RMSE | Folds 5–10 RMSE | Gain vs Ensemble 2 | Folds won vs Ensemble 2 |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for name, pred in predictions.items():
        wins = int((fold_scores[name] < fold_scores[reference] - 5e-7).sum())
        result = "—" if name == reference else f"{wins}/10"
        lines.append(f"| {name} | {rmse(y, pred):.6f} | {rmse(y[follow], pred[follow]):.6f} | "
                     f"{rmse(y, predictions[reference]) - rmse(y, pred):+.6f} | {result} |")
    lines += ["", "Positive gain means lower RMSE. Fold win counts treat differences below half a millionth as ties. "
              "The fixed blend averages bounded forecasts at 80/20. In each nested ensemble the original "
              "eight adjustable members and the added member compete for 76% of the weight on 2,250 internal users. "
              "The 16% XGBoost and 8% attention shares are fixed. Folds 5–10 are a consistency check on historical CV.",
              "", "| Matched comparison | OOF gain from pair learning | Approximate paired 95% interval | Folds won |",
              "| --- | ---: | ---: | ---: |"]
    contrasts = [("No pair training", "Pair-pretrained"), ("20% control", "20% pretrained"),
                 ("Nested control", "Nested pretrained"), (reference, "20% pretrained"), (reference, "Nested pretrained")]
    for a, b in contrasts:
        gain, lo, hi = paired_gain(y, predictions[a], predictions[b])
        wins = int((fold_scores[b] < fold_scores[a] - 5e-7).sum())
        lines.append(f"| {b} vs {a} | {gain:+.6f} | [{lo:+.6f}, {hi:+.6f}] | {wins}/10 |")
    lines += ["", "Intervals use matched users and treat the stored predictions as fixed. Training sets overlap and the "
              "same ten folds have been used in earlier rounds. The official hidden-test gap requires a course score.",
              "", "## Auxiliary task and transfer", "",
              "| Predictor | Pair accuracy | Pair log loss |", "| --- | ---: | ---: |",
              f"| Training movie means | {avg(pair, 'movie_mean_accuracy'):.2%} | — |",
              f"| Frozen initial encoder | {base_accuracy:.2%} | {avg(control, 'pair_log_loss'):.5f} |",
              f"| Pair-trained encoder | {rank_accuracy:.2%} | {avg(pair, 'pair_log_loss'):.5f} |", "",
              "Each eligible user supplied 12 randomly ordered, untied pairs per epoch for 20 fixed epochs. "
              "Sampling was uniform among that user's eligible pairs, with replacement. Users whose ratings were "
              "all tied still participated in target-star training and evaluation. The same 32 sampled comparisons "
              "per eligible outer-validation user were scored by both encoders. They are repeated measurements within users.", "",
              "Both arms initialized 16-dimensional item loadings and film means from auxiliary ratings of outer-training users. "
              "A film's utility combines its bias, the user's persistent taste and a taste profile weighted toward its supplied "
              "rating date. Binary cross-entropy on the difference in utility trains the encoder with AdamW. Both query ratings "
              "and their evidence contributions are hidden in every pair. Dates of both queries are available. "
              "The control freezes the same factor initialization.", "",
              f"The pretraining arm used {int(pair.training_pair_draws.min()):,} to {int(pair.training_pair_draws.max()):,} "
              "sampled comparisons per outer fit. Repeated draws and pairs sharing a user are dependent.", "",
              "The target head receives global and target-day vectors, 99 auxiliary utilities evaluated at the target date "
              "with the film itself excluded, and gaps between predicted and observed within-user ranks. Each arm adds these "
              "features to the same residual CatBoost procedure. A cross-fitted collaborative ridge supplies its baseline "
              "forecast. The supervised head learns continuous target stars using training users. All reported forecasts "
              "are clipped to [1, 5].", "",
              "## Decision", ""]
    transfer_gain = rmse(y, predictions["No pair training"]) - rmse(y, predictions["Pair-pretrained"])
    old_gain = rmse(y, predictions["Existing residual CatBoost"]) - rmse(y, predictions["Pair-pretrained"])
    accuracy_wins = int((pair.pair_accuracy > control.pair_accuracy).sum())
    transfer_change = "lowered" if transfer_gain > 0 else "raised"
    old_change = "lower" if old_gain > 0 else "higher"
    lines.append(f"Pair training changed ranking accuracy by {100 * (rank_accuracy - base_accuracy):+.2f} percentage "
                 f"points and won the ranking comparison in {accuracy_wins}/10 folds. "
                 f"It {transfer_change} standalone target RMSE by {abs(transfer_gain):.6f} against the matched control. "
                 f"Its target RMSE was {abs(old_gain):.6f} {old_change} than the earlier residual CatBoost without "
                 "the additional encoder views.")
    lines.append("")
    qualified = []
    for name, comparator in [("20% pretrained", "20% control"), ("Nested pretrained", "Nested control")]:
        pred, ref_pred = predictions[name], predictions[reference]
        follow_wins = (fold_scores[name][4:] < fold_scores[reference][4:] - 5e-7).sum()
        if (rmse(y, pred) < rmse(y, ref_pred) and rmse(y[follow], pred[follow]) < rmse(y[follow], ref_pred[follow])
                and follow_wins >= 4 and rmse(y, pred) < rmse(y, predictions[comparator])):
            qualified.append(name)
    if qualified:
        lines.append("Meets the prespecified OOF screen: " + ", ".join(qualified) + ". "
                     "The size and uncertainty of the gain still matter for a submission decision.")
    else:
        lines.append("Retain the scored submissions. Neither pair-pretrained ensemble met the OOF screen "
                     "of improving overall, improving on folds 5–10, winning at least four of those six, and beating "
                     "its matched control on pooled RMSE.")
    for label, key in [("Nested control", "cf_pairwise_control"), ("Nested pretrained", "cf_pairwise_pretrained")]:
        weight = 0.76 * pd.read_csv(out / runs[label] / "weights.csv")[key]
        lines.append(f"The added member's mean effective weight in {label.lower()} was {weight.mean():.2%} "
                     f"(range {weight.min():.2%} to {weight.max():.2%}).")
    spread = ratings.std(axis=1)
    lines += ["", "## Transfer across personal rating scales", "",
              "These two dispersion groups were defined in the previous shared-error round. "
              "Both columns use the same users; subgroup scores are descriptive.", "",
              "| Personal auxiliary rating SD | Users | Control target RMSE | Pretrained target RMSE |",
              "| --- | ---: | ---: | ---: |"]
    for label, group in [("Above 0.5 through 0.7", (spread > 0.5) & (spread <= 0.7)),
                         ("Above 1.3", spread > 1.3)]:
        lines.append(f"| {label} | {group.sum():,} | {rmse(y[group], predictions['No pair training'][group]):.6f} | "
                     f"{rmse(y[group], predictions['Pair-pretrained'][group]):.6f} |")
    lines += ["", "## Reproduction", "", "Data use was limited to training users, auxiliary movie ratings and supplied dates. No test predictions "
              "were generated. The [experiment index](pairwise_round.json) pins each parent, model and ensemble run. "
              "Their folders contain predictions in original row order, fold scores, settings and source snapshots. "
              "The report verifies the evaluation-pair fingerprints, parent blends, calibration row IDs and outer scores.", "",
              "```sh", "PYTHONPATH=src .venv/bin/python -m competition.train --reproduce EXPERIMENT_ID",
              "PYTHONPATH=src .venv/bin/python -m competition.report_pairwise", "```", ""]
    replay = index["archived_source_check"]
    assert replay["experiment_id"] == runs["Pair-pretrained"]
    lines += [f"A separate refit from the archived source reproduced fold {replay['outer_fold']} on "
              f"{replay['validation_users']:,} held-out users. The largest absolute difference in bounded forecasts "
              f"was {replay['max_abs_clipped_prediction_difference']:.1e}; the diagnostic pairs, accuracy and "
              "log loss matched as well.", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    root = Path.cwd()
    (root / "reports/PAIRWISE_PREFERENCE_RESULTS.md").write_text(generate(root))

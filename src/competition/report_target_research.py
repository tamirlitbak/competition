"""Rebuild the target-aware research report from matched OOF and local export artifacts."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from competition.blending import validate_pair
from competition.research_ensemble import read_json
from competition.tracking import file_hash
from competition.train import load_training_data
from competition.validation import make_fold_assignments, rmse


def generate(root):
    index = read_json(root / "reports/target_research_round.json")
    output = root / "outputs/experiments"
    receipts = {r["experiment_id"]: r for r in read_json(root / "reports/submission_scores.json")}
    receipt = receipts[index["incumbent"]]
    _, target, _ = load_training_data(root)
    reference = pd.read_csv(output / index["incumbent"] / "oof_predictions.csv", float_precision="round_trip")
    contract = read_json(output / index["incumbent"] / "config.json")["cv"]
    folds = make_fold_assignments(len(target), contract)
    validate_pair(reference, reference, folds, target)
    base_scores = (reference.prediction - target) ** 2
    old = rmse(target, reference.prediction)
    rows = ["| Model | OOF RMSE | Gain vs incumbent | Folds improved | 80% incumbent + 20% model |",
            "| --- | ---: | ---: | ---: | ---: |",
            f"| Official incumbent | {old:.6f} | — | — | — |"]
    all_frames = {}
    for label, eid in index["runs"].items():
        directory = output / eid
        frame = pd.read_csv(directory / "oof_predictions.csv", float_precision="round_trip")
        validate_pair(reference, frame, folds, target)
        all_frames[eid] = frame
        error = (frame.prediction - target) ** 2
        score = rmse(target, frame.prediction)
        np.testing.assert_allclose(score, read_json(directory / "metrics.json")["overall_oof_rmse"],
                                   rtol=0, atol=1e-12)
        wins = (error.groupby(frame.fold).mean() < base_scores.groupby(frame.fold).mean()).sum()
        sensitivity = rmse(target, 0.8 * reference.prediction + 0.2 * frame.prediction)
        rows.append(f"| {label} | {score:.6f} | {old-score:+.6f} | {wins}/10 | {sensitivity:.6f} |")
    selected = index["recommended"]
    candidate = all_frames[selected]
    score = rmse(target, candidate.prediction)
    dest = root / "outputs/submissions" / selected
    submission = read_json(dest / "manifest.json")
    values = np.loadtxt(dest / "predictions.txt")
    if (file_hash(dest / "predictions.txt") != submission["prediction_sha256"] or
            values.shape != (2931,) or not np.all((1 <= values) & (values <= 5))):
        raise ValueError("Local submission failed integrity checks")
    feedback = "The course score for Ensemble 2 is pending."
    if selected in receipts:
        selected_receipt = receipts[selected]
        if selected_receipt["prediction_sha256"] != submission["prediction_sha256"]:
            raise ValueError("Official score refers to a different prediction file")
        test_score = selected_receipt["test_rmse"]
        feedback = (f"The team reported an official test RMSE of **{test_score:.5f}** for Ensemble 2 "
                    f"on {selected_receipt['reported_on']}. The change from Ensemble 1 was "
                    f"**{test_score - receipt['test_rmse']:+.5f}** (Ensemble 2 minus Ensemble 1).")
    # The paired uncertainty applies to these saved predictions, conditional on model selection.
    # It does not account for refitting or reusing the folds to develop new families.
    errors = (candidate.prediction - target) ** 2
    influence = base_scores / (2 * old) - errors / (2 * score)
    se = influence.std(ddof=1) / np.sqrt(len(target))
    fold_rows = ["| Fold | Scored ensemble | Recommended ensemble | Gain |", "| ---: | ---: | ---: | ---: |"]
    for fold in sorted(folds.fold.unique()):
        keep = folds.fold == fold
        a, b = np.sqrt(base_scores[keep].mean()), np.sqrt(errors[keep].mean())
        fold_rows.append(f"| {fold} | {a:.6f} | {b:.6f} | {a-b:+.6f} |")
    kernel_id = index["runs"]["Taste and chronology kernel (expanded range)"]
    kernel_folds = pd.read_csv(output / kernel_id / "fold_metrics.csv")
    counts = kernel_folds.alpha.value_counts().sort_index()
    chosen = ", ".join(f"{p:g} in {n} folds" for p, n in counts.items())
    nine = all_frames[index["runs"]["Nine-member nested ensemble"]]
    affine = all_frames[index["runs"]["Ten-member ensemble with rating-scale calibration"]]
    delta_occasion = rmse(target, nine.prediction) - score
    delta_affine = rmse(target, affine.prediction) - score
    weight_rows = [f"| {name} | {w:.1%} |" for name,w in sorted(submission["weights"].items(),
                                                              key=lambda item: -item[1])]
    star_rows = ["| True stars | Users | Incumbent RMSE | New RMSE |", "| ---: | ---: | ---: | ---: |"]
    for stars in range(1,6):
        keep = target == stars
        star_rows.append(f"| {stars} | {keep.sum()} | {np.sqrt(base_scores[keep].mean()):.4f} | {np.sqrt(errors[keep].mean()):.4f} |")
    models = [
        "**Joint factorization.** Alternating ridge solves fitted stable and target-day movie loadings for 100 movies, including the training target with weight three. Each user's prediction solves for their factors from only 99 auxiliary movies. A CatBoost correction learned from internal cross-fitted residuals.",
        "**Session kernel.** The exact kernel compares imputed tastes, ordinal response patterns, observation indicators, rating chronology and time-local surprises. Movie relevance and scaling are learned inside each fitting set. Linear, quadratic and radial similarities are combined. The initial internal search reached its upper penalty bound in every fold, prompting a separate expanded search.",
        "**Proxy-film transfer.** Each internal fitting split identified eight related auxiliary films. The shared CatBoost correction learned from errors on the target and sampled auxiliary queries. Each query's own rating was removed from every predictor. Original users stayed together across all inner and outer boundaries.",
        "**Categorical energy model.** Tied five-category movie embeddings model long-term preferences and time-local preferences. Each update predicts the target and eight observed auxiliary ratings, hiding the queried film from its context. The prediction is the mean of its five-star distribution.",
        "**Occasion kernel.** Within a person's rating day, compare each movie to its peers by rating level, percentile, surprise and composition. Partial pooling stabilizes small sessions. Compare the target day with the nearest earlier and later observed occasions. The same exact kernel solver and five-penalty internal search evaluate this addition.",
    ]
    selected_name = next(label for label,eid in index["runs"].items() if eid == selected)
    summary = f"""# Target-aware collaborative research and next submission

**Recommended submission:** {selected_name}. Its pooled RMSE on 10,000 held-out training predictions is **{score:.6f}**, a gain of **{old-score:.6f}** over the scored ensemble's matched OOF predictions. The course returned **{receipt['test_rmse']:.5f}** for Ensemble 1. {feedback}

## Matched comparisons

{chr(10).join(rows)}

Positive gain means lower error. The last column is a fixed-weight sensitivity check using bounded OOF predictions. It is descriptive. The export candidate uses the nested weights listed below. All models use the same shuffled ten-fold assignment, seed 42.

## What was tested

{chr(10).join('- '+s for s in models)}

For each outer fold, 6,750 users fit the new ensemble members used in calibration and 2,250 others supplied calibration predictions. Final outer predictions came from parents trained on 9,000 users. The new ensemble reused checksummed inner predictions from unchanged members. Two historical anchor shares remained at 16% and 8%. The other members used nonnegative weights summing to the remaining 76%, with the existing shrinkage penalty.

The expanded kernel selected penalties of {chosen}. Adding the occasion kernel to the nine-member ensemble reduced pooled OOF RMSE by {delta_occasion:.6f}. A separate six-covariate ridge correction allowed the forecast to change with the user’s rating level, spread and target-day context. Coefficients were shrunk toward zero and fitted on internal calibration users. The corrected ensemble scored {delta_affine:.6f} higher than the selected ensemble. The matrix factorization and energy challengers also failed to improve the scored ensemble at a fixed 20% share.

## Evidence for the recommendation

{chr(10).join(fold_rows)}

The approximate 95% paired interval for the OOF RMSE gain is **[{old-score-1.96*se:+.6f}, {old-score+1.96*se:+.6f}]**. This user-level delta-method calculation treats the two sets of predictions as fixed. Overlapping training folds, adaptive model development, and deployment on a new population introduce additional uncertainty. The hidden-test gain can differ in size or direction.

{chr(10).join(star_rows)}

Each subgroup is defined by its observed outcome. These outcomes are unavailable at prediction time.

## Deployment and reproduction

Weights learned from the full training OOF table were applied to full-data component predictions. Previously scored components were reused by checksum. The file contains {len(values):,} continuous predictions in source order with range **[{values.min():.6f}, {values.max():.6f}]**.

| Member | Deployed weight |
| --- | ---: |
{chr(10).join(weight_rows)}

Experiment ID: `{selected}`. Submission SHA-256: `{submission['prediction_sha256']}`.

```bash
PYTHONPATH=src .venv/bin/python -m competition.train --reproduce {selected}
PYTHONPATH=src .venv/bin/python -m competition.research_ensemble --export {selected}
PYTHONPATH=src .venv/bin/python -m competition.report_target_research
```

The [round index](target_research_round.json) pins all experiment IDs. The local file is [predictions.txt](../outputs/submissions/{selected}/predictions.txt). Experiment and submission directories are excluded from Git.
"""
    (root / "reports/TARGET_AWARE_RESEARCH.md").write_text(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    generate(parser.parse_args().root.resolve())

# Two follow-ups to the first scored collaborative ensemble

The course returned **0.74068 test RMSE** for the submitted ensemble. Both follow-ups use the shared 10,000-user outer predictions as the reference. The official score identifies the incumbent and was excluded from fitting. [Official submission record](submission_scores.json) · [Original ensemble](COLLABORATIVE_FILTERING_RESULTS.md)

| Procedure | Overall OOF RMSE | Change vs submitted OOF | Folds improved |
| --- | ---: | ---: | ---: |
| Submitted ensemble | 0.744871 | Reference | Reference |
| Taste-neighbor correction | 0.745533 | +0.000662 | 2/10 |
| Session-specific ensemble weights | 0.744730 | -0.000142 | 4/10 |

**Decision.** Retain the scored submission. The neighbor correction increased error. Session-specific weights gave a small pooled gain driven by four folds. The official test result for both challengers is unknown. The OOF-to-test difference for the incumbent is specific to that submission.

## Taste-neighbor correction

For each outer fold, use the incumbent's saved 2,250 calibration users as donors. The five adjustable member models produced their donor predictions after fitting on 6,750 other users. A donor's error is their target minus the equal-weight mean of those five predictions. This is a proxy for the seven-member ensemble error. Subtract the donor-set average error to test the local taste signal in isolation.

Center a user's available auxiliary ratings by fitting-set movie means and their personal mean deviation. Compare users by cosine similarity on jointly rated movies, shrunk by overlap divided by overlap plus 12. Average donor errors across the 64 closest users with squared positive similarity weights. Add 35% of this estimate to the incumbent and clip to [1,5]. The constants were fixed for this comparison. The pooled correlation between the correction signal and the incumbent's held-out residual was 0.0032. This result applies to this donor definition, metric, and correction size.

## Session-specific ensemble weights

Count the user's auxiliary movies rated on the supplied target date. Use three groups with 0–5, 6–20, or at least 21 movies. Within each outer-training calibration set, estimate the existing five-member convex weights globally and separately for each group, with the incumbent penalty of 0.002. A group of size n uses the weighted average of its local and global weights with local share n/(n+500). Fix the two anchor shares at 16% XGBoost and 8% attention. The outer validation users determine no weights. Each of the 30 fold-by-group weight vectors is saved with the experiment.

## Reproduction

The ledger contains one new entry per challenger. Each experiment directory contains the original-order OOF predictions, raw and clipped scores, per-fold comparisons, the source snapshot and frozen configuration. The dated official feedback is stored separately from training inputs. Both archived configurations were replayed successfully in an isolated directory with prediction agreement to absolute tolerance 1e-12. Neither follow-up used the test set or generated a submission.

```bash
PYTHONPATH=src .venv/bin/python -m competition.train --reproduce 20261120T140649054617Z_cf_neighbor_residual_fe583467
PYTHONPATH=src .venv/bin/python -m competition.train --reproduce 20261120T140853277067Z_cf_session_blend_77bbcc59
```

[Neighbor settings](../configs/neighbor_residual.json) · [Session settings](../configs/session_blend.json) · [Shared fold evaluation](../src/competition/ensemble_followup.py)

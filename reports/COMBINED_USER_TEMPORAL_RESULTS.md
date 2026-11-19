# Combined user and temporal feature pilot

## Question and design

Does user rating behavior add predictive information to local temporal ratings? One new
XGBoost representation appends the existing user group A (10 variables) and local temporal
rating group (6) to all 99 original ratings: 115 predictors. Both sets are row-local,
label-free, and reused without changing definitions. Original missing ratings remain NaN;
valid zeros in derived features remain numeric. No generic imputation is performed.

The two references below are reused completed experiments, not new fits. Pre-fit guards
verify their saved artifact hashes, all four training-input hashes, exact candidate list,
feature constants, search settings, outer assignment, inner folds and original-row roles.
The historical source implementations differ only in the new selector/compatibility guard;
the XGBoost fitter, pipeline and score implementations are unchanged.

Outer fold 1's 1,000 users are unused. The remaining users retain exactly the same 7,200
training/development and 1,800 confirmation rows as the earlier pilot. Twelve fixed
candidates are each scored on three inner folds. Only inner training/validation labels
select parameters and early stopping. The median of the selected three tree counts is
used for a development-set refit without eval_set. Every RMSE and early-stopping score
uses predictions clipped to [1,5], without rounding. Raw predictions are also saved.
The new run has a 900-second external timeout and internal between-fit deadline checks.
Changing the budget changes its administrative pilot ID, but the actual partitions are
verified equal. No test inputs, full ten-fold evaluation, or submission predictions enter.

## Saved results

| model | features | selected_inner_mean_rmse | selected_inner_std_rmse | pilot_confirmation_rmse | gain_vs_control | gain_vs_time_only | development_training_rmse | training_gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Original 99 control | 99 | 0.762373 | 0.006305 | 0.754803 | 0.000000 | -0.003988 | 0.728631 | 0.026172 |
| Local temporal ratings | 105 | 0.759049 | 0.009166 | 0.750815 | 0.003988 | 0.000000 | 0.717091 | 0.033724 |
| Local temporal ratings + user A | 115 | 0.759246 | 0.009503 | 0.749617 | 0.005186 | 0.001198 | 0.715944 | 0.033673 |

The combined representation improves confirmation RMSE by 0.001198 relative to temporal features alone (0.750815 to 0.749617). Its selected inner RMSE is 0.759246, versus 0.759049; the confirmation-minus-training gap is 0.033673, versus 0.033724. These are exploratory diagnostics, not evidence of a stable full-CV improvement.

![Confirmation and training error](../outputs/experiments/reports/combined_pilot_c02c0afa3d5b/comparison.png)

## Selected hyperparameters

| model | max_depth | learning_rate | n_estimators | min_child_weight | reg_lambda | reg_alpha | subsample | colsample_bytree | gamma |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Original 99 control | 2 | 0.047833 | 313 | 8.896960 | 23.173467 | 0.000000 | 0.741926 | 0.759972 | 0.062289 |
| Local temporal ratings | 2 | 0.047833 | 402 | 8.896960 | 23.173467 | 0.000000 | 0.741926 | 0.759972 | 0.062289 |
| Local temporal ratings + user A | 2 | 0.050000 | 385 | 10.000000 | 10.000000 | 0.000000 | 0.850000 | 0.800000 | 0.000000 |

Inner minima are selection scores and use early stopping; they are not unbiased errors.
Only the new combined model was searched in this task (36 candidate/fold evaluations).

## Errors by observed target rating

| target | Original 99 control | Local temporal ratings | Local temporal ratings + user A | n_users |
| --- | --- | --- | --- | --- |
| 1 | 1.978283 | 1.937486 | 1.933954 | 35 |
| 2 | 1.099996 | 1.098442 | 1.096263 | 144 |
| 3 | 0.602121 | 0.600924 | 0.596667 | 621 |
| 4 | 0.493930 | 0.489538 | 0.491262 | 653 |
| 5 | 0.974962 | 0.973468 | 0.973457 | 347 |

These are descriptive cohorts, especially small for rating 1; they do not justify
rules that depend on the unavailable target at prediction time. Paired squared errors
for every confirmation user are saved in paired_errors.csv. Fold SD is not reported:
this is one reused confirmation sample, not full outer CV or OOF predictions.

## Interpretation and limitations

User summaries can express persistent rating generosity/spread; local temporal summaries
can express behavior near the supplied target date. Their information overlaps, including
the existing local-minus-history mean. A useful combination is possible through nonlinear
interactions, but cannot be assumed. Retuning with additional columns also changes feature
sampling; this experiment compares complete tuning procedures, not a causal feature effect.
User A alone was not rerun under this pilot protocol, so this is not a full interaction
ablation. Historical user-feature full-CV scores use a different protocol.

Confirmation labels have already informed earlier group comparisons. Reuse makes this an
exploratory follow-up, with possible selection optimism. Neither a tiny gain nor a loss
establishes a population effect. Do not subtract this pilot's improvement from historical
full-OOF scores or interpret it as progress measured on the hidden competition test set.
The target of test RMSE below 0.74 remains unverified. No further experiment starts here.

## Artifacts and reproduction

| model | experiment_id |
| --- | --- |
| Original 99 control | 20261114T082630429867Z_temporal_pilot_control_cc970dd2 |
| Local temporal ratings | 20261114T082939621777Z_temporal_pilot_local_ratings_5633a936 |
| Local temporal ratings + user A | 20261114T165831092809Z_combined_user_time_pilot_1233bef8 |

The central append-only ledger registers the new run as xgboost_pilot. External-fold and
OOF columns remain blank. Config, source snapshot, environment, hashes, original row roles,
36 search scores, selected settings and 1,800 confirmation predictions live in its run folder.

Run one new combined experiment from the repository root:
```bash
PYTHONPATH=src .venv/bin/python -m competition.train --config configs/combined_user_time_pilot.json
```
Replay the archived search/refit through the existing mechanism (creates a new ledger row):
```bash
PYTHONPATH=src .venv/bin/python -m competition.train --reproduce 20261114T165831092809Z_combined_user_time_pilot_1233bef8
```
The replay requires the frozen comparison run folders as well as the raw training files.
A selected-parameter archived-source refit is checked in this task; a second complete search
replay is not performed. Verification is recorded in outputs/experiments/combined_user_time_verification.json.
Refresh this report without fitting:
```bash
PYTHONPATH=src .venv/bin/python -m competition.report_combined_pilot
```
For a different completed combined run, pass --experiment EXPERIMENT_ID to that report command.
See [08_Combined_User_Temporal_Pilot.ipynb](../notebooks/08_Combined_User_Temporal_Pilot.ipynb).

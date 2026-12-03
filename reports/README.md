# Analysis summaries

Use the [submission index](../outputs/submissions/README.md) to find a prediction file, its experiment and its report by ensemble number.
[Ensemble 3](../outputs/submissions/README.md#ensemble-3-submission-receipt) was submitted on November 30, 2026. Its official test RMSE was **0.74092**. Ensemble 1 holds the best official score so far at **0.74068**.
For the equations, architectures and a worked submission example, see the [collaborative model guide](COLLABORATIVE_MODEL_GUIDE.md).
[Scored submission and follow-up experiments](ENSEMBLE_FOLLOWUP_RESULTS.md) records the official result and the two subsequent OOF comparisons.
[Ensemble 2 research](TARGET_AWARE_RESEARCH.md) compares its candidates with [Ensemble 1](COLLABORATIVE_FILTERING_RESULTS.md) and identifies the selected local file.

| Stage | Summary | Executed notebook |
| --- | --- | --- |
| Exploratory data analysis | [EDA_SUMMARY.md](EDA_SUMMARY.md) | [01_EDA.ipynb](../notebooks/01_EDA.ipynb) |
| Baselines and five-fold validation | [BASELINE_RESULTS.md](BASELINE_RESULTS.md) | [02_Baseline_Models.ipynb](../notebooks/02_Baseline_Models.ipynb) |
| XGBoost and ten-fold validation | [XGBOOST_RESULTS.md](XGBOOST_RESULTS.md) | [03_XGBoost_Baseline.ipynb](../notebooks/03_XGBoost_Baseline.ipynb) |
| User feature engineering | [USER_FEATURE_RESULTS.md](USER_FEATURE_RESULTS.md) | [04_User_Feature_Engineering.ipynb](../notebooks/04_User_Feature_Engineering.ipynb) |
| Step 1: fixed-weight OOF blending | [BLENDING_RESULTS.md](BLENDING_RESULTS.md) | [05_Ridge_XGBoost_Blending.ipynb](../notebooks/05_Ridge_XGBoost_Blending.ipynb) |
| Step 2: temporal design (no modeling) | [TEMPORAL_FEATURE_DESIGN.md](TEMPORAL_FEATURE_DESIGN.md) | [06_Temporal_Feature_Design.ipynb](../notebooks/06_Temporal_Feature_Design.ipynb) |
| Step 3: internal temporal pilot | [TEMPORAL_PILOT_RESULTS.md](TEMPORAL_PILOT_RESULTS.md) | [07_Temporal_Feature_Pilot.ipynb](../notebooks/07_Temporal_Feature_Pilot.ipynb) |
| Combined user and temporal pilot | [COMBINED_USER_TEMPORAL_RESULTS.md](COMBINED_USER_TEMPORAL_RESULTS.md) | [08_Combined_User_Temporal_Pilot.ipynb](../notebooks/08_Combined_User_Temporal_Pilot.ipynb) |
| Focused XGBoost feature decision | [XGB_FEATURE_COMPARISON.md](XGB_FEATURE_COMPARISON.md) | [09_XGB_Feature_Comparison.ipynb](../notebooks/09_XGB_Feature_Comparison.ipynb) |
| Full nested XGBoost 115 | [XGB_115_RESULTS.md](XGB_115_RESULTS.md) | [10_XGBoost_115_Nested_CV.ipynb](../notebooks/10_XGBoost_115_Nested_CV.ipynb) |
| Collaborative filtering and local submission | [COLLABORATIVE_FILTERING_RESULTS.md](COLLABORATIVE_FILTERING_RESULTS.md) | [11_Collaborative_Filtering.ipynb](../notebooks/11_Collaborative_Filtering.ipynb) |
| Personal proxy-film errors and Ensemble 1 | [PROXY_ERROR_RESULTS.md](PROXY_ERROR_RESULTS.md) | — |
| TabM and Ridge with movie-quarter ratings | [PERIOD_TABM_RESULTS.md](PERIOD_TABM_RESULTS.md) | — |
| Joint modeling of stars and rating availability | [OBSERVATION_MODEL_RESULTS.md](OBSERVATION_MODEL_RESULTS.md) | — |
| Focused subsample averaging of two ensemble components | [COMPONENT_BAGGING_RESULTS.md](COMPONENT_BAGGING_RESULTS.md) | — |
| Paired movie preferences and transfer to target stars | [PAIRWISE_PREFERENCE_RESULTS.md](PAIRWISE_PREFERENCE_RESULTS.md) | — |
| Shared errors, genre preferences and ensemble calibration | [SHARED_ERROR_RESULTS.md](SHARED_ERROR_RESULTS.md) | — |
| TabPFN-3.5-Fast and the two fixed blends | [TABPFN_RESULTS.md](TABPFN_RESULTS.md) | — |

The project [README](../README.md) contains setup and experiment instructions;
[COMPETITION.md](../COMPETITION.md) remains the competition rules document.
Commands below run from the repository root and only refresh reports from saved
results. They do not fit models or create new experiment runs.

```bash
PYTHONPATH=src .venv/bin/python -m competition.report
PYTHONPATH=src .venv/bin/python -m competition.report_xgboost
PYTHONPATH=src .venv/bin/python -m competition.report_user_features
PYTHONPATH=src .venv/bin/python -m competition.report_blending
PYTHONPATH=src .venv/bin/python -m competition.report_temporal
PYTHONPATH=src .venv/bin/python -m competition.report_temporal_pilot
PYTHONPATH=src .venv/bin/python -m competition.report_combined_pilot
PYTHONPATH=src .venv/bin/python -m competition.report_feature_decision
PYTHONPATH=src .venv/bin/python -m competition.report_xgb115
PYTHONPATH=src .venv/bin/python -m competition.report_research
PYTHONPATH=src .venv/bin/python -m competition.report_target_research
```

Future analysis summaries belong in this directory. Keep each generated summary's
output path here when adding a reporting module. The EDA summary is maintained
alongside its notebook rather than through a separate report command.

Charts referenced by these documents live under `outputs/experiments/reports/`;
image links use `../outputs/` because these summaries are one directory below the
repository root. Generated outputs remain local and Git-ignored. The executed
notebooks embed their charts and are tracked by Git.

Historical source snapshots and verification records retain their original paths
and fingerprints as records of the earlier project layout.

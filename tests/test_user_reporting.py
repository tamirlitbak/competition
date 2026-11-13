"""Verify signed ablation gains and additive-MSE interaction contrasts."""

import json
import numpy as np
import pandas as pd
import pytest

from competition.report_user_features import user_tables, user_notes


def test_ablation_tables_use_paired_scores_and_signed_gains():
    levels = {
        "xgboost_99": 0.95,
        "xgb_user_control": 1.0,
        "xgb_user_a": 0.9,
        "xgb_user_b": 0.8,
        "xgb_user_c": 0.85,
        "xgb_user_ab": 0.65,
        "xgb_user_ac": 0.75,
        "xgb_user_bc": 0.6,
        "xgb_user_abc": 0.5,
    }
    summary = []
    folds = []
    oof = []
    trials = []
    gains = []
    params = {
        name: 1
        for name in [
            "max_depth",
            "learning_rate",
            "min_child_weight",
            "subsample",
            "colsample_bytree",
            "reg_lambda",
            "reg_alpha",
            "gamma",
            "n_estimators",
        ]
    }
    for key, score in levels.items():
        summary.append(
            {
                "model_key": key,
                "model_name": key,
                "features": "all_99",
                "preprocessing": "native_missing",
                "hyperparameters": json.dumps({"params_by_outer_fold": [params]}),
                "mean_cv_rmse": score,
                "std_cv_rmse": 0.0,
                "overall_oof_rmse": score,
                "training_rmse": score - 0.1,
                "raw_oof_rmse": score,
                "n_clipped": 0,
                **{f"fold_{i}_rmse": score for i in range(1, 11)},
            }
        )
        for fold in range(1, 11):
            folds.append(
                {
                    "model_key": key,
                    "model_name": key,
                    "fold": fold,
                    "rmse": score,
                    "alpha": np.nan,
                    "hyperparameters_json": json.dumps(params),
                }
            )
            oof.append(
                {
                    "model_key": key,
                    "model_name": key,
                    "target": 3.0,
                    "prediction": 3.0 + score,
                    "n_missing": fold,
                }
            )
            if key != "xgboost_99":
                for inner in range(1, 4):
                    trials.append(
                        {
                            "model_key": key,
                            "outer_fold": fold,
                            "candidate_id": 0,
                            "inner_fold": inner,
                            "cap_extensions": 0,
                            "cap_reached": False,
                            "mean_inner_rmse": score,
                        }
                    )
                gains.append(
                    {
                        "model_key": key,
                        "outer_fold": fold,
                        "feature": "movie_01",
                        "total_gain": 1.0,
                    }
                )
    results = {
        "summary": pd.DataFrame(summary),
        "folds": pd.DataFrame(folds),
        "oof": pd.DataFrame(oof),
        "searches": pd.DataFrame(trials),
        "gains": pd.DataFrame(gains),
        "feature_columns": {key: ["movie_01"] for key in levels},
    }
    tables = user_tables(results)
    comparison = tables["comparison"].set_index("model_key")
    assert comparison.loc["xgb_user_a", "gain_vs_retuned"] == pytest.approx(0.1)
    assert comparison.loc["xgb_user_control", "gain_vs_original"] == pytest.approx(
        -0.05
    )
    assert comparison.loc["xgb_user_a", "wins_vs_retuned"] == 10
    interactions = tables["interactions"].set_index(["pair", "context"])
    assert interactions.loc[("AB", "None"), "mean_mse_interaction"] == pytest.approx(
        0.9**2 + 0.8**2 - 0.65**2 - 1.0
    )
    assert interactions.loc[("AB", "C"), "mean_mse_interaction"] == pytest.approx(
        0.75**2 + 0.6**2 - 0.5**2 - 0.85**2
    )
    notes = user_notes(results, tables)
    assert "0.500000" in notes["performance"] and "ABC" in notes["performance"]

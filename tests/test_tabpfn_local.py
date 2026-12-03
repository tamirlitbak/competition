import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor

from competition import tabpfn_local
from competition.train import evaluate_model
from competition.validation import make_fold_assignments


def test_pilot_checkpoint_is_reused_and_full_oof_is_bounded(tmp_path, monkeypatch):
    config_path = Path(__file__).resolve().parents[1] / "configs/tabpfn_35_fast.json"
    config = json.loads(config_path.read_text())
    target = np.tile([1., 2., 3., 4., 5.], 10)
    features = pd.DataFrame({"rating": target})
    assignments = make_fold_assignments(len(target), config["cv"])
    evaluated = []

    def predict(regressor, training, train_target, validation, version):
        assert training.index.intersection(validation.index).empty
        np.testing.assert_array_equal(train_target, target[training.index])
        evaluated.extend(validation.index)
        return np.full(len(validation), 5.2), {"checkpoint_sha256": "test"}

    monkeypatch.setattr(tabpfn_local, "build_regressor", lambda model: DummyRegressor())
    monkeypatch.setattr(tabpfn_local, "predict_fold", predict)
    arguments = features, target, np.zeros(len(target)), assignments, config, tmp_path
    assert evaluate_model(*arguments, pilot_only=True) is None
    assert evaluated == assignments.loc[assignments.fold.eq(1), "row_id"].tolist()
    oof, _, metrics, _, _ = evaluate_model(*arguments)
    assert sorted(evaluated) == list(range(len(target)))
    assert oof.prediction_raw.eq(5.2).all() and oof.prediction.eq(5).all()
    assert metrics["training_rmse"] is None

"""Local TabPFN regression and resource measurements on Apple Silicon."""

import resource
import time
from pathlib import Path
from threading import Event, Thread

import pandas as pd

import numpy as np

from competition.tracking import file_hash


def build_regressor(model):
    from tabpfn import TabPFNRegressor
    from tabpfn.constants import ModelVersion

    return TabPFNRegressor.create_default_for_version(
        ModelVersion(model["checkpoint_version"]), **model["parameters"]
    )


def predict_fold(regressor, train_features, train_target, valid_features, checkpoint_version,
                 *, chunk_cells=None, chunk_columns=None):
    """Fit on the outer training fold and predict the held-out users once."""
    import torch

    if not torch.backends.mps.is_available():
        raise RuntimeError("The local pilot requires the Apple Silicon GPU (MPS).")

    # Fetching weights and personal license acceptance are outside the timing window.
    weight_path = Path(regressor.model_path)
    if not weight_path.is_file():
        import truststore
        from tabpfn.constants import ModelVersion
        from tabpfn.model_loading import download_model

        # This Python.org macOS interpreter uses the system trust store for HTTPS.
        truststore.inject_into_ssl()
        downloaded = download_model(weight_path, version=ModelVersion(checkpoint_version),
                                    which="regressor", model_name=weight_path.name)
        if downloaded != "ok":
            raise RuntimeError(f"Unable to download {weight_path.name}") from downloaded[0]
    weight_hash = file_hash(weight_path)
    stop = Event()
    samples = []

    def sample_memory():
        while not stop.is_set():
            samples.append(torch.mps.driver_allocated_memory())
            stop.wait(0.25)

    monitor = Thread(target=sample_memory, daemon=True)
    monitor.start()
    start = time.perf_counter()
    try:
        regressor.fit(train_features, train_target)
        if chunk_cells is not None:
            # Bound temporary feature-embedding tensors while preserving the full training context.
            for network in regressor.models_:
                network.inference_chunk_cells = chunk_cells
                network.inference_col_chunk_size = chunk_columns
        torch.mps.synchronize()
        fitted = time.perf_counter()
        prediction = regressor.predict(valid_features, output_type="mean")
        torch.mps.synchronize()
        finished = time.perf_counter()
    finally:
        stop.set()
        monitor.join()

    # macOS reports process peak resident memory in bytes. Metal allocations may overlap it.
    diagnostics = {
        "checkpoint_filename": weight_path.name,
        "checkpoint_sha256": weight_hash,
        "fit_seconds": fitted - start,
        "predict_seconds": finished - fitted,
        "process_peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30,
        "sampled_peak_metal_driver_gib": max(samples, default=0) / 2**30,
    }
    return np.asarray(prediction, dtype=float), diagnostics


def compare_pilot(root, folder, settings, assignments, target):
    """Compare frozen predictions on the exact same users at a prespecified weight."""
    from competition.validation import clip_predictions, rmse

    fold = settings["outer_fold"]
    selected = assignments.fold.eq(fold)
    rows = assignments.loc[selected].copy()
    checkpoint = folder / "folds" / f"fold_{fold}" / "predictions.csv"
    pilot = pd.read_csv(checkpoint, float_precision="round_trip")
    np.testing.assert_array_equal(pilot.row_id, rows.row_id)
    y = target[selected]
    rows["target"] = y
    rows["prediction_raw"] = pilot.prediction_raw.to_numpy()
    rows["prediction"] = clip_predictions(rows.prediction_raw)
    weight = settings["reference_weight_for_tabpfn"]
    scores = []
    for reference_id in settings["comparisons"]:
        reference_path = root / "outputs/experiments" / reference_id / "oof_predictions.csv"
        reference = pd.read_csv(reference_path, float_precision="round_trip")
        pd.testing.assert_frame_equal(reference[list(assignments)], assignments)
        np.testing.assert_array_equal(reference.target, target)
        baseline = reference.loc[selected, "prediction"].to_numpy()
        blended = clip_predictions(weight * rows.prediction + (1 - weight) * baseline)
        scores.append({
            "reference_id": reference_id,
            "reference_oof_sha256": file_hash(reference_path),
            "reference_fold_rmse": rmse(y, baseline),
            "tabpfn_fold_rmse": rmse(y, rows.prediction),
            "tabpfn_weight": weight,
            "blend_fold_rmse": rmse(y, blended),
        })
    rows.to_csv(folder / "pilot_predictions.csv", index=False, float_format="%.17g")
    pd.DataFrame(scores).to_csv(folder / "pilot_comparison.csv", index=False)

"""Verify selected-parameter XGBoost refits against saved OOF using archived source.

This does not repeat full hyperparameter searches. Full search replay is available
through competition.train --reproduce. Verification creates no new experiment row.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

from competition.tracking import file_hash, environment_info, write_json

REFIT_SCRIPT = """
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from xgboost import XGBRegressor
from competition.train import load_training_data
from competition.features import select_features
root,folder=map(Path,sys.argv[1:3])
configuration=json.loads((folder/'config.json').read_text())
metadata=json.loads((folder/'metadata.json').read_text())
ratings,target,hashes=load_training_data(root)
if configuration['model']['features'].startswith('temporal_'):
    from competition.train import load_training_features
    features,extra_hashes=load_training_features(root,configuration,ratings)
    hashes.update(extra_hashes)
else:
    features=select_features(ratings,configuration['model']['features'])
assert hashes==metadata['data_hashes']
assert list(features.columns)==json.loads((folder/'feature_columns.json').read_text())
folds=pd.read_csv(folder/'fold_metrics.csv')
oof=pd.read_csv(folder/'oof_predictions.csv')
raw=np.full(len(target),np.nan)
with threadpool_limits(limits=1):
    for fold in folds.itertuples():
        validation=oof.fold.to_numpy()==fold.fold
        parameters=json.loads(fold.hyperparameters_json)
        assert 'eval_set' not in parameters and 'early_stopping_rounds' not in parameters
        fitted=XGBRegressor(**parameters).fit(features.loc[~validation],target[~validation])
        raw[validation]=fitted.predict(features.loc[validation])
np.testing.assert_allclose(raw,oof.prediction_raw,rtol=1e-12,atol=1e-12)
np.testing.assert_allclose(np.clip(raw,1,5),oof.prediction,rtol=1e-12,atol=1e-12)
print(json.dumps({'experiment_id':metadata['experiment_id'],'verified':True,
    'outer_refits':len(folds),'raw_and_clipped_predictions':len(raw),
    'maximum_absolute_raw_difference':float(np.max(np.abs(raw-oof.prediction_raw))),
    'rtol':1e-12,'atol':1e-12,'source':'exact source_snapshot.zip',
    'scope':'selected-parameter refit replay; hyperparameter searches not repeated'}))
"""


def verify_run(root, experiment_id):
    """Isolate imports so every run uses its own source snapshot."""
    folder = root / "outputs/experiments" / experiment_id
    metadata = json.loads((folder / "metadata.json").read_text())
    environment = environment_info()
    if (
        metadata["status"] != "complete"
        or metadata["environment"]["python"] != environment["python"]
    ):
        raise ValueError("Require a completed run and matching Python")
    if any(
        environment["packages"].get(name) != value
        for name, value in metadata["environment"]["packages"].items()
    ):
        raise ValueError("Restore the saved environment before refit verification")
    if file_hash(folder / "config.json") != metadata["config_hash"]:
        raise ValueError("Configuration changed")
    for name, digest in metadata["data_hashes"].items():
        if file_hash(root / "data/raw" / name) != digest:
            raise ValueError("Raw training input changed")
    artifacts = {
        name: file_hash(folder / name)
        for name in [
            "config.json",
            "source_snapshot.zip",
            "fold_metrics.csv",
            "oof_predictions.csv",
            "feature_columns.json",
        ]
    }
    proof_path = folder / "verification_refit.json"
    if proof_path.exists():
        previous = json.loads(proof_path.read_text())
        if previous.get("verified") and previous.get("artifact_hashes") == artifacts:
            print(f"Reuse verified archived refits: {experiment_id}", flush=True)
            return previous
    with tempfile.TemporaryDirectory(prefix="competition-refit-") as temporary:
        source = Path(temporary)
        with zipfile.ZipFile(folder / "source_snapshot.zip") as archive:
            if any(
                Path(name).is_absolute() or ".." in Path(name).parts
                for name in archive.namelist()
            ):
                raise ValueError("Invalid archive path")
            archive.extractall(source)
        for name, digest in metadata["source_hashes"].items():
            if file_hash(source / name) != digest:
                raise ValueError("Source archive changed")
        script = source / "verify_refit.py"
        script.write_text(REFIT_SCRIPT)
        variables = os.environ.copy()
        variables.update(
            PYTHONPATH=str(source / "src"),
            PYTHONDONTWRITEBYTECODE="1",
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            VECLIB_MAXIMUM_THREADS="1",
        )
        process = subprocess.run(
            [sys.executable, str(script), str(root), str(folder)],
            env=variables,
            capture_output=True,
            text=True,
            check=True,
        )
        result = json.loads(process.stdout.strip().splitlines()[-1])
        result["artifact_hashes"] = artifacts
        write_json(folder / "verification_refit.json", result)
        print(f"Verified archived refits: {experiment_id}", flush=True)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("outputs/experiments/user_features_round.json"),
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--inner-search-proof", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    manifest = args.manifest if args.manifest.is_absolute() else root / args.manifest
    ids = json.loads(manifest.read_text())["experiment_ids"]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(lambda eid: verify_run(root, eid), ids))
    proof = {
        "experiment_ids": ids,
        "refit_verifications": results,
        "full_experiment_search_replays": 0,
    }
    if args.inner_search_proof:
        inner = json.loads(args.inner_search_proof.read_text())
        if not inner["verified"] or inner["experiment_id"] not in ids:
            raise ValueError("Inner search proof belongs to a different round")
        proof["inner_search_replay"] = inner
        write_json(
            root
            / "outputs/experiments"
            / inner["experiment_id"]
            / "verification_inner_search.json",
            inner,
        )
    else:
        for eid in ids:
            saved = (
                root / "outputs/experiments" / eid / "verification_inner_search.json"
            )
            if saved.exists():
                proof["inner_search_replay"] = json.loads(saved.read_text())
    write_json(root / "outputs/experiments" / f"verification_{ids[0]}.json", proof)
    write_json(root / "outputs/experiments/user_features_verification.json", proof)
    print("All selected-parameter refit verifications passed.")


if __name__ == "__main__":
    main()

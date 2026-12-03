"""Small file-based experiment ledger with immutable run folders and source snapshots."""

import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
import re
import shutil
from pathlib import Path
import platform
import subprocess
import sys
import uuid
import zipfile

import pandas as pd
from threadpoolctl import threadpool_info


ENV_PACKAGES = ["numpy", "pandas", "scipy", "scikit-learn", "joblib", "threadpoolctl", "xgboost", "optuna"]


def write_json(path: Path, content):
    """Write readable JSON, rejecting nonstandard NaN values."""
    path.write_text(json.dumps(content, indent=2, sort_keys=True, allow_nan=False) + "\n")


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def environment_info() -> dict:
    """Record numerical dependencies and platform; single-thread execution is enforced."""
    versions = {name: importlib.metadata.version(name) for name in ENV_PACKAGES}
    for optional in ["catboost", "torch", "tabpfn", "tabm", "rtdl-num-embeddings"]:
        try:
            versions[optional] = importlib.metadata.version(optional)
        except importlib.metadata.PackageNotFoundError:
            pass
    return {"python": platform.python_version(), "platform": platform.platform(),
            "machine": platform.machine(),
            "packages": versions,
            "thread_limit": 1, "threadpools": threadpool_info()}


def git_output(root: Path, *arguments) -> str:
    result = subprocess.run(["git", "-C", str(root), *arguments], capture_output=True, text=True)
    return result.stdout.strip() if result.returncode == 0 else "unavailable"


def start_experiment(root: Path, config: dict, cv_id: str, data_hashes: dict,
                     reproduction_of: str | None = None):
    """Reserve a unique folder and capture the actual code, including uncommitted code."""
    now = datetime.now(timezone.utc)
    experiment_id = f"{now:%Y%m%dT%H%M%S%fZ}_{config['model']['key']}_{uuid.uuid4().hex[:8]}"
    folder = root / "outputs" / "experiments" / experiment_id
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder / "config.json", config)

    # __file__ identifies the code actually imported, including a replayed snapshot.
    source_root = Path(__file__).resolve().parents[2]
    paths = sorted((source_root / "src" / "competition").glob("*.py"))
    paths += sorted((source_root / "configs").glob("*.json"))
    paths += [source_root / "pyproject.toml"]
    source_hashes = {str(path.relative_to(source_root)): file_hash(path) for path in paths}
    code_hash = hashlib.sha256(json.dumps(source_hashes, sort_keys=True).encode()).hexdigest()
    with zipfile.ZipFile(folder / "source_snapshot.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(path, str(path.relative_to(source_root)))
    metadata = {"experiment_id": experiment_id, "created_at_utc": now.isoformat(),
                "model": config["model"], "cv_id": cv_id, "data_hashes": data_hashes,
                "code_hash": code_hash, "source_hashes": source_hashes,
                "config_hash": file_hash(folder / "config.json"),
                "git_commit": git_output(root, "rev-parse", "HEAD"),
                "git_status": git_output(root, "status", "--short"),
                "environment": environment_info(), "reproduction_of": reproduction_of,
                "status": "running"}
    write_json(folder / "metadata.json", metadata)
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"],
                            capture_output=True, text=True, check=True).stdout
    (folder / "environment_freeze.txt").write_text(freeze)
    # Editable installation is recreated from source, not an old absolute computer path.
    requirements = [line for line in freeze.splitlines()
                    if not line.startswith(("-e ", "#", "netflix-competition"))]
    (folder / "requirements_lock.txt").write_text("\n".join(requirements) + "\n")
    (folder / "working_tree.patch").write_text(git_output(root, "diff", "HEAD"))
    return folder, metadata


def append_experiment(root: Path, row: dict):
    """Append without replacing old rows; a lock prevents competing ledger writes."""
    folder = root / "outputs" / "experiments"
    folder.mkdir(parents=True, exist_ok=True)
    ledger = folder / "experiment_log.csv"
    lock = folder / ".experiment_log.lock"
    # A failed competing writer leaves its run artifacts intact and never erases history.
    with lock.open("x"):
        try:
            fieldnames = list(row)
            if ledger.exists():
                # Read text cells exactly: schema expansion must preserve historical scores.
                with ledger.open(newline="") as handle:
                    reader = csv.DictReader(handle)
                    fieldnames = reader.fieldnames
                    previous_rows = list(reader)
                if any(old["experiment_id"] == row["experiment_id"] for old in previous_rows):
                    raise ValueError("Experiment ID is already registered")
                added = [key for key in row if key not in fieldnames]
                missing = [key for key in fieldnames if key not in row]
                if any(not re.fullmatch(r"fold_\d+_rmse", key) for key in added + missing):
                    raise ValueError("Ledger schema changed beyond fold columns; migrate explicitly")
                if added:
                    # One-time backup plus atomic replacement; old rows only gain empty columns.
                    backup = folder / "experiment_log_before_10fold.csv"
                    if not backup.exists():
                        shutil.copyfile(ledger, backup)
                    fieldnames = fieldnames + added
                    temporary = folder / ".experiment_log.expanding.csv"
                    with temporary.open("w", newline="") as handle:
                        writer = csv.DictWriter(handle, fieldnames=fieldnames)
                        writer.writeheader()
                        writer.writerows(previous_rows)
                        handle.flush()
                        os.fsync(handle.fileno())
                    os.replace(temporary, ledger)
            with ledger.open("a", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                if handle.tell() == 0:
                    writer.writeheader()
                writer.writerow(row)
                handle.flush()
                os.fsync(handle.fileno())
        finally:
            lock.unlink()

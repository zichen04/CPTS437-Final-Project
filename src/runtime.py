"""Dependency records and RNG snapshots for experiment recovery."""

import platform
import hashlib
import random
import re
import subprocess
import sys
from importlib.metadata import distributions
from pathlib import Path

import numpy as np
import torch


def dependency_versions():
    return {
        "python": platform.python_version(),
        **{re.sub(r"[-_.]+", "-", distribution.metadata["Name"]).lower(): distribution.version
           for distribution in distributions() if distribution.metadata["Name"]},
    }


def training_source_hashes():
    root = Path(__file__).resolve().parent
    names = [
        "sac_experiment.py", "runtime.py", "checkpoints.py", "envs.py", "evaluate.py",
        "methods/dynamics.py", "methods/model_based.py", "methods/curiosity.py",
    ]
    return {name: hashlib.sha256((root / name).read_text(encoding="utf-8").encode()).hexdigest() for name in names}


def save_dependency_snapshot(output_dir):
    frozen = subprocess.run(
        [sys.executable, "-m", "pip", "freeze"], check=True,
        capture_output=True, text=True,
    ).stdout
    (output_dir / "requirements.lock.txt").write_text(frozen, encoding="utf-8")


def capture_rng():
    return {
        "python": random.getstate(), "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])

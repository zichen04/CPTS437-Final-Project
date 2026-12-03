"""Periodic SAC recovery snapshots, published only after every file is written.

Recovery restores policy/optimizers, replay, callbacks, curiosity, and RNG state.
It starts the next seeded episode; portable PyBullet physics state is not saved.
Load only snapshots produced by this project, since replay/trainer files use pickle.
"""

import hashlib
import json
import os
import pickle
import shutil
import uuid
from pathlib import Path

import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback

from src.envs import EpisodeSeedWrapper
from src.methods.curiosity import CuriosityWrapper
from src.runtime import capture_rng


def find_wrapper(env, wrapper_type):
    while env is not None:
        if isinstance(env, wrapper_type):
            return env
        env = getattr(env, "env", None)
    return None


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_checkpoint(path):
    path = Path(path)
    if path.is_dir() and (path / "latest.json").exists():
        path = path / "latest.json"
    if path.name == "latest.json":
        path = path.parent / json.loads(path.read_text(encoding="utf-8"))["checkpoint"]
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format_version") != 1:
        raise ValueError("Unsupported recovery snapshot format.")
    for name, expected in manifest["sha256"].items():
        if file_digest(path / name) != expected:
            raise ValueError(f"Incomplete or corrupted recovery file: {name}")
    return path


class RecoveryCallback(BaseCallback):
    def __init__(self, train_env, output_dir, config, evaluation, dynamics, frequency):
        super().__init__()
        self.train_env = train_env
        self.output_dir = output_dir
        self.config = config
        self.evaluation = evaluation
        self.dynamics = dynamics
        self.frequency = frequency
        self.last_checkpoint = 0
        self.last_health_check = -250
        self.latest = None

    def _on_step(self):
        observations = self.locals["new_obs"]
        if not all(np.isfinite(value).all() for value in observations.values()):
            raise FloatingPointError("Non-finite real observation; stop and inspect the run.")
        if not np.isfinite(self.locals["rewards"]).all():
            raise FloatingPointError("Non-finite real reward; stop and inspect the run.")
        return True

    def _on_rollout_start(self):
        # Previous step's transition and gradient update are complete here.
        if self.num_timesteps - self.last_health_check >= 250:
            self._check_parameters()
            if (
                self.dynamics is not None
                and self.num_timesteps > self.model.learning_starts + 250
                and self.model.replay_buffer.synthetic_samples_consumed == 0
            ):
                raise RuntimeError("SAC has consumed no synthetic samples; inspect the replay setup.")
            self.last_health_check = self.num_timesteps
        if self.num_timesteps - self.last_checkpoint >= self.frequency:
            self.save()

    def _check_parameters(self):
        parameters = list(self.model.policy.parameters())
        if self.model.log_ent_coef is not None:
            parameters.append(self.model.log_ent_coef)
        if not all(torch.isfinite(parameter).all() for parameter in parameters):
            raise FloatingPointError("Non-finite SAC parameters; recover the previous snapshot.")

    def save(self):
        self._check_parameters()
        parent = self.output_dir / "checkpoints"
        parent.mkdir(parents=True, exist_ok=True)
        destination = parent / f"step_{self.model.num_timesteps:09d}"
        if destination.exists():
            return
        pending = parent / f".incomplete_{uuid.uuid4().hex}"
        pending.mkdir()
        seed_wrapper = find_wrapper(self.train_env, EpisodeSeedWrapper)
        curiosity = find_wrapper(self.train_env, CuriosityWrapper)
        state = {
            "real_steps": self.model.num_timesteps,
            "rng": capture_rng(),
            "next_episode_seed": seed_wrapper.next_seed,
            "evaluation": self.evaluation.state_dict(),
            "dynamics": self.dynamics.state_dict() if self.dynamics else None,
            "curiosity": None if curiosity is None else {
                "model": curiosity.dynamics.state_dict(),
                "optimizer": curiosity.optimizer.state_dict(),
                "buffer": curiosity.buffer, "step_count": curiosity.step_count,
            },
        }
        self.model.save(str(pending / "policy"))
        self.model.save_replay_buffer(pending / "replay.pkl")
        with (pending / "trainer.pkl").open("wb") as file:
            pickle.dump(state, file, protocol=pickle.HIGHEST_PROTOCOL)
        (pending / "config.json").write_text(json.dumps(self.config, indent=2), encoding="utf-8")
        names = ["policy.zip", "replay.pkl", "trainer.pkl", "config.json"]
        for name in ("requirements.lock.txt", "dynamics_metrics.csv", "best_policy.zip"):
            source = self.output_dir / name
            if source.exists():
                shutil.copy2(source, pending / name)
                names.append(name)
        manifest = {
            "format_version": 1, "real_steps": self.model.num_timesteps,
            "sha256": {name: file_digest(pending / name) for name in names},
        }
        (pending / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        os.replace(pending, destination)
        pointer = parent / "latest.pending.json"
        pointer.write_text(json.dumps({"checkpoint": destination.name}), encoding="utf-8")
        os.replace(pointer, parent / "latest.json")
        self.last_checkpoint = self.model.num_timesteps
        self.latest = destination
        print(f"Recovery snapshot: {destination}", flush=True)

    def _on_training_end(self):
        self.save()

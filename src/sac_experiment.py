"""Train a matched SAC baseline, curiosity agent, or agent using model rollouts.

Run from the repository root. Each invocation runs one method and one seed;
use separate output directories to keep comparisons and reruns separate.
"""

import argparse
import csv
import json
import pickle
import shutil
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import set_random_seed

from src.envs import EpisodeSeedWrapper, goal_start_for_env, make_env, make_training_env
from src.evaluate import evaluate_agent
from src.methods.model_based import DynamicsRolloutCallback, MixedReplayBuffer
from src.methods.curiosity import CuriosityWrapper
from src.checkpoints import RecoveryCallback, find_wrapper, resolve_checkpoint
from src.runtime import dependency_versions, restore_rng, save_dependency_snapshot, training_source_hashes


class EvaluationCallback(BaseCallback):
    """Evaluate on a separate task-reward environment at fixed real-step counts."""

    def __init__(self, env, output_dir, *, frequency, episodes, seed, total_steps):
        super().__init__()
        self.env = env
        self.output_dir = output_dir
        self.frequency = frequency
        self.episodes = episodes
        self.seed = seed
        self.total_steps = total_steps
        self.best_success = -1.0
        self.best_return = -float("inf")
        self.rows = []
        self.elapsed_before_resume = 0.0

    def _evaluate(self):
        metrics = evaluate_agent(self.model, self.env, self.episodes, self.seed)
        row = {
            "real_steps": self.num_timesteps,
            "elapsed_seconds": self.elapsed_before_resume + time.perf_counter() - self.started,
            "policy_updates": self.model._n_updates,
            "synthetic_samples_consumed": getattr(self.model.replay_buffer, "synthetic_samples_consumed", 0),
            **metrics,
        }
        self.rows.append(row)
        path = self.output_dir / "evaluations.csv"
        with path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(row))
            if file.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        if (metrics["success_rate"], metrics["mean_return"]) > (
            self.best_success, self.best_return
        ):
            self.best_success = metrics["success_rate"]
            self.best_return = metrics["mean_return"]
            self.model.save(str(self.output_dir / "best_policy"))
        print(
            f"Real steps {self.num_timesteps}: "
            f"success={metrics['success_rate']:.1%}, "
            f"task return={metrics['mean_return']:.3f}"
        )

    def _on_training_start(self) -> None:
        self.started = time.perf_counter()
        # Restored history is copied to the new run before continuing.
        if self.rows:
            with (self.output_dir / "evaluations.csv").open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=list(self.rows[0]))
                writer.writeheader()
                writer.writerows(self.rows)
        else:
            self._evaluate()

    def _on_step(self) -> bool:
        # The final evaluation runs after the final policy update instead.
        if self.num_timesteps % self.frequency == 0 and self.num_timesteps < self.total_steps:
            self._evaluate()
        return True

    def _on_training_end(self) -> None:
        self._evaluate()

    def state_dict(self):
        return {
            "rows": self.rows, "best_success": self.best_success,
            "best_return": self.best_return,
            "elapsed": self.elapsed_before_resume + time.perf_counter() - self.started,
        }

    def load_state_dict(self, state):
        self.rows = state["rows"]
        self.best_success = state["best_success"]
        self.best_return = state["best_return"]
        self.elapsed_before_resume = state["elapsed"]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=["baseline", "curiosity", "dynamics"], default="dynamics")
    parser.add_argument("--env-id", default="PandaReach-v3")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--total-timesteps", type=int, default=100_000)
    parser.add_argument("--learning-starts", type=int, default=1_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--buffer-size", type=int, default=50_000)
    parser.add_argument("--eval-freq", type=int, default=5_000)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--curiosity-beta", type=float, default=0.1)
    parser.add_argument("--model-train-freq", type=int, default=1_000)
    parser.add_argument("--model-epochs", type=int, default=10)
    parser.add_argument("--model-max-transitions", type=int, default=5_000)
    parser.add_argument("--rollout-freq", type=int, default=250)
    parser.add_argument("--rollout-starts", type=int, default=128)
    parser.add_argument("--rollout-horizon", type=int, default=1)
    parser.add_argument("--real-fraction", type=float, default=0.5)
    parser.add_argument("--synthetic-buffer-size", type=int, default=10_000)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    parser.add_argument("--checkpoint-freq", type=int, default=10_000)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    early = argparse.ArgumentParser(add_help=False)
    early.add_argument("--resume-from", type=Path)
    preliminary, _ = early.parse_known_args()
    saved_config = None
    if preliminary.resume_from:
        checkpoint = resolve_checkpoint(preliminary.resume_from)
        saved_config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
        parser.set_defaults(**{
            key: value for key, value in saved_config.items()
            if key in {action.dest for action in parser._actions}
            and key not in {"output_dir", "resume_from"}
        })
    args = parser.parse_args()
    positive = (
        args.total_timesteps, args.learning_starts, args.batch_size, args.buffer_size,
        args.eval_freq, args.eval_episodes, args.model_train_freq, args.model_epochs,
        args.model_max_transitions, args.rollout_freq, args.rollout_starts,
        args.rollout_horizon, args.synthetic_buffer_size,
        args.checkpoint_freq,
    )
    if min(positive) < 1 or args.batch_size < 2 or args.model_max_transitions < 2:
        parser.error("Counts must be positive; batch size and model data cap must be at least 2.")
    if args.total_timesteps <= args.learning_starts or args.buffer_size < 2:
        parser.error("Training must exceed warm-up; real replay capacity must be at least 2.")
    if not 0 < args.real_fraction <= 1 or not np.isfinite(args.curiosity_beta) or args.curiosity_beta < 0:
        parser.error("Require 0 < real_fraction <= 1 and a finite, nonnegative curiosity beta.")
    if args.method == "dynamics" and int(args.batch_size * (1 - args.real_fraction)) < 1:
        parser.error("Dynamics runs must sample at least one synthetic transition per batch.")
    if saved_config:
        for key, value in vars(args).items():
            if key not in {"output_dir", "resume_from", "total_timesteps", "device"} and value != saved_config[key]:
                parser.error(f"Cannot change {key} while recovering an experiment.")
    if args.output_dir.exists() and (
        not args.output_dir.is_dir() or any(args.output_dir.iterdir())
    ):
        parser.error("Choose an empty output directory to avoid overwriting an earlier run.")
    return args


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config["versions"] = dependency_versions()
    config["source_sha256"] = training_source_hashes()
    save_dependency_snapshot(args.output_dir)
    (args.output_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    set_random_seed(args.seed)
    started = time.perf_counter()
    train_env = make_training_env(
        args.env_id, use_curiosity=args.method == "curiosity",
        curiosity_beta=args.curiosity_beta,
        seed=args.seed,
    )
    eval_env = None
    dynamics_callback = None
    try:
        eval_env = make_env(args.env_id)
        extra = {}
        if args.method == "dynamics":
            # Check the task API before starting a long training run.
            task = train_env.unwrapped.task
            goal_start = goal_start_for_env(train_env)
            probe, _ = train_env.reset(seed=args.seed)
            float(task.compute_reward(probe["achieved_goal"], probe["desired_goal"], {}))
            bool(task.is_success(probe["achieved_goal"], probe["desired_goal"]))
            extra = {
                "replay_buffer_class": MixedReplayBuffer,
                "replay_buffer_kwargs": {
                    "real_fraction": args.real_fraction,
                    "synthetic_buffer_size": args.synthetic_buffer_size,
                },
            }
            dynamics_callback = DynamicsRolloutCallback(
                task, args.output_dir, learning_starts=args.learning_starts,
                model_train_freq=args.model_train_freq, model_epochs=args.model_epochs,
                model_max_transitions=args.model_max_transitions,
                rollout_freq=args.rollout_freq, rollout_starts=args.rollout_starts,
                rollout_horizon=args.rollout_horizon, seed=args.seed,
                goal_start=goal_start,
            )
        if args.resume_from:
            checkpoint = resolve_checkpoint(args.resume_from)
            previous_config = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
            if previous_config["source_sha256"] != config["source_sha256"]:
                raise ValueError("Recovery requires the original training source bundle.")
            for name in ("stable-baselines3", "panda-gym", "gymnasium", "torch", "numpy", "pybullet", "scipy"):
                if previous_config["versions"].get(name) != config["versions"].get(name):
                    raise ValueError(f"Recovery requires the saved {name} version; see requirements.lock.txt.")
            with (checkpoint / "trainer.pkl").open("rb") as file:
                recovered = pickle.load(file)
            if args.total_timesteps <= recovered["real_steps"]:
                raise ValueError("The target step count must exceed the checkpoint step count.")
            model = SAC.load(checkpoint / "policy.zip", env=train_env, device=args.device, force_reset=True)
            model.load_replay_buffer(checkpoint / "replay.pkl")
            if isinstance(model.replay_buffer, MixedReplayBuffer):
                model.replay_buffer.synthetic.device = model.device
            seed_wrapper = find_wrapper(train_env, EpisodeSeedWrapper)
            seed_wrapper.next_seed = recovered["next_episode_seed"]
            model.get_env().seed(seed_wrapper.next_seed)
            if dynamics_callback is not None:
                dynamics_callback.load_state_dict(recovered["dynamics"])
            curiosity = find_wrapper(train_env, CuriosityWrapper)
            if curiosity is not None:
                saved = recovered["curiosity"]
                curiosity.dynamics.load_state_dict(saved["model"])
                curiosity.optimizer.load_state_dict(saved["optimizer"])
                curiosity.buffer = saved["buffer"]
                curiosity.step_count = saved["step_count"]
            for name in ("dynamics_metrics.csv", "best_policy.zip"):
                if (checkpoint / name).exists():
                    shutil.copy2(checkpoint / name, args.output_dir / name)
        else:
            model = SAC(
                "MultiInputPolicy", train_env, seed=args.seed, device=args.device,
                learning_rate=3e-4, buffer_size=args.buffer_size,
                learning_starts=args.learning_starts, batch_size=args.batch_size,
                train_freq=1, gradient_steps=1,
                policy_kwargs={"net_arch": [128, 128]}, verbose=1, **extra,
            )
        evaluation = EvaluationCallback(
            eval_env, args.output_dir, frequency=args.eval_freq,
            episodes=args.eval_episodes, seed=args.seed, total_steps=args.total_timesteps,
        )
        callbacks = [evaluation]
        if dynamics_callback is not None:
            callbacks.append(dynamics_callback)
        recovery = RecoveryCallback(
            train_env, args.output_dir, config, evaluation, dynamics_callback,
            frequency=args.checkpoint_freq,
        )
        callbacks.append(recovery)
        if args.resume_from:
            evaluation.load_state_dict(recovered["evaluation"])
            recovery.last_checkpoint = recovered["real_steps"]
            restore_rng(recovered["rng"])
        model.learn(
            total_timesteps=args.total_timesteps - model.num_timesteps,
            callback=callbacks, reset_num_timesteps=not bool(args.resume_from),
        )
        model.save(str(args.output_dir / "final_policy"))
        summary = {
            "method": args.method, "env_id": args.env_id, "seed": args.seed,
            "real_training_steps": model.num_timesteps,
            "elapsed_seconds_including_evaluation": evaluation.elapsed_before_resume + time.perf_counter() - started,
            "final_evaluation": evaluation.rows[-1],
            "model_updates": dynamics_callback.model_updates if dynamics_callback else 0,
            "synthetic_transitions_generated": dynamics_callback.synthetic_generated if dynamics_callback else 0,
            "synthetic_samples_consumed": getattr(model.replay_buffer, "synthetic_samples_consumed", 0),
            "real_samples_consumed": getattr(
                model.replay_buffer, "real_samples_consumed", model._n_updates * args.batch_size
            ),
            "policy_updates": model._n_updates,
            "resumed_from": str(args.resume_from) if args.resume_from else None,
            "latest_checkpoint": str(recovery.latest),
        }
        (args.output_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved run to {args.output_dir}")
    finally:
        train_env.close()
        if eval_env is not None:
            eval_env.close()


if __name__ == "__main__":
    main()

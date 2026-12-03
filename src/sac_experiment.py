"""Train a matched SAC baseline, curiosity agent, or agent using model rollouts.

Run from the repository root. Each invocation runs one method and one seed;
use separate output directories to keep comparisons and reruns separate.
"""

import argparse
import csv
import json
import platform
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import set_random_seed

from src.envs import make_env, make_training_env
from src.evaluate import evaluate_agent
from src.methods.model_based import DynamicsRolloutCallback, MixedReplayBuffer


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

    def _evaluate(self):
        metrics = evaluate_agent(self.model, self.env, self.episodes, self.seed)
        row = {
            "real_steps": self.num_timesteps,
            "elapsed_seconds": time.perf_counter() - self.started,
            **metrics,
        }
        self.rows.append(row)
        path = self.output_dir / "evaluations.csv"
        with path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(row))
            if len(self.rows) == 1:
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
        self._evaluate()

    def _on_step(self) -> bool:
        # The final evaluation runs after the final policy update instead.
        if self.num_timesteps % self.frequency == 0 and self.num_timesteps < self.total_steps:
            self._evaluate()
        return True

    def _on_training_end(self) -> None:
        self._evaluate()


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
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    positive = (
        args.total_timesteps, args.learning_starts, args.batch_size, args.buffer_size,
        args.eval_freq, args.eval_episodes, args.model_train_freq, args.model_epochs,
        args.model_max_transitions, args.rollout_freq, args.rollout_starts,
        args.rollout_horizon, args.synthetic_buffer_size,
    )
    if min(positive) < 1 or args.batch_size < 2 or args.model_max_transitions < 2:
        parser.error("Counts must be positive; batch size and model data cap must be at least 2.")
    if args.total_timesteps <= args.learning_starts or args.buffer_size < 2:
        parser.error("Training must exceed warm-up; real replay capacity must be at least 2.")
    if not 0 < args.real_fraction <= 1 or not np.isfinite(args.curiosity_beta) or args.curiosity_beta < 0:
        parser.error("Require 0 < real_fraction <= 1 and a finite, nonnegative curiosity beta.")
    if args.output_dir.exists() and (
        not args.output_dir.is_dir() or any(args.output_dir.iterdir())
    ):
        parser.error("Choose an empty output directory to avoid overwriting an earlier run.")
    return args


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config["versions"] = {
        "python": platform.python_version(),
        **{name: version(name) for name in ("stable-baselines3", "panda-gym", "gymnasium", "torch", "numpy")},
    }
    (args.output_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    set_random_seed(args.seed)
    started = time.perf_counter()
    train_env = make_training_env(
        args.env_id, use_curiosity=args.method == "curiosity",
        curiosity_beta=args.curiosity_beta,
    )
    eval_env = None
    dynamics_callback = None
    try:
        eval_env = make_env(args.env_id)
        extra = {}
        if args.method == "dynamics":
            # Check the task API before starting a long training run.
            task = train_env.unwrapped.task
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
            )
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
        model.learn(total_timesteps=args.total_timesteps, callback=callbacks)
        model.save(str(args.output_dir / "final_policy"))
        summary = {
            "method": args.method, "env_id": args.env_id, "seed": args.seed,
            "real_training_steps": model.num_timesteps,
            "elapsed_seconds_including_evaluation": time.perf_counter() - started,
            "final_evaluation": evaluation.rows[-1],
            "model_updates": dynamics_callback.model_updates if dynamics_callback else 0,
            "synthetic_transitions_generated": dynamics_callback.synthetic_generated if dynamics_callback else 0,
        }
        (args.output_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"Saved run to {args.output_dir}")
    finally:
        train_env.close()
        if eval_env is not None:
            eval_env.close()


if __name__ == "__main__":
    main()

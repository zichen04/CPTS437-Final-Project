"""Collect PandaReach transitions, fit dynamics, and measure rollout error.

Run from the repository root with:
    python -m src.dynamics_experiment --output-dir runs/dynamics_seed42
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import panda_gym  # noqa: F401 - registers PandaReach with Gymnasium
import torch

from src.methods.dynamics import (
    Transition,
    copy_observation,
    dynamic_state,
    fit_dynamics,
    imagine_rollout,
    dynamics_checkpoint,
)
from src.envs import goal_start_for_env
from src.runtime import dependency_versions, save_dependency_snapshot


def collect_episodes(env: gym.Env, count: int, seed: int) -> list[list[Transition]]:
    """Gather real transitions with seeded random actions."""
    env.action_space.seed(seed)
    episodes: list[list[Transition]] = []
    for episode_index in range(count):
        observation, _ = env.reset(seed=seed + episode_index)
        transitions: list[Transition] = []
        done = False
        while not done:
            action = np.asarray(env.action_space.sample(), dtype=np.float32)
            next_observation, _, terminated, truncated, _ = env.step(action)
            transitions.append(
                Transition(
                    observation=copy_observation(observation),
                    action=action.copy(),
                    next_observation=copy_observation(next_observation),
                )
            )
            observation = next_observation
            done = bool(terminated or truncated)
        episodes.append(transitions)
    return episodes


def split_episodes(
    episodes: list[list[Transition]], train_fraction: float, seed: int
) -> tuple[list[list[Transition]], list[list[Transition]]]:
    """Keep complete episodes together to avoid train/evaluation leakage."""
    if len(episodes) < 2 or not 0.0 < train_fraction < 1.0:
        raise ValueError("Use at least two episodes and 0 < train_fraction < 1.")
    indices = np.random.default_rng(seed).permutation(len(episodes))
    train_count = max(1, min(len(episodes) - 1, int(len(episodes) * train_fraction)))
    return (
        [episodes[index] for index in indices[:train_count]],
        [episodes[index] for index in indices[train_count:]],
    )


def rollout_metrics(
    model,
    held_out_episodes: list[list[Transition]],
    horizons: list[int],
    max_windows: int,
    seed: int,
    reward_fn,
    success_fn,
) -> list[dict[str, float | int]]:
    """Compare imagined open-loop states with real held-out trajectories."""
    rng = np.random.default_rng(seed)
    goal_slice = slice(model.goal_start, model.goal_start + 3)
    rows: list[dict[str, float | int]] = []

    for horizon in horizons:
        if horizon < 1:
            raise ValueError("Rollout horizons must be positive.")
        windows = [
            (episode, start)
            for episode in held_out_episodes
            for start in range(len(episode) - horizon + 1)
        ]
        if not windows:
            raise ValueError(f"No held-out episode has {horizon} transitions.")
        chosen = rng.choice(len(windows), size=min(len(windows), max_windows), replace=False)

        predicted_states = []
        true_states = []
        unchanged_states = []
        for index in chosen:
            episode, start = windows[int(index)]
            first_observation = episode[start].observation
            actions = [step.action for step in episode[start : start + horizon]]
            imagined = imagine_rollout(
                model,
                first_observation,
                actions,
                reward_fn,
                success_fn,
                stop_on_success=False,
            )
            predicted_states.append(dynamic_state(imagined[-1].next_observation))
            true_states.append(
                dynamic_state(episode[start + horizon - 1].next_observation)
            )
            unchanged_states.append(dynamic_state(first_observation))

        predicted = np.stack(predicted_states)
        actual = np.stack(true_states)
        unchanged = np.stack(unchanged_states)
        rows.append(
            {
                "horizon": horizon,
                "windows": len(chosen),
                "model_state_rmse": float(np.sqrt(np.mean((predicted - actual) ** 2))),
                "unchanged_state_rmse": float(np.sqrt(np.mean((unchanged - actual) ** 2))),
                "model_goal_rmse": float(
                    np.sqrt(np.mean((predicted[:, goal_slice] - actual[:, goal_slice]) ** 2))
                ),
                "unchanged_goal_rmse": float(
                    np.sqrt(np.mean((unchanged[:, goal_slice] - actual[:, goal_slice]) ** 2))
                ),
            }
        )

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-id", default="PandaReach-v3")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--train-fraction", type=float, default=0.8)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--horizons", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument("--max-windows", type=int, default=200)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/dynamics_seed42"))
    args = parser.parse_args()

    if args.episodes < 2 or args.max_windows < 1:
        parser.error("--episodes must be at least 2 and --max-windows must be positive.")
    if args.epochs < 1 or args.batch_size < 1 or any(h < 1 for h in args.horizons):
        parser.error("Epochs, batch size, and horizons must be positive.")
    if not 0 < args.train_fraction < 1:
        parser.error("Require 0 < train_fraction < 1.")
    if args.output_dir.exists() and (
        not args.output_dir.is_dir() or any(args.output_dir.iterdir())
    ):
        parser.error("Choose an empty output directory; existing pilot results will not be overwritten.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_dependency_snapshot(args.output_dir)

    started = time.perf_counter()
    env = gym.make(args.env_id)
    try:
        task = env.unwrapped.task
        goal_start = goal_start_for_env(env)
        reward_fn = lambda achieved, desired: task.compute_reward(
            achieved, desired, {}
        )
        success_fn = lambda achieved, desired: task.is_success(achieved, desired)
        probe, _ = env.reset(seed=args.seed)
        achieved, desired = probe['achieved_goal'], probe['desired_goal']
        float(reward_fn(achieved, desired))
        bool(success_fn(achieved, desired))

        episodes = collect_episodes(env, args.episodes, args.seed)
        training_episodes, held_out_episodes = split_episodes(
            episodes, args.train_fraction, args.seed
        )
        training_transitions = [
            transition for episode in training_episodes for transition in episode
        ]
        model, training_loss = fit_dynamics(
            training_transitions,
            epochs=args.epochs,
            batch_size=args.batch_size,
            seed=args.seed,
            goal_start=goal_start,
        )

        rows = rollout_metrics(
            model,
            held_out_episodes,
            args.horizons,
            args.max_windows,
            args.seed,
            reward_fn,
            success_fn,
        )
    finally:
        env.close()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "rollout_metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    torch.save(
        dynamics_checkpoint(model),
        args.output_dir / "dynamics_model.pt",
    )
    summary = {
        "env_id": args.env_id,
        "seed": args.seed,
        "training_episodes": len(training_episodes),
        "held_out_episodes": len(held_out_episodes),
        "training_transitions": len(training_transitions),
        "held_out_transitions": sum(len(episode) for episode in held_out_episodes),
        "epochs": args.epochs,
        "final_normalized_training_loss": training_loss,
        "elapsed_seconds": time.perf_counter() - started,
        "model_format_version": 2,
        "goal_start": model.goal_start,
        "versions": dependency_versions(),
    }
    (args.output_dir / "run_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    print(f"Saved model and metrics to {args.output_dir}")
    print(f"Training transitions: {summary['training_transitions']}")
    for row in rows:
        print(
            f"H={row['horizon']}: goal RMSE model={row['model_goal_rmse']:.4f}, "
            f"unchanged={row['unchanged_goal_rmse']:.4f} ({row['windows']} windows)"
        )


if __name__ == "__main__":
    main()

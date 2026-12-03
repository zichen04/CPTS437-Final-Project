"""Run the original PPO comparison: python -m src.train.

This entry point preserves the starter baseline/curiosity experiment. Model-based
policy training will have a separate entry point using an off-policy learner.
"""

import argparse
import csv
import random
from pathlib import Path

import numpy as np
import torch
from stable_baselines3.common.callbacks import EvalCallback

from src.config import PPOConfig
from src.envs import make_env, make_training_env
from src.evaluate import evaluate_agent
from src.methods.baseline import build_ppo


def run_experiment(
    name: str, use_curiosity: bool, config: PPOConfig | None = None
) -> dict[str, str | int | float]:
    config = config or PPOConfig()
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nStarting experiment: {name}")

    train_env = make_training_env(
        config.env_id,
        use_curiosity=use_curiosity,
        curiosity_beta=config.curiosity_beta,
        batch_size=config.batch_size,
        seed=config.seed,
    )
    eval_env = None
    try:
        eval_env = make_env(config.env_id)
        callback = EvalCallback(
            eval_env,
            best_model_save_path=str(output_dir / name / "best"),
            log_path=str(output_dir / name),
            eval_freq=config.eval_freq,
            n_eval_episodes=config.eval_episodes,
            deterministic=True,
            verbose=1,
        )
        model = build_ppo(train_env, config)
        model.learn(total_timesteps=config.total_timesteps, callback=callback)
        model.save(str(output_dir / f"{name}_final"))
        metrics = evaluate_agent(
            model, eval_env, episodes=config.eval_episodes, seed=config.seed
        )
        print(f"\nResults: {name}")
        print(f"Mean task return: {metrics['mean_return']:.3f}")
        print(f"Return std:       {metrics['std_return']:.3f}")
        print(f"Success rate:     {metrics['success_rate']:.1%}")
        return {"method": name, "timesteps": config.total_timesteps, **metrics}
    finally:
        train_env.close()
        if eval_env is not None:
            eval_env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-id", default="PandaReach-v3")
    parser.add_argument("--total-timesteps", type=int, default=100_000)
    parser.add_argument("--eval-freq", type=int, default=10_000)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default="results")
    args = parser.parse_args()
    if min(args.total_timesteps, args.eval_freq, args.eval_episodes) < 1:
        parser.error("Training steps, evaluation frequency, and episodes must be positive.")
    config = PPOConfig(**vars(args))

    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    random.seed(config.seed)
    results = [
        run_experiment("baseline_ppo", False, config),
        run_experiment("curiosity_ppo", True, config),
    ]
    csv_path = Path(config.output_dir) / "comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)

    print("\nFinal comparison")
    for result in results:
        print(result)
    print(f"\nResults saved to {csv_path}")


if __name__ == "__main__":
    main()

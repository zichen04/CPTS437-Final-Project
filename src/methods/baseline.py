"""Construct the original PPO learner with the starter hyperparameters."""

from stable_baselines3 import PPO

from src.config import PPOConfig


def build_ppo(env, config: PPOConfig) -> PPO:
    return PPO(
        "MultiInputPolicy",
        env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=config.batch_size,
        gamma=0.99,
        seed=config.seed,
        verbose=1,
    )

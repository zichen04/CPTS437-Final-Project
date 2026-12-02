"""Settings for the original PPO baseline and curiosity comparison."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PPOConfig:
    env_id: str = "PandaReach-v3"
    total_timesteps: int = 100_000
    eval_freq: int = 10_000
    eval_episodes: int = 10
    seed: int = 42
    curiosity_beta: float = 0.1
    batch_size: int = 64
    output_dir: str = "results"

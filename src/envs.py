"""Shared environment creation for training and task-reward evaluation."""

import gymnasium as gym
import panda_gym  # noqa: F401 - registers the Panda environments


def make_env(env_id: str = "PandaReach-v3") -> gym.Env:
    return gym.make(env_id)


def make_training_env(
    env_id: str = "PandaReach-v3",
    *,
    use_curiosity: bool = False,
    curiosity_beta: float = 0.1,
    batch_size: int = 64,
) -> gym.Env:
    env = make_env(env_id)
    if use_curiosity:
        from src.methods.curiosity import CuriosityWrapper

        try:
            env = CuriosityWrapper(env, beta=curiosity_beta, batch_size=batch_size)
        except Exception:
            env.close()
            raise
    return env

"""Shared environment creation for training and task-reward evaluation."""

import gymnasium as gym
import panda_gym  # noqa: F401 - registers the Panda environments


def make_env(env_id: str = "PandaReach-v3") -> gym.Env:
    return gym.make(env_id)


class EpisodeSeedWrapper(gym.Wrapper):
    """Supply explicit episode seeds even when SB3 automatically resets with None."""

    def __init__(self, env, seed=42):
        super().__init__(env)
        self.next_seed = seed

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.next_seed = int(seed)
        episode_seed = self.next_seed
        self.next_seed += 1
        return self.env.reset(seed=episode_seed, options=options)


def goal_start_for_env(env) -> int:
    """Select the known physical position used as the task's achieved goal.

    Reach uses robot position; object-position tasks use the first task fields,
    following the robot observation. Flip and Stack require other mappings.
    Real transitions are also checked against the mapping before model fitting.
    """
    task_name = type(env.unwrapped.task).__name__
    if task_name == "Reach":
        return 0
    if task_name in {"Push", "Slide", "PickAndPlace"}:
        return len(env.unwrapped.robot.get_obs())
    raise ValueError(f"No achieved-goal mapping implemented for {task_name}.")


def make_training_env(
    env_id: str = "PandaReach-v3",
    *,
    use_curiosity: bool = False,
    curiosity_beta: float = 0.1,
    batch_size: int = 64,
    seed: int = 42,
) -> gym.Env:
    env = EpisodeSeedWrapper(make_env(env_id), seed=seed)
    if use_curiosity:
        from src.methods.curiosity import CuriosityWrapper

        try:
            env = CuriosityWrapper(env, beta=curiosity_beta, batch_size=batch_size)
        except Exception:
            env.close()
            raise
    return env

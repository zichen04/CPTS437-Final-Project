"""Shared environment factory. Every method must use this so observations match.

Observation format (fixed for all methods): float32 vector
    concat(observation[6], desired_goal[3]) -> shape (9,)
Reward: panda-gym sparse reward (0 on success, -1 otherwise).
Success: info["is_success"] at the last step of an episode.
"""
import gymnasium as gym
import numpy as np
import panda_gym  # noqa: F401  (registers PandaReach-v3 etc.)


class FlatGoalObs(gym.ObservationWrapper):
    def __init__(self, env):
        super().__init__(env)
        spaces = env.observation_space.spaces
        dim = spaces["observation"].shape[0] + spaces["desired_goal"].shape[0]
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (dim,), np.float32)

    def observation(self, obs):
        return np.concatenate([obs["observation"], obs["desired_goal"]]).astype(np.float32)


def make_env(env_id: str = "PandaReach-v3"):
    return FlatGoalObs(gym.make(env_id))

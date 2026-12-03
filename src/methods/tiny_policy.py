"""Matched SAC architecture for the PandaReach initialization experiment.

The mean network is 6 -> 16 ReLU -> 3 (163 parameters). A separate trainable
log-standard-deviation head starts at a constant value in every condition.
The original SAC/dynamics experiment continues to use its existing architecture.

SB3 actor layout reference:
https://github.com/DLR-RM/stable-baselines3/blob/v2.7.1/stable_baselines3/sac/policies.py
"""

import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3 import SAC
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn


FEATURE_NAMES = (
    "goal_error_x", "goal_error_y", "goal_error_z",
    "end_effector_velocity_x", "end_effector_velocity_y", "end_effector_velocity_z",
)
INITIAL_LOG_STD = -1.0
HIDDEN_SIZE = 16


class ReachFeatures(BaseFeaturesExtractor):
    """Shared physical features in fixed order: desired-achieved, then velocity.

    Goal error is in metres; end-effector velocity is in metres per second.
    Both actor and critics receive these same features in every condition.
    """

    def __init__(self, observation_space):
        expected = {"observation": (6,), "achieved_goal": (3,), "desired_goal": (3,)}
        if not isinstance(observation_space, spaces.Dict) or set(observation_space.spaces) != set(expected):
            raise ValueError("Tiny Reach policy requires a PandaReach observation dictionary.")
        if any(observation_space[key].shape != shape for key, shape in expected.items()):
            raise ValueError("Tiny Reach policy requires physical observation size 6 and 3D goals.")
        super().__init__(observation_space, features_dim=6)

    def forward(self, observations):
        error = observations["desired_goal"] - observations["achieved_goal"]
        velocity = observations["observation"][..., 3:6]
        return torch.cat((error, velocity), dim=-1)


def mean_layers(model):
    """Locate only the supported actor layers; fail if the architecture differs."""
    actor = model.actor
    if (
        actor.use_sde or not isinstance(actor.features_extractor, ReachFeatures)
        or len(actor.latent_pi) != 2
        or not isinstance(actor.latent_pi[0], nn.Linear)
        or not isinstance(actor.latent_pi[1], nn.ReLU)
        or not isinstance(actor.mu, nn.Linear)
        or not isinstance(actor.log_std, nn.Linear)
    ):
        raise ValueError("Expected the shared tiny Reach SAC architecture without gSDE.")
    hidden = actor.latent_pi[0]
    if (
        (hidden.in_features, hidden.out_features) != (6, HIDDEN_SIZE)
        or (actor.mu.in_features, actor.mu.out_features) != (HIDDEN_SIZE, 3)
        or (actor.log_std.in_features, actor.log_std.out_features) != (HIDDEN_SIZE, 3)
    ):
        raise ValueError("Actor dimensions do not match the 6 -> 16 -> 3 contract.")
    return hidden, actor.mu


def build_tiny_sac(
    env, *, seed=42, device="cpu", learning_starts=1_000,
    buffer_size=50_000, batch_size=256,
):
    """Construct every initialization condition with the same learner settings."""
    if getattr(getattr(env, "spec", None), "id", None) != "PandaReach-v3":
        raise ValueError("The initialization experiment currently supports PandaReach-v3 only.")
    action_space = env.action_space
    if (
        not isinstance(action_space, spaces.Box) or action_space.shape != (3,)
        or not np.array_equal(action_space.low, np.full(3, -1.0))
        or not np.array_equal(action_space.high, np.full(3, 1.0))
    ):
        raise ValueError("Expected three end-effector displacement actions in [-1, 1].")
    model = SAC(
        "MultiInputPolicy", env, seed=seed, device=device,
        learning_rate=3e-4, buffer_size=buffer_size, batch_size=batch_size,
        learning_starts=learning_starts, train_freq=1, gradient_steps=1,
        policy_kwargs={
            "features_extractor_class": ReachFeatures,
            "net_arch": {"pi": [HIDDEN_SIZE], "qf": [128, 128]},
            "activation_fn": nn.ReLU,
            "share_features_extractor": False,
        },
        verbose=1,
    )
    mean_layers(model)
    # Zero weights make uncertainty independent of the differently initialized
    # hidden activations. Both uncertainty heads remain trainable afterward.
    with torch.no_grad():
        model.actor.log_std.weight.zero_()
        model.actor.log_std.bias.fill_(INITIAL_LOG_STD)
    return model

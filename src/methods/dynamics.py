"""Learn one-step PandaReach dynamics and generate short imagined rollouts.

This module does not update an RL policy. The imagined transitions are intended
for model validation now and for a later off-policy learner integration.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Sequence

import numpy as np
import torch
from torch import nn

Observation = Mapping[str, np.ndarray]
RewardFunction = Callable[[np.ndarray, np.ndarray], float]
SuccessFunction = Callable[[np.ndarray, np.ndarray], bool]


@dataclass(frozen=True)
class Transition:
    observation: dict[str, np.ndarray]
    action: np.ndarray
    next_observation: dict[str, np.ndarray]


@dataclass(frozen=True)
class ImaginedTransition:
    observation: dict[str, np.ndarray]
    action: np.ndarray
    next_observation: dict[str, np.ndarray]
    reward: float
    terminated: bool


def copy_observation(observation: Observation) -> dict[str, np.ndarray]:
    """Copy a goal-conditioned observation so stored transitions do not alias."""
    return {key: np.asarray(value, dtype=np.float32).copy()
            for key, value in observation.items()}


def dynamic_state(observation: Observation) -> np.ndarray:
    """Predict physical observation once; achieved_goal is derived from it."""
    return np.asarray(observation["observation"], dtype=np.float32)


class DeltaDynamics(nn.Module):
    """Predict the change in dynamic state caused by an action."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128, goal_start: int = 0):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.goal_start = goal_start
        if goal_start < 0 or goal_start + 3 > state_dim:
            raise ValueError("The physical observation must contain the 3D achieved goal.")
        self.network = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, state_dim),
        )
        self.register_buffer("input_mean", torch.zeros(state_dim + action_dim))
        self.register_buffer("input_std", torch.ones(state_dim + action_dim))
        self.register_buffer("delta_mean", torch.zeros(state_dim))
        self.register_buffer("delta_std", torch.ones(state_dim))

    def calibrate(
        self, states: torch.Tensor, actions: torch.Tensor, next_states: torch.Tensor
    ) -> None:
        """Fit scaling values on training transitions only."""
        inputs = torch.cat((states, actions), dim=1)
        deltas = next_states - states
        self.input_mean.copy_(inputs.mean(dim=0))
        self.input_std.copy_(inputs.std(dim=0, unbiased=False).clamp_min(1e-3))
        self.delta_mean.copy_(deltas.mean(dim=0))
        self.delta_std.copy_(deltas.std(dim=0, unbiased=False).clamp_min(1e-3))

    def normalized_delta(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        inputs = torch.cat((states, actions), dim=1)
        return self.network((inputs - self.input_mean) / self.input_std)

    def normalized_target(
        self, states: torch.Tensor, next_states: torch.Tensor
    ) -> torch.Tensor:
        return ((next_states - states) - self.delta_mean) / self.delta_std

    def forward(self, states: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        delta = self.normalized_delta(states, actions) * self.delta_std + self.delta_mean
        return states + delta

    @torch.no_grad()
    def predict_next(self, state: np.ndarray, action: np.ndarray) -> np.ndarray:
        """Return one predicted next state for a single state-action pair."""
        state_tensor = torch.as_tensor(state, dtype=torch.float32).reshape(1, -1)
        action_tensor = torch.as_tensor(action, dtype=torch.float32).reshape(1, -1)
        self.eval()
        return self(state_tensor, action_tensor).squeeze(0).cpu().numpy()


def fit_dynamics(
    transitions: Sequence[Transition],
    *,
    epochs: int = 40,
    batch_size: int = 256,
    learning_rate: float = 1e-3,
    seed: int = 42,
    goal_start: int = 0,
) -> tuple[DeltaDynamics, float]:
    """Train on real transitions; return the model and final normalized loss."""
    if not transitions:
        raise ValueError("At least one real transition is required.")
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be positive.")

    for transition in transitions:
        for observation in (transition.observation, transition.next_observation):
            physical_goal = dynamic_state(observation)[goal_start : goal_start + 3]
            if np.shape(observation["achieved_goal"]) != (3,) or not np.allclose(
                physical_goal, observation["achieved_goal"], rtol=0, atol=1e-6
            ):
                raise ValueError("The achieved-goal mapping does not match the real observations.")

    states = torch.as_tensor(
        np.stack([dynamic_state(t.observation) for t in transitions]),
        dtype=torch.float32,
    )
    actions = torch.as_tensor(
        np.stack([t.action for t in transitions]), dtype=torch.float32
    )
    next_states = torch.as_tensor(
        np.stack([dynamic_state(t.next_observation) for t in transitions]),
        dtype=torch.float32,
    )

    torch.manual_seed(seed)
    model = DeltaDynamics(states.shape[1], actions.shape[1], goal_start=goal_start)
    model.calibrate(states, actions, next_states)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    generator = torch.Generator().manual_seed(seed)
    final_loss = float("nan")

    for _ in range(epochs):
        model.train()
        permutation = torch.randperm(len(transitions), generator=generator)
        total_loss = 0.0
        for batch_indices in permutation.split(batch_size):
            prediction = model.normalized_delta(
                states[batch_indices], actions[batch_indices]
            )
            target = model.normalized_target(
                states[batch_indices], next_states[batch_indices]
            )
            loss = nn.functional.mse_loss(prediction, target)
            if not torch.isfinite(loss):
                raise FloatingPointError("Dynamics training produced a non-finite loss.")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch_indices)
        final_loss = total_loss / len(transitions)

    return model, final_loss


def imagine_rollout(
    model: DeltaDynamics,
    initial_observation: Observation,
    actions: Sequence[np.ndarray],
    reward_fn: RewardFunction,
    success_fn: SuccessFunction,
    *,
    stop_on_success: bool = True,
) -> list[ImaginedTransition]:
    """Predict consecutive transitions for a supplied action sequence.

    The desired goal stays fixed. Rewards and success are recomputed from the
    predicted achieved goal; the simulator is never stepped here.
    """
    current = copy_observation(initial_observation)
    if len(dynamic_state(current)) != model.state_dim:
        raise ValueError("The observation shape does not match the dynamics model.")

    imagined: list[ImaginedTransition] = []
    for action in actions:
        action_array = np.asarray(action, dtype=np.float32).copy()
        next_state = model.predict_next(dynamic_state(current), action_array)
        next_observation = copy_observation(current)
        next_observation["observation"] = next_state.copy()
        next_observation["achieved_goal"] = next_state[model.goal_start : model.goal_start + 3].copy()

        achieved = next_observation["achieved_goal"]
        desired = next_observation["desired_goal"]
        terminated = bool(success_fn(achieved, desired))
        reward = float(reward_fn(achieved, desired))
        imagined.append(
            ImaginedTransition(
                observation=current,
                action=action_array,
                next_observation=next_observation,
                reward=reward,
                terminated=terminated,
            )
        )
        current = next_observation
        if terminated and stop_on_success:
            break

    return imagined


def dynamics_checkpoint(model: DeltaDynamics) -> dict:
    return {
        "format_version": 2,
        "state_dim": model.state_dim,
        "action_dim": model.action_dim,
        "hidden_dim": model.hidden_dim,
        "goal_start": model.goal_start,
        "state_dict": model.state_dict(),
    }


def restore_dynamics(checkpoint: dict) -> DeltaDynamics:
    if checkpoint.get("format_version") != 2:
        raise ValueError("Old dynamics checkpoints predict redundant goal fields; retrain the model.")
    model = DeltaDynamics(
        checkpoint["state_dim"], checkpoint["action_dim"],
        checkpoint["hidden_dim"], checkpoint["goal_start"],
    )
    model.load_state_dict(checkpoint["state_dict"])
    return model

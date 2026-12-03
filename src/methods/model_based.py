"""Short model rollouts and separate real/synthetic replay for SAC.

This is a small MBPO-inspired method, using the existing deterministic predictor.
It does not reproduce MBPO's ensemble or uncertainty estimates. One training
environment is supported, without VecNormalize or HER.

SB3 integration references:
https://stable-baselines3.readthedocs.io/en/v2.7.1/_modules/stable_baselines3/common/buffers.html
https://stable-baselines3.readthedocs.io/en/v2.7.1/_modules/stable_baselines3/common/off_policy_algorithm.html
"""

import csv
from pathlib import Path

import numpy as np
import torch
from stable_baselines3.common.buffers import DictReplayBuffer
from stable_baselines3.common.callbacks import BaseCallback

from src.methods.dynamics import (
    Transition, dynamic_state, dynamics_checkpoint, fit_dynamics, imagine_rollout,
    restore_dynamics,
)


class MixedReplayBuffer(DictReplayBuffer):
    """Keep real data in the parent buffer; mix synthetic data only at sampling.

    A 0.5 real fraction gives half real, half imagined samples per SAC update.
    Until synthetic data exists, every sample is real. Both buffers store actions
    in SB3's scaled [-1, 1] convention, and preserve timeout bootstrapping.
    """

    def __init__(
        self, *args, real_fraction=0.5, synthetic_buffer_size=10_000, **kwargs
    ):
        if not 0 < real_fraction <= 1 or synthetic_buffer_size < 1:
            raise ValueError("Require 0 < real_fraction <= 1 and a positive capacity.")
        super().__init__(*args, **kwargs)
        if self.n_envs != 1:
            raise ValueError("Model-based replay currently supports one environment.")
        self.real_fraction = real_fraction
        self.real_samples_consumed = 0
        self.synthetic_samples_consumed = 0
        self.synthetic_samples_since_refit = 0
        self.synthetic = DictReplayBuffer(
            synthetic_buffer_size,
            self.observation_space,
            self.action_space,
            device=self.device,
            n_envs=1,
        )

    def sample(self, batch_size, env=None):
        if env is not None:
            raise ValueError("VecNormalize is not supported by this experiment.")
        synthetic_count = min(
            batch_size - 1, int(batch_size * (1 - self.real_fraction))
        )
        if self.synthetic.size() == 0 or synthetic_count <= 0:
            self.real_samples_consumed += batch_size
            return super().sample(batch_size)
        real = super().sample(batch_size - synthetic_count)
        synthetic = self.synthetic.sample(synthetic_count)
        self.real_samples_consumed += batch_size - synthetic_count
        self.synthetic_samples_consumed += synthetic_count
        self.synthetic_samples_since_refit += synthetic_count
        # _replace preserves optional fields in SB3's sample named tuple.
        return real._replace(
            observations={
                key: torch.cat((value, synthetic.observations[key]), dim=0)
                for key, value in real.observations.items()
            },
            next_observations={
                key: torch.cat((value, synthetic.next_observations[key]), dim=0)
                for key, value in real.next_observations.items()
            },
            actions=torch.cat((real.actions, synthetic.actions), dim=0),
            rewards=torch.cat((real.rewards, synthetic.rewards), dim=0),
            dones=torch.cat((real.dones, synthetic.dones), dim=0),
        )


class DynamicsRolloutCallback(BaseCallback):
    """Fit on real data, then generate short rollouts using the current policy.

    Work happens at rollout end, after SB3 has stored the newest real transition
    (including its terminal observation) and before SAC samples a training batch.
    The model is refit from scratch periodically on a capped real-data subset.
    Synthetic data is cleared after every refit to discard outdated predictions.
    """

    def __init__(
        self, task, output_dir: Path, *, learning_starts=1_000,
        model_train_freq=1_000, model_epochs=10, model_max_transitions=5_000,
        rollout_freq=250, rollout_starts=128, rollout_horizon=1, seed=42, goal_start=0,
    ):
        super().__init__()
        self.task = task
        self.output_dir = output_dir
        self.learning_starts = learning_starts
        self.model_train_freq = model_train_freq
        self.model_epochs = model_epochs
        self.model_max_transitions = model_max_transitions
        self.rollout_freq = rollout_freq
        self.rollout_starts = rollout_starts
        self.rollout_horizon = rollout_horizon
        self.seed = seed
        self.goal_start = goal_start
        self.rng = np.random.default_rng(seed + 10_000)
        self.dynamics = None
        self.model_updates = 0
        self.synthetic_generated = 0
        self.generated_since_refit = 0
        self.last_fit = 0
        self.last_rollout = 0
        self.training_loss = float("nan")
        self.validation_metrics = {}
        with torch.random.fork_rng():
            torch.manual_seed(seed + 20_000)
            self.action_rng = {
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            }

    def _on_step(self) -> bool:
        return True

    def _observation(self, arrays, index):
        return {key: values[index, 0].copy() for key, values in arrays.items()}

    def _fit(self, buffer):
        indices = self.rng.choice(
            buffer.size(), min(buffer.size(), self.model_max_transitions),
            replace=False,
        )
        transitions = [
            Transition(
                observation=self._observation(buffer.observations, index),
                action=self.model.policy.unscale_action(
                    buffer.actions[index, 0].reshape(1, -1)
                )[0],
                next_observation=self._observation(buffer.next_observations, index),
            )
            for index in indices
        ]
        validation_count = max(1, len(transitions) // 5)
        training = transitions[validation_count:]
        validation = transitions[:validation_count]
        # fit_dynamics seeds torch. Preserve SAC's CPU and CUDA RNG states.
        with torch.random.fork_rng():
            self.dynamics, self.training_loss = fit_dynamics(
                training, epochs=self.model_epochs, goal_start=self.goal_start,
                seed=self.seed + self.model_updates,
            )
        if not np.isfinite(self.training_loss):
            raise FloatingPointError("Dynamics training produced a non-finite loss.")
        predicted = np.stack([
            self.dynamics.predict_next(dynamic_state(t.observation), t.action)
            for t in validation
        ])
        actual = np.stack([dynamic_state(t.next_observation) for t in validation])
        unchanged = np.stack([dynamic_state(t.observation) for t in validation])
        goal = slice(self.goal_start, self.goal_start + 3)
        self.validation_metrics = {
            "held_out_transitions": validation_count,
            "held_out_state_rmse": float(np.sqrt(np.mean((predicted - actual) ** 2))),
            "held_out_goal_rmse": float(np.sqrt(np.mean((predicted[:, goal] - actual[:, goal]) ** 2))),
            "held_out_unchanged_goal_rmse": float(np.sqrt(np.mean((unchanged[:, goal] - actual[:, goal]) ** 2))),
        }
        if not np.isfinite(list(self.validation_metrics.values())).all():
            raise FloatingPointError("Dynamics validation produced non-finite predictions.")
        self.model_updates += 1
        self.last_fit = self.num_timesteps
        buffer.synthetic.reset()
        buffer.synthetic_samples_since_refit = 0
        self.generated_since_refit = 0

    def _generate(self, buffer):
        # Use a persistent, separate action-sampling stream for imagined data.
        with torch.random.fork_rng():
            torch.set_rng_state(self.action_rng["torch"])
            if self.action_rng["cuda"] and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(self.action_rng["cuda"])
            self._generate_with_isolated_rng(buffer)
            self.action_rng = {
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            }

    def _generate_with_isolated_rng(self, buffer):
        generated = 0
        rejected = 0
        for index in self.rng.integers(buffer.size(), size=self.rollout_starts):
            observation = self._observation(buffer.observations, index)
            for _ in range(self.rollout_horizon):
                action, _ = self.model.predict(observation, deterministic=False)
                imagined = imagine_rollout(
                    self.dynamics, observation, [action],
                    lambda achieved, desired: self.task.compute_reward(achieved, desired, {}),
                    lambda achieved, desired: self.task.is_success(achieved, desired),
                )[0]
                if not (
                    all(np.isfinite(value).all() for value in imagined.next_observation.values())
                    and np.isfinite(imagined.reward)
                    and buffer.observation_space.contains(imagined.next_observation)
                ):
                    rejected += 1
                    break
                buffer.synthetic.add(
                    {key: value[None] for key, value in observation.items()},
                    {key: value[None] for key, value in imagined.next_observation.items()},
                    self.model.policy.scale_action(action.reshape(1, -1)),
                    np.array([imagined.reward], dtype=np.float32),
                    np.array([imagined.terminated], dtype=np.float32),
                    [{}],
                )
                generated += 1
                observation = imagined.next_observation
                # Reaching the goal terminates standard panda-gym tasks.
                # Reaching the model rollout horizon does NOT terminate the MDP.
                if imagined.terminated:
                    break
        if generated == 0:
            raise RuntimeError("All model predictions were rejected; stop and inspect dynamics accuracy.")
        self.synthetic_generated += generated
        self.generated_since_refit += generated
        self.last_rollout = self.num_timesteps
        row = {
            "real_steps": self.num_timesteps,
            "model_updates": self.model_updates,
            "normalized_training_loss": self.training_loss,
            "generated_this_round": generated,
            "generated_total": self.synthetic_generated,
            "rejected_predictions": rejected,
            "synthetic_buffer_size": buffer.synthetic.size(),
            "real_samples_consumed": buffer.real_samples_consumed,
            "synthetic_samples_consumed": buffer.synthetic_samples_consumed,
            "synthetic_samples_since_refit": buffer.synthetic_samples_since_refit,
            "samples_per_generated_transition_since_refit": (
                buffer.synthetic_samples_since_refit / self.generated_since_refit
            ),
            **self.validation_metrics,
        }
        path = self.output_dir / "dynamics_metrics.csv"
        exists = path.exists()
        with path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(row))
            if not exists:
                writer.writeheader()
            writer.writerow(row)

    def _on_rollout_end(self) -> None:
        buffer = self.model.replay_buffer
        if not isinstance(buffer, MixedReplayBuffer):
            raise TypeError("Dynamics callback requires MixedReplayBuffer.")
        if self.num_timesteps < self.learning_starts or buffer.size() < 2:
            return
        refit = self.dynamics is None or self.num_timesteps - self.last_fit >= self.model_train_freq
        if refit:
            self._fit(buffer)
        if refit or self.num_timesteps - self.last_rollout >= self.rollout_freq:
            self._generate(buffer)

    def _on_training_end(self) -> None:
        if self.dynamics is not None:
            torch.save(
                dynamics_checkpoint(self.dynamics),
                self.output_dir / "dynamics_model.pt",
            )

    def state_dict(self):
        return {
            "dynamics": dynamics_checkpoint(self.dynamics) if self.dynamics else None,
            "rng": self.rng.bit_generator.state, "action_rng": self.action_rng,
            **{key: getattr(self, key) for key in (
                "model_updates", "synthetic_generated", "generated_since_refit", "last_fit", "last_rollout",
                "training_loss", "validation_metrics",
            )},
        }

    def load_state_dict(self, state):
        self.dynamics = restore_dynamics(state["dynamics"]) if state["dynamics"] else None
        self.rng.bit_generator.state = state["rng"]
        for key in ("action_rng", "model_updates", "synthetic_generated", "generated_since_refit", "last_fit",
                    "last_rollout", "training_loss", "validation_metrics"):
            setattr(self, key, state[key])

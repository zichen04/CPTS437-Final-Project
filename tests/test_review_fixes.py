"""Focused manual checks: python -m unittest discover -s tests -v.

These do not train an RL policy or start PyBullet. The Colab smoke and recovery
runs are still needed to validate the complete experiment in its target runtime.
"""

import json
import tempfile
import unittest
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces

from src.checkpoints import file_digest, resolve_checkpoint
from src.envs import EpisodeSeedWrapper
from src.methods.dynamics import DeltaDynamics, Transition, fit_dynamics, imagine_rollout
from src.methods.model_based import MixedReplayBuffer


def observation(position=0.0):
    return {
        "observation": np.array([position, 0, 0, 0, 0, 0], dtype=np.float32),
        "achieved_goal": np.array([position, 0, 0], dtype=np.float32),
        "desired_goal": np.ones(3, dtype=np.float32),
    }


class SeedRecorder(gym.Env):
    def __init__(self):
        self.seeds = []

    def reset(self, *, seed=None, options=None):
        self.seeds.append(seed)
        return observation(), {}


class ReviewFixTests(unittest.TestCase):
    def test_automatic_resets_receive_explicit_episode_seeds(self):
        raw = SeedRecorder()
        env = EpisodeSeedWrapper(raw, seed=42)
        env.reset()
        env.reset()
        env.reset(seed=90)
        env.reset()
        self.assertEqual(raw.seeds, [42, 43, 90, 91])

    def test_imagined_goal_is_derived_from_physical_position(self):
        model = DeltaDynamics(6, 3)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            model.delta_mean[0] = 0.1
        steps = imagine_rollout(
            model, observation(), [np.zeros(3), np.zeros(3)],
            lambda achieved, desired: -float(np.linalg.norm(achieved - desired)),
            lambda achieved, desired: False,
        )
        for step in steps:
            np.testing.assert_array_equal(
                step.next_observation["achieved_goal"], step.next_observation["observation"][:3]
            )
        self.assertAlmostEqual(float(steps[-1].next_observation["achieved_goal"][0]), 0.2)

    def test_incorrect_task_mapping_is_rejected_before_training(self):
        wrong = observation()
        wrong["achieved_goal"] = np.ones(3, dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "mapping"):
            fit_dynamics([Transition(wrong, np.zeros(3), wrong)], epochs=1)

    def test_synthetic_rewards_and_done_masks_reach_sampled_batches(self):
        obs_space = spaces.Dict({
            key: spaces.Box(-10, 10, shape=value.shape, dtype=np.float32)
            for key, value in observation().items()
        })
        buffer = MixedReplayBuffer(
            10, obs_space, spaces.Box(-1, 1, shape=(3,), dtype=np.float32),
            device="cpu", real_fraction=0.5,
        )
        real_obs = {key: value[None] for key, value in observation().items()}
        fake_obs = {key: value[None] for key, value in observation(0.5).items()}
        buffer.add(
            real_obs, real_obs, np.zeros((1, 3)), np.array([1.0]), np.array([1.0]),
            [{"TimeLimit.truncated": True}],
        )
        buffer.synthetic.add(fake_obs, fake_obs, np.zeros((1, 3)), np.array([9.0]), np.array([1.0]), [{}])
        batch = buffer.sample(8)
        synthetic = batch.rewards.flatten() == 9
        self.assertEqual(int(synthetic.sum()), 4)
        self.assertTrue(torch.all(batch.dones.flatten()[synthetic] == 1))
        self.assertTrue(torch.all(batch.dones.flatten()[~synthetic] == 0))
        self.assertTrue(torch.all(batch.observations["achieved_goal"][synthetic, 0] == 0.5))
        self.assertEqual(buffer.size(), 1)  # No synthetic contamination of real storage.
        self.assertEqual(buffer.synthetic_samples_consumed, 4)
        self.assertEqual(buffer.real_samples_consumed, 4)

    def test_corrupted_snapshot_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            payload = path / "trainer.pkl"
            payload.write_bytes(b"complete snapshot placeholder")
            (path / "manifest.json").write_text(json.dumps({
                "format_version": 1, "sha256": {"trainer.pkl": file_digest(payload)},
            }), encoding="utf-8")
            self.assertEqual(resolve_checkpoint(path), path)
            payload.write_bytes(b"truncated")
            with self.assertRaisesRegex(ValueError, "corrupted"):
                resolve_checkpoint(path)


if __name__ == "__main__":
    unittest.main()

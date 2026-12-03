"""Manual initialization checks; no LLM inference, RL training, or physics.

Run after installing requirements:
    python -m unittest discover -s tests -p test_llm_init.py -v
"""

import copy
import json
import tempfile
import unittest
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces
from gymnasium.envs.registration import EnvSpec

from src.methods.llm_init import (
    apply_proposal, export_mean_weights, load_proposal, parse_proposal,
    proportional_proposal, proposal_digest, save_proposal, validate_proposal,
)
from src.methods.tiny_policy import INITIAL_LOG_STD, ReachFeatures, build_tiny_sac


class DummyReach(gym.Env):
    """Shape-compatible fixture for construction and forward passes only."""

    def __init__(self):
        self.spec = EnvSpec(id="PandaReach-v3")
        self.observation_space = spaces.Dict({
            "observation": spaces.Box(-10, 10, shape=(6,), dtype=np.float32),
            "achieved_goal": spaces.Box(-10, 10, shape=(3,), dtype=np.float32),
            "desired_goal": spaces.Box(-10, 10, shape=(3,), dtype=np.float32),
        })
        self.action_space = spaces.Box(-1, 1, shape=(3,), dtype=np.float32)


def sample_observation():
    return {
        "observation": np.array([0.1, 0.2, 0.3, 0.2, -0.3, 0.4], dtype=np.float32),
        "achieved_goal": np.array([0.1, 0.2, 0.3], dtype=np.float32),
        "desired_goal": np.array([0.15, 0.1, 0.4], dtype=np.float32),
    }


class ProposalTests(unittest.TestCase):
    def test_json_round_trip_preserves_initialization_identity(self):
        proposal = proportional_proposal()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "proposal.json"
            save_proposal(proposal, path)
            restored = load_proposal(path)
            self.assertEqual(proposal_digest(restored), proposal_digest(proposal))
            with self.assertRaises(FileExistsError):
                save_proposal(proposal, path)

    def test_invalid_weights_are_rejected(self):
        for bad_value in (True, "1", float("nan"), float("inf"), 33.0):
            proposal = proportional_proposal()
            proposal["weights"]["mean_bias"][0] = bad_value
            with self.subTest(value=bad_value), self.assertRaises(ValueError):
                validate_proposal(proposal)
        proposal = proportional_proposal()
        proposal["weights"]["hidden_weight"].pop()
        with self.assertRaises(ValueError):
            validate_proposal(proposal)

    def test_duplicate_unknown_fields_and_fenced_text_are_rejected(self):
        with self.assertRaises(ValueError):
            parse_proposal('{"schema_version":1,"schema_version":1}')
        proposal = proportional_proposal()
        proposal["critic_weights"] = []
        with self.assertRaises(ValueError):
            validate_proposal(proposal)
        with self.assertRaises(ValueError):
            parse_proposal('```json\n' + json.dumps(proportional_proposal()) + '\n```')


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.env = DummyReach()
        self.model = build_tiny_sac(self.env, seed=42, buffer_size=16)

    def tearDown(self):
        self.model.get_env().close()

    def test_feature_order_and_sign_match_physical_definition(self):
        extractor = ReachFeatures(self.env.observation_space)
        obs = {key: torch.as_tensor(value[None]) for key, value in sample_observation().items()}
        np.testing.assert_allclose(
            extractor(obs).numpy(), [[0.05, -0.1, 0.1, 0.2, -0.3, 0.4]], atol=1e-7,
        )

    def test_proposal_changes_executed_policy_without_changing_critics_or_uncertainty(self):
        critic = copy.deepcopy(self.model.critic.state_dict())
        target = copy.deepcopy(self.model.critic_target.state_dict())
        uncertainty = copy.deepcopy(self.model.actor.log_std.state_dict())
        parameters_before = tuple(id(parameter) for parameter in self.model.actor.parameters())
        proposal = proportional_proposal(position_gain=10, velocity_gain=1)
        digest = apply_proposal(self.model, proposal)
        self.assertEqual(digest, proposal_digest(export_mean_weights(self.model)))
        self.assertEqual(parameters_before, tuple(id(p) for p in self.model.actor.parameters()))
        for original, current in (
            (critic, self.model.critic.state_dict()),
            (target, self.model.critic_target.state_dict()),
            (uncertainty, self.model.actor.log_std.state_dict()),
        ):
            for key in original:
                self.assertTrue(torch.equal(original[key], current[key]), key)
        observation = sample_observation()
        action, _ = self.model.predict(observation, deterministic=True)
        expected = np.tanh(
            10 * (observation["desired_goal"] - observation["achieved_goal"])
            - observation["observation"][3:6]
        )
        np.testing.assert_allclose(action, expected, atol=1e-6)
        tensors = {key: torch.as_tensor(value[None]) for key, value in observation.items()}
        _, log_std, _ = self.model.actor.get_action_dist_params(tensors)
        np.testing.assert_allclose(log_std.detach().numpy(), INITIAL_LOG_STD)
        with self.assertRaisesRegex(ValueError, "already"):
            apply_proposal(self.model, proposal)

    def test_rejected_proposal_cannot_partially_modify_actor(self):
        before = copy.deepcopy(self.model.actor.state_dict())
        proposal = proportional_proposal()
        proposal["weights"]["mean_bias"][2] = 100.0
        with self.assertRaises(ValueError):
            apply_proposal(self.model, proposal)
        for key, value in before.items():
            self.assertTrue(torch.equal(value, self.model.actor.state_dict()[key]), key)

    def test_initialization_is_rejected_after_experience_collection(self):
        self.model.num_timesteps = 1
        with self.assertRaisesRegex(ValueError, "before"):
            apply_proposal(self.model, proportional_proposal())

    def test_seed_matched_builds_have_identical_initial_critics(self):
        second = build_tiny_sac(DummyReach(), seed=42, buffer_size=16)
        try:
            for key, value in self.model.critic.state_dict().items():
                self.assertTrue(torch.equal(value, second.critic.state_dict()[key]), key)
        finally:
            second.get_env().close()


if __name__ == "__main__":
    unittest.main()

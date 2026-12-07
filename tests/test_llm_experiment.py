"""Manual comparison checks: fixtures only; no physics, LLM download, or training.

Run: python -m unittest discover -s tests -p test_llm_experiment.py -v
"""

import copy
import json
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces
from gymnasium.envs.registration import EnvSpec

from src.llm_evaluation import StepCounter, isolated_evaluation
from src.llm_experiment import (
    controlled_states, initialize_condition, load_generation, parse_args, state_digests,
)
from src.methods.llm_init import apply_proposal, proposal_digest, proportional_proposal, save_proposal
from src.methods.tiny_policy import build_tiny_sac
from src.runtime import capture_rng, restore_rng


class TwoStepReach(gym.Env):
    """Shape-compatible fixture that intentionally consumes global RNG in evaluation."""

    def __init__(self):
        self.spec = EnvSpec(id="PandaReach-v3")
        self.observation_space = spaces.Dict({
            "observation": spaces.Box(-10, 10, shape=(6,), dtype=np.float32),
            "achieved_goal": spaces.Box(-10, 10, shape=(3,), dtype=np.float32),
            "desired_goal": spaces.Box(-10, 10, shape=(3,), dtype=np.float32),
        })
        self.action_space = spaces.Box(-1, 1, shape=(3,), dtype=np.float32)
        self.reset_seeds = []
        self.episode_steps = 0

    def observation(self):
        return {"observation": np.zeros(6, dtype=np.float32),
                "achieved_goal": np.zeros(3, dtype=np.float32),
                "desired_goal": np.full(3, .1, dtype=np.float32)}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.reset_seeds.append(seed)
        self.episode_steps = 0
        return self.observation(), {}

    def step(self, action):
        random.random()
        np.random.random()
        torch.rand(1)
        self.episode_steps += 1
        done = self.episode_steps == 2
        return self.observation(), -1.0, False, done, {"is_success": done}


class EvaluationIsolationTests(unittest.TestCase):
    def test_evaluation_counts_real_steps_without_consuming_learner_rng(self):
        train_env = TwoStepReach()
        evaluation_fixture = TwoStepReach()
        evaluation_env = StepCounter(evaluation_fixture)
        model = build_tiny_sac(train_env, seed=42, buffer_size=16)
        try:
            model.policy.set_training_mode(True)
            controls = state_digests(controlled_states(model))
            state = capture_rng()
            expected = (random.random(), np.random.random(), torch.rand(3))
            restore_rng(state)
            result = isolated_evaluation(model, evaluation_env, episodes=3, seed_start=12300)
            actual = (random.random(), np.random.random(), torch.rand(3))
            self.assertEqual(actual[:2], expected[:2])
            self.assertTrue(torch.equal(actual[2], expected[2]))
            self.assertEqual(evaluation_fixture.reset_seeds, [12300, 12301, 12302])
            self.assertEqual(result['evaluation_steps_this_round'], 6)
            self.assertEqual(result['evaluation_episodes_this_round'], 3)
            self.assertEqual(result['success_rate'], 1.0)
            self.assertEqual(model.num_timesteps, 0)
            self.assertEqual(model._n_updates, 0)
            self.assertEqual(train_env.reset_seeds, [])
            self.assertTrue(model.policy.training)
            self.assertEqual(state_digests(controlled_states(model)), controls)
        finally:
            model.get_env().close()
            evaluation_env.close()

    def test_evaluation_exception_also_restores_learner_rng_and_mode(self):
        env = StepCounter(TwoStepReach())
        model = build_tiny_sac(TwoStepReach(), seed=42, buffer_size=16)
        try:
            model.policy.set_training_mode(True)
            state = capture_rng()
            expected = torch.rand(3)
            restore_rng(state)

            def fail(*args, **kwargs):
                model.policy.set_training_mode(False)
                torch.rand(30)
                raise RuntimeError('fixture failure')

            with patch('src.llm_evaluation.evaluate_agent', side_effect=fail):
                with self.assertRaisesRegex(RuntimeError, 'fixture failure'):
                    isolated_evaluation(model, env, episodes=1, seed_start=12300)
            self.assertTrue(model.policy.training)
            self.assertTrue(torch.equal(torch.rand(3), expected))
        finally:
            model.get_env().close()
            env.close()


class InitializationAuditTests(unittest.TestCase):
    def test_runner_detects_accidental_critic_mutation_during_initialization(self):
        model = build_tiny_sac(TwoStepReach(), seed=42, buffer_size=16)
        try:
            def broken_initializer(model, proposal):
                apply_proposal(model, proposal)
                with torch.no_grad():
                    next(model.critic.parameters()).add_(1)

            with patch('src.llm_experiment.apply_proposal', side_effect=broken_initializer):
                with self.assertRaisesRegex(RuntimeError, 'critics'):
                    initialize_condition(model, 'controller')
        finally:
            model.get_env().close()

    def test_all_conditions_have_matching_controls_and_export_executed_weights(self):
        reference = None
        proposal = proportional_proposal(position_gain=8)
        for condition in ('random', 'llm', 'controller'):
            model = build_tiny_sac(TwoStepReach(), seed=42, buffer_size=16)
            try:
                actual, controls, record = initialize_condition(
                    model, condition, proposal if condition == 'llm' else None,
                )
                self.assertEqual(record['initial_mean_sha256'], proposal_digest(actual))
                self.assertEqual(record['controlled_sha256'], state_digests(controls))
                if condition == 'random':
                    self.assertEqual(record['initial_mean_sha256'], record['random_mean_sha256_before_initialization'])
                if condition == 'llm':
                    self.assertEqual(record['initial_mean_sha256'], proposal_digest(proposal))
                if reference is None:
                    reference = record['controlled_sha256']
                self.assertEqual(record['controlled_sha256'], reference)
            finally:
                model.get_env().close()


class GenerationProvenanceTests(unittest.TestCase):
    def test_proposal_cost_is_loaded_without_inference_and_bad_provenance_fails(self):
        proposal = proportional_proposal()
        metadata = {'status': 'accepted', 'proposal_sha256': proposal_digest(proposal),
                    'generate_calls': 1, 'environment_interactions': 0,
                    'ended_with_eos': True, 'hit_limit': False,
                    'timings_seconds': {'total': 123.5}, 'resolved_revision': 'fixture-revision'}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            save_proposal(proposal, root / 'proposal.json')
            path = root / 'generation_summary.json'
            path.write_text(json.dumps(metadata))
            actual, _, seconds = load_generation(root)
            self.assertEqual(proposal_digest(actual), proposal_digest(proposal))
            self.assertEqual(seconds, 123.5)
            mutations = [dict(status='rejected'), dict(proposal_sha256='wrong'),
                         dict(environment_interactions=1), dict(generate_calls=2),
                         dict(ended_with_eos=False), dict(hit_limit=True),
                         dict(timings_seconds={'total': -1}), dict(timings_seconds={'total': True})]
            for mutation in mutations:
                with self.subTest(mutation=mutation):
                    changed = copy.deepcopy(metadata)
                    changed.update(mutation)
                    path.write_text(json.dumps(changed))
                    with self.assertRaises(ValueError):
                        load_generation(root)


class ConfigurationTests(unittest.TestCase):
    def test_overlapping_goal_sets_duplicate_conditions_and_missing_proposal_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            base = ['--conditions', 'random', '--output-dir', str(Path(directory) / 'new')]
            parse_args(base)
            for extra in (['--eval-seed-start', '42'],
                          ['--final-eval-seed-start', '1000000'],
                          ['--seeds', '42', '42'],
                          ['--conditions', 'random', 'random'],
                          ['--conditions', 'llm']):
                with self.subTest(extra=extra), self.assertRaises(SystemExit):
                    parse_args(base + extra)


if __name__ == '__main__':
    unittest.main()

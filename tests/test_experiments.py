import csv
import contextlib
import io
import json
import re
import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import SAC, HerReplayBuffer


PROJECT = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "src" / "project_437_set-up1.py")
)
RNDWrapper = PROJECT["RNDWrapper"]
FAST_OPTIONS = [
    "--net-arch", "64", "64", "--batch-size", "64",
    "--buffer-size", "256", "--train-freq", "8", "--device", "cpu",
]


class TinyGoalEnv(gym.Env):
    def __init__(self):
        self.action_space = gym.spaces.Box(-1.0, 1.0, (1,), dtype=np.float32)
        self.observation_space = gym.spaces.Dict({
            "observation": gym.spaces.Box(-10.0, 10.0, (2,), dtype=np.float32),
            "achieved_goal": gym.spaces.Box(-10.0, 10.0, (1,), dtype=np.float32),
            "desired_goal": gym.spaces.Box(-10.0, 10.0, (1,), dtype=np.float32),
        })
        self.seeds = []

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.seeds.append(seed)
        self.steps = 0
        return self.observation(), {}

    def observation(self):
        return {
            "observation": np.asarray([self.steps, -self.steps], dtype=np.float32),
            "achieved_goal": np.asarray([0.0], dtype=np.float32),
            "desired_goal": np.asarray([1.0], dtype=np.float32),
        }

    def step(self, action):
        self.steps += 1
        return self.observation(), -1.0, False, self.steps == 4, {
            "is_success": self.steps == 4,
            "intrinsic_reward": 100.0,
        }


class ExperimentTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def test_rnd_trains_only_predictor_and_preserves_task_signals(self):
        env = RNDWrapper(TinyGoalEnv(), batch_size=4)
        self.addCleanup(env.close)
        target_before = [parameter.clone() for parameter in env.target.parameters()]
        predictor_before = [parameter.clone() for parameter in env.predictor.parameters()]
        env.reset(seed=42)
        for step in range(4):
            _, reward, terminated, truncated, info = env.step(np.zeros(1))
            self.assertAlmostEqual(reward, -1.0 + env.beta * info["intrinsic_reward"])
            self.assertEqual(info["extrinsic_reward"], -1.0)
            self.assertTrue(np.isfinite(info["rnd_error"]))
            self.assertGreaterEqual(info["intrinsic_reward"], 0.0)
            self.assertLessEqual(info["intrinsic_reward"], 5.0)
            self.assertFalse(terminated)
            self.assertEqual(truncated, step == 3)
        self.assertTrue(all(
            torch.equal(old, new) and new.grad is None
            for old, new in zip(target_before, env.target.parameters())
        ))
        self.assertTrue(any(
            not torch.equal(old, new)
            for old, new in zip(predictor_before, env.predictor.parameters())
        ))

    def test_prediction_error_decreases_for_repeated_observations(self):
        env = RNDWrapper(TinyGoalEnv())
        self.addCleanup(env.close)
        states = torch.ones((64, 2))
        with torch.no_grad():
            before = (env.predictor(states) - env.target(states)).square().mean().item()
        for _ in range(60):
            env.pending_states = [state.numpy() for state in states]
            env._train_predictor()
        with torch.no_grad():
            after = (env.predictor(states) - env.target(states)).square().mean().item()
        self.assertLess(after, before * 0.1)

    def test_evaluation_uses_matching_seeds_and_only_task_rewards(self):
        class Policy:
            def predict(self, obs, deterministic):
                return np.zeros(1), None

        env = TinyGoalEnv()
        first = PROJECT["evaluate_agent"](Policy(), env, episodes=3, seed=1042)
        second = PROJECT["evaluate_agent"](Policy(), env, episodes=3, seed=1042)
        self.assertEqual(env.seeds, [1042, 1043, 1044] * 2)
        self.assertEqual(first, second)
        self.assertEqual(first["mean_return"], -4.0)
        self.assertEqual(first["success_rate"], 1.0)

    def test_no_action_uses_same_episodes_and_zero_float32_actions(self):
        class RecordingEnv(TinyGoalEnv):
            def __init__(self):
                super().__init__()
                self.actions = []

            def step(self, action):
                self.actions.append(action)
                return super().step(action)

        env = RecordingEnv()
        metrics = PROJECT["evaluate_agent"](None, env, episodes=3, seed=1042)
        self.assertEqual(env.seeds, [1042, 1043, 1044])
        self.assertEqual(metrics["success_rate"], 1.0)
        self.assertEqual(len(env.actions), 12)
        for action in env.actions:
            np.testing.assert_array_equal(action, np.zeros(1, dtype=np.float32))
            self.assertEqual(action.dtype, np.float32)

    def test_evaluation_seed_ranges_are_disjoint_for_all_seeds(self):
        args = PROJECT["parse_args"]([
            "--seeds", "44", "42", "43", "--eval-episodes", "20",
            "--final-eval-episodes", "100",
        ])
        ranges = []
        for seed in args.seeds:
            checkpoint, final = PROJECT["evaluation_seed_starts"](args, seed)
            ranges.extend([
                set(range(checkpoint, checkpoint + args.eval_episodes)),
                set(range(final, final + args.final_eval_episodes)),
            ])
        for index, first in enumerate(ranges):
            for second in ranges[index + 1:]:
                self.assertTrue(first.isdisjoint(second))

    def test_invalid_hyperparameters_are_rejected(self):
        for options in (
            ["--net-arch", "256"], ["--learning-rate", "nan"],
            ["--gamma", "1.1"], ["--tau", "0"],
            ["--buffer-size", "50"], ["--gradient-steps", "0"],
        ):
            with self.subTest(options=options), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    PROJECT["parse_args"](options)

    def test_all_methods_train_and_save_exact_budget_and_her_relabels(self):
        with tempfile.TemporaryDirectory() as temporary:
            PROJECT["main"]([
                "--steps", "128", "--learning-starts", "64",
                "--eval-freq", "64", "--eval-episodes", "2",
                "--final-eval-episodes", "3", "--output-dir", temporary,
            ] + FAST_OPTIONS)
            root, = Path(temporary).iterdir()
            config = json.loads((root / "config.json").read_text())
            self.assertEqual(config["workers"], 1)
            self.assertEqual(config["evaluation_seed_starts"]["42"], {
                "checkpoint": 1000, "final": 1002,
            })
            with (root / "comparison.csv").open(newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(
                [row["method"] for row in rows], ["baseline_sac", "sac_rnd", "sac_her"]
            )
            for row in rows:
                self.assertEqual(int(row["timesteps"]), 128)
                self.assertEqual(int(row["eval_episodes"]), 3)
                self.assertGreaterEqual(float(row["no_action_success_rate"]), 0)
                self.assertLessEqual(float(row["no_action_success_rate"]), 1)
                self.assertEqual(int(row["final_eval_seed_start"]), 1002)
                self.assertEqual(row["device"], "cpu")
                folder = root / "seed42" / row["method"]
                self.assertTrue((folder / "final_model.zip").is_file())
                with (folder / "learning_curve.csv").open(newline="") as file:
                    curve = list(csv.DictReader(file))
                self.assertEqual([int(row["timesteps"]) for row in curve], [0, 64, 128])
            self.assertTrue((root / "seed42" / "sac_rnd" / "rnd.pt").is_file())
            env = gym.make("PandaPush-v3", reward_type="sparse")
            try:
                model = SAC.load(
                    root / "seed42" / "sac_her" / "final_model.zip", env=env
                )
                self.assertIsInstance(model.replay_buffer, HerReplayBuffer)
                self.assertEqual(model.buffer_size, 256)
                self.assertEqual(model.batch_size, 64)
                self.assertEqual(model.gamma, 0.95)
                self.assertEqual(model.tau, 0.05)
                model.learn(total_timesteps=128)
                indices = np.arange(50)
                samples = model.replay_buffer._get_virtual_samples(
                    indices, np.zeros(50, dtype=int)
                )
                goals = samples.observations["desired_goal"].numpy()
                self.assertFalse(np.array_equal(
                    goals, model.replay_buffer.observations["desired_goal"][indices, 0]
                ))
                np.testing.assert_array_equal(
                    goals, samples.next_observations["desired_goal"].numpy()
                )
                expected_rewards = env.unwrapped.compute_reward(
                    samples.next_observations["achieved_goal"].numpy(), goals, [{}] * 50
                )
                np.testing.assert_allclose(
                    samples.rewards.numpy().ravel(), expected_rewards
                )
                self.assertTrue(np.all(samples.dones.numpy() == 0))
            finally:
                env.close()

    def test_her_rejects_warmup_shorter_than_an_episode(self):
        with contextlib.redirect_stderr(io.StringIO()) as stderr:
            with self.assertRaises(SystemExit):
                PROJECT["parse_args"](["--methods", "sac_her", "--learning-starts", "32"])
        self.assertIn("collect a complete episode", stderr.getvalue())

    def test_spawn_pool_saves_every_seed_method_with_limited_threads(self):
        script = Path(__file__).resolve().parents[1] / "src" / "project_437_set-up1.py"
        with tempfile.TemporaryDirectory() as temporary:
            result = subprocess.run(
                [
                    sys.executable, str(script),
                    "--steps", "128", "--learning-starts", "64",
                    "--eval-freq", "64", "--eval-episodes", "2",
                    "--final-eval-episodes", "3", "--seeds", "42", "43",
                    "--workers", "2", "--threads", "1", "--output-dir", temporary,
                ] + FAST_OPTIONS,
                capture_output=True, text=True, timeout=120,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            starts = re.findall(
                r"\[seed(\d+)/(\w+)\] Starting experiment "
                r"\(pid=(\d+), threads=1, OMP=1, MKL=1\)", result.stdout
            )
            self.assertEqual(len(starts), 6, result.stdout)
            self.assertEqual(len({pid for _, _, pid in starts}), 2)
            root, = Path(temporary).iterdir()
            config = json.loads((root / "config.json").read_text())
            self.assertEqual(config["workers"], 2)
            self.assertEqual(config["evaluation_seed_starts"]["42"]["final"], 1002)
            self.assertEqual(config["evaluation_seed_starts"]["43"]["final"], 1007)
            with (root / "comparison.csv").open(newline="") as file:
                rows = list(csv.DictReader(file))
            expected = {
                (seed, method) for seed in (42, 43)
                for method in ("baseline_sac", "sac_rnd", "sac_her")
            }
            self.assertEqual(len(rows), 6)
            self.assertEqual(
                {(int(row["seed"]), row["method"]) for row in rows}, expected
            )
            for row in rows:
                self.assertEqual(int(row["timesteps"]), 128)
                self.assertIn("no_action_success_rate", row)
                folder = root / f"seed{row['seed']}" / row["method"]
                self.assertTrue((folder / "final_model.zip").is_file())
                with (folder / "learning_curve.csv").open(newline="") as file:
                    curve = list(csv.DictReader(file))
                self.assertEqual([int(point["timesteps"]) for point in curve], [0, 64, 128])


if __name__ == "__main__":
    unittest.main()

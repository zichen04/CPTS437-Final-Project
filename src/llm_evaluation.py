"""Count and isolate evaluation for the tiny-policy initialization comparison."""

import csv
import time

import gymnasium as gym
from stable_baselines3.common.callbacks import BaseCallback

from src.evaluate import evaluate_agent
from src.runtime import capture_rng, restore_rng


class StepCounter(gym.Wrapper):
    """Count actual simulator steps separately for each environment instance."""

    def __init__(self, env):
        super().__init__(env)
        self.steps = 0
        self.episodes = 0

    def reset(self, **kwargs):
        result = self.env.reset(**kwargs)
        self.episodes += 1
        return result

    def step(self, action):
        result = self.env.step(action)
        self.steps += 1
        return result


def isolated_evaluation(model, env, *, episodes, seed_start):
    """Reuse task-reward evaluation, preserving learner RNG and policy mode.

    evaluate_agent adds 1000 to its seed argument. Subtract it here so the
    explicitly recorded seed_start is the actual first environment reset seed.
    The caller must supply a separate StepCounter environment, never training's.
    """
    before_steps, before_episodes = env.steps, env.episodes
    rng = capture_rng()
    was_training = model.policy.training
    started = time.perf_counter()
    try:
        metrics = evaluate_agent(model, env, episodes=episodes, seed=seed_start - 1000)
    finally:
        try:
            model.policy.set_training_mode(was_training)
        finally:
            restore_rng(rng)
    return {
        **metrics,
        "evaluation_steps_this_round": env.steps - before_steps,
        "evaluation_episodes_this_round": env.episodes - before_episodes,
        "evaluation_seconds_this_round": time.perf_counter() - started,
        "evaluation_seed_start": seed_start,
    }


class InitializationEvaluation(BaseCallback):
    """Evaluate at step zero, fixed real-step intervals, and after the last update.

    Periodic measurements use SB3's rollout-end hook, after storing a transition
    but before that step's gradient update. Policy update counts make this
    explicit. Final measurement follows the final update. Policy snapshots are
    scheduled by step count, never selected using final hold-out performance.
    """

    def __init__(
        self, env, output_dir, *, total_steps, frequency, episodes, seed_start,
        checkpoint_frequency, run_started, proposal_seconds=0.0,
    ):
        super().__init__()
        self.env = env
        self.output_dir = output_dir
        self.total_steps = total_steps
        self.frequency = frequency
        self.episodes = episodes
        self.seed_start = seed_start
        self.checkpoint_frequency = checkpoint_frequency
        self.run_started = run_started
        self.proposal_seconds = proposal_seconds
        self.rows = []
        self.evaluation_seconds = 0.0
        self.loop_started = None
        self.loop_seconds_excluding_evaluation = 0.0

    def _evaluate(self):
        metrics = isolated_evaluation(
            self.model, self.env, episodes=self.episodes, seed_start=self.seed_start,
        )
        self.evaluation_seconds += metrics["evaluation_seconds_this_round"]
        elapsed = time.perf_counter() - self.run_started
        row = {
            "real_steps": self.model.num_timesteps,
            "policy_updates": self.model._n_updates,
            "elapsed_seconds": elapsed,
            "elapsed_seconds_plus_proposal_unamortized": elapsed + self.proposal_seconds,
            "learning_loop_seconds_excluding_evaluation": max(
                0.0, time.perf_counter() - self.loop_started - self.evaluation_seconds,
            ),
            "evaluation_steps": self.env.steps,
            "evaluation_episodes": self.env.episodes,
            "evaluation_seconds": self.evaluation_seconds,
            **metrics,
        }
        self.rows.append(row)
        path = self.output_dir / "evaluations.csv"
        with path.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(row))
            if file.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        print(f"Steps {row['real_steps']}: success={row['success_rate']:.1%}, "
              f"return={row['mean_return']:.2f}")

    def _on_training_start(self):
        self.loop_started = time.perf_counter()
        self._evaluate()

    def _on_step(self):
        return True

    def _on_rollout_end(self):
        steps = self.model.num_timesteps
        if steps < self.total_steps and steps % self.frequency == 0:
            self._evaluate()
        if steps < self.total_steps and steps % self.checkpoint_frequency == 0:
            directory = self.output_dir / "policy_snapshots"
            directory.mkdir(exist_ok=True)
            self.model.save(directory / f"step_{steps:09d}.zip")

    def _on_training_end(self):
        self._evaluate()
        self.loop_seconds_excluding_evaluation = max(
            0.0, time.perf_counter() - self.loop_started - self.evaluation_seconds,
        )

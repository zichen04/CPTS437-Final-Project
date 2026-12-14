"""Compare SAC, SAC + RND, and SAC + HER on sparse-reward panda-gym tasks."""

import argparse
import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path

import gymnasium as gym
import numpy as np
import panda_gym  # Registers the Panda environments.
import torch
from stable_baselines3 import SAC, HerReplayBuffer
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.running_mean_std import RunningMeanStd
from torch import nn


class RNDWrapper(gym.Wrapper):
    """Reward novelty using a trainable predictor of a frozen random network."""

    def __init__(self, env, beta=0.1, batch_size=64):
        super().__init__(env)
        state_dim = env.observation_space["observation"].shape[0]

        def network():
            return nn.Sequential(
                nn.Linear(state_dim, 64),
                nn.ReLU(),
                nn.Linear(64, 64),
                nn.ReLU(),
                nn.Linear(64, 32),
            )

        self.target = network().requires_grad_(False).eval()
        self.predictor = network()
        self.optimizer = torch.optim.Adam(self.predictor.parameters(), lr=1e-3)
        self.observation_stats = RunningMeanStd(shape=(state_dim,))
        self.reward_stats = RunningMeanStd(shape=())
        self.beta = beta
        self.batch_size = batch_size
        self.pending_states = []
        self.last_loss = 0.0

    def _normalized_state(self, obs):
        # Exclude the desired goal so new targets alone do not earn novelty.
        state = np.asarray(obs["observation"], dtype=np.float32)
        self.observation_stats.update(state[None, :])
        normalized = (state - self.observation_stats.mean) / np.sqrt(
            self.observation_stats.var + 1e-8
        )
        return np.clip(normalized, -5.0, 5.0).astype(np.float32)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._normalized_state(obs)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        state = self._normalized_state(obs)
        with torch.no_grad():
            state_t = torch.from_numpy(state).unsqueeze(0)
            error = (self.predictor(state_t) - self.target(state_t)).square().mean().item()

        # Compute the bonus before learning this observation. Do not center rewards.
        self.reward_stats.update(np.asarray([error]))
        bonus = float(np.clip(error / np.sqrt(self.reward_stats.var + 1e-8), 0, 5))
        self.pending_states.append(state)
        if len(self.pending_states) == self.batch_size:
            self._train_predictor()

        info = dict(info)
        info.update(
            extrinsic_reward=float(reward),
            intrinsic_reward=bonus,
            rnd_error=error,
            rnd_loss=self.last_loss,
        )
        return obs, float(reward) + self.beta * bonus, terminated, truncated, info

    def _train_predictor(self):
        states = torch.from_numpy(np.stack(self.pending_states))
        with torch.no_grad():
            targets = self.target(states)
        loss = nn.functional.mse_loss(self.predictor(states), targets)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        self.last_loss = loss.item()
        self.pending_states.clear()

    def save(self, path):
        torch.save(
            {
                "target": self.target.state_dict(),
                "predictor": self.predictor.state_dict(),
                "observation_mean": self.observation_stats.mean,
                "observation_var": self.observation_stats.var,
                "observation_count": self.observation_stats.count,
                "reward_mean": self.reward_stats.mean,
                "reward_var": self.reward_stats.var,
                "reward_count": self.reward_stats.count,
                "beta": self.beta,
            },
            path,
        )


def evaluate_agent(model, env, episodes, seed):
    """Measure task return and final-step success; None selects zero actions."""
    returns, successes = [], []
    for episode in range(episodes):
        obs, _ = env.reset(seed=seed + episode)
        total_reward = 0.0
        while True:
            if model is None:
                action = np.zeros(env.action_space.shape, dtype=np.float32)
            else:
                action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += float(reward)
            if terminated or truncated:
                returns.append(total_reward)
                successes.append(float(np.asarray(info["is_success"]).item()))
                break
    return {
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "success_rate": float(np.mean(successes)),
    }


class EvaluationCallback(BaseCallback):
    def __init__(self, env, output_dir, frequency, episodes, seed):
        super().__init__()
        self.env = env
        self.output_dir = output_dir
        self.frequency = frequency
        self.episodes = episodes
        self.seed = seed
        self.evaluation_seconds = 0.0
        self.best_score = (-1.0, -float("inf"))
        self.log_prefix = f"[{output_dir.parent.name}/{output_dir.name}]"

    def _on_training_start(self):
        self.started = time.perf_counter()
        self._evaluate()

    def _on_step(self):
        if self.num_timesteps % self.frequency == 0:
            self._evaluate()
        infos = self.locals["infos"]
        if "intrinsic_reward" in infos[0]:
            for key in ("intrinsic_reward", "rnd_error", "rnd_loss"):
                self.logger.record_mean(f"rnd/{key}", infos[0][key])
        return True

    def _evaluate(self):
        started = time.perf_counter()
        metrics = evaluate_agent(self.model, self.env, self.episodes, self.seed)
        self.evaluation_seconds += time.perf_counter() - started
        path = self.output_dir / "learning_curve.csv"
        row = {
            "timesteps": self.num_timesteps,
            "elapsed_seconds": time.perf_counter() - self.started,
            **metrics,
        }
        with path.open("a", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=row.keys())
            if file.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        score = (metrics["success_rate"], metrics["mean_return"])
        if score > self.best_score:
            self.best_score = score
            self.model.save(self.output_dir / "best_model")
        print(
            f"{self.log_prefix} {self.num_timesteps:,} steps, "
            f"success={metrics['success_rate']:.0%}, "
            f"return={metrics['mean_return']:.2f}, "
            f"elapsed={row['elapsed_seconds'] / 60:.1f} min",
            flush=True,
        )


def evaluation_seed_starts(args, seed):
    """Allocate disjoint evaluation blocks by sorted training-seed position."""
    block_size = args.eval_episodes + args.final_eval_episodes
    start = 1000 + sorted(args.seeds).index(seed) * block_size
    return start, start + args.eval_episodes


def run_experiment(args, seed, name, output_dir):
    method_dir = output_dir / f"seed{seed}" / name
    method_dir.mkdir(parents=True)
    log_prefix = f"[seed{seed}/{name}]"
    print(
        f"{log_prefix} Starting experiment (pid={os.getpid()}, "
        f"threads={torch.get_num_threads()}, "
        f"OMP={os.environ.get('OMP_NUM_THREADS')}, "
        f"MKL={os.environ.get('MKL_NUM_THREADS')})",
        flush=True,
    )
    started = time.perf_counter()
    # Isolate RND initialization from SAC's policy initialization/random seed.
    set_random_seed(seed)
    train_env = gym.make(args.env, reward_type="sparse")
    try:
        rnd_env = None
        if name == "sac_rnd":
            rnd_env = RNDWrapper(train_env, beta=args.beta)
            train_env = rnd_env
        eval_env = gym.make(args.env, reward_type="sparse")
        try:
            checkpoint_seed, final_seed = evaluation_seed_starts(args, seed)
            callback = EvaluationCallback(
                eval_env, method_dir, args.eval_freq, args.eval_episodes, checkpoint_seed
            )
            model = SAC(
                "MultiInputPolicy",
                train_env,
                learning_rate=args.learning_rate,
                buffer_size=args.buffer_size,
                learning_starts=args.learning_starts,
                batch_size=args.batch_size,
                train_freq=args.train_freq,
                gradient_steps=args.gradient_steps,
                gamma=args.gamma,
                tau=args.tau,
                replay_buffer_class=HerReplayBuffer if name == "sac_her" else None,
                replay_buffer_kwargs={
                    "n_sampled_goal": 4,
                    "goal_selection_strategy": "future",
                } if name == "sac_her" else None,
                policy_kwargs={"net_arch": args.net_arch},
                seed=seed,
                device=args.device,
                verbose=0,
            )
            print(f"{log_prefix} SAC device: {model.device}", flush=True)
            learn_started = time.perf_counter()
            model.learn(total_timesteps=args.steps, callback=callback)
            training_seconds = (
                time.perf_counter() - learn_started - callback.evaluation_seconds
            )
            model.save(method_dir / "final_model")
            if rnd_env is not None:
                rnd_env.save(method_dir / "rnd.pt")
            # Hold out these goals from checkpoint selection.
            metrics = evaluate_agent(
                model, eval_env, args.final_eval_episodes, final_seed
            )
            no_action = evaluate_agent(
                None, eval_env, args.final_eval_episodes, final_seed
            )
            row = {
                "method": name,
                "env_id": args.env,
                "seed": seed,
                "requested_timesteps": args.steps,
                "timesteps": model.num_timesteps,
                "eval_episodes": args.final_eval_episodes,
                "eval_seed_start": checkpoint_seed,
                "final_eval_seed_start": final_seed,
                "device": str(model.device),
                "training_seconds": training_seconds,
                "wall_seconds": time.perf_counter() - started,
                **metrics,
                "no_action_success_rate": no_action["success_rate"],
            }
            print(f"{log_prefix} Final result: {row}", flush=True)
            return row
        finally:
            eval_env.close()
    finally:
        train_env.close()


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", default="PandaPush-v3")
    parser.add_argument("--steps", type=positive_int, default=50_000)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument(
        "--methods", nargs="+", choices=("baseline_sac", "sac_rnd", "sac_her"),
        default=["baseline_sac", "sac_rnd", "sac_her"],
    )
    parser.add_argument("--eval-freq", type=positive_int, default=10_000)
    parser.add_argument("--eval-episodes", type=positive_int, default=20)
    parser.add_argument("--final-eval-episodes", type=positive_int, default=50)
    parser.add_argument("--learning-starts", type=positive_int, default=1000)
    parser.add_argument("--net-arch", type=positive_int, nargs="+", default=[256, 256])
    parser.add_argument("--batch-size", type=positive_int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--tau", type=float, default=0.05)
    parser.add_argument("--buffer-size", type=positive_int, default=1_000_000)
    parser.add_argument("--train-freq", type=positive_int, default=1)
    parser.add_argument("--gradient-steps", type=positive_int, default=1)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threads", type=positive_int, default=1)
    parser.add_argument("--workers", type=positive_int, default=1)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args(argv)
    if args.steps <= args.learning_starts:
        parser.error("--steps must exceed --learning-starts to train SAC")
    if len(set(args.methods)) != len(args.methods):
        parser.error("--methods must not contain duplicates")
    if len(args.net_arch) < 2:
        parser.error("--net-arch requires at least two layer sizes")
    if not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate must be finite and positive")
    if not np.isfinite(args.gamma) or not 0 <= args.gamma <= 1:
        parser.error("--gamma must be finite and between 0 and 1")
    if not np.isfinite(args.tau) or not 0 < args.tau <= 1:
        parser.error("--tau must be finite and in (0, 1]")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requested but CUDA is unavailable")
    if "sac_her" in args.methods:
        episode_steps = gym.spec(args.env).max_episode_steps
        if episode_steps is None:
            parser.error("HER requires an environment with a finite episode limit")
        if args.learning_starts < episode_steps:
            parser.error(
                f"--learning-starts must be at least {episode_steps} for HER "
                "to collect a complete episode before sampling"
            )
        if args.buffer_size <= episode_steps:
            parser.error(f"--buffer-size must exceed the HER episode limit ({episode_steps})")
    if args.steps % args.train_freq or args.eval_freq % args.train_freq:
        parser.error("--steps and --eval-freq must be multiples of --train-freq")
    if not np.isfinite(args.beta) or args.beta < 0:
        parser.error("--beta must be finite and nonnegative")
    if len(set(args.seeds)) != len(args.seeds) or any(
        seed < 0 or seed > 2**32 - 1 for seed in args.seeds
    ):
        parser.error("--seeds must be distinct nonnegative seeds within NumPy's range")
    if 1000 + len(args.seeds) * (args.eval_episodes + args.final_eval_episodes) > 2**32:
        parser.error("too many evaluation episodes for the available seed range")
    return args


def initialize_worker(threads):
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    torch.set_num_threads(threads)


def experiment_results(args, output_dir):
    if args.workers == 1:
        for seed in args.seeds:
            for name in args.methods:
                yield run_experiment(args, seed, name, output_dir)
    else:
        # Spawned children inherit these limits before importing NumPy/PyTorch.
        initialize_worker(args.threads)
        with ProcessPoolExecutor(
            max_workers=args.workers,
            mp_context=get_context("spawn"),
            initializer=initialize_worker,
            initargs=(args.threads,),
        ) as executor:
            futures = [
                executor.submit(run_experiment, args, seed, name, output_dir)
                for seed in args.seeds
                for name in args.methods
            ]
            for future in as_completed(futures):
                yield future.result()


def main(argv=None):
    args = parse_args(argv)
    torch.set_num_threads(args.threads)
    output_dir = args.output_dir / (
        f"{args.env}_sac_steps{args.steps}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    )
    output_dir.mkdir(parents=True)
    config = {
        **vars(args),
        "output_dir": str(output_dir),
        "evaluation_seed_starts": {
            str(seed): dict(zip(
                ("checkpoint", "final"), evaluation_seed_starts(args, seed)
            ))
            for seed in args.seeds
        },
    }
    (output_dir / "config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    print(
        f"Results: {output_dir}\n"
        f"Running {', '.join(args.methods)} for {args.steps:,} real steps per seed. "
        "The default is a pilot, not a convergence guarantee.",
        flush=True,
    )
    with (output_dir / "comparison.csv").open("w", newline="") as file:
        writer = None
        for row in experiment_results(args, output_dir):
            if writer is None:
                writer = csv.DictWriter(file, fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
            file.flush()
    print(f"Results saved to {output_dir / 'comparison.csv'}", flush=True)


if __name__ == "__main__":
    main()

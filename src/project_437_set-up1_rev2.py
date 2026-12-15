#made and revised using ChatGPT
import os
import csv
import random
from collections import deque

import gymnasium as gym
import panda_gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback


# ============================================================
# 1. Experiment configuration
# ============================================================

ENV_ID = "PandaReach-v3"

TOTAL_TIMESTEPS = 500_000
EVAL_FREQ = 25_000
N_EVAL_EPISODES = 50

SEED = 42

NUM_TARGETS = 5
MAX_EPISODE_STEPS = 400

# Fixed target positions in metres.
# Within the standard PandaReach goal workspace.

TARGET_POSITIONS = np.array([
    [ 0.12, -0.12, 0.12],
    [ 0.12,  0.12, 0.12],
    [-0.12,  0.12, 0.22],
    [-0.12, -0.12, 0.22],
    [ 0.00,  0.00, 0.27],
], dtype=np.float32)

TARGET_COMPLETION_BONUS = 1.0

CURIOSITY_BETA = 0.1
BATCH_SIZE = 64
BUFFER_SIZE = 50_000

OUTPUT_DIR = "results"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 2. Reproducibility
# ============================================================

def set_seeds(seed):

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 3. Sequential target wrapper
# ============================================================

class SequentialTargetWrapper(gym.Wrapper):

    def __init__(self, env):

        super().__init__(env)

        if len(TARGET_POSITIONS) != NUM_TARGETS:
            raise ValueError(
                "Number of target positions does not match NUM_TARGETS."
            )

        if (
            np.any(TARGET_POSITIONS[:, 0] < -0.15)
            or np.any(TARGET_POSITIONS[:, 0] > 0.15)
            or np.any(TARGET_POSITIONS[:, 1] < -0.15)
            or np.any(TARGET_POSITIONS[:, 1] > 0.15)
            or np.any(TARGET_POSITIONS[:, 2] < 0.0)
            or np.any(TARGET_POSITIONS[:, 2] > 0.30)
        ):

            raise ValueError(
                "One or more targets are outside the PandaReach workspace."
            )

        self.targets = TARGET_POSITIONS.copy()
        self.targets_completed = 0

        self.base_env = self.env.unwrapped

        if not hasattr(self.base_env, "task"):
            raise RuntimeError(
                "Could not access the Panda Gym task."
            )

        if not hasattr(self.base_env.task, "sim"):
            raise RuntimeError(
                "Panda Gym task does not expose its simulation."
            )

    def _set_active_goal(self, obs):

        target = self.targets[self.targets_completed].copy()

        # Update actual task goal.

        self.base_env.task.goal = target.copy()

        # Update visible target marker.

        self.base_env.task.sim.set_base_pose(
            "target",
            target,
            np.array([0.0, 0.0, 0.0, 1.0])
        )

        # Update policy observation.

        obs = dict(obs)
        obs["desired_goal"] = target.copy()

        return obs

    def reset(self, **kwargs):

        obs, info = self.env.reset(**kwargs)

        self.targets_completed = 0

        obs = self._set_active_goal(obs)

        info = dict(info)

        info["targets_completed"] = 0
        info["target_reached"] = False
        info["episode_success"] = False

        return obs, info

    def step(self, action):

        obs, reward, terminated, truncated, info = (
            self.env.step(action)
        )

        info = dict(info)

        environment_reward = float(reward)

        target_reached = bool(
            info.get("is_success", terminated)
        )

        target_bonus = 0.0

        if target_reached:

            self.targets_completed += 1

            target_bonus = TARGET_COMPLETION_BONUS

            if self.targets_completed < NUM_TARGETS:

                obs = self._set_active_goal(obs)

                terminated = False

            else:

                terminated = True

        task_reward = environment_reward + target_bonus

        info["environment_reward"] = environment_reward
        info["target_bonus"] = target_bonus
        info["extrinsic_reward"] = task_reward

        info["target_reached"] = target_reached

        info["targets_completed"] = self.targets_completed

        info["episode_success"] = (
            self.targets_completed == NUM_TARGETS
        )

        info["is_success"] = (
            self.targets_completed == NUM_TARGETS
        )

        return (
            obs,
            task_reward,
            terminated,
            truncated,
            info,
        )

# ============================================================
# 4. Learned dynamics model
#    Predicts the change in observation after an action
# ============================================================

class DynamicsModel(nn.Module):

    def __init__(self, state_dim, action_dim):

        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(state_dim + action_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, state_dim),
        )

    def forward(self, state, action):

        x = torch.cat([state, action], dim=1)

        return self.network(x)


# ============================================================
# 5. Curiosity wrapper
#    Adds prediction-error-based intrinsic reward
# ============================================================


class CuriosityWrapper(gym.Wrapper):

    def __init__(
        self,
        env,
        beta=CURIOSITY_BETA,
        batch_size=BATCH_SIZE,
        buffer_size=BUFFER_SIZE,
    ):

        super().__init__(env)

        self.beta = beta
        self.batch_size = batch_size

        state_dim = env.observation_space[
            "observation"
        ].shape[0]

        action_dim = env.action_space.shape[0]

        self.dynamics = DynamicsModel(
            state_dim,
            action_dim
        )

        self.optimizer = optim.Adam(
            self.dynamics.parameters(),
            lr=1e-3
        )

        self.loss_fn = nn.MSELoss()

        self.buffer = deque(maxlen=buffer_size)

        self.step_count = 0

        self.last_dynamics_loss = 0.0

        self._last_obs = None

    def _state(self, obs):

        return np.asarray(
            obs["observation"],
            dtype=np.float32
        )

    def step(self, action):

        if self._last_obs is None:
            raise RuntimeError(
                "Environment must be reset before stepping."
            )

        obs, reward, terminated, truncated, info = (
            self.env.step(action)
        )

        state = self._state(self._last_obs)

        next_state = self._state(obs)

        action = np.asarray(
            action,
            dtype=np.float32
        )

        state_t = torch.as_tensor(
            state,
            dtype=torch.float32
        ).unsqueeze(0)

        action_t = torch.as_tensor(
            action,
            dtype=torch.float32
        ).unsqueeze(0)

        actual_delta = next_state - state

        actual_delta_t = torch.as_tensor(
            actual_delta,
            dtype=torch.float32
        ).unsqueeze(0)

        # Calculate prediction error before training.

        with torch.no_grad():

            predicted_delta = self.dynamics(
                state_t,
                action_t
            )

            prediction_error = torch.mean(
                (predicted_delta - actual_delta_t) ** 2
            ).item()

        # Protect against invalid numerical values.

        prediction_error = float(
            np.nan_to_num(
                prediction_error,
                nan=0.0,
                posinf=1.0,
                neginf=0.0
            )
        )

        intrinsic_reward = min(
            max(prediction_error, 0.0),
            1.0
        )

        # Store transition.

        self.buffer.append(
            (
                state,
                action,
                actual_delta
            )
        )

        self.step_count += 1

        # Train dynamics model.

        if (
            len(self.buffer) >= self.batch_size
            and self.step_count % 4 == 0
        ):

            self._train_dynamics()

        # Update observation.

        self._last_obs = obs

        # Calculate combined reward.

        task_reward = float(reward)

        combined_reward = (
            task_reward
            + self.beta * intrinsic_reward
        )

        info = dict(info)

        info["task_reward"] = task_reward

        info["prediction_error"] = prediction_error

        info["intrinsic_reward"] = intrinsic_reward

        info["combined_reward"] = combined_reward

        return (
            obs,
            combined_reward,
            terminated,
            truncated,
            info
        )

    def _train_dynamics(self):

        batch = random.sample(
            self.buffer,
            self.batch_size
        )

        states, actions, deltas = zip(*batch)

        states_t = torch.as_tensor(
            np.asarray(states),
            dtype=torch.float32
        )

        actions_t = torch.as_tensor(
            np.asarray(actions),
            dtype=torch.float32
        )

        deltas_t = torch.as_tensor(
            np.asarray(deltas),
            dtype=torch.float32
        )

        predictions = self.dynamics(
            states_t,
            actions_t
        )

        loss = self.loss_fn(
            predictions,
            deltas_t
        )

        self.optimizer.zero_grad()

        loss.backward()

        self.optimizer.step()

        self.last_dynamics_loss = float(
            loss.detach().item()
        )

    def reset(self, **kwargs):

        obs, info = self.env.reset(**kwargs)

        self._last_obs = obs

        return obs, info

# ============================================================
# 6. Create training and evaluation environments
# ============================================================

from stable_baselines3.common.monitor import Monitor

def make_training_env(use_curiosity):

    # Set episode limit to 400 steps.

    env = gym.make(
        ENV_ID,
        max_episode_steps=MAX_EPISODE_STEPS
    )

    # Add sequential target task.

    env = SequentialTargetWrapper(env)

    # Add curiosity only to training environment.

    if use_curiosity:

        env = CuriosityWrapper(env)

    return env

def make_evaluation_env():

    env = gym.make(
        ENV_ID,
        max_episode_steps=MAX_EPISODE_STEPS
    )

    env = SequentialTargetWrapper(env)

    env = Monitor(env)

    return env

# ============================================================
# 7. Evaluate using task rewards and original environment rewards
# ============================================================

def evaluate_agent(
    model,
    env,
    episodes=N_EVAL_EPISODES,
    seed=SEED + 1000
):

    episode_returns = []
    environment_returns = []

    successes = []
    targets_reached = []

    for episode in range(episodes):

        obs, info = env.reset(
            seed=seed + episode
        )

        total_task_reward = 0.0
        total_environment_reward = 0.0

        episode_success = False
        episode_targets = 0

        while True:

            action, _ = model.predict(
                obs,
                deterministic=True
            )

            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            # Accumulate task reward, including
            # target completion bonus.

            total_task_reward += float(
                info.get("extrinsic_reward", reward)
            )

            # Separately record original Panda Gym reward.

            total_environment_reward += float(
                info.get("environment_reward", reward)
            )

            episode_targets = max(
                episode_targets,
                int(info.get("targets_completed", 0))
            )

            if info.get("episode_success", False):

                episode_success = True

            if terminated or truncated:

                break

        episode_returns.append(total_task_reward)

        environment_returns.append(
            total_environment_reward
        )

        successes.append(
            float(episode_success)
        )

        targets_reached.append(
            episode_targets
        )

    return {

        "mean_return": float(
            np.mean(episode_returns)
        ),

        "std_return": float(
            np.std(episode_returns)
        ),

        "mean_environment_return": float(
            np.mean(environment_returns)
        ),

        "success_rate": float(
            np.mean(successes)
        ),

        "mean_targets_reached": float(
            np.mean(targets_reached)
        ),

        "target_completion_rate": float(
            np.mean(targets_reached) / NUM_TARGETS
        ),
    }

# ============================================================
# 8. Train and compare baseline vs curiosity PPO
# ============================================================

def run_experiment(name, use_curiosity):

    print(f"\nStarting experiment: {name}")

    # Reset seeds before creating environments.

    set_seeds(SEED)

    train_env = make_training_env(
        use_curiosity
    )

    eval_env = make_evaluation_env()

    try:

        # Initialize evaluation environment's random stream.

        eval_env.reset(seed=SEED + 5000)

        experiment_dir = os.path.join(
            OUTPUT_DIR,
            name
        )

        best_dir = os.path.join(
            experiment_dir,
            "best"
        )

        os.makedirs(best_dir, exist_ok=True)

        # Periodic evaluation and best-model saving.

        callback = EvalCallback(

            eval_env,

            best_model_save_path=best_dir,

            log_path=experiment_dir,

            eval_freq=EVAL_FREQ,

            n_eval_episodes=N_EVAL_EPISODES,

            deterministic=True,

            verbose=1,
        )

        # Reset PyTorch RNG so curiosity network
        # initialization does not change PPO initialization.

        torch.manual_seed(SEED)

        if torch.cuda.is_available():

            torch.cuda.manual_seed_all(SEED)

        # PPO configuration.

        model = PPO(

            "MultiInputPolicy",

            train_env,

            learning_rate=3e-4,

            n_steps=2048,

            batch_size=64,

            gamma=0.99,

            seed=SEED,

            verbose=1,
        )

        # Train.

        model.learn(

            total_timesteps=TOTAL_TIMESTEPS,

            callback=callback,
        )

        # Save final model.

        final_model_path = os.path.join(
            OUTPUT_DIR,
            f"{name}_final"
        )

        model.save(final_model_path)

        # ----------------------------------------------------
        # Evaluate FINAL model
        # ----------------------------------------------------

        final_metrics = evaluate_agent(
            model,
            eval_env,
            episodes=N_EVAL_EPISODES,
            seed=SEED + 1000,
        )

        # ----------------------------------------------------
        # Evaluate BEST model
        # ----------------------------------------------------

        best_model_path = os.path.join(
            best_dir,
            "best_model.zip"
        )

        if not os.path.isfile(best_model_path):

            raise RuntimeError(
                f"Best model was not saved for {name}. "
                "Check the evaluation callback."
            )

        best_model = PPO.load(
            best_model_path,
            env=eval_env
        )

        best_metrics = evaluate_agent(
            best_model,
            eval_env,
            episodes=N_EVAL_EPISODES,
            seed=SEED + 1000,
        )

        # ----------------------------------------------------
        # Print results
        # ----------------------------------------------------

        print(f"\nResults: {name}")

        print("\nFINAL MODEL")

        print(
            f"Mean task return: "
            f"{final_metrics['mean_return']:.3f}"
        )

        print(
            f"Return std: "
            f"{final_metrics['std_return']:.3f}"
        )

        print(
            f"Mean original environment return: "
            f"{final_metrics['mean_environment_return']:.3f}"
        )

        print(
            f"Five-target success rate: "
            f"{final_metrics['success_rate']:.1%}"
        )

        print(
            f"Average targets reached: "
            f"{final_metrics['mean_targets_reached']:.2f}/"
            f"{NUM_TARGETS}"
        )

        print(
            f"Target completion rate: "
            f"{final_metrics['target_completion_rate']:.1%}"
        )

        print("\nBEST MODEL")

        print(
            f"Mean task return: "
            f"{best_metrics['mean_return']:.3f}"
        )

        print(
            f"Return std: "
            f"{best_metrics['std_return']:.3f}"
        )

        print(
            f"Mean original environment return: "
            f"{best_metrics['mean_environment_return']:.3f}"
        )

        print(
            f"Five-target success rate: "
            f"{best_metrics['success_rate']:.1%}"
        )

        print(
            f"Average targets reached: "
            f"{best_metrics['mean_targets_reached']:.2f}/"
            f"{NUM_TARGETS}"
        )

        print(
            f"Target completion rate: "
            f"{best_metrics['target_completion_rate']:.1%}"
        )

        return {

            "method": name,

            "timesteps": TOTAL_TIMESTEPS,

            "final_mean_return":
                final_metrics["mean_return"],

            "final_std_return":
                final_metrics["std_return"],

            "final_environment_return":
                final_metrics["mean_environment_return"],

            "final_success_rate":
                final_metrics["success_rate"],

            "final_mean_targets":
                final_metrics["mean_targets_reached"],

            "final_target_completion":
                final_metrics["target_completion_rate"],

            "best_mean_return":
                best_metrics["mean_return"],

            "best_std_return":
                best_metrics["std_return"],

            "best_environment_return":
                best_metrics["mean_environment_return"],

            "best_success_rate":
                best_metrics["success_rate"],

            "best_mean_targets":
                best_metrics["mean_targets_reached"],

            "best_target_completion":
                best_metrics["target_completion_rate"],
        }

    finally:

        train_env.close()

        eval_env.close()


# ============================================================
# 9. Run experiments and save comparison
# ============================================================

if __name__ == "__main__":

    results = []

    # Baseline PPO.

    results.append(
        run_experiment(
            name="baseline_ppo",
            use_curiosity=False,
        )
    )

    # Curiosity-driven PPO.

    results.append(
        run_experiment(
            name="curiosity_ppo",
            use_curiosity=True,
        )
    )

    # Save comparison CSV.

    csv_path = os.path.join(
        OUTPUT_DIR,
        "comparison.csv"
    )

    with open(
        csv_path,
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()

        writer.writerows(results)

    # Display final comparison.

    print("\nFINAL COMPARISON")

    for result in results:

        print("\n", result)

    print(
        f"\nResults saved to {csv_path}"
    )

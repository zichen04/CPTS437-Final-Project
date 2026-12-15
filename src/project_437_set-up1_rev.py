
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

TOTAL_TIMESTEPS = 100_000
EVAL_FREQ = 10_000
N_EVAL_EPISODES = 50

SEED = 42

CURIOSITY_BETA = 0.1
BATCH_SIZE = 64
BUFFER_SIZE = 50_000

OUTPUT_DIR = "results"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 2. Reproducibility
# ============================================================

def set_seeds(seed):
    """Reset random number generators before each experiment."""

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 3. Learned dynamics model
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
# 4. Curiosity wrapper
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

    def _state(self, obs):

        return np.asarray(
            obs["observation"],
            dtype=np.float32
        )

    def step(self, action):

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

        # Calculate prediction error before training
        # on the current transition.

        with torch.no_grad():

            predicted_delta = self.dynamics(
                state_t,
                action_t
            )

            actual_delta = torch.as_tensor(
                next_state - state,
                dtype=torch.float32
            ).unsqueeze(0)

            prediction_error = torch.mean(
                (predicted_delta - actual_delta) ** 2
            ).item()

        # Bound intrinsic reward.

        intrinsic_reward = min(
            prediction_error,
            1.0
        )

        # Store transition.

        self.buffer.append(
            (state, action, next_state - state)
        )

        self.step_count += 1

        # Train dynamics model every four steps
        # once sufficient experience is available.

        if (
            len(self.buffer) >= self.batch_size
            and self.step_count % 4 == 0
        ):

            self._train_dynamics()

        self._last_obs = obs

        # Combine environmental and intrinsic rewards.

        combined_reward = float(reward) + (
            self.beta * intrinsic_reward
        )

        info = dict(info)

        info["extrinsic_reward"] = float(reward)
        info["intrinsic_reward"] = float(
            intrinsic_reward
        )

        return (
            obs,
            combined_reward,
            terminated,
            truncated,
            info,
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

    def reset(self, **kwargs):

        obs, info = self.env.reset(**kwargs)

        self._last_obs = obs

        return obs, info


# ============================================================
# 5. Create training environments
# ============================================================

def make_training_env(use_curiosity):

    env = gym.make(ENV_ID)

    if use_curiosity:

        env = CuriosityWrapper(env)

    return env


# ============================================================
# 6. Evaluate using ORIGINAL task reward
# ============================================================

def evaluate_agent(
    model,
    env,
    episodes=N_EVAL_EPISODES,
    seed=SEED + 1000
):

    episode_returns = []
    successes = []

    for episode in range(episodes):

        obs, info = env.reset(
            seed=seed + episode
        )

        total_reward = 0.0
        episode_success = False

        while True:

            action, _ = model.predict(
                obs,
                deterministic=True
            )

            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            # Always evaluate original task reward.

            total_reward += float(
                info.get("extrinsic_reward", reward)
            )

            if "is_success" in info:

                episode_success = bool(
                    np.asarray(
                        info["is_success"]
                    ).item()
                )

            if terminated or truncated:

                break

        episode_returns.append(total_reward)

        successes.append(
            float(episode_success)
        )

    return {

        "mean_return": float(
            np.mean(episode_returns)
        ),

        "std_return": float(
            np.std(episode_returns)
        ),

        "success_rate": float(
            np.mean(successes)
        ),
    }


# ============================================================
# 7. Train and compare baseline vs curiosity PPO
# ============================================================

def run_experiment(name, use_curiosity):

    print(f"\nStarting experiment: {name}")

    # Reset seeds BEFORE creating the environments
    # and initializing the curiosity network.

    set_seeds(SEED)

    train_env = make_training_env(
        use_curiosity
    )

    eval_env = gym.make(ENV_ID)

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

        # PPO configuration remains unchanged.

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
            f"Success rate: "
            f"{final_metrics['success_rate']:.1%}"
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
            f"Success rate: "
            f"{best_metrics['success_rate']:.1%}"
        )

        return {

            "method": name,

            "timesteps": TOTAL_TIMESTEPS,

            "final_mean_return":
                final_metrics["mean_return"],

            "final_std_return":
                final_metrics["std_return"],

            "final_success_rate":
                final_metrics["success_rate"],

            "best_mean_return":
                best_metrics["mean_return"],

            "best_std_return":
                best_metrics["std_return"],

            "best_success_rate":
                best_metrics["success_rate"],
        }

    finally:

        train_env.close()

        eval_env.close()


# ============================================================
# 8. Run experiments and save comparison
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

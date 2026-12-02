"""Evaluate a policy using task rewards and the starter success definition.

Success is taken from the final step of each episode, as in the original script.
Use an unwrapped task-reward environment for comparisons between methods.
"""

import numpy as np


def evaluate_agent(model, env, episodes=10, seed=42):
    episode_returns = []
    successes = []

    for episode in range(episodes):
        obs, info = env.reset(seed=seed + 1000 + episode)
        total_reward = 0.0
        episode_success = False

        while True:
            action, _ = model.predict(
                obs, deterministic=True
            )

            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            # Use the task reward, not the curiosity reward.
            total_reward += float(
                info.get("extrinsic_reward", reward)
            )

            if "is_success" in info:
                episode_success = bool(
                    np.asarray(info["is_success"]).item()
                )

            if terminated or truncated:
                break

        episode_returns.append(total_reward)
        successes.append(float(episode_success))

    return {
        "mean_return": float(np.mean(episode_returns)),
        "std_return": float(np.std(episode_returns)),
        "success_rate": float(np.mean(successes)),
    }

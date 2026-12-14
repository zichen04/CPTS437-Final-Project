"""Shared evaluation: deterministic policy, fixed number of episodes, success rate."""
import numpy as np
from .envs import make_env


def evaluate(policy_fn, env_id: str, n_episodes: int, seed: int) -> dict:
    """policy_fn(obs: np.ndarray) -> action. Returns success rate and mean return."""
    env = make_env(env_id)
    successes, returns = [], []
    for ep in range(n_episodes):
        obs, _ = env.reset(seed=seed * 10_000 + ep)
        done, ret, info = False, 0.0, {}
        while not done:
            obs, r, term, trunc, info = env.step(policy_fn(obs))
            ret += r
            done = term or trunc
        successes.append(float(info.get("is_success", 0.0)))
        returns.append(ret)
    env.close()
    return {"success_rate": float(np.mean(successes)), "mean_return": float(np.mean(returns))}

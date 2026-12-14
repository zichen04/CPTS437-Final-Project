"""SAC baseline (Stable-Baselines3). Other methods plug in via the same interface:
build(cfg, env, seed) -> model with .learn / .predict, plus optional callbacks."""
from stable_baselines3 import SAC


def build(cfg: dict, env, seed: int):
    h = cfg["sac"]
    return SAC("MlpPolicy", env, seed=seed, device=cfg.get("device", "cpu"),
               learning_rate=h["learning_rate"], buffer_size=h["buffer_size"],
               batch_size=h["batch_size"], learning_starts=h["learning_starts"],
               gamma=h["gamma"], tau=h["tau"], train_freq=h["train_freq"],
               gradient_steps=h["gradient_steps"],
               policy_kwargs=dict(net_arch=h["net_arch"]), verbose=0)


def callbacks(cfg: dict, model):
    return []

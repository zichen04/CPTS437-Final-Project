"""Usage: python -m src.train --config configs/sac_pandareach.yaml --seed 0 [--steps N] [--out DIR]"""
import argparse, importlib, os, yaml
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from .envs import make_env
from .evaluate import evaluate
from .logger import RunLogger


class EvalCallback(BaseCallback):
    def __init__(self, cfg, seed, logger, ckpt_path):
        super().__init__()
        self.cfg, self.seed, self.run_log, self.ckpt = cfg, seed, logger, ckpt_path
        self.every, self.next_eval = cfg["eval_every"], 0

    def _eval(self):
        m = evaluate(lambda o: self.model.predict(o, deterministic=True)[0],
                     self.cfg["env_id"], self.cfg["eval_episodes"], self.seed)
        self.run_log.log(self.num_timesteps, m)

    def _on_training_start(self):
        self._eval(); self.next_eval = self.every

    def _on_step(self):
        if self.num_timesteps >= self.next_eval:
            self._eval(); self.next_eval += self.every
        return True

    def _on_training_end(self):
        if self.next_eval - self.every != self.num_timesteps:  # skip duplicate row
            self._eval()
        self.model.save(self.ckpt)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=None, help="override total_steps")
    p.add_argument("--out", default="runs", help="log/checkpoint root (keep out of git)")
    a = p.parse_args()
    cfg = yaml.safe_load(open(a.config))
    if a.steps: cfg["total_steps"] = a.steps
    method = importlib.import_module(f"src.methods.{cfg['method']}")
    env = make_env(cfg["env_id"]); env.reset(seed=a.seed)
    model = method.build(cfg, env, a.seed)
    d = os.path.join(a.out, cfg["method"], cfg["env_id"], f"seed{a.seed}")
    logger = RunLogger(os.path.join(d, "log.csv"), cfg["method"], cfg["env_id"], a.seed)
    cbs = CallbackList([EvalCallback(cfg, a.seed, logger, os.path.join(d, "model")),
                        *method.callbacks(cfg, model)])
    model.learn(total_timesteps=cfg["total_steps"], callback=cbs)


if __name__ == "__main__":
    main()

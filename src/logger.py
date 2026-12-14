"""CSV log with a fixed schema shared by all methods (agreed fields)."""
import csv, os, time

FIELDS = ["method", "env", "seed", "env_steps", "success_rate", "mean_return", "wall_clock_s"]


class RunLogger:
    def __init__(self, path: str, method: str, env: str, seed: int):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.path, self.method, self.env, self.seed = path, method, env, seed
        self.t0 = time.time()
        with open(path, "w", newline="") as f:
            csv.DictWriter(f, FIELDS).writeheader()

    def log(self, env_steps: int, metrics: dict):
        row = {"method": self.method, "env": self.env, "seed": self.seed,
               "env_steps": env_steps, "success_rate": metrics["success_rate"],
               "mean_return": metrics["mean_return"],
               "wall_clock_s": round(time.time() - self.t0, 1)}
        with open(self.path, "a", newline="") as f:
            csv.DictWriter(f, FIELDS).writerow(row)
        print(row, flush=True)

"""Compatibility launcher for the original teammate PPO experiment.

Preferred command from the repository root: python -m src.train
The original command, python src/project_437_set-up1.py, still works.

The implementation now lives in config.py, envs.py, evaluate.py, train.py,
and methods/baseline.py and methods/curiosity.py.
"""

# Direct execution puts src/ on sys.path; add its parent so src imports work.
if __package__ in (None, ""):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.train import main


if __name__ == "__main__":
    main()

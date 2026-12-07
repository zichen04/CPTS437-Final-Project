"""Package local Python files for the upload-based Colab notebooks.

From the repository root:
    python tools/build_colab_bundle.py

This uses only Python's standard library and does not run experiments. Rebuild
after changing source files or requirements. Generated ZIPs are ignored by Git.
"""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parent.parent
COMMON = ["requirements.txt", "src/__init__.py", "src/methods/__init__.py"]
BUNDLES = {
    "pilot": (
        "dynamics_colab_bundle.zip",
        COMMON + ["src/methods/dynamics.py", "src/dynamics_experiment.py", "src/envs.py", "src/runtime.py"],
    ),
    "training": (
        "training_colab_bundle.zip",
        COMMON + [
            "src/envs.py", "src/evaluate.py", "src/sac_experiment.py",
            "src/methods/curiosity.py", "src/methods/dynamics.py",
            "src/methods/model_based.py",
            "src/checkpoints.py", "src/runtime.py",
            "tests/test_review_fixes.py",
        ],
    ),
    "llm": (
        "llm_colab_bundle.zip",
        COMMON + [
            "requirements-llm.txt", "src/envs.py", "src/evaluate.py", "src/runtime.py",
            "src/methods/tiny_policy.py", "src/methods/llm_init.py",
            "src/llm_prompt.py", "src/llm_generate.py", "src/llm_experiment.py",
            "src/llm_evaluation.py", "src/llm_colab.py",
            "tests/test_llm_init.py", "tests/test_llm_generation.py",
            "tests/test_llm_experiment.py", "tests/test_llm_colab.py",
            "notebooks/llm_colab.ipynb",
        ],
    ),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=[*BUNDLES, "all"], default="all")
    args = parser.parse_args()
    selected = BUNDLES if args.kind == "all" else {args.kind: BUNDLES[args.kind]}
    for archive_name, names in selected.values():
        missing = [name for name in names if not (ROOT / name).is_file()]
        if missing:
            raise FileNotFoundError(f"Cannot build {archive_name}; missing {missing}")
        destination = ROOT / archive_name
        with ZipFile(destination, "w", compression=ZIP_DEFLATED) as archive:
            for name in names:
                archive.write(ROOT / name, arcname=name)
        print(f"Built {destination} ({len(names)} files)")


if __name__ == "__main__":
    main()

"""Versioned task and tensor contract supplied to the initialization LLM."""

import json

from src.methods.llm_init import ARCHITECTURE, MAX_ABS_WEIGHT, WEIGHT_SHAPES
from src.methods.tiny_policy import FEATURE_NAMES, INITIAL_LOG_STD


PROMPT_VERSION = "reach_initialization_v1"


def build_messages():
    """Describe the task without examples of controller weights or test goals."""
    system = (
        "Design the initial numerical weights of a small robot-control network. "
        "Return exactly one complete JSON object, with no Markdown, reasoning, "
        "comments, code, or extra fields. Fill every tensor with explicit numbers. "
        "Do not use expressions, ellipses, loops, or placeholders."
    )
    specification = {
        "task": "PandaReach-v3, sparse-reward Franka Panda reaching",
        "objective": "Move the end effector toward a stationary target quickly and smoothly.",
        "feature_order": list(FEATURE_NAMES),
        "feature_definitions": {
            "goal_error": "desired_goal - achieved_goal, x/y/z in metres",
            "velocity": "current end-effector x/y/z velocity in metres per second",
        },
        "network": {
            "hidden": "h = ReLU(hidden_weight @ features + hidden_bias)",
            "output": "mu = mean_weight @ h + mean_bias",
            "deterministic_action": "action = tanh(mu), elementwise",
            "stochastic_action": (
                "SAC samples a Gaussian before applying tanh. Initial log std is "
                f"{INITIAL_LOG_STD} in every action dimension. You cannot edit uncertainty."
            ),
            "action_meaning": (
                "Three normalized world-coordinate x/y/z end-effector displacements "
                "in [-1, 1]. Positive values request positive movement along that axis. "
                "The controller scales each action by 0.05 metres to form a target "
                "displacement; the physical robot may not reach it exactly in one step."
            ),
        },
        "required_json": {
            "schema_version": 1,
            "architecture": ARCHITECTURE,
            "weights": {
                name: {"shape": list(shape), "meaning": "dense numerical array, output units in rows"}
                for name, shape in WEIGHT_SHAPES.items()
            },
        },
        "format_note": (
            "The shape descriptions above describe the required arrays; do not return "
            "those descriptions. Return actual nested arrays under each weight name."
        ),
        "numeric_constraints": f"All values must be finite JSON numbers within +/-{MAX_ABS_WEIGHT}.",
        "experiment": (
            "This is one initialization before ordinary SAC training. You receive no "
            "simulator, gradients, trajectories, validation scores, or test goals. "
            "Critics and all other learner settings are held fixed."
        ),
    }
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(specification, indent=2)},
    ]

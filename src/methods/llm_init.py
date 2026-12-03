"""Strict, reusable weight artifacts for one-time SAC actor initialization.

No LLM inference is performed here. A proposal contains only numerical tensors;
Python code, Markdown fences, duplicate keys, and unknown fields are rejected.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from src.methods.tiny_policy import INITIAL_LOG_STD, mean_layers


ARCHITECTURE = "reach_6_16_3_v1"
MAX_ABS_WEIGHT = 32.0
MAX_JSON_BYTES = 32_768
WEIGHT_SHAPES = {
    "hidden_weight": (16, 6), "hidden_bias": (16,),
    "mean_weight": (3, 16), "mean_bias": (3,),
}


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"Non-finite JSON constant: {value}")


def _check_numeric_list(value):
    if type(value) is list:
        for item in value:
            _check_numeric_list(item)
    elif type(value) not in (int, float):
        raise ValueError("Weights must contain JSON numbers, not booleans or strings.")


def validate_proposal(document):
    """Validate every field before returning independent float32 arrays."""
    if type(document) is not dict or set(document) != {"schema_version", "architecture", "weights"}:
        raise ValueError("Expected exactly schema_version, architecture, and weights.")
    if type(document["schema_version"]) is not int or document["schema_version"] != 1:
        raise ValueError("Unsupported proposal schema version.")
    if document["architecture"] != ARCHITECTURE:
        raise ValueError(f"Proposal architecture must be {ARCHITECTURE}.")
    weights = document["weights"]
    if type(weights) is not dict or set(weights) != set(WEIGHT_SHAPES):
        raise ValueError("Proposal must specify exactly the four mean-network tensors.")
    arrays = {}
    for name, shape in WEIGHT_SHAPES.items():
        if type(weights[name]) is not list:
            raise ValueError(f"{name} must be a JSON array.")
        _check_numeric_list(weights[name])
        try:
            values = np.asarray(weights[name], dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"Invalid numeric array for {name}.") from error
        if values.shape != shape:
            raise ValueError(f"{name} must have shape {shape}, got {values.shape}.")
        if not np.isfinite(values).all() or np.any(np.abs(values) > MAX_ABS_WEIGHT):
            raise ValueError(f"{name} must be finite and within +/-{MAX_ABS_WEIGHT}.")
        arrays[name] = values.astype(np.float32)
    return arrays


def parse_proposal(text):
    if len(text.encode("utf-8")) > MAX_JSON_BYTES:
        raise ValueError("Weight proposal exceeds the maximum JSON size.")
    try:
        document = json.loads(
            text, object_pairs_hook=_unique_object, parse_constant=_reject_constant,
        )
    except (json.JSONDecodeError, RecursionError) as error:
        raise ValueError("Expected one complete JSON object without surrounding text.") from error
    validate_proposal(document)
    return document


def load_proposal(path):
    path = Path(path)
    if path.stat().st_size > MAX_JSON_BYTES:
        raise ValueError("Weight proposal exceeds the maximum JSON size.")
    return parse_proposal(path.read_text(encoding="utf-8"))


def proposal_from_arrays(arrays):
    document = {
        "schema_version": 1, "architecture": ARCHITECTURE,
        "weights": {name: np.asarray(value).tolist() for name, value in arrays.items()},
    }
    validate_proposal(document)
    return document


def proposal_digest(document):
    arrays = validate_proposal(document)
    canonical = proposal_from_arrays(arrays)
    payload = json.dumps(canonical, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def save_proposal(document, path):
    canonical = proposal_from_arrays(validate_proposal(document))
    payload = json.dumps(canonical, indent=2, allow_nan=False) + "\n"
    if len(payload.encode("utf-8")) > MAX_JSON_BYTES:
        raise ValueError("Serialized proposal exceeds the maximum JSON size.")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        file.write(payload)


def export_mean_weights(model):
    hidden, mean = mean_layers(model)
    return proposal_from_arrays({
        "hidden_weight": hidden.weight.detach().cpu().numpy(),
        "hidden_bias": hidden.bias.detach().cpu().numpy(),
        "mean_weight": mean.weight.detach().cpu().numpy(),
        "mean_bias": mean.bias.detach().cpu().numpy(),
    })


def apply_proposal(model, document):
    """Apply all validated tensors once, before experience or optimizer updates.

    Copies into existing Parameters preserve optimizer references. The critics,
    target critics, log-std head, and entropy coefficient are never assigned here.
    """
    arrays = validate_proposal(document)
    hidden, mean = mean_layers(model)
    if getattr(model, "_weight_initialization_digest", None) is not None:
        raise ValueError("A weight proposal has already been applied to this policy.")
    if model.num_timesteps != 0 or model._n_updates != 0 or model.actor.optimizer.state:
        raise ValueError("Weight initialization must happen before collecting data or training.")
    if not torch.equal(model.actor.log_std.weight, torch.zeros_like(model.actor.log_std.weight)) or not torch.equal(
        model.actor.log_std.bias, torch.full_like(model.actor.log_std.bias, INITIAL_LOG_STD)
    ):
        raise ValueError("Every condition must start with the shared constant uncertainty head.")
    destinations = {
        "hidden_weight": hidden.weight, "hidden_bias": hidden.bias,
        "mean_weight": mean.weight, "mean_bias": mean.bias,
    }
    prepared = {
        name: torch.as_tensor(arrays[name], dtype=value.dtype, device=value.device)
        for name, value in destinations.items()
    }
    digest = proposal_digest(document)
    # Prepare every tensor before mutation, so invalid proposals cannot leave a
    # partially changed actor. No generated code is evaluated or executed.
    with torch.no_grad():
        for name, parameter in destinations.items():
            parameter.copy_(prepared[name])
    model._weight_initialization_digest = digest
    return digest


def proportional_proposal(position_gain=10.0, velocity_gain=1.0):
    """Encode mu = position_gain * goal_error - velocity_gain * velocity.

    Twelve ReLU units represent positive/negative parts of six inputs; four units
    are unused. SAC then squashes mu through tanh. Gains are fixed controls, not
    claimed optimal settings, and pass through the same validation as LLM weights.
    """
    if not np.isfinite([position_gain, velocity_gain]).all() or min(position_gain, velocity_gain) < 0:
        raise ValueError("Controller gains must be finite and nonnegative.")
    hidden_weight = np.zeros((16, 6), dtype=np.float32)
    hidden_weight[:6] = np.eye(6)
    hidden_weight[6:12] = -np.eye(6)
    linear = np.concatenate((position_gain * np.eye(3), -velocity_gain * np.eye(3)), axis=1)
    mean_weight = np.zeros((3, 16), dtype=np.float32)
    mean_weight[:, :6] = linear
    mean_weight[:, 6:12] = -linear
    return proposal_from_arrays({
        "hidden_weight": hidden_weight, "hidden_bias": np.zeros(16),
        "mean_weight": mean_weight, "mean_bias": np.zeros(3),
    })

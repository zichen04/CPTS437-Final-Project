"""Matched SAC runs from random, saved LLM, and fixed-controller initial weights.

No LLM is loaded here. Run after generating an accepted proposal:
    python -m src.llm_experiment --proposal-dir runs/llm_proposal_qwen9b_seed42 \
        --seeds 42 43 44 --output-dir runs/llm_comparison

SB3 callback ordering reference:
https://github.com/DLR-RM/stable-baselines3/blob/v2.7.1/stable_baselines3/common/off_policy_algorithm.py
"""

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import time
from pathlib import Path

PROCESS_STARTED = time.perf_counter()

import torch

from src.envs import EpisodeSeedWrapper, make_env
from src.llm_evaluation import InitializationEvaluation, StepCounter, isolated_evaluation
from src.methods.llm_init import (
    ARCHITECTURE, apply_proposal, export_mean_weights, load_proposal,
    proportional_proposal, proposal_digest, save_proposal,
)
from src.methods.tiny_policy import FEATURE_NAMES, INITIAL_LOG_STD, build_tiny_sac
from src.runtime import dependency_versions, save_dependency_snapshot


CONDITIONS = ("random", "llm", "controller")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def controlled_states(model):
    """Copy everything whose initialization must match for a given RL seed."""
    entropy = (model.log_ent_coef if model.log_ent_coef is not None else model.ent_coef_tensor)
    groups = {
        "critic": model.critic.state_dict(),
        "critic_target": model.critic_target.state_dict(),
        "log_std": model.actor.log_std.state_dict(),
        "entropy": {"coefficient_parameter": entropy},
    }
    return {group: {name: tensor.detach().cpu().clone() for name, tensor in state.items()}
            for group, state in groups.items()}


def state_digests(groups):
    result = {}
    for group, state in groups.items():
        digest = hashlib.sha256()
        for name, tensor in sorted(state.items()):
            digest.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode())
            digest.update(tensor.contiguous().numpy().tobytes())
        result[group] = digest.hexdigest()
    return result


def initialize_condition(model, condition, proposal=None):
    """Change only mean weights; verify controlled tensors before/after."""
    if condition not in CONDITIONS or (condition == "llm") != (proposal is not None):
        raise ValueError("Supply a proposal only for the llm condition.")
    if model.num_timesteps != 0 or model._n_updates != 0 or model.actor.optimizer.state:
        raise ValueError("Initialization auditing requires a fresh, untrained model.")
    before = state_digests(controlled_states(model))
    random_digest = proposal_digest(export_mean_weights(model))
    selected = proposal if condition == "llm" else proportional_proposal() if condition == "controller" else None
    if selected is not None:
        apply_proposal(model, selected)
    actual = export_mean_weights(model)
    actual_digest = proposal_digest(actual)
    if selected is not None and actual_digest != proposal_digest(selected):
        raise RuntimeError("Executed actor weights do not match the requested initialization.")
    controls = controlled_states(model)
    if state_digests(controls) != before:
        raise RuntimeError("Initialization changed critics, uncertainty, or entropy coefficient.")
    return actual, controls, {
        "condition": condition, "architecture": ARCHITECTURE,
        "random_mean_sha256_before_initialization": random_digest,
        "initial_mean_sha256": actual_digest,
        "controlled_sha256": before,
        "feature_order": list(FEATURE_NAMES), "initial_log_std": INITIAL_LOG_STD,
        "editable_mean_parameters": 163,
        "controller_gains": {"position": 10.0, "velocity": 1.0} if condition == "controller" else None,
    }


def load_generation(directory):
    """Require accepted output plus its recorded cost, without importing inference."""
    proposal = load_proposal(directory / "proposal.json")
    summary = json.loads((directory / "generation_summary.json").read_text(encoding="utf-8"))
    if summary.get("status") != "accepted" or summary.get("proposal_sha256") != proposal_digest(proposal):
        raise ValueError("Generation must be accepted and its digest must match proposal.json.")
    if summary.get("ended_with_eos") is not True or summary.get("hit_limit") is not False:
        raise ValueError("Generation must be complete, with EOS and without a token/time-limit rejection.")
    if type(summary.get("generate_calls")) is not int or summary["generate_calls"] != 1:
        raise ValueError("Expected exactly one recorded generation call.")
    if type(summary.get("environment_interactions")) is not int or summary["environment_interactions"] != 0:
        raise ValueError("Proposal generation must have zero recorded environment interactions.")
    seconds = summary.get("timings_seconds", {}).get("total")
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0:
        raise ValueError("Generation summary must contain a finite nonnegative total elapsed time.")
    if not isinstance(summary.get("resolved_revision"), str) or not summary["resolved_revision"]:
        raise ValueError("Generation summary must identify the resolved model revision.")
    return proposal, summary, float(seconds)


def validate_seed_ranges(args):
    """Reserve disjoint training, curve-evaluation and final-evaluation ranges.

    At most one episode ends per training step. Include the automatic reset after
    the last step, so all possible training episode seeds are reserved here.
    """
    maximum = 2**32 - 1
    ranges = [
        ("curve evaluation", args.eval_seed_start, args.eval_seed_start + args.eval_episodes - 1),
        ("final evaluation", args.final_eval_seed_start, args.final_eval_seed_start + args.final_eval_episodes - 1),
    ]
    for label, start, end in ranges:
        if not 0 <= start <= end <= maximum:
            raise ValueError(f"Invalid {label} seed range.")
    if max(ranges[0][1], ranges[1][1]) <= min(ranges[0][2], ranges[1][2]):
        raise ValueError("Curve and final evaluation seed ranges must be disjoint.")
    for seed in args.seeds:
        end = seed + args.total_timesteps
        if not 0 <= seed <= end <= maximum:
            raise ValueError("Training seed range exceeds the supported 32-bit range.")
        for label, first, last in ranges:
            if max(seed, first) <= min(end, last):
                raise ValueError(f"Training seed range overlaps {label} seeds.")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--proposal-dir", type=Path)
    parser.add_argument("--total-timesteps", type=int, default=100_000)
    parser.add_argument("--learning-starts", type=int, default=1_000)
    parser.add_argument("--buffer-size", type=int, default=50_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--eval-freq", type=int, default=5_000)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--eval-seed-start", type=int, default=1_000_000)
    parser.add_argument("--final-eval-episodes", type=int, default=100)
    parser.add_argument("--final-eval-seed-start", type=int, default=2_000_000)
    parser.add_argument("--checkpoint-freq", type=int, default=10_000)
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    counts = (args.total_timesteps, args.buffer_size, args.batch_size, args.eval_freq,
              args.eval_episodes, args.final_eval_episodes, args.checkpoint_freq, args.torch_threads)
    if min(counts) < 1 or min(args.buffer_size, args.batch_size) < 2:
        parser.error("Counts must be positive; buffer and batch sizes must be at least 2.")
    if not 0 <= args.learning_starts < args.total_timesteps:
        parser.error("Require 0 <= learning_starts < total_timesteps.")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.conditions)) != len(args.conditions):
        parser.error("Seeds and conditions must not contain duplicates.")
    if ("llm" in args.conditions) != (args.proposal_dir is not None):
        parser.error("Supply --proposal-dir exactly when the llm condition is selected.")
    try:
        validate_seed_ranges(args)
    except ValueError as error:
        parser.error(str(error))
    if args.output_dir.exists() and (not args.output_dir.is_dir() or any(args.output_dir.iterdir())):
        parser.error("Choose an empty output directory; runs are never overwritten.")
    return args


def hardware_record(model):
    record = {"device": str(model.device), "platform": platform.platform(),
              "processor": platform.processor(), "logical_cpus": os.cpu_count(),
              "torch_threads": torch.get_num_threads()}
    if model.device.type == "cuda":
        record.update(gpu=torch.cuda.get_device_name(model.device), cuda_version=torch.version.cuda)
    return record


def run_condition(args, condition, seed, proposal, proposal_seconds, expected_controls):
    directory = args.output_dir / f"{condition}_seed{seed}"
    directory.mkdir()
    started = time.perf_counter()
    train_env = train_counter = eval_env = model = callback = None
    summary = {"status": "started", "condition": condition, "seed": seed,
               "proposal_generation_seconds_unamortized": proposal_seconds if condition == "llm" else 0.0}
    write_json(directory / "run_summary.json", summary)
    try:
        train_counter = StepCounter(make_env("PandaReach-v3"))
        train_env = EpisodeSeedWrapper(train_counter, seed=seed)
        eval_env = StepCounter(make_env("PandaReach-v3"))
        model = build_tiny_sac(
            train_env, seed=seed, device=args.device, learning_starts=args.learning_starts,
            buffer_size=args.buffer_size, batch_size=args.batch_size,
        )
        actual, controls, initialization = initialize_condition(
            model, condition, proposal if condition == "llm" else None,
        )
        if expected_controls is not None and initialization["controlled_sha256"] != expected_controls:
            raise RuntimeError("Initial controlled parameters differ between conditions for this seed.")
        save_proposal(actual, directory / "initial_mean_weights.json")
        torch.save(controls, directory / "initial_controls.pt")
        write_json(directory / "initialization.json", initialization)
        summary["initialization"] = initialization
        summary["hardware"] = hardware_record(model)
        write_json(directory / "config.json", {
            **json.loads((args.output_dir / "config.json").read_text(encoding="utf-8")),
            "condition": condition, "seed": seed, "hardware": summary["hardware"],
        })
        callback = InitializationEvaluation(
            eval_env, directory, total_steps=args.total_timesteps, frequency=args.eval_freq,
            episodes=args.eval_episodes, seed_start=args.eval_seed_start,
            checkpoint_frequency=args.checkpoint_freq, run_started=started,
            proposal_seconds=summary["proposal_generation_seconds_unamortized"],
        )
        summary["status"] = "training"
        write_json(directory / "run_summary.json", summary)
        model.learn(total_timesteps=args.total_timesteps, callback=callback)
        if model.num_timesteps != args.total_timesteps or train_counter.steps != model.num_timesteps:
            raise RuntimeError("Actual simulator interactions do not match the real training budget.")
        if model._n_updates != args.total_timesteps - args.learning_starts:
            raise RuntimeError("Policy update count differs from the matched one-update-per-step schedule.")
        # A separate goal set is evaluated once, after training. No policy selection.
        held_out = isolated_evaluation(
            model, eval_env, episodes=args.final_eval_episodes, seed_start=args.final_eval_seed_start,
        )
        write_json(directory / "final_evaluation.json", held_out)
        model.save(directory / "final_policy.zip")
        summary.update(
            status="complete", final_curve_evaluation=callback.rows[-1], final_held_out_evaluation=held_out,
            learning_loop_seconds_excluding_evaluation=callback.loop_seconds_excluding_evaluation,
        )
        return summary
    except BaseException as error:
        summary["status"] = "interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "error"
        summary["error"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        summary["elapsed_seconds_including_setup_evaluation_and_saving"] = time.perf_counter() - started
        summary["elapsed_seconds_plus_proposal_unamortized"] = (
            summary["elapsed_seconds_including_setup_evaluation_and_saving"]
            + summary["proposal_generation_seconds_unamortized"]
        )
        summary["real_training_steps"] = train_counter.steps if train_counter else 0
        summary["policy_updates"] = model._n_updates if model is not None else 0
        summary["evaluation_steps"] = eval_env.steps if eval_env else 0
        summary["evaluation_episodes"] = eval_env.episodes if eval_env else 0
        summary["total_environment_steps"] = summary["real_training_steps"] + summary["evaluation_steps"]
        summary["evaluation_seconds"] = (
            (callback.evaluation_seconds if callback else 0.0)
            + summary.get("final_held_out_evaluation", {}).get("evaluation_seconds_this_round", 0.0)
        )
        try:
            write_json(directory / "run_summary.json", summary)
        finally:
            try:
                if train_env is not None:
                    train_env.close()
                elif train_counter is not None:
                    train_counter.close()
            finally:
                if eval_env is not None:
                    eval_env.close()


def main():
    args = parse_args()
    proposal = generation = None
    proposal_seconds = 0.0
    if args.proposal_dir is not None:
        proposal, generation, proposal_seconds = load_generation(args.proposal_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.torch_threads)
    root = Path(__file__).resolve().parent
    config = {
        "env_id": "PandaReach-v3", "architecture": ARCHITECTURE,
        "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "learner": {"learning_rate": 3e-4, "train_freq": 1, "gradient_steps": 1,
                    "actor_hidden": [16], "critic_hidden": [128, 128], "initial_log_std": INITIAL_LOG_STD},
        "versions": dependency_versions(),
        "source_sha256": {name: hashlib.sha256((root / name).read_text(encoding="utf-8").encode()).hexdigest()
                          for name in ("llm_experiment.py", "llm_evaluation.py", "methods/llm_init.py",
                                       "methods/tiny_policy.py", "envs.py", "evaluate.py", "runtime.py")},
        "evaluation_seeds": list(range(args.eval_seed_start, args.eval_seed_start + args.eval_episodes)),
        "final_evaluation_seeds": list(range(args.final_eval_seed_start, args.final_eval_seed_start + args.final_eval_episodes)),
        "proposal_sha256": proposal_digest(proposal) if proposal is not None else None,
        "proposal_generation_seconds_once": proposal_seconds,
        "proposal_cost_scope": "Recorded accepted generation attempt only; report any other manual attempts separately.",
        "warm_up": "Uniform random actions for learning_starts steps in every condition; initial actor does not control these actions.",
        "policy_snapshots": "Scheduled policies only, without replay or a supported training-resume command.",
    }
    write_json(args.output_dir / "config.json", config)
    save_dependency_snapshot(args.output_dir)
    if generation is not None:
        directory = args.output_dir / "proposal"
        directory.mkdir()
        save_proposal(proposal, directory / "proposal.json")
        shutil.copyfile(args.proposal_dir / "generation_summary.json", directory / "generation_summary.json")
        for name in ("messages.json", "prompt.txt", "raw_response.txt", "response.txt", "output_token_ids.json", "requirements.lock.txt"):
            source = args.proposal_dir / name
            if source.is_file():
                shutil.copyfile(source, directory / name)
    comparison = {"status": "running", "completed_runs": [], "controlled_sha256_by_seed": {},
                  "proposal_generation_seconds_once": proposal_seconds, "llm_inference_calls_in_this_comparison": 0}

    def persist_comparison():
        elapsed = time.perf_counter() - PROCESS_STARTED
        completed_llm = sum(r["condition"] == "llm" for r in comparison["completed_runs"])
        comparison.update(
            local_elapsed_seconds=elapsed,
            local_elapsed_plus_recorded_generation_seconds=elapsed + proposal_seconds,
            completed_llm_runs=completed_llm,
            proposal_generation_seconds_per_completed_llm_run=(proposal_seconds / completed_llm if completed_llm else None),
        )
        write_json(args.output_dir / "comparison_summary.json", comparison)

    persist_comparison()
    try:
        for seed in args.seeds:
            expected = None
            for condition in args.conditions:
                comparison["active_run"] = f"{condition}_seed{seed}"
                persist_comparison()
                result = run_condition(args, condition, seed, proposal, proposal_seconds, expected)
                expected = result["initialization"]["controlled_sha256"]
                comparison["controlled_sha256_by_seed"][str(seed)] = expected
                comparison["completed_runs"].append(result)
                comparison["active_run"] = None
                persist_comparison()
        comparison["status"] = "complete"
    except BaseException as error:
        comparison["status"] = "interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "error"
        comparison["error"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        persist_comparison()
    print(f"Saved matched comparison: {args.output_dir}")


if __name__ == "__main__":
    main()

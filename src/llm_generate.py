"""Generate one reusable policy initialization using a local open-weight model.

Example on a CUDA runtime, after installing requirements-llm.txt:
    python -m src.llm_generate --output-dir runs/llm_proposal_qwen_seed42

No simulator interactions, policy training, automatic retries, or API charges.
Loading/downloading time and generation time are recorded separately. The token
budget is strict; max_time is a best-effort Transformers decoding time limit.

API references:
https://huggingface.co/docs/transformers/model_doc/qwen3_5
https://huggingface.co/docs/transformers/quantization/bitsandbytes
"""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

PROCESS_STARTED = time.perf_counter()

import torch

from src.llm_prompt import PROMPT_VERSION, build_messages
from src.methods.llm_init import parse_proposal, proposal_digest, save_proposal
from src.runtime import dependency_versions, save_dependency_snapshot


SUPPORTED_MODELS = ("Qwen/Qwen3.5-9B", "Qwen/Qwen3.5-4B")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_response_artifacts(
    output_dir, raw_response, response, output_ids, *, ended_with_eos, hit_limit,
):
    """Keep the exact output even when it is truncated or fails schema validation."""
    names = ("raw_response.txt", "response.txt", "output_token_ids.json", "proposal.json")
    if any((output_dir / name).exists() for name in names):
        raise FileExistsError("Response artifacts already exist; use a fresh attempt directory.")
    (output_dir / "raw_response.txt").write_text(raw_response, encoding="utf-8")
    (output_dir / "response.txt").write_text(response, encoding="utf-8")
    write_json(output_dir / "output_token_ids.json", output_ids)
    if hit_limit:
        raise ValueError("Generation reached a token/time limit without EOS; response is not accepted.")
    if not ended_with_eos:
        raise ValueError("Generation did not finish with EOS; response is not accepted.")
    document = parse_proposal(response)
    save_proposal(document, output_dir / "proposal.json")
    return proposal_digest(document)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", choices=SUPPORTED_MODELS, default=SUPPORTED_MODELS[0])
    parser.add_argument("--revision", default="main")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-context-tokens", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int, default=2048)
    parser.add_argument("--max-generation-seconds", type=float, default=300)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.seed < 0 or not 0 < args.max_new_tokens < args.max_context_tokens:
        parser.error("Use a nonnegative seed and 0 < max_new_tokens < max_context_tokens.")
    if (
        not math.isfinite(args.max_generation_seconds) or args.max_generation_seconds <= 0
        or not math.isfinite(args.temperature) or args.temperature < 0
    ):
        parser.error("Use a positive finite time budget and a nonnegative finite temperature.")
    if args.output_dir.exists() and (
        not args.output_dir.is_dir() or any(args.output_dir.iterdir())
    ):
        parser.error("Choose an empty output directory; proposal attempts are never overwritten.")
    return args


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = PROCESS_STARTED
    summary = {
        "status": "started", "prompt_version": PROMPT_VERSION,
        "settings": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "versions": dependency_versions(), "generate_calls": 0,
        "environment_interactions": 0, "timings_seconds": {},
        "source_sha256": {
            name: hashlib.sha256((Path(__file__).resolve().parent / name).read_text(encoding="utf-8").encode()).hexdigest()
            for name in ("llm_generate.py", "llm_prompt.py", "methods/llm_init.py", "methods/tiny_policy.py", "runtime.py")
        },
        "quantization": {
            "bits": 4, "type": "nf4", "double_quant": True,
            "compute_dtype": "float16", "attention_implementation": "eager",
            "device_map": "entire model on cuda:0; no CPU offload",
        },
    }
    messages = build_messages()
    write_json(args.output_dir / "messages.json", messages)
    write_json(args.output_dir / "generation_summary.json", summary)
    model = None
    tokenizer = None
    try:
        save_dependency_snapshot(args.output_dir)
        if not torch.cuda.is_available():
            raise RuntimeError("Proposal generation requires an NVIDIA GPU; select a Colab GPU runtime.")
        properties = torch.cuda.get_device_properties(0)
        summary["hardware"] = {
            "gpu": properties.name, "total_vram_bytes": properties.total_memory,
            "cuda_version": torch.version.cuda,
        }
        # Lazy imports let schema checks and RL runs work without the LLM stack.
        from huggingface_hub import HfApi
        from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen3_5ForConditionalGeneration, set_seed

        resolving = time.perf_counter()
        resolved = HfApi().model_info(args.model_id, revision=args.revision).sha
        if not resolved:
            raise RuntimeError("Could not resolve an immutable model revision.")
        summary["resolved_revision"] = resolved
        summary["timings_seconds"]["resolve_revision"] = time.perf_counter() - resolving
        loading_tokenizer = time.perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(args.model_id, revision=resolved, trust_remote_code=False)
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        (args.output_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        input_tokens = int(inputs["input_ids"].shape[1])
        summary["input_tokens"] = input_tokens
        if input_tokens + args.max_new_tokens > args.max_context_tokens:
            raise ValueError("Prompt plus output allowance exceeds the configured context budget.")
        summary["timings_seconds"]["tokenizer_and_prompt"] = time.perf_counter() - loading_tokenizer
        set_seed(args.seed)
        torch.cuda.reset_peak_memory_stats(0)
        loading_model = time.perf_counter()
        quantization = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float16,
        )
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            args.model_id, revision=resolved, trust_remote_code=False,
            quantization_config=quantization, dtype=torch.float16,
            device_map={"": 0}, attn_implementation="eager",
        )
        model.eval()
        torch.cuda.synchronize(0)
        summary["timings_seconds"]["model_load"] = time.perf_counter() - loading_model
        summary["model_memory_footprint_bytes"] = int(model.get_memory_footprint())
        inputs = {key: value.to("cuda:0") for key, value in inputs.items()}
        generation_settings = {
            "max_new_tokens": args.max_new_tokens,
            "max_time": args.max_generation_seconds,
            "do_sample": args.temperature > 0,
            "num_beams": 1, "num_return_sequences": 1,
            "return_dict_in_generate": True,
            "use_cache": True,
        }
        if args.temperature > 0:
            generation_settings.update(temperature=args.temperature, top_p=0.95, top_k=20)
        summary["generation_settings"] = generation_settings
        summary["generate_calls"] = 1
        summary["status"] = "generating"
        write_json(args.output_dir / "generation_summary.json", summary)
        generating = time.perf_counter()
        with torch.inference_mode():
            result = model.generate(**inputs, **generation_settings)
        torch.cuda.synchronize(0)
        generation_seconds = time.perf_counter() - generating
        summary["timings_seconds"]["generation"] = generation_seconds
        output_ids = result.sequences[0, input_tokens:].detach().cpu().tolist()
        summary["output_tokens"] = len(output_ids)
        eos = model.generation_config.eos_token_id
        eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
        ended_with_eos = bool(output_ids and output_ids[-1] in eos_ids)
        summary["ended_with_eos"] = ended_with_eos
        summary["hit_limit"] = not ended_with_eos and (
            len(output_ids) >= args.max_new_tokens or generation_seconds >= args.max_generation_seconds
        )
        raw_response = tokenizer.decode(output_ids, skip_special_tokens=False)
        response = tokenizer.decode(output_ids, skip_special_tokens=True)
        validating = time.perf_counter()
        try:
            summary["proposal_sha256"] = save_response_artifacts(
                args.output_dir, raw_response, response, output_ids,
                ended_with_eos=ended_with_eos, hit_limit=summary["hit_limit"],
            )
        except ValueError:
            summary["status"] = "rejected"
            raise
        finally:
            summary["timings_seconds"]["validation"] = time.perf_counter() - validating
        summary["status"] = "accepted"
        print(f"Saved validated initialization: {args.output_dir / 'proposal.json'}")
    except BaseException as error:
        if summary["status"] != "rejected":
            summary["status"] = "interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "error"
        summary["error"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        summary["timings_seconds"]["total"] = time.perf_counter() - started
        if torch.cuda.is_available():
            try:
                summary["peak_allocated_vram_bytes"] = int(torch.cuda.max_memory_allocated(0))
                summary["peak_reserved_vram_bytes"] = int(torch.cuda.max_memory_reserved(0))
            except RuntimeError:
                pass
        write_json(args.output_dir / "generation_summary.json", summary)
        del model, tokenizer


if __name__ == "__main__":
    main()

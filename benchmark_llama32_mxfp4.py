#!/usr/bin/env python3

import argparse
import inspect
import math
import statistics
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, FPQuantConfig


DTYPE_MAP = {
    "auto": "auto",
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark BF16 or MXFP4 inference with Transformers + FP-Quant."
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--mode", choices=["bf16", "mxfp4"], default="mxfp4")
    parser.add_argument(
        "--prompt",
        default="Explain why low-bit quantization can speed up large language model inference.",
    )
    parser.add_argument(
        "--system-prompt",
        default="You are a helpful assistant.",
    )
    parser.add_argument("--prompt-repeat", type=int, default=1)
    parser.add_argument("--target-input-tokens", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=10)
    parser.add_argument(
        "--torch-dtype",
        choices=sorted(DTYPE_MAP.keys()),
        default="bfloat16",
    )
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument(
        "--forward-method",
        choices=["quest", "abs_max"],
        default="quest",
    )
    parser.add_argument(
        "--hadamard-group-size",
        type=int,
        choices=[32, 64, 128],
        default=32,
    )
    parser.add_argument(
        "--transform-init",
        choices=["hadamard", "identity", "gsr", "none"],
        default="hadamard",
    )
    parser.add_argument(
        "--transform-modules",
        nargs="*",
        default=None,
        help="Only these module-name suffixes keep the requested transform; other linear layers fall back to none.",
    )
    parser.add_argument("--pseudoquantization", action="store_true")
    return parser.parse_args()


def resolve_dtype(name: str):
    return DTYPE_MAP[name]


def resolve_input_device(model):
    hf_device_map = getattr(model, "hf_device_map", None)
    if hf_device_map:
        for value in hf_device_map.values():
            if value == "disk":
                continue
            if isinstance(value, int):
                return f"cuda:{value}"
            if isinstance(value, str):
                return value
    if hasattr(model, "device"):
        return str(model.device)
    return "cuda" if torch.cuda.is_available() else "cpu"


def sync_if_needed(device):
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def build_prompt_text(tokenizer, system_prompt, user_prompt):
    if getattr(tokenizer, "chat_template", None):
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    if system_prompt:
        return f"System: {system_prompt}\nUser: {user_prompt}\nAssistant:"
    return user_prompt


def build_inputs(tokenizer, prompt_text, target_input_tokens, prompt_repeat, batch_size):
    encoded = tokenizer(prompt_text, return_tensors="pt")
    input_ids = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]

    if target_input_tokens is not None:
        repeats = max(1, math.ceil(target_input_tokens / input_ids.shape[1]))
        input_ids = input_ids.repeat(1, repeats)[:, :target_input_tokens]
        attention_mask = attention_mask.repeat(1, repeats)[:, :target_input_tokens]
    elif prompt_repeat > 1:
        input_ids = input_ids.repeat(1, prompt_repeat)
        attention_mask = attention_mask.repeat(1, prompt_repeat)

    if batch_size > 1:
        input_ids = input_ids.repeat(batch_size, 1)
        attention_mask = attention_mask.repeat(batch_size, 1)

    return {
        "input_ids": input_ids.contiguous(),
        "attention_mask": attention_mask.contiguous(),
    }


def move_inputs_to_device(inputs, device):
    return {name: tensor.to(device) for name, tensor in inputs.items()}


def patch_transformers_fp_quant_adapt_config():
    try:
        import transformers.integrations.fp_quant as hf_fp_quant
    except Exception:
        return

    if getattr(hf_fp_quant, "_qutlass_modules_to_transform_patched", False):
        return

    original = hf_fp_quant.adapt_fp_quant_config

    def wrapped(config):
        adapted = original(config)
        modules_to_transform = getattr(config, "modules_to_transform", None)
        if modules_to_transform is not None:
            adapted.modules_to_transform = list(modules_to_transform)
        return adapted

    hf_fp_quant.adapt_fp_quant_config = wrapped
    hf_fp_quant._qutlass_modules_to_transform_patched = True


def build_model(args):
    load_kwargs = {
        "device_map": args.device_map,
        "trust_remote_code": args.trust_remote_code,
        "dtype": resolve_dtype(args.torch_dtype),
    }

    if args.mode == "mxfp4":
        patch_transformers_fp_quant_adapt_config()
        quant_config = FPQuantConfig(
            forward_dtype="mxfp4",
            forward_method=args.forward_method,
            backward_dtype="bf16",
            store_master_weights=False,
            hadamard_group_size=args.hadamard_group_size,
            pseudoquantization=args.pseudoquantization,
            transform_init="identity" if args.transform_init == "none" else args.transform_init,
            modules_to_not_convert=["lm_head"],
        )
        if args.transform_init == "none":
            quant_config.transform_init = "none"
        if args.transform_modules:
            quant_config.modules_to_transform = list(args.transform_modules)
        load_kwargs["quantization_config"] = quant_config

    load_start = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(args.model, **load_kwargs)
    model.eval()
    load_time = time.perf_counter() - load_start
    return model, load_time


def model_forward_kwargs(model, kwargs):
    signature = inspect.signature(model.forward).parameters
    if "logits_to_keep" in signature:
        kwargs["logits_to_keep"] = 1
    return kwargs


def benchmark_once(model, inputs, args):
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]

    sync_if_needed(input_ids.device)
    total_start = time.perf_counter()

    prefill_kwargs = model_forward_kwargs(
        model,
        {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "use_cache": True,
            "return_dict": True,
        },
    )
    outputs = model(**prefill_kwargs)
    sync_if_needed(input_ids.device)
    prefill_end = time.perf_counter()
    prefill_time = prefill_end - total_start

    next_tokens = outputs.logits[:, -1:].argmax(dim=-1)
    sync_if_needed(input_ids.device)
    ttft = time.perf_counter() - total_start

    decode_only_time = 0.0
    generated_tokens_per_seq = args.max_new_tokens

    if args.max_new_tokens > 1:
        past_key_values = outputs.past_key_values
        decode_start = time.perf_counter()
        current_tokens = next_tokens
        current_attention_mask = attention_mask

        for _ in range(args.max_new_tokens - 1):
            current_attention_mask = torch.cat(
                [
                    current_attention_mask,
                    torch.ones(
                        current_attention_mask.shape[0],
                        1,
                        device=current_attention_mask.device,
                        dtype=current_attention_mask.dtype,
                    ),
                ],
                dim=-1,
            )

            model_inputs = model.prepare_inputs_for_generation(
                current_tokens,
                past_key_values=past_key_values,
                attention_mask=current_attention_mask,
                use_cache=True,
            )
            model_inputs["return_dict"] = True
            model_inputs = model_forward_kwargs(model, model_inputs)
            outputs = model(**model_inputs)
            past_key_values = outputs.past_key_values
            current_tokens = outputs.logits[:, -1:].argmax(dim=-1)

        sync_if_needed(input_ids.device)
        decode_only_time = time.perf_counter() - decode_start

    total_generation_time = ttft + decode_only_time
    decode_tokens_after_first_per_seq = max(generated_tokens_per_seq - 1, 0)
    total_generated_tokens = generated_tokens_per_seq * args.batch_size
    total_decode_tokens_after_first = decode_tokens_after_first_per_seq * args.batch_size

    return {
        "prefill_time_s": prefill_time,
        "ttft_s": ttft,
        "decode_only_time_s": decode_only_time,
        "total_generation_time_s": total_generation_time,
        "generated_tokens_per_seq": float(generated_tokens_per_seq),
        "decode_tokens_after_first_per_seq": float(decode_tokens_after_first_per_seq),
        "total_generated_tokens": float(total_generated_tokens),
        "total_decode_tokens_after_first": float(total_decode_tokens_after_first),
    }


def aggregate(results):
    metrics = {}
    for key in results[0]:
        values = [result[key] for result in results]
        metrics[key] = statistics.mean(values)
    return metrics


def add_rate_metrics(metrics):
    decode_time = metrics["decode_only_time_s"]
    total_time = metrics["total_generation_time_s"]

    if decode_time > 0:
        metrics["avg_decode_tokens_per_s_per_seq"] = (
            metrics["decode_tokens_after_first_per_seq"] / decode_time
        )
        metrics["avg_decode_tokens_per_s_total"] = (
            metrics["total_decode_tokens_after_first"] / decode_time
        )
    else:
        metrics["avg_decode_tokens_per_s_per_seq"] = 0.0
        metrics["avg_decode_tokens_per_s_total"] = 0.0

    metrics["avg_all_generated_tokens_per_s_per_seq"] = (
        metrics["generated_tokens_per_seq"] / total_time if total_time > 0 else 0.0
    )
    metrics["avg_all_generated_tokens_per_s_total"] = (
        metrics["total_generated_tokens"] / total_time if total_time > 0 else 0.0
    )
    return metrics


def main():
    args = parse_args()

    if args.transform_init == "none":
        if args.mode != "mxfp4":
            raise SystemExit("transform_init=none only supports --mode mxfp4")
        if args.forward_method != "abs_max":
            raise SystemExit("transform_init=none only supports --forward-method abs_max")
        if args.hadamard_group_size != 32:
            raise SystemExit("transform_init=none only supports --hadamard-group-size 32")
        if args.pseudoquantization:
            raise SystemExit("transform_init=none does not support --pseudoquantization")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        trust_remote_code=args.trust_remote_code,
    )
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model, load_time = build_model(args)
    input_device = resolve_input_device(model)

    prompt_text = build_prompt_text(tokenizer, args.system_prompt, args.prompt)
    raw_inputs = build_inputs(
        tokenizer,
        prompt_text,
        args.target_input_tokens,
        args.prompt_repeat,
        args.batch_size,
    )
    inputs = move_inputs_to_device(raw_inputs, input_device)
    input_tokens = int(inputs["input_ids"].shape[-1])

    for _ in range(args.warmup):
        _ = benchmark_once(model, inputs, args)

    results = [benchmark_once(model, inputs, args) for _ in range(args.repeat)]
    metrics = add_rate_metrics(aggregate(results))

    print("=== Config ===")
    print(f"model: {args.model}")
    print(f"mode: {args.mode}")
    print(f"torch_dtype: {args.torch_dtype}")
    print(f"device_map: {args.device_map}")
    print(f"input_device: {input_device}")
    print(f"load_time_s: {load_time:.3f}")
    if args.mode == "mxfp4":
        print(f"forward_method: {args.forward_method}")
        print(f"hadamard_group_size: {args.hadamard_group_size}")
        print(f"transform_init: {args.transform_init}")
        print(
            "transform_modules: "
            + (",".join(args.transform_modules) if args.transform_modules else "all")
        )
        print(f"pseudoquantization: {args.pseudoquantization}")
    print()

    print("=== Workload ===")
    print(f"batch_size: {float(args.batch_size):.1f}")
    print(f"prompt_repeat: {args.prompt_repeat}")
    print(f"target_input_tokens: {args.target_input_tokens}")
    print(f"input_tokens: {input_tokens}")
    print(f"max_new_tokens: {args.max_new_tokens}")
    print(f"warmup: {args.warmup}")
    print(f"repeat: {args.repeat}")
    print()

    print("=== Result ===")
    print(f"prefill_time_s: {metrics['prefill_time_s']:.6f}")
    print(f"ttft_s: {metrics['ttft_s']:.6f}")
    print(f"decode_only_time_s: {metrics['decode_only_time_s']:.6f}")
    print(f"total_generation_time_s: {metrics['total_generation_time_s']:.6f}")
    print(f"generated_tokens_per_seq: {metrics['generated_tokens_per_seq']:.1f}")
    print(
        f"decode_tokens_after_first_per_seq: {metrics['decode_tokens_after_first_per_seq']:.1f}"
    )
    print(f"total_generated_tokens: {metrics['total_generated_tokens']:.1f}")
    print(
        f"total_decode_tokens_after_first: {metrics['total_decode_tokens_after_first']:.1f}"
    )
    print(
        f"avg_decode_tokens_per_s_per_seq: {metrics['avg_decode_tokens_per_s_per_seq']:.2f}"
    )
    print(
        f"avg_decode_tokens_per_s_total: {metrics['avg_decode_tokens_per_s_total']:.2f}"
    )
    print(
        f"avg_all_generated_tokens_per_s_per_seq: {metrics['avg_all_generated_tokens_per_s_per_seq']:.2f}"
    )
    print(
        f"avg_all_generated_tokens_per_s_total: {metrics['avg_all_generated_tokens_per_s_total']:.2f}"
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3

import argparse
import inspect
import math
import statistics
import time
from copy import copy

import torch
from fast_hadamard_transform import hadamard_transform
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer

from fp_quant.module import FPQuantLinear
from fp_quant.utils import FPQuantConfig, FPQuantDtype


DTYPE_MAP = {
    "auto": "auto",
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


class FullChannelHadamardWrapper(nn.Module):
    def __init__(self, linear: FPQuantLinear):
        super().__init__()
        self.linear = linear
        self.in_features = linear.in_features
        self.scale = 1.0 / math.sqrt(self.in_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_shape = x.shape
        x = hadamard_transform(
            x.contiguous().reshape(-1, self.in_features),
            scale=self.scale,
        ).reshape(x_shape)
        return self.linear(x)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark MXFP4 inference with full-channel FHT before selected modules and none-path quantization."
    )
    parser.add_argument("--model", required=True)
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
        "--fht-modules",
        nargs="*",
        default=["down_proj"],
        help="Module-name suffixes that apply full-channel FHT before the MXFP4 none-path linear.",
    )
    parser.add_argument(
        "--modules-to-not-convert",
        nargs="*",
        default=["lm_head"],
    )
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


def build_quant_config(args):
    return FPQuantConfig(
        forward_dtype=FPQuantDtype.MXFP4,
        forward_method="abs_max",
        backward_dtype=FPQuantDtype.BF16,
        store_master_weights=False,
        hadamard_group_size=32,
        pseudoquantization=False,
        transform_init="none",
        modules_to_not_convert=list(args.modules_to_not_convert),
    )


def rotate_weight_for_full_hadamard(weight: torch.Tensor) -> torch.Tensor:
    in_features = weight.shape[-1]
    if in_features & (in_features - 1):
        raise ValueError(
            f"Full-channel Hadamard requires power-of-two input dim, got {in_features}."
        )
    return hadamard_transform(weight.contiguous(), scale=1.0 / math.sqrt(in_features))


def build_fpquant_linear(module: nn.Linear, config: FPQuantConfig, apply_full_fht: bool):
    module_config = copy(config)
    quant_linear = FPQuantLinear(
        module.in_features,
        module.out_features,
        config=module_config,
        bias=module.bias is not None,
        device=module.weight.device,
        dtype=module.weight.dtype,
    )

    weight = module.weight.data
    if apply_full_fht:
        weight = rotate_weight_for_full_hadamard(weight)

    quant_linear.weight.data.copy_(weight)
    if module.bias is not None:
        quant_linear.bias.data.copy_(module.bias.data)
    quant_linear.source_cls = type(module)
    quant_linear.requires_grad_(False)
    quant_linear.pre_forward()

    if apply_full_fht:
        return FullChannelHadamardWrapper(quant_linear)
    return quant_linear


def replace_linears_with_fpquant(model, config: FPQuantConfig, fht_modules):
    transformed = []

    def recurse(module, prefix=()):
        for name, child in list(module.named_children()):
            full_name = ".".join((*prefix, name))
            if isinstance(child, nn.Linear):
                if any(full_name.endswith(skip) for skip in config.modules_to_not_convert):
                    continue
                apply_full_fht = any(full_name.endswith(key) for key in fht_modules)
                module._modules[name] = build_fpquant_linear(child, config, apply_full_fht)
                if apply_full_fht:
                    transformed.append(full_name)
            else:
                recurse(child, (*prefix, name))

    recurse(model)
    return model, transformed


def build_model(args):
    load_start = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        device_map=args.device_map,
        trust_remote_code=args.trust_remote_code,
        dtype=resolve_dtype(args.torch_dtype),
    )
    quant_config = build_quant_config(args)
    model, transformed_modules = replace_linears_with_fpquant(
        model,
        quant_config,
        args.fht_modules,
    )
    model.eval()
    load_time = time.perf_counter() - load_start
    return model, load_time, transformed_modules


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

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        trust_remote_code=args.trust_remote_code,
    )
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model, load_time, transformed_modules = build_model(args)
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
    print("mode: mxfp4_full_fht_none")
    print(f"torch_dtype: {args.torch_dtype}")
    print(f"device_map: {args.device_map}")
    print(f"input_device: {input_device}")
    print(f"load_time_s: {load_time:.3f}")
    print("forward_method: abs_max")
    print("hadamard_group_size: 32")
    print(f"fht_modules: {','.join(args.fht_modules)}")
    print(
        "transformed_modules: "
        + (",".join(transformed_modules) if transformed_modules else "none")
    )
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

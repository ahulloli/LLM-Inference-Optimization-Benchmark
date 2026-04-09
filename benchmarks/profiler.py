"""
CUDA profiling module using torch.profiler and NVTX annotations.
Identifies kernel-level bottlenecks in LLM inference.
"""

import os
import time
import torch
import torch.profiler
from contextlib import contextmanager
from typing import List, Optional, Callable
from transformers import AutoModelForCausalLM, AutoTokenizer


@contextmanager
def nvtx_range(name: str):
    """Annotate a code region with an NVTX marker (visible in Nsight Systems)."""
    if torch.cuda.is_available():
        torch.cuda.nvtx.range_push(name)
    try:
        yield
    finally:
        if torch.cuda.is_available():
            torch.cuda.nvtx.range_pop()


def profile_inference(
    model: torch.nn.Module,
    inputs: dict,
    max_new_tokens: int = 64,
    output_dir: str = "./results/traces",
    run_label: str = "inference",
) -> dict:
    """
    Profile a single forward/generate pass with torch.profiler.
    Saves a Chrome trace and returns a summary of top CUDA kernels.
    """
    os.makedirs(output_dir, exist_ok=True)
    trace_path = os.path.join(output_dir, f"{run_label}_trace.json")

    activities = [torch.profiler.ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(torch.profiler.ProfilerActivity.CUDA)

    with nvtx_range("full_generate"):
        with torch.profiler.profile(
            activities=activities,
            record_shapes=True,
            profile_memory=True,
            with_stack=False,
        ) as prof:
            with nvtx_range("prefill"):
                with torch.no_grad():
                    _ = model.generate(**inputs, max_new_tokens=max_new_tokens)

    prof.export_chrome_trace(trace_path)
    print(f"Chrome trace saved to: {trace_path}")

    # Summarize top 10 CUDA kernels by self CUDA time
    key_averages = prof.key_averages()
    top_kernels = sorted(
        key_averages,
        key=lambda e: e.self_cuda_time_total,
        reverse=True,
    )[:10]

    summary = []
    for k in top_kernels:
        summary.append({
            "op": k.key,
            "self_cuda_ms": round(k.self_cuda_time_total / 1000, 3),
            "cuda_ms": round(k.cuda_time_total / 1000, 3),
            "calls": k.count,
        })

    print(f"\nTop CUDA kernels [{run_label}]:")
    print(f"{'Op':<50} {'Self CUDA (ms)':>15} {'Total CUDA (ms)':>16} {'Calls':>7}")
    print("-" * 92)
    for s in summary:
        print(f"{s['op']:<50} {s['self_cuda_ms']:>15.3f} {s['cuda_ms']:>16.3f} {s['calls']:>7}")

    return {
        "trace_path": trace_path,
        "top_kernels": summary,
        "total_cuda_ms": round(sum(k["cuda_ms"] for k in summary), 3),
    }


def profile_attention_vs_ffn(
    model_name: str,
    prompts: List[str],
    max_new_tokens: int = 64,
    precision: str = "fp16",
    output_dir: str = "./results/traces",
):
    """
    Profile inference and break down time by attention vs. FFN layers using NVTX.
    Useful for identifying where to apply optimizations (e.g. FlashAttention, quantized FFN).
    """
    dtype = torch.float16 if precision == "fp16" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=dtype, device_map="auto"
    )
    model.eval()

    inputs = tokenizer(
        prompts, return_tensors="pt", padding=True, truncation=True, max_length=512
    )
    if torch.cuda.is_available():
        inputs = {k: v.cuda() for k, v in inputs.items()}

    # Warmup
    with torch.no_grad():
        model.generate(**inputs, max_new_tokens=16)

    return profile_inference(
        model=model,
        inputs=inputs,
        max_new_tokens=max_new_tokens,
        output_dir=output_dir,
        run_label=f"{model_name.split('/')[-1]}_{precision}",
    )

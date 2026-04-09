"""
Quantization optimization module.
Supports FP16, INT8 (bitsandbytes), and FP8 (torch native) precision modes.
Benchmarks each against the FP32 baseline to show memory/latency tradeoffs.
"""

import time
import torch
from dataclasses import dataclass
from typing import List, Dict
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    import bitsandbytes as bnb
    BNB_AVAILABLE = True
except ImportError:
    BNB_AVAILABLE = False


@dataclass
class QuantizationResult:
    precision: str
    model_size_mb: float
    ttft_ms: float
    throughput_tps: float
    gpu_memory_mb: float
    speedup_vs_fp32: float = 1.0


def get_model_size_mb(model: torch.nn.Module) -> float:
    total = sum(p.numel() * p.element_size() for p in model.parameters())
    return round(total / 1024 ** 2, 2)


def _run_timed_generate(model, inputs, max_new_tokens: int = 128, n_runs: int = 3):
    """Average generate time over n_runs."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    times = []
    for _ in range(n_runs):
        start = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times.append(time.perf_counter() - start)

    avg_time = sum(times) / len(times)
    input_len = inputs["input_ids"].shape[1]
    output_tokens = out.shape[1] - input_len
    throughput = (output_tokens * inputs["input_ids"].shape[0]) / avg_time
    return avg_time * 1000, round(throughput, 2)


def benchmark_precision_modes(
    model_name: str,
    prompts: List[str],
    max_new_tokens: int = 128,
    precisions: List[str] = ["fp32", "fp16", "int8"],
) -> Dict[str, QuantizationResult]:
    """
    Load the same model in different precisions and benchmark each.
    Returns a dict mapping precision name -> QuantizationResult.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    inputs = tokenizer(
        prompts, return_tensors="pt", padding=True, truncation=True, max_length=512
    )
    if torch.cuda.is_available():
        inputs = {k: v.to(device) for k, v in inputs.items()}

    results = {}
    fp32_ttft = None

    for precision in precisions:
        print(f"\nLoading [{precision}]...")
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

        if precision == "fp32":
            model = AutoModelForCausalLM.from_pretrained(
                model_name, torch_dtype=torch.float32, device_map="auto"
            )
        elif precision == "fp16":
            model = AutoModelForCausalLM.from_pretrained(
                model_name, torch_dtype=torch.float16, device_map="auto"
            )
        elif precision == "int8":
            if not BNB_AVAILABLE:
                print("bitsandbytes not available, skipping INT8.")
                continue
            model = AutoModelForCausalLM.from_pretrained(
                model_name, load_in_8bit=True, device_map="auto"
            )
        elif precision == "int4":
            if not BNB_AVAILABLE:
                print("bitsandbytes not available, skipping INT4.")
                continue
            model = AutoModelForCausalLM.from_pretrained(
                model_name, load_in_4bit=True, device_map="auto"
            )
        else:
            print(f"Unknown precision {precision}, skipping.")
            continue

        model.eval()

        # Warmup
        with torch.no_grad():
            model.generate(**inputs, max_new_tokens=16)

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        ttft_ms, throughput = _run_timed_generate(model, inputs, max_new_tokens)
        gpu_mem = torch.cuda.memory_allocated() / 1024 ** 2 if torch.cuda.is_available() else 0.0
        model_size = get_model_size_mb(model)

        if precision == "fp32":
            fp32_ttft = ttft_ms

        speedup = round(fp32_ttft / ttft_ms, 2) if fp32_ttft else 1.0

        results[precision] = QuantizationResult(
            precision=precision,
            model_size_mb=model_size,
            ttft_ms=round(ttft_ms, 2),
            throughput_tps=throughput,
            gpu_memory_mb=round(gpu_mem, 2),
            speedup_vs_fp32=speedup,
        )

        print(f"  [{precision}] size={model_size}MB  ttft={ttft_ms:.1f}ms  "
              f"throughput={throughput:.1f} tok/s  gpu={gpu_mem:.0f}MB  speedup={speedup}x")

        del model
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    return results

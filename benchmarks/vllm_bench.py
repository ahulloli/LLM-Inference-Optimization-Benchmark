"""
vLLM backend benchmarker.
Uses PagedAttention for high-throughput inference.
Measures TTFT, TPOT, and throughput under batch loads.
"""

import time
from dataclasses import dataclass
from typing import List, Optional

from benchmarks.baseline import BenchmarkResult

try:
    from vllm import LLM, SamplingParams
    VLLM_AVAILABLE = True
except ImportError:
    VLLM_AVAILABLE = False
    print("Warning: vllm not installed. Install with: pip install vllm")


class VLLMBenchmark:
    def __init__(
        self,
        model_name: str = "facebook/opt-1.3b",
        precision: str = "fp16",
        gpu_memory_utilization: float = 0.90,
        max_model_len: int = 2048,
    ):
        if not VLLM_AVAILABLE:
            raise RuntimeError("vllm is not installed. Run: pip install vllm")

        self.model_name = model_name
        self.precision = precision

        dtype = "float16" if precision == "fp16" else "bfloat16"
        print(f"Loading {model_name} with vLLM [{precision}]...")
        self.llm = LLM(
            model=model_name,
            dtype=dtype,
            gpu_memory_utilization=gpu_memory_utilization,
            max_model_len=max_model_len,
        )
        print("vLLM engine ready.")

    def run(
        self,
        prompts: List[str],
        max_new_tokens: int = 128,
        temperature: float = 0.0,
        warmup_runs: int = 2,
    ) -> BenchmarkResult:
        sampling_params = SamplingParams(
            temperature=temperature,
            max_tokens=max_new_tokens,
        )

        # Warmup
        for _ in range(warmup_runs):
            self.llm.generate(prompts[:1], SamplingParams(max_tokens=16), use_tqdm=False)

        # TTFT: single prompt, 1 token
        start = time.perf_counter()
        self.llm.generate(
            prompts[:1],
            SamplingParams(temperature=temperature, max_tokens=1),
            use_tqdm=False,
        )
        ttft_ms = (time.perf_counter() - start) * 1000

        # Full batch run
        start = time.perf_counter()
        outputs = self.llm.generate(prompts, sampling_params, use_tqdm=False)
        total_time_s = time.perf_counter() - start

        total_output_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
        avg_output_tokens = total_output_tokens / len(prompts)
        tpot_ms = (total_time_s * 1000) / max(avg_output_tokens, 1)
        throughput = total_output_tokens / total_time_s

        # Approximate input token count from first output
        input_tokens = len(outputs[0].prompt_token_ids) if outputs else 0

        return BenchmarkResult(
            backend="vllm",
            model_name=self.model_name,
            batch_size=len(prompts),
            input_tokens=input_tokens,
            output_tokens=int(avg_output_tokens),
            ttft_ms=round(ttft_ms, 2),
            tpot_ms=round(tpot_ms, 2),
            throughput_tps=round(throughput, 2),
            gpu_memory_mb=0.0,  # vLLM manages memory internally
            precision=self.precision,
        )


def sweep_batch_sizes(
    model_name: str,
    prompts: List[str],
    batch_sizes: List[int],
    max_new_tokens: int = 128,
    precision: str = "fp16",
) -> List[BenchmarkResult]:
    """Run vLLM across multiple batch sizes to find throughput/latency tradeoff."""
    bench = VLLMBenchmark(model_name=model_name, precision=precision)
    results = []
    for bs in batch_sizes:
        batch = (prompts * ((bs // len(prompts)) + 1))[:bs]
        print(f"Running vLLM batch_size={bs}...")
        result = bench.run(batch, max_new_tokens=max_new_tokens)
        results.append(result)
        print(f"  throughput={result.throughput_tps:.1f} tok/s  ttft={result.ttft_ms:.1f}ms  tpot={result.tpot_ms:.1f}ms")
    return results

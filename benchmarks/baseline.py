"""
Baseline HuggingFace inference benchmarker.
Measures throughput (tokens/sec), TTFT, and TPOT using vanilla PyTorch + Transformers.
"""

import time
import torch
from dataclasses import dataclass
from typing import List, Optional
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class BenchmarkResult:
    backend: str
    model_name: str
    batch_size: int
    input_tokens: int
    output_tokens: int
    ttft_ms: float           # Time to first token (ms)
    tpot_ms: float           # Time per output token (ms)
    throughput_tps: float    # Total tokens per second
    gpu_memory_mb: float
    precision: str


def get_gpu_memory_mb() -> float:
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / 1024 ** 2
    return 0.0


class HuggingFaceBaseline:
    def __init__(
        self,
        model_name: str = "facebook/mbart-large-cc25",
        precision: str = "fp16",
        device: str = "cuda",
    ):
        self.model_name = model_name
        self.precision = precision
        self.device = device if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if precision == "fp16" else torch.float32

        print(f"Loading {model_name} [{precision}] on {self.device}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=self.dtype,
            device_map="auto",
        )
        self.model.eval()
        print("Model loaded.")

    def _encode(self, prompts: List[str]) -> dict:
        return self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(self.device)

    def run(
        self,
        prompts: List[str],
        max_new_tokens: int = 128,
        warmup_runs: int = 2,
    ) -> BenchmarkResult:
        inputs = self._encode(prompts)
        input_len = inputs["input_ids"].shape[1]

        # Warmup
        with torch.no_grad():
            for _ in range(warmup_runs):
                self.model.generate(**inputs, max_new_tokens=16)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        # TTFT: time until first token generated
        start = time.perf_counter()
        with torch.no_grad():
            first_token_output = self.model.generate(
                **inputs,
                max_new_tokens=1,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        ttft_ms = (time.perf_counter() - start) * 1000

        # Full generation for throughput + TPOT
        start = time.perf_counter()
        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        total_time_s = time.perf_counter() - start

        output_tokens = output.shape[1] - input_len
        total_output_tokens = output_tokens * len(prompts)
        tpot_ms = (total_time_s * 1000) / max(output_tokens, 1)
        throughput = total_output_tokens / total_time_s
        gpu_mem = get_gpu_memory_mb()

        return BenchmarkResult(
            backend="huggingface",
            model_name=self.model_name,
            batch_size=len(prompts),
            input_tokens=input_len,
            output_tokens=output_tokens,
            ttft_ms=round(ttft_ms, 2),
            tpot_ms=round(tpot_ms, 2),
            throughput_tps=round(throughput, 2),
            gpu_memory_mb=round(gpu_mem, 2),
            precision=self.precision,
        )

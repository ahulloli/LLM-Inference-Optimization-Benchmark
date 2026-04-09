"""
Main benchmark runner.
Orchestrates baseline vs. vLLM comparison, quantization sweep, and CUDA profiling.

Usage:
    python scripts/run_benchmark.py --config configs/benchmark_config.yaml
    python scripts/run_benchmark.py --model facebook/opt-1.3b --backends hf vllm --precisions fp32 fp16 int8
"""

import os
import sys
import json
import argparse
import yaml
from datetime import datetime
from dataclasses import asdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from benchmarks.baseline import HuggingFaceBaseline
from benchmarks.vllm_bench import VLLMBenchmark
from benchmarks.profiler import profile_attention_vs_ffn
from optimizations.quantization import benchmark_precision_modes

MULTILINGUAL_PROMPTS = [
    "Translate the following English text to French: The ancient Greek manuscripts contain important historical records.",
    "Summarize the following text in three sentences: The Roman Empire was one of the largest empires in ancient history.",
    "What is the linguistic relationship between Latin and modern Romance languages?",
    "Describe the historical significance of the Byzantine Empire in preserving classical knowledge.",
    "Explain the role of Arabic scholars in translating Greek philosophical texts during the medieval period.",
    "How did the printing press transform the dissemination of knowledge in Renaissance Europe?",
    "Compare the grammatical structures of Ancient Greek and Sanskrit.",
    "What were the major contributions of the Library of Alexandria to ancient scholarship?",
]


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)


def save_results(results: list, output_dir: str, label: str):
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(output_dir, f"{label}_{timestamp}.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {path}")
    return path


def run_backend_comparison(cfg: dict) -> list:
    model = cfg["model"]
    prompts = MULTILINGUAL_PROMPTS[: cfg.get("num_prompts", 4)]
    max_new_tokens = cfg.get("max_new_tokens", 128)
    precision = cfg.get("precision", "fp16")
    results = []

    if "hf" in cfg.get("backends", ["hf"]):
        print("\n--- HuggingFace Baseline ---")
        bench = HuggingFaceBaseline(model_name=model, precision=precision)
        for bs in cfg.get("batch_sizes", [1, 4, 8]):
            batch = (prompts * ((bs // len(prompts)) + 1))[:bs]
            result = bench.run(batch, max_new_tokens=max_new_tokens)
            print(f"  [HF] bs={bs} throughput={result.throughput_tps} tok/s  ttft={result.ttft_ms}ms")
            results.append(asdict(result))

    if "vllm" in cfg.get("backends", []):
        try:
            from benchmarks.vllm_bench import VLLMBenchmark
            print("\n--- vLLM Backend ---")
            bench = VLLMBenchmark(model_name=model, precision=precision)
            for bs in cfg.get("batch_sizes", [1, 4, 8]):
                batch = (prompts * ((bs // len(prompts)) + 1))[:bs]
                result = bench.run(batch, max_new_tokens=max_new_tokens)
                print(f"  [vLLM] bs={bs} throughput={result.throughput_tps} tok/s  ttft={result.ttft_ms}ms")
                results.append(asdict(result))
        except RuntimeError as e:
            print(f"vLLM skipped: {e}")

    return results


def run_quantization_sweep(cfg: dict) -> list:
    print("\n--- Quantization Sweep ---")
    prompts = MULTILINGUAL_PROMPTS[: cfg.get("num_prompts", 2)]
    quant_results = benchmark_precision_modes(
        model_name=cfg["model"],
        prompts=prompts,
        max_new_tokens=cfg.get("max_new_tokens", 64),
        precisions=cfg.get("precisions", ["fp32", "fp16", "int8"]),
    )
    return [asdict(v) for v in quant_results.values()]


def run_profiling(cfg: dict):
    print("\n--- CUDA Profiling ---")
    prompts = MULTILINGUAL_PROMPTS[:2]
    profile_attention_vs_ffn(
        model_name=cfg["model"],
        prompts=prompts,
        max_new_tokens=cfg.get("max_new_tokens", 64),
        precision=cfg.get("precision", "fp16"),
        output_dir=cfg.get("output_dir", "./results/traces"),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/benchmark_config.yaml")
    parser.add_argument("--model", type=str)
    parser.add_argument("--backends", nargs="+", choices=["hf", "vllm"])
    parser.add_argument("--precisions", nargs="+", choices=["fp32", "fp16", "int8", "int4"])
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--output-dir", type=str, default="./results")
    args = parser.parse_args()

    cfg = load_config(args.config) if os.path.exists(args.config) else {}

    # CLI overrides config
    if args.model:
        cfg["model"] = args.model
    if args.backends:
        cfg["backends"] = args.backends
    if args.precisions:
        cfg["precisions"] = args.precisions
    if args.output_dir:
        cfg["output_dir"] = args.output_dir

    cfg.setdefault("model", "facebook/opt-1.3b")
    cfg.setdefault("backends", ["hf"])
    cfg.setdefault("precisions", ["fp32", "fp16"])
    cfg.setdefault("batch_sizes", [1, 4, 8])
    cfg.setdefault("max_new_tokens", 128)
    cfg.setdefault("output_dir", "./results")

    print(f"\nModel: {cfg['model']}")
    print(f"Backends: {cfg['backends']}")
    print(f"Precisions: {cfg['precisions']}")

    all_results = []

    backend_results = run_backend_comparison(cfg)
    all_results.extend(backend_results)
    save_results(backend_results, cfg["output_dir"], "backend_comparison")

    if len(cfg["precisions"]) > 1:
        quant_results = run_quantization_sweep(cfg)
        all_results.extend(quant_results)
        save_results(quant_results, cfg["output_dir"], "quantization_sweep")

    if args.profile:
        run_profiling(cfg)

    print("\nDone. Run: python scripts/plot_results.py to visualize.")


if __name__ == "__main__":
    main()

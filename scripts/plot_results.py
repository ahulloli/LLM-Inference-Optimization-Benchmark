"""
Visualization script for benchmark results.
Generates throughput vs. batch size, latency breakdown, and quantization comparison charts.

Usage:
    python scripts/plot_results.py --results-dir ./results
"""

import os
import json
import glob
import argparse
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from collections import defaultdict


def load_latest(results_dir: str, label: str) -> list:
    pattern = os.path.join(results_dir, f"{label}_*.json")
    files = sorted(glob.glob(pattern))
    if not files:
        return []
    with open(files[-1]) as f:
        return json.load(f)


def plot_backend_comparison(data: list, output_dir: str):
    if not data:
        print("No backend comparison data found.")
        return

    by_backend = defaultdict(lambda: {"batch_sizes": [], "throughput": [], "ttft": []})
    for r in data:
        b = r["backend"]
        by_backend[b]["batch_sizes"].append(r["batch_size"])
        by_backend[b]["throughput"].append(r["throughput_tps"])
        by_backend[b]["ttft"].append(r["ttft_ms"])

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Backend Comparison: HuggingFace vs. vLLM", fontsize=14, fontweight="bold")

    colors = {"huggingface": "#4C72B0", "vllm": "#DD8452"}

    for backend, vals in by_backend.items():
        bs = vals["batch_sizes"]
        color = colors.get(backend, "gray")
        axes[0].plot(bs, vals["throughput"], marker="o", label=backend, color=color, linewidth=2)
        axes[1].plot(bs, vals["ttft"], marker="s", label=backend, color=color, linewidth=2)

    axes[0].set_title("Throughput vs. Batch Size")
    axes[0].set_xlabel("Batch Size")
    axes[0].set_ylabel("Tokens / Second")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].set_title("Time to First Token vs. Batch Size")
    axes[1].set_xlabel("Batch Size")
    axes[1].set_ylabel("TTFT (ms)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    path = os.path.join(output_dir, "backend_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close()


def plot_quantization_sweep(data: list, output_dir: str):
    if not data:
        print("No quantization data found.")
        return

    precisions = [r["precision"] for r in data]
    throughputs = [r["throughput_tps"] for r in data]
    gpu_mems = [r["gpu_memory_mb"] for r in data]
    speedups = [r["speedup_vs_fp32"] for r in data]
    model_sizes = [r["model_size_mb"] for r in data]

    fig = plt.figure(figsize=(14, 5))
    fig.suptitle("Quantization Impact on Performance & Memory", fontsize=14, fontweight="bold")
    gs = gridspec.GridSpec(1, 3, figure=fig)

    palette = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]

    ax1 = fig.add_subplot(gs[0])
    bars = ax1.bar(precisions, throughputs, color=palette[:len(precisions)])
    ax1.set_title("Throughput")
    ax1.set_ylabel("Tokens / Second")
    ax1.set_xlabel("Precision")
    for bar, val in zip(bars, throughputs):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                 f"{val:.0f}", ha="center", va="bottom", fontsize=9)

    ax2 = fig.add_subplot(gs[1])
    bars2 = ax2.bar(precisions, gpu_mems, color=palette[:len(precisions)])
    ax2.set_title("GPU Memory Usage")
    ax2.set_ylabel("GPU Memory (MB)")
    ax2.set_xlabel("Precision")
    for bar, val in zip(bars2, gpu_mems):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                 f"{val:.0f}", ha="center", va="bottom", fontsize=9)

    ax3 = fig.add_subplot(gs[2])
    bars3 = ax3.bar(precisions, speedups, color=palette[:len(precisions)])
    ax3.axhline(y=1.0, color="red", linestyle="--", alpha=0.5, label="FP32 baseline")
    ax3.set_title("Speedup vs. FP32")
    ax3.set_ylabel("Speedup (x)")
    ax3.set_xlabel("Precision")
    ax3.legend(fontsize=8)
    for bar, val in zip(bars3, speedups):
        ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                 f"{val:.2f}x", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    path = os.path.join(output_dir, "quantization_sweep.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close()


def plot_latency_breakdown(data: list, output_dir: str):
    """TTFT vs TPOT scatter — shows latency profile per backend/precision."""
    if not data:
        return

    fig, ax = plt.subplots(figsize=(8, 6))
    fig.suptitle("Latency Profile: TTFT vs. TPOT", fontsize=14, fontweight="bold")

    seen = set()
    colors = {"huggingface": "#4C72B0", "vllm": "#DD8452"}
    for r in data:
        backend = r.get("backend", "unknown")
        precision = r.get("precision", "")
        label = f"{backend} [{precision}]"
        color = colors.get(backend, "gray")
        sc = ax.scatter(r["ttft_ms"], r["tpot_ms"], color=color, s=80,
                        label=label if label not in seen else "_nolegend_", alpha=0.8)
        seen.add(label)
        ax.annotate(f"bs={r['batch_size']}", (r["ttft_ms"], r["tpot_ms"]),
                    textcoords="offset points", xytext=(5, 4), fontsize=7, alpha=0.7)

    ax.set_xlabel("Time to First Token (ms)")
    ax.set_ylabel("Time per Output Token (ms)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    path = os.path.join(output_dir, "latency_profile.png")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved: {path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=str, default="./results")
    args = parser.parse_args()

    os.makedirs(args.results_dir, exist_ok=True)

    backend_data = load_latest(args.results_dir, "backend_comparison")
    quant_data = load_latest(args.results_dir, "quantization_sweep")

    plot_backend_comparison(backend_data, args.results_dir)
    plot_quantization_sweep(quant_data, args.results_dir)
    plot_latency_breakdown(backend_data, args.results_dir)

    print("\nAll plots saved to:", args.results_dir)


if __name__ == "__main__":
    main()

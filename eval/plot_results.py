"""Generate clean matplotlib charts for MeMo-Lite training curves & benchmark comparison."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_training_curves(metrics_root: Path = Path("eval/results/training_metrics"), out_dir: Path = Path("eval/results")) -> Path | None:
    files = sorted(metrics_root.glob("*/training_metrics.json"))
    if not files:
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    labels = {
        "full_1.5b": "MeMo-Lite 1.5B (Full Stages 1–5)",
        "no_xdoc_1.5b": "Ablation 1.5B (No Stage-5 Cross-Doc)",
        "distractors_1.5b": "MeMo-Lite 1.5B (+Distractor Docs)",
        "fullft_0.5b": "Qwen2.5-0.5B (Full Fine-Tuning)",
    }

    for f in files:
        data = json.loads(f.read_text(encoding="utf-8"))
        exp = data["experiment"]
        hist = data.get("log_history", [])
        tr_x = [h["epoch"] for h in hist if "loss" in h and "epoch" in h]
        tr_y = [h["loss"] for h in hist if "loss" in h and "epoch" in h]
        va_x = [h["epoch"] for h in hist if "eval_loss" in h and "epoch" in h]
        va_y = [h["eval_loss"] for h in hist if "eval_loss" in h and "epoch" in h]
        lbl = labels.get(exp, exp)
        if tr_x:
            ax1.plot(tr_x, tr_y, marker="", linewidth=2, label=lbl)
        if va_x:
            ax2.plot(va_x, va_y, marker="o", linewidth=2, label=lbl)

    ax1.set_title("Training Loss (Assistant Response Tokens Only)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8.5)

    ax2.set_title("Validation Loss Across Epochs")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Validation Loss")
    ax2.grid(alpha=0.3)
    ax2.legend(fontsize=8.5)

    fig.tight_layout()
    out_path = out_dir / "training_curves.png"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved training curves -> {out_path}")
    return out_path


def plot_benchmark_bars(summary_path: Path = Path("eval/results/summary.json"), out_dir: Path = Path("eval/results")) -> Path | None:
    if not summary_path.exists():
        return None
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    order = [
        ("closed_book", "Closed-Book\n(No Memory)"),
        ("dense_rag", "Dense RAG\n(top-3)"),
        ("dense_rag_distractors", "Dense RAG\n(+Distractors)"),
        ("bm25_rag", "BM25 RAG\n(top-3)"),
        ("memory_0.5b_fullft", "0.5B Memory\n(1-Shot)"),
        ("memory_no_xdoc", "1.5B No-XDoc\n(1-Shot)"),
        ("memory_distractors", "1.5B +Noise\n(1-Shot)"),
        ("memory_alone", "1.5B Full\n(1-Shot)"),
        ("memo_no_xdoc", "MeMo 3-Stage\n(No Stage-5)"),
        ("memo_full", "MeMo 3-Stage\n(1.5B Full)"),
    ]
    present = [(k, lbl) for k, lbl in order if k in summary]
    if not present:
        return None

    names = [lbl for _, lbl in present]
    overall = [summary[k]["overall_pct"] for k, _ in present]
    multihop = [summary[k]["by_category_pct"].get("multi_hop", 0.0) for k, _ in present]

    x = np.arange(len(present))
    w = 0.36
    fig, ax = plt.subplots(figsize=(12.5, 5.0))
    b1 = ax.bar(x - w / 2, overall, w, label="Overall Score (%)", color="#2563eb")
    b2 = ax.bar(x + w / 2, multihop, w, label="Multi-Hop Cross-Doc (%)", color="#f59e0b")

    ax.set_ylabel("Accuracy (%)")
    ax.set_title("MeMo-Lite vs. RAG & Ablations on NimbusForge Robotics Benchmark")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8.5)
    ax.set_ylim(0, 112)
    ax.grid(axis="y", alpha=0.3)
    ax.legend()

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.0f}%",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    fig.tight_layout()
    out_path = out_dir / "benchmark_comparison.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved benchmark chart -> {out_path}")
    return out_path


if __name__ == "__main__":
    plot_training_curves()
    plot_benchmark_bars()

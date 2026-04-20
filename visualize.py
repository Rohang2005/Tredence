"""Plotting utilities for the self-pruning network experiments.

This module is used both by ``run_sweep.py`` (automatically) and can be
invoked directly on any finished run directory::

    python visualize.py runs/lam_1e-02
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_gate_histogram(
    gates: np.ndarray,
    out_path: Path,
    threshold: float = 1e-2,
    title: str | None = None,
) -> None:
    """Histogram of the sigmoid gate values.

    A healthy self-pruned network shows a **bimodal** shape: a large spike
    near 0 (pruned gates) and a cluster near 1 (surviving gates).
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(gates, bins=80, range=(0.0, 1.0), color="#3b7bbf", edgecolor="white")
    ax.axvline(
        threshold,
        color="crimson",
        linestyle="--",
        linewidth=1.2,
        label=f"pruning threshold = {threshold:g}",
    )
    sparsity_pct = 100.0 * (gates < threshold).mean()
    ax.set_yscale("log")
    ax.set_xlabel("gate value = sigmoid(gate_score)")
    ax.set_ylabel("count (log scale)")
    ax.set_title(
        title
        or f"Final gate distribution  —  sparsity {sparsity_pct:.1f}% "
        f"({(gates < threshold).sum():,} / {gates.size:,} gates below threshold)"
    )
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_training_curves(history: list[dict], out_path: Path) -> None:
    """Per-epoch train CE, test accuracy, and sparsity %."""
    epochs = [h["epoch"] for h in history]
    train_ce = [h["train_ce"] for h in history]
    test_acc = [h["test_acc"] * 100 for h in history]
    sparsity = [h["sparsity_pct"] for h in history]

    fig, ax1 = plt.subplots(figsize=(9, 5))
    color_ce = "#555555"
    color_acc = "#2a9d8f"
    color_sp = "#e76f51"

    ax1.plot(epochs, train_ce, color=color_ce, label="train CE", linewidth=1.6)
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("cross-entropy loss", color=color_ce)
    ax1.tick_params(axis="y", labelcolor=color_ce)

    ax2 = ax1.twinx()
    ax2.plot(epochs, test_acc, color=color_acc, label="test acc (%)", linewidth=1.8)
    ax2.plot(
        epochs,
        sparsity,
        color=color_sp,
        label="sparsity (%)",
        linewidth=1.8,
        linestyle="--",
    )
    ax2.set_ylabel("percentage")
    ax2.set_ylim(0, 100)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right")
    ax1.set_title("Training dynamics")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_sparsity_vs_accuracy(
    sweep_results: list[dict], out_path: Path
) -> None:
    """Scatter / line plot of the sparsity-vs-accuracy trade-off across λ."""
    sweep_results = sorted(sweep_results, key=lambda r: r["lambda"])
    lambdas = [r["lambda"] for r in sweep_results]
    accs = [r["best_test_acc"] * 100 for r in sweep_results]
    sps = [r["overall_sparsity_pct"] for r in sweep_results]

    fig, ax = plt.subplots(figsize=(8, 5))
    sc = ax.scatter(sps, accs, c=np.log10(lambdas), cmap="viridis", s=110, zorder=3)
    ax.plot(sps, accs, color="#888", linewidth=1.0, zorder=2)
    for lam, sp, acc in zip(lambdas, sps, accs):
        ax.annotate(
            f"λ={lam:g}",
            (sp, acc),
            textcoords="offset points",
            xytext=(8, 6),
            fontsize=9,
        )
    cbar = plt.colorbar(sc, ax=ax)
    cbar.set_label("log10(λ)")
    ax.set_xlabel("sparsity (% of gates below threshold)")
    ax.set_ylabel("best test accuracy (%)")
    ax.set_title("Sparsity–accuracy trade-off across λ")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_per_layer_sparsity(per_layer: list[dict], out_path: Path) -> None:
    """Bar chart of per-layer sparsity %."""
    labels = [f"L{i}\n{tuple(p['shape'])}" for i, p in enumerate(per_layer)]
    sps = [p["sparsity_pct"] for p in per_layer]

    fig, ax = plt.subplots(figsize=(max(6, len(per_layer) * 1.4), 5))
    bars = ax.bar(labels, sps, color="#3b7bbf", edgecolor="white")
    for bar, sp in zip(bars, sps):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 1,
            f"{sp:.1f}%",
            ha="center",
            fontsize=9,
        )
    ax.set_ylabel("sparsity (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Per-layer sparsity of the final model")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def make_all_plots(run_dir: Path, figures_dir: Path) -> dict:
    """Generate all per-run plots. Returns a dict of output paths."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    tag = run_dir.name

    with (run_dir / "history.json").open() as f:
        history = json.load(f)
    with (run_dir / "metrics.json").open() as f:
        metrics = json.load(f)
    gates = np.load(run_dir / "gates.npy")

    paths = {}

    paths["histogram"] = figures_dir / f"gate_histogram_{tag}.png"
    plot_gate_histogram(
        gates,
        paths["histogram"],
        threshold=metrics.get("threshold", 1e-2),
        title=(
            f"Gate distribution — {tag} "
            f"(λ={metrics['lambda']:g}, sparsity={metrics['overall_sparsity_pct']:.1f}%)"
        ),
    )

    paths["curves"] = figures_dir / f"training_curves_{tag}.png"
    plot_training_curves(history, paths["curves"])

    paths["per_layer"] = figures_dir / f"per_layer_sparsity_{tag}.png"
    plot_per_layer_sparsity(metrics["per_layer_sparsity"], paths["per_layer"])

    return paths


def _parse() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plot results of a run directory.")
    p.add_argument("run_dir", type=str)
    p.add_argument("--figures-dir", type=str, default="report/figures")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse()
    make_all_plots(Path(args.run_dir), Path(args.figures_dir))

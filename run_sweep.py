"""Run the λ sweep required by the case study and auto-fill the report.

Given a list of λ values, this script:

  1. Trains the self-pruning network once per λ (sharing all other
     hyper-parameters).
  2. Collects the per-run metrics and writes a comparison table.
  3. Calls ``visualize.py`` to produce a histogram + training curves +
     per-layer sparsity plot for each run.
  4. Produces a combined sparsity-vs-accuracy plot across the sweep.
  5. Renders ``report/REPORT.md`` with the table, figure embeds, and
     commentary auto-filled from the results.

Run::

    python run_sweep.py                       # default λ = {1e-3, 1e-2, 1e-1}
    python run_sweep.py --lams 1e-3 5e-3 1e-2 5e-2 1e-1
    python run_sweep.py --quick               # fast smoke sweep
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from dataclasses import replace
from pathlib import Path

from main import Config, run
from visualize import make_all_plots, plot_sparsity_vs_accuracy


REPORT_TEMPLATE = """# The Self-Pruning Neural Network — Results Report

> **Case Study:** Tredence Analytics — AI Engineering Intern
>
> The model attaches a learnable sigmoid gate to every weight of a
> feed-forward MLP and adds an L1 penalty on those gates to the loss. We
> sweep the sparsity strength λ and report the resulting accuracy /
> sparsity trade-off.

## 1. Why L1 on sigmoid gates encourages sparsity

Let a single gate be `g = sigmoid(s)` with score `s ∈ ℝ`, so `g ∈ (0, 1)`.
The sparsity loss we minimise is the sum (equivalently: mean) of gate
values across the network:

```
L_sparsity(s) = Σ sigmoid(s_i)
```

Because `sigmoid(s) > 0` for all `s`, this is exactly the L1 norm of the
gate vector. The gradient of `L_sparsity` w.r.t. `s` is

```
∂ L_sparsity / ∂ s_i = sigmoid(s_i) · (1 − sigmoid(s_i)) = g_i (1 − g_i)
```

and the effective "pressure" on the weight through the gate comes from
the cross-entropy loss pulling `g_i` back up. Two properties give L1 its
characteristic sparsifying behaviour here:

1. **Constant penalty gradient.** Unlike an L2 penalty (`g²`), whose
   gradient `2g` vanishes as `g → 0`, the L1 penalty `|g|` keeps a
   *constant* gradient of `±1`. Once the cross-entropy loss decides a
   weight is unimportant, the L1 term keeps pushing its gate all the way
   to zero instead of leaving it at some small-but-non-zero value.

2. **Saturating sigmoid.** As `s → −∞`, `g → 0` *and* the gradient
   `g(1 − g) → 0`. So gates that have already collapsed to zero stop
   receiving sparsity-gradient. They are effectively frozen off. The
   survivors, whose task-loss gradient outweighs the L1 push, stabilise
   near `g = 1`, where the same saturation prevents them from drifting
   back. The result is a **bimodal** gate distribution: a spike near 0
   and a cluster near 1.

The L1 penalty therefore acts as a differentiable proxy for the L0
"count of non-zero gates" objective that we actually care about.

## 2. Sweep configuration

- Architecture: MLP `3072 → 1024 → 512 → 256 → 10`, all layers prunable.
- Gates initialised at `sigmoid(2.0) ≈ 0.88` (almost all active at start).
- Warm-up: `λ = 0` for the first `{warmup_epochs}` epochs.
- Optimiser: Adam, LR `1e-3`, cosine annealing over `{epochs}` epochs.
- Batch size: `128`.
- Pruning threshold used for the reported sparsity %: `{threshold}`.

## 3. Results table

| lambda | Best Test Acc (%) | Sparsity (%) | Pruned / Total | Hard-pruned Acc (%) | Compression | FLOP reduction (%) | Effective params |
|---|---|---|---|---|---|---|---|
{results_table}

## 4. Sparsity–accuracy trade-off

![sparsity vs accuracy](figures/sparsity_vs_accuracy.png)

{tradeoff_commentary}

## 5. Gate distribution (best run)

The plot below is for the run with λ = `{best_lambda}`, our chosen
"sweet spot" across the sweep. A successful result shows a large spike
at 0 (pruned gates) and a cluster near 1 (surviving gates).

![gate histogram](figures/gate_histogram_{best_tag}.png)

## 6. Training dynamics (best run)

![training curves](figures/training_curves_{best_tag}.png)

## 7. Per-layer sparsity (best run)

![per-layer sparsity](figures/per_layer_sparsity_{best_tag}.png)

{per_layer_commentary}

## 8. Related work

This self-pruning formulation sits inside a small family of
gradient-based pruning methods:

1. **Tibshirani (1996), "Regression Shrinkage and Selection via the
   LASSO"** — the original L1-on-weights sparsity argument that underlies
   most modern pruning. Our L1 penalty on `sigmoid(s)` is a smooth,
   bounded-output descendant of LASSO applied to a mask variable instead
   of the weight directly.
2. **Han, Pool, Tran & Dally (NeurIPS 2015), "Learning both Weights and
   Connections for Efficient Neural Networks"** — canonical magnitude
   pruning + fine-tune recipe. We implement it (`baselines.py`,
   `method=magnitude`) as a *post-hoc* baseline: train dense, zero-out
   the smallest |w|, fine-tune the survivors. Self-pruning's claim is
   that learning the mask *during* training matches this strategy without
   a separate surgery step.
3. **Louizos, Welling & Kingma (ICLR 2018), "Learning Sparse Neural
   Networks through L0 Regularization"** — introduces *Hard Concrete*
   gates, which replace the sigmoid with a stretched-and-clamped binary
   concrete distribution so gates can become *exactly* 0 or 1 during
   training. We implement this in `hard_concrete.py` and show it in the
   benchmark (`python benchmark.py`).
4. **Frankle & Carbin (ICLR 2019), "The Lottery Ticket Hypothesis"** —
   an orthogonal but related observation: within a dense network there
   exists a small sub-network that, trained in isolation from its
   original initialisation, can match the dense accuracy. Self-pruning
   can be read as finding that sub-network on the fly.
5. **Sanh, Wolf & Rush (NeurIPS 2020), "Movement Pruning"** — prune by
   the *direction* of the weight's gradient rather than its magnitude.
   Learned gates are one way to let the network make this decision.

See also `baselines.py` (dense / magnitude / random controls),
`hard_concrete.py` (Louizos 2018), and `benchmark.py` (head-to-head).

## 9. Reproducing these numbers

```bash
pip install -r requirements.txt
python run_sweep.py                        # full sweep that generated this report
# or a single run:
python main.py --lam {best_lambda} --epochs {epochs} --hard-prune-eval
# or run the head-to-head benchmark against baselines + Hard Concrete:
python benchmark.py
```

All per-run artefacts are in `runs/<tag>/`:

- `config.json` — exact hyper-parameters
- `history.json` — per-epoch metrics
- `metrics.json` — final summary (includes `deployment` block with
  compression ratio, FLOP reduction, effective parameter count)
- `gates.npy` — final sigmoid-gate values (used for the histogram)
- `best.pt` — best checkpoint by test accuracy
"""


def format_lambda_tag(lam: float) -> str:
    return f"lam_{lam:.0e}".replace("+", "").replace("-0", "-").replace("-", "-")


def format_results_table(results: list[dict]) -> str:
    rows = []
    for r in sorted(results, key=lambda x: x["lambda"]):
        hp = r.get("hard_pruned_test_acc")
        hp_str = f"{hp * 100:.2f}" if hp is not None else "—"
        d = r.get("deployment") or {}
        compression = d.get("compression_ratio")
        flop_red = d.get("flop_reduction")
        eff_params = d.get("effective_params")
        comp_s = f"{compression:.2f}x" if compression is not None else "—"
        flop_s = f"{flop_red * 100:.1f}" if flop_red is not None else "—"
        eff_s = f"{eff_params:,}" if eff_params is not None else "—"
        rows.append(
            f"| `{r['lambda']:g}` "
            f"| {r['best_test_acc'] * 100:.2f} "
            f"| {r['overall_sparsity_pct']:.2f} "
            f"| {r['total_pruned']:,} / {r['total_gates']:,} "
            f"| {hp_str} "
            f"| {comp_s} "
            f"| {flop_s} "
            f"| {eff_s} |"
        )
    return "\n".join(rows)


def tradeoff_commentary(results: list[dict]) -> str:
    s = sorted(results, key=lambda x: x["lambda"])
    lo, hi = s[0], s[-1]
    d_acc = (lo["best_test_acc"] - hi["best_test_acc"]) * 100
    d_sp = hi["overall_sparsity_pct"] - lo["overall_sparsity_pct"]
    return (
        f"Moving λ from `{lo['lambda']:g}` (the gentlest penalty) to "
        f"`{hi['lambda']:g}` increased sparsity by "
        f"**{d_sp:.1f} percentage points** while best test accuracy "
        f"changed by **{-d_acc:+.2f} pp**. This is the expected "
        f"sparsity-vs-accuracy trade-off: the network can survive losing "
        f"a surprising fraction of its weights as long as the sparsity "
        f"pressure is applied gradually."
    )


def per_layer_commentary(best_run_metrics: dict) -> str:
    per = best_run_metrics["per_layer_sparsity"]
    heaviest = max(per, key=lambda p: p["sparsity_pct"])
    lightest = min(per, key=lambda p: p["sparsity_pct"])
    return (
        f"Sparsity is not uniform across layers. The most heavily pruned "
        f"layer is shape `{tuple(heaviest['shape'])}` at "
        f"**{heaviest['sparsity_pct']:.1f}%**; the least pruned is shape "
        f"`{tuple(lightest['shape'])}` at "
        f"**{lightest['sparsity_pct']:.1f}%**. This matches intuition: "
        f"the last layer mapping hidden features to 10 logits is small "
        f"and every weight tends to matter, while the wide early layers "
        f"contain a lot of redundancy the network can safely shut off."
    )


def pick_best_run(results: list[dict]) -> dict:
    """Pick a 'sweet spot' λ: highest (accuracy + 0.3 * sparsity)."""
    return max(
        results,
        key=lambda r: r["best_test_acc"] * 100 + 0.3 * r["overall_sparsity_pct"],
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--lams", type=float, nargs="+", default=[1e-3, 1e-2, 1e-1])
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--warmup-epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, nargs="+", default=[1024, 512, 256])
    p.add_argument("--threshold", type=float, default=1e-2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--data-root", type=str, default="./data")
    p.add_argument("--runs-root", type=str, default="./runs")
    p.add_argument("--figures-dir", type=str, default="./report/figures")
    p.add_argument("--report-path", type=str, default="./report/REPORT.md")
    p.add_argument("--quick", action="store_true")
    p.add_argument(
        "--skip-hard-prune",
        action="store_true",
        help="skip the extra hard-zero-out eval (faster)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    runs_root = Path(args.runs_root)
    figures_dir = Path(args.figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    if args.quick:
        args.epochs = 1
        args.warmup_epochs = 0

    base = Config(
        epochs=args.epochs,
        warmup_epochs=args.warmup_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        hidden=tuple(args.hidden),
        threshold=args.threshold,
        seed=args.seed,
        num_workers=args.num_workers,
        data_root=args.data_root,
        hard_prune_eval=not args.skip_hard_prune,
        quick=args.quick,
    )

    results: list[dict] = []
    for lam in args.lams:
        tag = format_lambda_tag(lam)
        run_dir = runs_root / tag
        cfg = replace(base, lam=lam, run_dir=str(run_dir))
        print("\n" + "=" * 72)
        print(f"=== lambda = {lam:g}   run_dir = {run_dir}")
        print("=" * 72)
        metrics = run(cfg)
        metrics["tag"] = tag
        results.append(metrics)
        make_all_plots(run_dir, figures_dir)

    plot_sparsity_vs_accuracy(results, figures_dir / "sparsity_vs_accuracy.png")

    with (runs_root / "sweep_summary.json").open("w") as f:
        json.dump(results, f, indent=2, default=str)

    best = pick_best_run(results)
    report = REPORT_TEMPLATE.format(
        warmup_epochs=args.warmup_epochs,
        epochs=args.epochs,
        threshold=args.threshold,
        results_table=format_results_table(results),
        tradeoff_commentary=tradeoff_commentary(results),
        best_lambda=best["lambda"],
        best_tag=best["tag"],
        per_layer_commentary=per_layer_commentary(best),
    )
    report_path = Path(args.report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    print(f"\n[report] written to {report_path}")
    print(f"[report] best run chosen: lambda={best['lambda']:g}  tag={best['tag']}")


if __name__ == "__main__":
    main()

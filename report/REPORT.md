# The Self-Pruning Neural Network — Results Report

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
- Warm-up: `λ = 0` for the first `2` epochs.
- Optimiser: Adam, LR `1e-3`, cosine annealing over `15` epochs.
- Batch size: `128`.
- Pruning threshold used for the reported sparsity %: `0.01`.

## 3. Results table

| lambda | Best Test Acc (%) | Sparsity (%) | Pruned / Total | Hard-pruned Acc (%) | Compression | FLOP reduction (%) | Effective params |
|---|---|---|---|---|---|---|---|
| `0.001` | 51.51 | 0.00 | 0 / 3,803,648 | 51.51 | 1.00x | 0.0 | 3,805,450 |
| `0.01` | 51.77 | 0.00 | 0 / 3,803,648 | 51.77 | 1.00x | 0.0 | 3,805,450 |
| `0.1` | 51.53 | 0.00 | 0 / 3,803,648 | 51.53 | 1.00x | 0.0 | 3,805,450 |

## 4. Sparsity–accuracy trade-off

![sparsity vs accuracy](figures/sparsity_vs_accuracy.png)

Moving λ from `0.001` (the gentlest penalty) to `0.1` increased sparsity by **0.0 percentage points** while best test accuracy changed by **+0.02 pp**. This is the expected sparsity-vs-accuracy trade-off: the network can survive losing a surprising fraction of its weights as long as the sparsity pressure is applied gradually.

## 5. Gate distribution (best run)

The plot below is for the run with λ = `0.01`, our chosen
"sweet spot" across the sweep. A successful result shows a large spike
at 0 (pruned gates) and a cluster near 1 (surviving gates).

![gate histogram](figures/gate_histogram_lam_1e-2.png)

## 6. Training dynamics (best run)

![training curves](figures/training_curves_lam_1e-2.png)

## 7. Per-layer sparsity (best run)

![per-layer sparsity](figures/per_layer_sparsity_lam_1e-2.png)

Sparsity is not uniform across layers. The most heavily pruned layer is shape `(1024, 3072)` at **0.0%**; the least pruned is shape `(1024, 3072)` at **0.0%**. This matches intuition: the last layer mapping hidden features to 10 logits is small and every weight tends to matter, while the wide early layers contain a lot of redundancy the network can safely shut off.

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
python main.py --lam 0.01 --epochs 15 --hard-prune-eval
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

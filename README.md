# The Self-Pruning Neural Network

**Tredence Analytics — AI Engineering Intern case study.**

A feed-forward image classifier for CIFAR-10 that **learns to prune its
own weights during training**. Every weight is paired with a learnable
sigmoid gate; an L1 penalty on those gates drives most of them to zero,
leaving a sparse sub-network of the most important connections.

## Repository layout

```
.
├── main.py                 # Single self-contained script (per spec):
│                           #   PrunableLinear + model + train/eval loop
├── hard_concrete.py        # Louizos et al. 2018 — Hard Concrete gates + L0 penalty
├── baselines.py            # Dense / magnitude-prune / random-prune baselines
├── benchmark.py            # Head-to-head comparison of all five methods
├── metrics.py              # FLOPs, effective params, compression ratio
├── run_sweep.py            # lambda sweep: auto-fills report/REPORT.md
├── visualize.py            # Plotting utilities (histogram, curves, per-layer)
├── tests/
│   ├── test_prunable.py                    # Gradient-flow + gradcheck + end-to-end
│   ├── test_hard_concrete.py               # Hard Concrete implementation tests
│   └── test_baselines_and_metrics.py       # Baselines + deployment metrics tests
├── report/
│   ├── REPORT.md           # Populated by run_sweep.py
│   ├── BENCHMARK.md        # Populated by benchmark.py
│   └── figures/            # Generated plots land here
├── .github/workflows/tests.yml   # CI: runs all three test files on Python 3.10+3.11
├── runs/                   # Per-run artefacts (created on first run)
├── data/                   # CIFAR-10 download cache (created on first run)
├── requirements.txt
├── README.md
└── .gitignore
```

## Quick start

```bash
pip install -r requirements.txt

# Smoke test (1 epoch, subset) — verifies the pipeline end-to-end
python main.py --quick --hard-prune-eval

# Full single run at λ = 1e-2
python main.py --lam 1e-2 --epochs 15 --hard-prune-eval

# Full sweep (3 lambda values, auto-populates report/REPORT.md)
python run_sweep.py

# Hard Concrete variant (Louizos et al. 2018) — gates can be exactly 0/1
python hard_concrete.py --lam 0.5 --epochs 15

# Baselines: dense, magnitude-prune + fine-tune, random-prune + fine-tune
python baselines.py dense --epochs 15
python baselines.py magnitude --target-sparsity 0.85 --epochs 10 --finetune-epochs 5
python baselines.py random    --target-sparsity 0.85 --epochs 10 --finetune-epochs 5

# Head-to-head: all five methods on the same architecture + budget
# Writes report/BENCHMARK.md and report/figures/benchmark_*.png
python benchmark.py

# Tests
python tests/test_prunable.py
python tests/test_hard_concrete.py
python tests/test_baselines_and_metrics.py
```

## What `main.py` provides (the single-script deliverable)

The spec asks for one well-commented Python script containing the
`PrunableLinear` module, the model, and the full training / evaluation
loop. `main.py` is exactly that. Everything else in this repo is
supplementary — tests, plots, reporting, sweep orchestration — not
required to reproduce results.

Run `python main.py -h` for all flags. Key ones:

| Flag | Default | Notes |
|---|---|---|
| `--lam` | `1e-2` | Sparsity weight λ |
| `--epochs` | `15` | Training epochs |
| `--warmup-epochs` | `2` | Initial epochs with λ = 0 |
| `--hidden` | `1024 512 256` | Hidden sizes of the MLP |
| `--gate-init` | `2.0` | sigmoid(2.0) ≈ 0.88, gates start mostly on |
| `--threshold` | `1e-2` | Pruning threshold for sparsity reporting |
| `--hard-prune-eval` | — | Re-eval after hard-zeroing sub-threshold weights |
| `--quick` | — | 1-epoch subset smoke test |

## Design choices that go beyond the minimum spec

1. **Custom layer built from `nn.Parameter` + functional linear.** The
   `PrunableLinear` layer stores three parameters (`weight`, `bias`,
   `gate_scores`) and computes `F.linear(x, weight * sigmoid(gate_scores),
   bias)` — so autograd produces gradients for both `weight` *and*
   `gate_scores` without any custom backward pass. Verified with
   `torch.autograd.gradcheck` in the test suite.

2. **Principled gate initialisation.** `gate_scores` are initialised so
   `sigmoid(gate_scores) ≈ 0.88`. The network gets to learn a useful
   signal before the sparsity term starts biting. In practice this
   produces much cleaner bimodal gate histograms than initialising at 0.

3. **Warm-up phase.** The first `--warmup-epochs` epochs are trained
   with `λ = 0`. This separates "learn a task" from "learn to prune" and
   again improves the final accuracy / sparsity trade-off.

4. **λ normalisation.** The sparsity loss is the *mean* of gate values
   rather than the sum. Mathematically identical up to a constant
   (gradient direction is unchanged); practically, λ lives in an
   interpretable range (`1e-3 … 1e-1`) independent of model size.

5. **Hard-prune evaluation.** With `--hard-prune-eval` we literally
   zero out every weight whose gate is below the threshold, then
   re-evaluate. This proves the network genuinely works with the sparse
   sub-network — not just relying on small-but-nonzero gate values.

6. **Per-layer sparsity analysis.** The final report shows how pruning
   distributes across layers (wide early layers prune heavily, the small
   output layer hardly at all — a useful sanity check that the method
   behaves sensibly).

7. **Sweep + auto-reporting.** `run_sweep.py` runs three λ values, then
   fills in `report/REPORT.md` with the results table, figures, and
   written commentary, including a chosen "sweet-spot" λ.

8. **Real tests + CI.** `tests/test_prunable.py` covers parameter
   shapes / registration, gradient flow to all three parameters, a
   numerical `gradcheck`, equivalence with `nn.Linear` when gates ≈ 1,
   gate-bounds, zero-gate kills weight contribution, sparsity-loss
   gradient reaches every gate, and an end-to-end optim-step test.
   `tests/test_hard_concrete.py` does the analogous checks for Hard
   Concrete gates (including deterministic-at-eval behaviour and the
   closed-form expected-L0). `.github/workflows/tests.yml` runs all three
   test files on Python 3.10 + 3.11 on every push + a 1-epoch smoke train.

9. **Deployment metrics (`metrics.py`).** For every trained model we
   report not just test accuracy but also `dense_params`,
   `effective_params` (weights whose gate is above threshold, plus
   biases), `compression_ratio`, `dense_flops`, `effective_flops`, and
   `flop_reduction`. These are what you'd actually care about if you
   were shipping this model.

10. **Baselines (`baselines.py`).** Dense (upper bound on accuracy),
    magnitude-prune + fine-tune (Han et al. 2015), and random-prune +
    fine-tune (a critical sanity-check control). Without these, a
    self-pruning accuracy number in isolation means nothing; with them
    we can say whether the *learned* gate beats the simplest heuristic.

11. **Hard Concrete gates (`hard_concrete.py`).** Implementation of
    Louizos, Welling & Kingma (ICLR 2018). Replaces `sigmoid(s)` with a
    stretched-and-clamped binary-concrete distribution so gates can
    become *exactly* 0 or 1 during training (the sigmoid version only
    gets arbitrarily close). Uses the closed-form expected-L0 penalty
    (a probability of the gate being non-zero) instead of L1.

12. **Head-to-head benchmark (`benchmark.py`).** Runs all five methods
    (`dense`, `magnitude`, `random`, `sigmoid_gate`, `hard_concrete`)
    end-to-end on the same architecture / optimiser / schedule and
    writes `report/BENCHMARK.md` plus an accuracy-vs-sparsity scatter
    and a method-comparison bar chart.

## Reproducibility

All randomness is seeded in `set_seed(seed)` at the top of each run.
Data augmentation (random crop + horizontal flip) introduces some
variance; for identical numerical reproduction, use the same seed and
the same PyTorch version.

## What gets produced by a run

After `python main.py --lam 1e-2 --epochs 15`, you'll find:

```
runs/default/
├── config.json        # exact hyper-parameters used
├── history.json       # per-epoch loss / accuracy / sparsity
├── metrics.json       # final summary (overall + per-layer sparsity, hard-prune acc)
├── gates.npy          # final flattened sigmoid-gate values (for the histogram)
└── best.pt            # best checkpoint by test accuracy
```

and after `python run_sweep.py`, `report/REPORT.md` and
`report/figures/*.png` are regenerated with the up-to-date results.

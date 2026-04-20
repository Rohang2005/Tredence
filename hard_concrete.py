"""Hard Concrete gates — Louizos, Welling & Kingma (ICLR 2018).

Reference
---------
    Christos Louizos, Max Welling, Diederik P. Kingma.
    "Learning Sparse Neural Networks through L0 Regularization."
    ICLR 2018. arXiv:1712.01312.

Why this exists
---------------
The sigmoid-gate variant in ``main.py`` drives gates *close* to 0 but
rarely *exactly* to 0 during training: L1 on ``sigmoid(s)`` has a
vanishing gradient as ``s → -∞``. Hard Concrete gates fix this by:

  1. Sampling a binary-concrete random variable ``s ∈ (0, 1)``.
  2. Stretching it linearly to ``(gamma, zeta)`` with ``gamma = -0.1``,
     ``zeta = 1.1``.
  3. Clamping ("hard-sigmoid") to ``[0, 1]``.

The clamp makes it possible for the gate to be *exactly* 0 or *exactly*
1 with non-zero probability during training, not just asymptotically.
And because we know the CDF of the binary-concrete distribution, we can
compute the *expected L0 norm* (the probability that the gate is
non-zero) in closed form — that becomes the sparsity penalty.

At inference we drop the stochastic noise and use the deterministic
median gate, which is still hard-sigmoid so it's genuinely 0/1 for
committed gates.

Run examples
------------
    python hard_concrete.py --quick                  # smoke test
    python hard_concrete.py --lam 0.5 --epochs 15    # full run
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

# Re-use everything non-gate-specific from main.py so behaviour matches.
from main import (
    Config,
    evaluate,
    make_loaders,
    set_seed,
)


# Hard-concrete hyper-parameters (defaults from the paper).
BETA_DEFAULT = 2.0 / 3.0
GAMMA = -0.1
ZETA = 1.1
EPS = 1e-6

# Cached constant used by the closed-form L0 expectation.
_LOG_RATIO = math.log(-GAMMA / ZETA)


# =============================================================================
# 1.  HardConcretePrunableLinear
# =============================================================================


class HardConcretePrunableLinear(nn.Module):
    """Linear layer with a Hard-Concrete gate on every weight.

    Parameters
    ----------
    in_features, out_features : int
    bias : bool, default True
    log_alpha_init : float, default 2.3
        Initial value for ``log_alpha``. Paper-recommended init is
        ``log(-gamma / (zeta - gamma)) ≈ -0.3`` for *balanced* gates.
        We bias slightly positive so gates start mostly on, matching
        ``gate_init=2.0`` in the sigmoid version.
    beta : float, default 2/3
        Temperature of the underlying binary-concrete distribution.
    """

    __constants__ = ["in_features", "out_features"]

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        log_alpha_init: float = 2.3,
        beta: float = BETA_DEFAULT,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.beta = float(beta)

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
            bound = 1.0 / math.sqrt(in_features)
            nn.init.uniform_(self.bias, -bound, bound)
        else:
            self.register_parameter("bias", None)

        self.log_alpha = nn.Parameter(
            torch.full((out_features, in_features), float(log_alpha_init))
        )

    # -- sampling ----------------------------------------------------------
    def _sample_z(self) -> torch.Tensor:
        """Differentiable Hard-Concrete sample, clamped to [0, 1]."""
        if self.training:
            u = torch.empty_like(self.log_alpha).uniform_(EPS, 1.0 - EPS)
            s = torch.sigmoid(
                (torch.log(u) - torch.log1p(-u) + self.log_alpha) / self.beta
            )
        else:
            # Deterministic median of the binary concrete at eval.
            s = torch.sigmoid(self.log_alpha / self.beta)
        s_hat = s * (ZETA - GAMMA) + GAMMA
        return s_hat.clamp(0.0, 1.0)

    # -- interface expected by metrics.py and visualize.py -----------------
    def gates(self) -> torch.Tensor:
        return self._sample_z()

    @torch.no_grad()
    def sparsity(self, threshold: float = 1e-2) -> float:
        was_training = self.training
        self.eval()
        try:
            g = self._sample_z()
        finally:
            if was_training:
                self.train()
        return (g < threshold).float().mean().item()

    @torch.no_grad()
    def num_gates(self) -> int:
        return self.log_alpha.numel()

    # -- L0 penalty --------------------------------------------------------
    def expected_l0(self) -> torch.Tensor:
        """Sum of ``P(gate > 0)`` over every gate in this layer.

        This is the closed-form expected L0 norm for the stretched binary
        concrete: ``P(z > 0) = sigmoid(log_alpha - beta * log(-gamma/zeta))``.
        """
        p_nonzero = torch.sigmoid(self.log_alpha - self.beta * _LOG_RATIO)
        return p_nonzero.sum()

    # -- forward -----------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self._sample_z()
        return F.linear(x, self.weight * z, self.bias)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, beta={self.beta:g}"
        )


# =============================================================================
# 2.  Model
# =============================================================================


class HardConcreteMLP(nn.Module):
    """MLP using Hard-Concrete prunable layers everywhere."""

    def __init__(
        self,
        input_dim: int = 3 * 32 * 32,
        hidden: tuple[int, ...] = (1024, 512, 256),
        num_classes: int = 10,
        dropout: float = 0.1,
        log_alpha_init: float = 2.3,
        beta: float = BETA_DEFAULT,
    ) -> None:
        super().__init__()
        dims = [input_dim, *hidden]
        self.hidden_layers = nn.ModuleList(
            HardConcretePrunableLinear(
                dims[i], dims[i + 1], log_alpha_init=log_alpha_init, beta=beta
            )
            for i in range(len(dims) - 1)
        )
        self.out = HardConcretePrunableLinear(
            dims[-1], num_classes, log_alpha_init=log_alpha_init, beta=beta
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.flatten(x, 1)
        for layer in self.hidden_layers:
            x = F.relu(layer(x))
            x = self.dropout(x)
        return self.out(x)

    def prunable_layers(self) -> Iterable[HardConcretePrunableLinear]:
        for m in self.modules():
            if isinstance(m, HardConcretePrunableLinear):
                yield m


def expected_l0_loss(model: nn.Module) -> torch.Tensor:
    """Mean expected-L0 across the model (for size-independent lambda)."""
    totals, n = [], 0
    for layer in model.modules():
        if isinstance(layer, HardConcretePrunableLinear):
            totals.append(layer.expected_l0())
            n += layer.log_alpha.numel()
    if not totals:
        return torch.tensor(0.0)
    return torch.stack(totals).sum() / max(n, 1)


# =============================================================================
# 3.  Training + eval (thin wrapper around main.evaluate)
# =============================================================================


@dataclass
class HCConfig:
    lam: float = 0.5
    epochs: int = 15
    warmup_epochs: int = 2
    batch_size: int = 128
    lr: float = 1e-3
    dropout: float = 0.1
    hidden: tuple[int, ...] = (1024, 512, 256)
    log_alpha_init: float = 2.3
    beta: float = BETA_DEFAULT
    threshold: float = 1e-2
    seed: int = 42
    num_workers: int = 0
    data_root: str = "./data"
    run_dir: str = "./runs/hc_default"
    quick: bool = False

    def to_jsonable(self) -> dict:
        d = asdict(self)
        d["hidden"] = list(self.hidden)
        return d


def train_one_epoch_hc(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    lam: float,
    device: torch.device,
) -> dict:
    model.train()
    ce_sum, sp_sum, correct, seen = 0.0, 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        ce = F.cross_entropy(logits, y)
        sp = expected_l0_loss(model)
        loss = ce + lam * sp
        loss.backward()
        optimizer.step()

        ce_sum += ce.item() * x.size(0)
        sp_sum += sp.item() * x.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        seen += x.size(0)
    return {
        "train_ce": ce_sum / seen,
        "train_sparsity_loss": sp_sum / seen,
        "train_acc": correct / seen,
    }


def run_hc(cfg: HCConfig) -> dict:
    from metrics import deployment_metrics

    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path(cfg.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(
        json.dumps(cfg.to_jsonable(), indent=2), encoding="utf-8"
    )

    print(f"[info] HARD CONCRETE   device={device}  run_dir={run_dir}")

    train_loader, test_loader = make_loaders(
        cfg.data_root, cfg.batch_size, cfg.num_workers, cfg.quick
    )
    model = HardConcreteMLP(
        hidden=cfg.hidden,
        dropout=cfg.dropout,
        log_alpha_init=cfg.log_alpha_init,
        beta=cfg.beta,
    ).to(device)
    print(
        f"[info] params={sum(p.numel() for p in model.parameters()):,}  "
        f"gates={sum(l.num_gates() for l in model.prunable_layers()):,}  "
        f"lambda={cfg.lam}  beta={cfg.beta:g}"
    )

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(cfg.epochs, 1)
    )

    history, best_acc, best_epoch = [], 0.0, -1
    for epoch in range(cfg.epochs):
        lam_now = 0.0 if epoch < cfg.warmup_epochs else cfg.lam
        t0 = time.time()
        train_m = train_one_epoch_hc(model, train_loader, optimizer, lam_now, device)
        eval_m = evaluate(model, test_loader, device)
        scheduler.step()

        # sparsity stats in eval mode so gates are deterministic
        with torch.no_grad():
            was_training = model.training
            model.eval()
            all_g = torch.cat(
                [l.gates().detach().flatten() for l in model.prunable_layers()]
            )
            if was_training:
                model.train()
        sp_pct = (all_g < cfg.threshold).float().mean().item() * 100

        row = {
            "epoch": epoch,
            "lambda_used": lam_now,
            "sparsity_pct": sp_pct,
            "lr": optimizer.param_groups[0]["lr"],
            "epoch_time_s": time.time() - t0,
            **train_m,
            **eval_m,
        }
        history.append(row)
        print(
            f"[epoch {epoch:3d}] "
            f"train_ce={row['train_ce']:.3f}  "
            f"test_acc={row['test_acc'] * 100:5.2f}%  "
            f"sparsity={sp_pct:5.1f}%  "
            f"lam={lam_now:.0e}  "
            f"time={row['epoch_time_s']:4.1f}s"
        )
        if eval_m["test_acc"] > best_acc:
            best_acc, best_epoch = eval_m["test_acc"], epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": cfg.to_jsonable(),
                    "epoch": epoch,
                    "test_acc": best_acc,
                },
                run_dir / "best.pt",
            )

    # Final artefacts ------------------------------------------------------
    model.eval()
    with torch.no_grad():
        all_g = torch.cat(
            [l.gates().detach().flatten() for l in model.prunable_layers()]
        ).cpu().numpy()
    np.save(run_dir / "gates.npy", all_g)

    per_layer = []
    for i, l in enumerate(model.prunable_layers()):
        with torch.no_grad():
            g = l.gates().detach().cpu().numpy().ravel()
        per_layer.append(
            {
                "layer_idx": i,
                "shape": list(l.log_alpha.shape),
                "num_gates": g.size,
                "num_pruned": int((g < cfg.threshold).sum()),
                "sparsity_pct": 100.0 * (g < cfg.threshold).mean(),
                "mean_gate": float(g.mean()),
                "median_gate": float(np.median(g)),
            }
        )

    deploy = deployment_metrics(model, threshold=cfg.threshold)

    metrics = {
        "method": "hard_concrete",
        "final_test_acc": history[-1]["test_acc"],
        "best_test_acc": best_acc,
        "best_epoch": best_epoch,
        "overall_sparsity_pct": (all_g < cfg.threshold).mean() * 100,
        "total_gates": all_g.size,
        "total_pruned": int((all_g < cfg.threshold).sum()),
        "per_layer_sparsity": per_layer,
        "threshold": cfg.threshold,
        "lambda": cfg.lam,
        "beta": cfg.beta,
        "deployment": deploy,
    }
    (run_dir / "history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    print(
        f"[done] best acc {best_acc * 100:.2f}%  "
        f"sparsity {metrics['overall_sparsity_pct']:.1f}%  "
        f"compression {deploy['compression_ratio']:.2f}x  "
        f"FLOPs -{deploy['flop_reduction'] * 100:.1f}%"
    )
    return metrics


# =============================================================================
# 4.  CLI
# =============================================================================


def parse_args() -> HCConfig:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--lam", type=float, default=0.5)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--warmup-epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--hidden", type=int, nargs="+", default=[1024, 512, 256])
    p.add_argument("--log-alpha-init", type=float, default=2.3)
    p.add_argument("--beta", type=float, default=BETA_DEFAULT)
    p.add_argument("--threshold", type=float, default=1e-2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--data-root", type=str, default="./data")
    p.add_argument("--run-dir", type=str, default="./runs/hc_default")
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()
    if args.quick:
        args.epochs = 1
        args.warmup_epochs = 0
    return HCConfig(
        lam=args.lam,
        epochs=args.epochs,
        warmup_epochs=args.warmup_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        dropout=args.dropout,
        hidden=tuple(args.hidden),
        log_alpha_init=args.log_alpha_init,
        beta=args.beta,
        threshold=args.threshold,
        seed=args.seed,
        num_workers=args.num_workers,
        data_root=args.data_root,
        run_dir=args.run_dir,
        quick=args.quick,
    )


if __name__ == "__main__":
    run_hc(parse_args())

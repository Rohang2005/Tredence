"""
The Self-Pruning Neural Network
================================

A feed-forward image classifier (CIFAR-10) that learns to prune its own
weights *during* training by attaching a learnable sigmoid gate to every
weight and adding an L1 penalty on those gates to the loss.

This file is the single-script deliverable required by the case study. It
contains:

  1. The custom ``PrunableLinear`` layer (weight, bias, and a learnable
     ``gate_scores`` tensor of the same shape as the weight).
  2. The network (``PrunableMLP``) built from those layers.
  3. The training and evaluation loop, including the composite loss
     ``L = CE + lambda * SparsityLoss``.

Run examples
------------
  python main.py                         # sensible defaults
  python main.py --lam 1e-2 --epochs 15  # custom lambda / epochs
  python main.py --quick                 # fast smoke test (1 epoch, subset)
  python main.py --hard-prune-eval       # also report accuracy after a
                                         # hard zero-out of low-gate weights

Outputs
-------
Per run, a directory ``runs/<run_name>/`` is created containing:
  - ``config.json``   : hyper-parameters used
  - ``history.json``  : per-epoch loss / accuracy / sparsity
  - ``metrics.json``  : final metrics (accuracy, sparsity, per-layer stats)
  - ``gates.npy``     : flattened final gate values (for plotting)
  - ``best.pt``       : best checkpoint (by test accuracy)

Design notes
------------
* The sparsity loss is the *mean* of the sigmoid gate values across the
  whole network. This is mathematically equivalent to the "sum of gate
  values" specified in the brief up to a constant (the total number of
  gates), with the practical benefit that ``lambda`` becomes independent
  of model size and lives in an interpretable range (roughly 1e-3 to 1e-1
  for the MLP used here). This is documented in the report.
* ``gate_scores`` are initialised to a positive value (default 2.0, so
  ``sigmoid(2.0) ~= 0.88``). This lets the network first learn to
  classify with almost every connection active, before the sparsity
  penalty drives the weaker gates to zero.
* An optional ``--warmup`` period trains with ``lambda = 0`` for the
  first N epochs, then switches on the sparsity term. This consistently
  yields cleaner bimodal gate distributions in practice.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


# =============================================================================
# 1.  PrunableLinear: linear layer with a learnable gate on every weight
# =============================================================================


class PrunableLinear(nn.Module):
    """Linear layer ``y = (W * sigmoid(s)) x + b``.

    Parameters
    ----------
    in_features, out_features : int
        Same meaning as :class:`torch.nn.Linear`.
    bias : bool, default True
        Whether to include a bias term.
    gate_init : float, default 2.0
        Initial value for every entry of ``gate_scores``. A positive value
        means gates start mostly "on" (``sigmoid(2.0) ~ 0.88``), which
        helps the network learn a useful signal before the sparsity
        penalty starts pulling gates toward zero.

    Notes
    -----
    The gate mechanism is implemented entirely with differentiable
    operations (``torch.sigmoid`` and element-wise multiply), so PyTorch's
    autograd automatically produces gradients for both ``weight`` and
    ``gate_scores`` without any manual backward pass.
    """

    __constants__ = ["in_features", "out_features"]

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        gate_init: float = 2.0,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))

        if bias:
            self.bias = nn.Parameter(torch.empty(out_features))
            bound = 1.0 / math.sqrt(in_features)
            nn.init.uniform_(self.bias, -bound, bound)
        else:
            self.register_parameter("bias", None)

        # One gate per weight. Registered as nn.Parameter so the optimizer
        # will see it in model.parameters() and update it via backprop.
        self.gate_scores = nn.Parameter(
            torch.full((out_features, in_features), float(gate_init))
        )

    # -- differentiable helpers --------------------------------------------
    def gates(self) -> torch.Tensor:
        """Current gate values, in ``(0, 1)``. Keeps gradients attached."""
        return torch.sigmoid(self.gate_scores)

    def effective_weight(self) -> torch.Tensor:
        """``weight * gate`` — the actual weight used in the forward pass."""
        return self.weight * self.gates()

    # -- forward -----------------------------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.effective_weight(), self.bias)

    # -- analysis helpers (no grad) ----------------------------------------
    @torch.no_grad()
    def sparsity(self, threshold: float = 1e-2) -> float:
        """Fraction of gates below ``threshold``."""
        g = self.gates()
        return (g < threshold).float().mean().item()

    @torch.no_grad()
    def num_gates(self) -> int:
        return self.gate_scores.numel()

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}"
        )


# =============================================================================
# 2.  Model: a simple flattened-input MLP made of PrunableLinear layers
# =============================================================================


class PrunableMLP(nn.Module):
    """Feed-forward MLP for 32x32x3 images → 10 classes, all layers prunable."""

    def __init__(
        self,
        input_dim: int = 3 * 32 * 32,
        hidden: tuple[int, ...] = (1024, 512, 256),
        num_classes: int = 10,
        dropout: float = 0.1,
        gate_init: float = 2.0,
    ) -> None:
        super().__init__()
        dims = [input_dim, *hidden]
        self.hidden_layers = nn.ModuleList(
            PrunableLinear(dims[i], dims[i + 1], gate_init=gate_init)
            for i in range(len(dims) - 1)
        )
        self.out = PrunableLinear(dims[-1], num_classes, gate_init=gate_init)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.flatten(x, 1)
        for layer in self.hidden_layers:
            x = F.relu(layer(x))
            x = self.dropout(x)
        return self.out(x)

    def prunable_layers(self) -> Iterable[PrunableLinear]:
        for m in self.modules():
            if isinstance(m, PrunableLinear):
                yield m


# =============================================================================
# 3.  Losses and metrics
# =============================================================================


def sparsity_loss(model: nn.Module) -> torch.Tensor:
    """Mean of sigmoid gate values over the whole network.

    Since all gate values are in ``(0, 1)`` (positive), their L1 norm is
    simply their sum. We return the *mean* instead of the sum so that
    ``lambda`` does not need to be rescaled when the architecture changes.
    This is a constant factor away from the sum — the gradient direction
    is identical.
    """
    totals = []
    counts = 0
    for layer in model.modules():
        if isinstance(layer, PrunableLinear):
            g = layer.gates()
            totals.append(g.sum())
            counts += g.numel()
    if not totals:
        return torch.tensor(0.0)
    return torch.stack(totals).sum() / counts


@torch.no_grad()
def gate_stats(model: nn.Module, threshold: float = 1e-2) -> dict:
    """Return overall + per-layer sparsity statistics."""
    per_layer: list[dict] = []
    total_gates, total_pruned = 0, 0
    all_gate_values: list[np.ndarray] = []
    for idx, layer in enumerate(model.modules()):
        if not isinstance(layer, PrunableLinear):
            continue
        g = layer.gates().detach().cpu().numpy().ravel()
        pruned = int((g < threshold).sum())
        n = g.size
        per_layer.append(
            {
                "layer_idx": idx,
                "shape": list(layer.gate_scores.shape),
                "num_gates": n,
                "num_pruned": pruned,
                "sparsity_pct": 100.0 * pruned / n,
                "mean_gate": float(g.mean()),
                "median_gate": float(np.median(g)),
            }
        )
        total_gates += n
        total_pruned += pruned
        all_gate_values.append(g)
    return {
        "threshold": threshold,
        "total_gates": total_gates,
        "total_pruned": total_pruned,
        "overall_sparsity_pct": 100.0 * total_pruned / max(total_gates, 1),
        "per_layer": per_layer,
        "all_gates": np.concatenate(all_gate_values) if all_gate_values else np.array([]),
    }


# =============================================================================
# 4.  Data
# =============================================================================


def make_loaders(
    data_root: str,
    batch_size: int,
    num_workers: int,
    quick: bool = False,
) -> tuple[DataLoader, DataLoader]:
    """CIFAR-10 with standard normalization."""
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2470, 0.2435, 0.2616)

    train_tf = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    test_tf = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize(mean, std)]
    )

    train = datasets.CIFAR10(data_root, train=True, download=True, transform=train_tf)
    test = datasets.CIFAR10(data_root, train=False, download=True, transform=test_tf)

    if quick:
        train = Subset(train, list(range(2048)))
        test = Subset(test, list(range(1024)))

    train_loader = DataLoader(
        train,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,
        drop_last=True,
    )
    test_loader = DataLoader(
        test,
        batch_size=max(batch_size, 256),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )
    return train_loader, test_loader


# =============================================================================
# 5.  Training / evaluation
# =============================================================================


@dataclass
class Config:
    lam: float = 1e-2
    epochs: int = 15
    warmup_epochs: int = 2
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 0.0  # the sparsity term is our regulariser
    dropout: float = 0.1
    hidden: tuple[int, ...] = (1024, 512, 256)
    gate_init: float = 2.0
    threshold: float = 1e-2
    seed: int = 42
    num_workers: int = 0
    data_root: str = "./data"
    run_dir: str = "./runs/default"
    hard_prune_eval: bool = False
    quick: bool = False

    def to_jsonable(self) -> dict:
        d = asdict(self)
        d["hidden"] = list(self.hidden)
        return d


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_one_epoch(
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
        sp = sparsity_loss(model)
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


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    ce_sum, correct, seen = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x)
        ce_sum += F.cross_entropy(logits, y, reduction="sum").item()
        correct += (logits.argmax(1) == y).sum().item()
        seen += x.size(0)
    return {"test_ce": ce_sum / seen, "test_acc": correct / seen}


@torch.no_grad()
def hard_pruned_eval(
    model: nn.Module, loader: DataLoader, device: torch.device, threshold: float
) -> dict:
    """Zero out every weight whose gate is below ``threshold`` and evaluate.

    This proves the network is genuinely functioning with the sparse
    subset, not just relying on small-but-nonzero gate values.
    """
    model.eval()
    originals: list[tuple[PrunableLinear, torch.Tensor]] = []
    try:
        for layer in model.modules():
            if isinstance(layer, PrunableLinear):
                originals.append((layer, layer.weight.data.clone()))
                mask = (layer.gates() >= threshold).to(layer.weight.dtype)
                layer.weight.data.mul_(mask)
        metrics = evaluate(model, loader, device)
    finally:
        for layer, w in originals:
            layer.weight.data.copy_(w)
    return {"hard_pruned_test_acc": metrics["test_acc"]}


# =============================================================================
# 6.  Orchestration
# =============================================================================


def run(cfg: Config) -> dict:
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path(cfg.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    with (run_dir / "config.json").open("w") as f:
        json.dump(cfg.to_jsonable(), f, indent=2)

    print(f"[info] device={device}  run_dir={run_dir}")

    train_loader, test_loader = make_loaders(
        cfg.data_root, cfg.batch_size, cfg.num_workers, cfg.quick
    )

    model = PrunableMLP(
        hidden=cfg.hidden, dropout=cfg.dropout, gate_init=cfg.gate_init
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_gates = sum(
        l.num_gates() for l in model.modules() if isinstance(l, PrunableLinear)
    )
    print(
        f"[info] params={n_params:,}  gates={n_gates:,}  "
        f"hidden={cfg.hidden}  lambda={cfg.lam}"
    )

    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(cfg.epochs, 1)
    )

    history: list[dict] = []
    best_acc, best_epoch = 0.0, -1

    for epoch in range(cfg.epochs):
        # During warmup, train with lambda=0 so the network can learn
        # useful features before the sparsity pressure kicks in.
        current_lam = 0.0 if epoch < cfg.warmup_epochs else cfg.lam

        t0 = time.time()
        train_metrics = train_one_epoch(
            model, train_loader, optimizer, current_lam, device
        )
        eval_metrics = evaluate(model, test_loader, device)
        stats = gate_stats(model, threshold=cfg.threshold)
        scheduler.step()
        dt = time.time() - t0

        row = {
            "epoch": epoch,
            "lambda_used": current_lam,
            "sparsity_pct": stats["overall_sparsity_pct"],
            "lr": optimizer.param_groups[0]["lr"],
            "epoch_time_s": dt,
            **train_metrics,
            **eval_metrics,
        }
        history.append(row)

        print(
            f"[epoch {epoch:3d}] "
            f"train_ce={row['train_ce']:.3f} "
            f"test_acc={row['test_acc']*100:5.2f}%  "
            f"sparsity={row['sparsity_pct']:5.1f}%  "
            f"lam={current_lam:.0e}  time={dt:4.1f}s"
        )

        if eval_metrics["test_acc"] > best_acc:
            best_acc = eval_metrics["test_acc"]
            best_epoch = epoch
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": cfg.to_jsonable(),
                    "epoch": epoch,
                    "test_acc": best_acc,
                },
                run_dir / "best.pt",
            )

    # Final evaluation + artefacts --------------------------------------------
    final_stats = gate_stats(model, threshold=cfg.threshold)
    np.save(run_dir / "gates.npy", final_stats.pop("all_gates"))

    metrics: dict = {
        "final_test_acc": history[-1]["test_acc"],
        "best_test_acc": best_acc,
        "best_epoch": best_epoch,
        "overall_sparsity_pct": final_stats["overall_sparsity_pct"],
        "total_gates": final_stats["total_gates"],
        "total_pruned": final_stats["total_pruned"],
        "per_layer_sparsity": final_stats["per_layer"],
        "threshold": cfg.threshold,
        "lambda": cfg.lam,
    }

    if cfg.hard_prune_eval:
        hp = hard_pruned_eval(model, test_loader, device, cfg.threshold)
        metrics.update(hp)
        print(
            f"[info] hard-pruned test acc: "
            f"{metrics['hard_pruned_test_acc']*100:.2f}%"
        )

    # Deployment metrics (FLOPs, compression, effective param count).
    # Imported lazily so ``main.py`` stays runnable even if ``metrics.py``
    # hasn't been added yet (graceful degradation).
    try:
        from metrics import deployment_metrics

        metrics["deployment"] = deployment_metrics(model, threshold=cfg.threshold)
        d = metrics["deployment"]
        print(
            f"[info] compression={d['compression_ratio']:.2f}x  "
            f"dense_params={d['dense_params']:,}  "
            f"effective_params={d['effective_params']:,}  "
            f"flop_reduction={d['flop_reduction']*100:.1f}%"
        )
    except ImportError:
        pass

    with (run_dir / "history.json").open("w") as f:
        json.dump(history, f, indent=2)
    with (run_dir / "metrics.json").open("w") as f:
        json.dump(metrics, f, indent=2)

    print(
        f"[done] best test acc {best_acc*100:.2f}%  "
        f"sparsity {metrics['overall_sparsity_pct']:.1f}%"
    )
    return metrics


# =============================================================================
# 7.  CLI
# =============================================================================


def parse_args() -> Config:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    p.add_argument("--lam", type=float, default=1e-2, help="sparsity weight λ")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--warmup-epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument(
        "--hidden",
        type=int,
        nargs="+",
        default=[1024, 512, 256],
        help="hidden sizes for the MLP",
    )
    p.add_argument("--gate-init", type=float, default=2.0)
    p.add_argument("--threshold", type=float, default=1e-2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--data-root", type=str, default="./data")
    p.add_argument("--run-dir", type=str, default="./runs/default")
    p.add_argument("--hard-prune-eval", action="store_true")
    p.add_argument(
        "--quick",
        action="store_true",
        help="fast smoke test: 1 epoch + 2k train / 1k test subset",
    )
    args = p.parse_args()

    if args.quick:
        args.epochs = 1
        args.warmup_epochs = 0

    return Config(
        lam=args.lam,
        epochs=args.epochs,
        warmup_epochs=args.warmup_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        dropout=args.dropout,
        hidden=tuple(args.hidden),
        gate_init=args.gate_init,
        threshold=args.threshold,
        seed=args.seed,
        num_workers=args.num_workers,
        data_root=args.data_root,
        run_dir=args.run_dir,
        hard_prune_eval=args.hard_prune_eval,
        quick=args.quick,
    )


if __name__ == "__main__":
    cfg = parse_args()
    run(cfg)

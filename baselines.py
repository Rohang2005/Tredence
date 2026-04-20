"""Baselines that the self-pruning method should be compared against.

Three methods, all using *exactly the same* architecture / optimiser /
schedule as ``main.py`` so only the pruning mechanism changes:

  1. ``dense``    — no pruning at all. Upper bound on accuracy.
  2. ``magnitude`` — train dense, then zero out the smallest-magnitude X%
                     of weights per layer, then fine-tune the survivors.
                     This is the classic Han et al. 2015 recipe.
  3. ``random``    — train dense, then zero out a random X% of weights
                     per layer. A necessary control: if self-pruning
                     only *matches* random pruning, the learnable gates
                     aren't actually doing anything useful.

Each method trains a ``DenseMLP`` (plain ``nn.Linear``) so that a
side-by-side comparison against the gated ``PrunableMLP`` is fair.

Run::

    python baselines.py dense --epochs 15
    python baselines.py magnitude --target-sparsity 0.85 --epochs 10 --finetune-epochs 5
    python baselines.py random --target-sparsity 0.85 --epochs 10 --finetune-epochs 5
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from main import evaluate, make_loaders, set_seed
from metrics import deployment_metrics


# =============================================================================
# 1.  Dense model
# =============================================================================


class DenseMLP(nn.Module):
    """Same shape as ``PrunableMLP`` but plain ``nn.Linear`` everywhere."""

    def __init__(
        self,
        input_dim: int = 3 * 32 * 32,
        hidden: tuple[int, ...] = (1024, 512, 256),
        num_classes: int = 10,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        dims = [input_dim, *hidden]
        self.hidden_layers = nn.ModuleList(
            nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)
        )
        self.out = nn.Linear(dims[-1], num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.flatten(x, 1)
        for layer in self.hidden_layers:
            x = F.relu(layer(x))
            x = self.dropout(x)
        return self.out(x)

    def linear_layers(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                yield m


# =============================================================================
# 2.  Generic dense training loop
# =============================================================================


def train_dense(
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    epochs: int,
    lr: float,
    device: torch.device,
    tag: str = "dense",
    masks: dict[int, torch.Tensor] | None = None,
) -> list[dict]:
    """Standard train loop. If ``masks`` is given, zero out masked
    weights after every optimiser step so they stay pruned."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    history = []
    for epoch in range(epochs):
        model.train()
        ce_sum, correct, seen = 0.0, 0, 0
        t0 = time.time()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            ce = F.cross_entropy(model(x), y)
            ce.backward()
            optimizer.step()

            if masks is not None:
                with torch.no_grad():
                    for layer in model.modules():
                        if isinstance(layer, nn.Linear) and id(layer) in masks:
                            layer.weight.mul_(masks[id(layer)])

            ce_sum += ce.item() * x.size(0)
            seen += x.size(0)
            with torch.no_grad():
                correct += (model(x).argmax(1) == y).sum().item()
        scheduler.step()
        eval_m = evaluate(model, test_loader, device)
        row = {
            "epoch": epoch,
            "train_ce": ce_sum / seen,
            "train_acc": correct / seen,
            "epoch_time_s": time.time() - t0,
            **eval_m,
        }
        history.append(row)
        print(
            f"[{tag}] epoch {epoch:3d}  "
            f"train_ce={row['train_ce']:.3f}  "
            f"test_acc={row['test_acc'] * 100:5.2f}%  "
            f"time={row['epoch_time_s']:4.1f}s"
        )
    return history


# =============================================================================
# 3.  Pruning mechanisms (applied between train and fine-tune)
# =============================================================================


@torch.no_grad()
def magnitude_prune_masks(
    model: DenseMLP, target_sparsity: float
) -> dict[int, torch.Tensor]:
    """Per-layer bottom-k by absolute value."""
    masks = {}
    for layer in model.linear_layers():
        w = layer.weight.data
        k = int(round(w.numel() * target_sparsity))
        if k <= 0:
            mask = torch.ones_like(w)
        else:
            threshold = w.abs().flatten().kthvalue(k).values
            mask = (w.abs() > threshold).to(w.dtype)
        layer.weight.mul_(mask)
        masks[id(layer)] = mask
    return masks


@torch.no_grad()
def random_prune_masks(
    model: DenseMLP, target_sparsity: float, generator: torch.Generator | None = None
) -> dict[int, torch.Tensor]:
    """Per-layer random binary mask with ``target_sparsity`` density of zeros."""
    masks = {}
    for layer in model.linear_layers():
        w = layer.weight.data
        keep_prob = 1.0 - target_sparsity
        mask = (
            torch.rand(w.shape, generator=generator, device=w.device) < keep_prob
        ).to(w.dtype)
        layer.weight.mul_(mask)
        masks[id(layer)] = mask
    return masks


@torch.no_grad()
def mask_sparsity(masks: dict[int, torch.Tensor]) -> float:
    total_zero, total = 0, 0
    for m in masks.values():
        total_zero += (m == 0).sum().item()
        total += m.numel()
    return total_zero / max(total, 1) * 100.0


# =============================================================================
# 4.  Shim so DenseMLP + mask work with metrics.py (duck-typed)
# =============================================================================


class MaskedLinearProxy:
    """Wraps an nn.Linear + binary mask so it exposes the same interface
    as a prunable layer (``gates()``, ``in_features``, ``out_features``,
    ``weight``). Lets us reuse ``metrics.deployment_metrics``."""

    def __init__(self, linear: nn.Linear, mask: torch.Tensor) -> None:
        self.linear = linear
        self.mask = mask

    @property
    def in_features(self) -> int:
        return self.linear.in_features

    @property
    def out_features(self) -> int:
        return self.linear.out_features

    @property
    def weight(self) -> torch.Tensor:
        return self.linear.weight

    @property
    def bias(self) -> torch.Tensor | None:
        return self.linear.bias

    @property
    def training(self) -> bool:
        return self.linear.training

    def eval(self) -> None:
        self.linear.eval()

    def train(self, mode: bool = True) -> None:
        self.linear.train(mode)

    def gates(self) -> torch.Tensor:
        return self.mask


def _deployment_metrics_for_masked_model(
    model: DenseMLP, masks: dict[int, torch.Tensor] | None, threshold: float
) -> dict:
    """Manually compute compression/FLOPs for dense+mask (no gated layers)."""
    dense_params = 0
    effective_params = 0
    dense_flops = 0
    effective_flops = 0

    for layer in model.modules():
        if isinstance(layer, nn.Linear):
            w = layer.weight
            if masks is not None and id(layer) in masks:
                density = masks[id(layer)].float().mean().item()
            else:
                density = 1.0
            dense_params += w.numel()
            effective_params += int(round(w.numel() * density))
            if layer.bias is not None:
                dense_params += layer.bias.numel()
                effective_params += layer.bias.numel()
            fan_in, fan_out = layer.in_features, layer.out_features
            full = 2 * fan_in * fan_out
            dense_flops += full
            effective_flops += int(round(full * density))
            if layer.bias is not None:
                dense_flops += fan_out
                effective_flops += fan_out

    return {
        "dense_params": dense_params,
        "effective_params": effective_params,
        "compression_ratio": dense_params / max(effective_params, 1),
        "gate_overhead": 0,
        "threshold": threshold,
        "dense_flops": dense_flops,
        "effective_flops": effective_flops,
        "flop_reduction": 1.0 - effective_flops / max(dense_flops, 1),
    }


# =============================================================================
# 5.  Orchestration
# =============================================================================


@dataclass
class BaselineConfig:
    method: str = "dense"  # "dense" | "magnitude" | "random"
    target_sparsity: float = 0.85
    epochs: int = 15
    finetune_epochs: int = 5
    batch_size: int = 128
    lr: float = 1e-3
    dropout: float = 0.1
    hidden: tuple[int, ...] = (1024, 512, 256)
    threshold: float = 1e-2
    seed: int = 42
    num_workers: int = 0
    data_root: str = "./data"
    run_dir: str = "./runs/baseline_dense"
    quick: bool = False

    def to_jsonable(self) -> dict:
        d = asdict(self)
        d["hidden"] = list(self.hidden)
        return d


def run_baseline(cfg: BaselineConfig) -> dict:
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    run_dir = Path(cfg.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(
        json.dumps(cfg.to_jsonable(), indent=2), encoding="utf-8"
    )

    print(f"[info] BASELINE method={cfg.method}  device={device}  run_dir={run_dir}")

    train_loader, test_loader = make_loaders(
        cfg.data_root, cfg.batch_size, cfg.num_workers, cfg.quick
    )
    model = DenseMLP(hidden=cfg.hidden, dropout=cfg.dropout).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[info] params={n_params:,}  method={cfg.method}")

    # Phase 1: train dense
    history = train_dense(
        model, train_loader, test_loader, cfg.epochs, cfg.lr, device, tag=cfg.method
    )

    # Phase 2: prune (if applicable)
    masks = None
    pre_prune_acc = history[-1]["test_acc"]
    post_prune_acc = None
    if cfg.method == "magnitude":
        masks = magnitude_prune_masks(model, cfg.target_sparsity)
    elif cfg.method == "random":
        g = torch.Generator(device="cpu").manual_seed(cfg.seed)
        masks = random_prune_masks(model, cfg.target_sparsity, generator=g)
    elif cfg.method != "dense":
        raise ValueError(f"unknown method {cfg.method!r}")

    if masks is not None:
        post_prune_acc = evaluate(model, test_loader, device)["test_acc"]
        print(
            f"[{cfg.method}] post-prune acc (no fine-tune): "
            f"{post_prune_acc * 100:.2f}%  "
            f"mask_sparsity={mask_sparsity(masks):.1f}%"
        )

        # Phase 3: fine-tune with mask enforced
        ft_hist = train_dense(
            model,
            train_loader,
            test_loader,
            cfg.finetune_epochs,
            cfg.lr * 0.3,
            device,
            tag=f"{cfg.method}-finetune",
            masks=masks,
        )
        history.extend(ft_hist)

    best_acc = max(h["test_acc"] for h in history)
    deploy = _deployment_metrics_for_masked_model(model, masks, cfg.threshold)

    # Build a gates.npy-like artefact for plotting consistency.
    if masks is not None:
        all_gates = torch.cat([m.flatten() for m in masks.values()]).cpu().numpy()
    else:
        all_gates = np.concatenate(
            [np.ones(l.weight.numel()) for l in model.linear_layers()]
        )
    np.save(run_dir / "gates.npy", all_gates)

    sp_pct = float((all_gates < cfg.threshold).mean() * 100)
    total_pruned = int((all_gates < cfg.threshold).sum())

    metrics = {
        "method": cfg.method,
        "target_sparsity": cfg.target_sparsity if masks is not None else 0.0,
        "pre_prune_test_acc": pre_prune_acc,
        "post_prune_test_acc": post_prune_acc,
        "final_test_acc": history[-1]["test_acc"],
        "best_test_acc": best_acc,
        "overall_sparsity_pct": sp_pct,
        "total_gates": int(all_gates.size),
        "total_pruned": total_pruned,
        "threshold": cfg.threshold,
        "deployment": deploy,
    }

    (run_dir / "history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    (run_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )

    print(
        f"[done] {cfg.method}  best={best_acc * 100:.2f}%  "
        f"sparsity={sp_pct:.1f}%  "
        f"compression={deploy['compression_ratio']:.2f}x"
    )
    return metrics


def parse_args() -> BaselineConfig:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("method", choices=["dense", "magnitude", "random"])
    p.add_argument("--target-sparsity", type=float, default=0.85)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--finetune-epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--hidden", type=int, nargs="+", default=[1024, 512, 256])
    p.add_argument("--threshold", type=float, default=1e-2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--data-root", type=str, default="./data")
    p.add_argument("--run-dir", type=str, default=None)
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()
    if args.quick:
        args.epochs = 1
        args.finetune_epochs = 1
    if args.run_dir is None:
        args.run_dir = f"./runs/baseline_{args.method}"
    return BaselineConfig(
        method=args.method,
        target_sparsity=args.target_sparsity,
        epochs=args.epochs,
        finetune_epochs=args.finetune_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        hidden=tuple(args.hidden),
        threshold=args.threshold,
        seed=args.seed,
        num_workers=args.num_workers,
        data_root=args.data_root,
        run_dir=args.run_dir,
        quick=args.quick,
    )


if __name__ == "__main__":
    run_baseline(parse_args())

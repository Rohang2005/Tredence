"""Deployment-oriented metrics for self-pruning / pruned networks.

We report the quantities you'd actually care about if you were shipping
a pruned model to a latency- or memory-constrained environment:

  * dense_params      : total learnable weight+bias count of the network
                        if it were fully dense (ignoring gates).
  * effective_params  : count of weights whose gate is *above* a pruning
                        threshold, plus all biases. This is the size of
                        the deployable sparse model.
  * compression_ratio : dense_params / effective_params  -- how much
                        smaller the shipped model is.
  * dense_flops       : multiply-add count for one forward pass if
                        every gate were 1.
  * effective_flops   : multiply-add count accounting for the measured
                        per-layer gate density. This is the theoretical
                        inference-time FLOP budget.
  * flop_reduction    : 1 - effective_flops / dense_flops.
  * gate_overhead     : number of ``gate_scores``/``log_alpha`` params
                        (training-time only, discarded at inference).

The functions here are deliberately duck-typed: any module that exposes
both ``gates()`` and ``weight`` / ``in_features`` / ``out_features`` is
treated as a prunable layer. That means they work with the sigmoid-gate
``PrunableLinear`` from ``main.py`` *and* the ``HardConcretePrunableLinear``
from ``hard_concrete.py`` without modification.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------


def _is_prunable(m: nn.Module) -> bool:
    """Duck-type check for any prunable-linear-style layer."""
    return (
        hasattr(m, "gates")
        and hasattr(m, "weight")
        and hasattr(m, "in_features")
        and hasattr(m, "out_features")
        and callable(getattr(m, "gates"))
    )


def _iter_prunable(model: nn.Module) -> Iterable[nn.Module]:
    for m in model.modules():
        if _is_prunable(m):
            yield m


@torch.no_grad()
def layer_gate_density(layer: nn.Module, threshold: float = 1e-2) -> float:
    """Fraction of this layer's gates that are *above* ``threshold``.

    Uses ``.eval()`` mode temporarily so stochastic gates (e.g. Hard
    Concrete at training-time) give a deterministic value.
    """
    was_training = layer.training
    layer.eval()
    try:
        g = layer.gates()
    finally:
        if was_training:
            layer.train()
    return (g >= threshold).float().mean().item()


# ---------------------------------------------------------------- parameters


def count_parameters(model: nn.Module, threshold: float = 1e-2) -> dict:
    """Count dense vs. effective (post-prune) parameters."""
    dense_params = 0
    effective_params = 0
    gate_overhead = 0

    for m in model.modules():
        if _is_prunable(m):
            w = m.weight
            dense_params += w.numel()
            # Effective weight count = weights whose gate is above threshold.
            density = layer_gate_density(m, threshold)
            effective_params += int(round(w.numel() * density))
            if m.bias is not None:
                dense_params += m.bias.numel()
                effective_params += m.bias.numel()
            # gate_scores / log_alpha is overhead that's discarded at
            # inference; record it separately.
            for name, p in m.named_parameters(recurse=False):
                if name not in ("weight", "bias"):
                    gate_overhead += p.numel()
        elif isinstance(m, nn.Linear):
            dense_params += m.weight.numel()
            effective_params += m.weight.numel()
            if m.bias is not None:
                dense_params += m.bias.numel()
                effective_params += m.bias.numel()
        elif isinstance(m, (nn.Conv2d, nn.BatchNorm1d, nn.BatchNorm2d)):
            for p in m.parameters(recurse=False):
                dense_params += p.numel()
                effective_params += p.numel()

    compression = dense_params / max(effective_params, 1)
    return {
        "dense_params": dense_params,
        "effective_params": effective_params,
        "compression_ratio": compression,
        "gate_overhead": gate_overhead,
        "threshold": threshold,
    }


# --------------------------------------------------------------------- FLOPs


def count_parameters_simple(model: nn.Module) -> int:
    """Just total trainable params (for the dense baseline)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_flops(model: nn.Module, threshold: float = 1e-2) -> dict:
    """Theoretical multiply-add count for one sample going forward.

    Bias adds are counted as 1 FLOP per output unit (negligible but
    included for honesty). Activations and dropout are free.
    """
    dense_flops = 0
    effective_flops = 0

    for m in model.modules():
        if _is_prunable(m):
            fan_in = m.in_features
            fan_out = m.out_features
            # A linear layer is fan_in * fan_out multiplies + same #adds.
            per_out_muls = fan_in
            full = 2 * per_out_muls * fan_out
            density = layer_gate_density(m, threshold)
            dense_flops += full
            effective_flops += int(round(full * density))
            if m.bias is not None:
                dense_flops += fan_out
                effective_flops += fan_out
        elif isinstance(m, nn.Linear):
            fan_in, fan_out = m.in_features, m.out_features
            full = 2 * fan_in * fan_out
            dense_flops += full
            effective_flops += full
            if m.bias is not None:
                dense_flops += fan_out
                effective_flops += fan_out

    reduction = 1.0 - effective_flops / max(dense_flops, 1)
    return {
        "dense_flops": dense_flops,
        "effective_flops": effective_flops,
        "flop_reduction": reduction,
        "threshold": threshold,
    }


# ---------------------------------------------------- one-call summary


def deployment_metrics(model: nn.Module, threshold: float = 1e-2) -> dict:
    """Combined params + FLOPs summary."""
    p = count_parameters(model, threshold)
    f = model_flops(model, threshold)
    return {
        **p,
        "dense_flops": f["dense_flops"],
        "effective_flops": f["effective_flops"],
        "flop_reduction": f["flop_reduction"],
    }


# ---------------------------------------------- pretty-print for reports


def format_deployment_metrics(d: dict) -> str:
    """Return a short, human-readable string summary."""
    return (
        f"dense_params={d['dense_params']:,}  "
        f"effective_params={d['effective_params']:,}  "
        f"compression={d['compression_ratio']:.2f}x  "
        f"dense_flops={d['dense_flops']:,}  "
        f"effective_flops={d['effective_flops']:,}  "
        f"flop_reduction={d['flop_reduction'] * 100:.1f}%"
    )


def dump_metrics(d: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(d, indent=2), encoding="utf-8")


if __name__ == "__main__":
    # Tiny self-test: build a prunable model, print its deployment metrics.
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from main import PrunableMLP

    model = PrunableMLP(hidden=(128, 64))
    d = deployment_metrics(model, threshold=1e-2)
    print(format_deployment_metrics(d))

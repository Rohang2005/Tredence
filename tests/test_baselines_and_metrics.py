"""Tests for baselines.py and metrics.py."""

from __future__ import annotations

import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from baselines import (  # noqa: E402
    DenseMLP,
    magnitude_prune_masks,
    random_prune_masks,
    mask_sparsity,
)
from main import PrunableMLP  # noqa: E402
from metrics import count_parameters, deployment_metrics, model_flops  # noqa: E402


class TestMagnitudePrune(unittest.TestCase):
    def test_target_sparsity_is_hit(self) -> None:
        torch.manual_seed(0)
        model = DenseMLP(input_dim=32, hidden=(16, 8), num_classes=4)
        masks = magnitude_prune_masks(model, target_sparsity=0.5)
        sp = mask_sparsity(masks)
        self.assertAlmostEqual(sp, 50.0, delta=1.0)

    def test_smallest_weights_are_pruned(self) -> None:
        """After magnitude pruning, no zeroed-out weight should have
        greater magnitude than the smallest surviving weight."""
        torch.manual_seed(0)
        model = DenseMLP(input_dim=32, hidden=(16, 8), num_classes=4)
        orig_weights = {
            id(l): l.weight.data.clone() for l in model.linear_layers()
        }
        masks = magnitude_prune_masks(model, target_sparsity=0.5)
        for layer in model.linear_layers():
            w = orig_weights[id(layer)]
            m = masks[id(layer)].bool()
            kept = w[m].abs()
            pruned = w[~m].abs()
            if kept.numel() > 0 and pruned.numel() > 0:
                self.assertGreaterEqual(kept.min().item(), pruned.max().item())


class TestRandomPrune(unittest.TestCase):
    def test_target_sparsity_roughly_hit(self) -> None:
        torch.manual_seed(0)
        model = DenseMLP(input_dim=32, hidden=(16, 8), num_classes=4)
        g = torch.Generator().manual_seed(0)
        masks = random_prune_masks(model, target_sparsity=0.7, generator=g)
        sp = mask_sparsity(masks)
        self.assertAlmostEqual(sp, 70.0, delta=3.0)


class TestMetrics(unittest.TestCase):
    def test_params_dense_match_counted_params(self) -> None:
        """For a dense model, dense_params == sum of parameters."""
        model = DenseMLP(input_dim=32, hidden=(16, 8), num_classes=4)
        # Wrap with a PrunableMLP equivalent architecture so count works.
        p_model = PrunableMLP(input_dim=32, hidden=(16, 8), num_classes=4)
        cp = count_parameters(p_model, threshold=1e-6)
        # With threshold 1e-6, every gate starts at ~0.88 so is "above",
        # hence effective_params == dense_params.
        self.assertEqual(cp["effective_params"], cp["dense_params"])

    def test_compression_increases_with_pruning(self) -> None:
        """Pushing gates toward zero should increase compression ratio."""
        model = PrunableMLP(input_dim=32, hidden=(16, 8), num_classes=4)
        low = count_parameters(model, threshold=1e-2)["compression_ratio"]
        # Zero out most log_alphas (via gate_scores here).
        with torch.no_grad():
            for m in model.modules():
                if hasattr(m, "gate_scores"):
                    m.gate_scores.fill_(-20.0)
        high = count_parameters(model, threshold=1e-2)["compression_ratio"]
        self.assertGreater(high, low)

    def test_flop_reduction_in_0_to_1(self) -> None:
        model = PrunableMLP(input_dim=32, hidden=(16, 8), num_classes=4)
        f = model_flops(model, threshold=1e-2)
        self.assertGreaterEqual(f["flop_reduction"], 0.0)
        self.assertLessEqual(f["flop_reduction"], 1.0)

    def test_deployment_metrics_has_all_keys(self) -> None:
        model = PrunableMLP(input_dim=32, hidden=(16, 8), num_classes=4)
        d = deployment_metrics(model, threshold=1e-2)
        for k in (
            "dense_params",
            "effective_params",
            "compression_ratio",
            "gate_overhead",
            "dense_flops",
            "effective_flops",
            "flop_reduction",
        ):
            self.assertIn(k, d)


if __name__ == "__main__":
    unittest.main(verbosity=2)

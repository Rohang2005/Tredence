"""Tests for the Hard Concrete gate implementation.

Reference: Louizos et al. 2018, "Learning Sparse Neural Networks through
L0 Regularization" (arXiv:1712.01312).
"""

from __future__ import annotations

import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from hard_concrete import (  # noqa: E402
    HardConcreteMLP,
    HardConcretePrunableLinear,
    expected_l0_loss,
)


class TestHardConcreteLinear(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.layer = HardConcretePrunableLinear(8, 4)

    def test_parameter_shapes(self) -> None:
        self.assertEqual(tuple(self.layer.weight.shape), (4, 8))
        self.assertEqual(tuple(self.layer.log_alpha.shape), (4, 8))
        self.assertEqual(tuple(self.layer.bias.shape), (4,))

    def test_parameters_registered(self) -> None:
        names = {n for n, _ in self.layer.named_parameters()}
        self.assertEqual(names, {"weight", "bias", "log_alpha"})

    def test_gate_in_unit_interval(self) -> None:
        self.layer.eval()
        g = self.layer.gates()
        self.assertTrue(torch.all(g >= 0.0))
        self.assertTrue(torch.all(g <= 1.0))

    def test_gates_exactly_zero_or_one_possible(self) -> None:
        """With extreme log_alpha, eval gates should clamp to exactly 0 or 1."""
        self.layer.eval()
        with torch.no_grad():
            self.layer.log_alpha.fill_(20.0)
        self.assertTrue(torch.all(self.layer.gates() == 1.0))
        with torch.no_grad():
            self.layer.log_alpha.fill_(-20.0)
        self.assertTrue(torch.all(self.layer.gates() == 0.0))

    def test_gradients_flow_to_all_params(self) -> None:
        x = torch.randn(3, 8)
        target = torch.randn(3, 4)
        self.layer.train()
        loss = (self.layer(x) - target).pow(2).mean()
        loss.backward()
        for name in ("weight", "bias", "log_alpha"):
            p = getattr(self.layer, name)
            self.assertIsNotNone(p.grad, f"{name}.grad is None")
            self.assertFalse(torch.all(p.grad == 0), f"{name}.grad is all zero")

    def test_expected_l0_is_sum_of_probabilities(self) -> None:
        """``expected_l0`` must equal sum of sigmoid(log_alpha - beta*log(-gamma/zeta))."""
        import math
        from hard_concrete import GAMMA, ZETA

        layer = HardConcretePrunableLinear(5, 3)
        p_expected = torch.sigmoid(
            layer.log_alpha - layer.beta * math.log(-GAMMA / ZETA)
        ).sum()
        self.assertTrue(torch.allclose(layer.expected_l0(), p_expected))

    def test_stochastic_in_training_deterministic_in_eval(self) -> None:
        """Two gate() calls should differ in train mode, match in eval mode."""
        self.layer.train()
        g1 = self.layer.gates().detach().clone()
        g2 = self.layer.gates().detach().clone()
        self.assertFalse(torch.allclose(g1, g2), "training gates should be stochastic")

        self.layer.eval()
        g3 = self.layer.gates().detach().clone()
        g4 = self.layer.gates().detach().clone()
        self.assertTrue(torch.allclose(g3, g4), "eval gates should be deterministic")


class TestHardConcreteLoss(unittest.TestCase):
    def test_loss_gradient_reaches_log_alpha(self) -> None:
        model = HardConcreteMLP(input_dim=16, hidden=(8, 4), num_classes=2)
        expected_l0_loss(model).backward()
        for m in model.modules():
            if isinstance(m, HardConcretePrunableLinear):
                self.assertIsNotNone(m.log_alpha.grad)
                self.assertFalse(torch.all(m.log_alpha.grad == 0))

    def test_decreasing_log_alpha_decreases_l0(self) -> None:
        model = HardConcreteMLP(input_dim=16, hidden=(8, 4), num_classes=2)
        high = expected_l0_loss(model).item()
        with torch.no_grad():
            for m in model.modules():
                if isinstance(m, HardConcretePrunableLinear):
                    m.log_alpha.fill_(-5.0)
        low = expected_l0_loss(model).item()
        self.assertLess(low, high)


class TestHardConcreteMLP(unittest.TestCase):
    def test_one_step_updates_log_alpha(self) -> None:
        torch.manual_seed(0)
        model = HardConcreteMLP(input_dim=3 * 8 * 8, hidden=(16,), num_classes=4)
        before = {
            id(m): m.log_alpha.detach().clone()
            for m in model.modules()
            if isinstance(m, HardConcretePrunableLinear)
        }
        x = torch.randn(8, 3, 8, 8)
        y = torch.randint(0, 4, (8,))
        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(x), y) + 0.5 * expected_l0_loss(model)
        loss.backward()
        opt.step()
        moved = sum(
            (not torch.allclose(m.log_alpha, before[id(m)]))
            for m in model.modules()
            if isinstance(m, HardConcretePrunableLinear)
        )
        self.assertGreater(moved, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""Unit tests for ``PrunableLinear``.

These verify the part the case study explicitly calls out as a challenge:
*"ensuring that gradients flow correctly through both the weight and
gate_scores parameters."*

Run with::

    python -m pytest tests/ -v

or, if pytest isn't installed::

    python tests/test_prunable.py
"""

from __future__ import annotations

import math
import os
import sys
import unittest

import torch
import torch.nn as nn

# Allow running as a plain script from the repo root.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from main import PrunableLinear, PrunableMLP, sparsity_loss  # noqa: E402


class TestPrunableLinear(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.in_features = 16
        self.out_features = 8
        self.layer = PrunableLinear(self.in_features, self.out_features)

    # -------------------------------------------------------------- shapes
    def test_parameter_shapes(self) -> None:
        self.assertEqual(
            tuple(self.layer.weight.shape), (self.out_features, self.in_features)
        )
        self.assertEqual(tuple(self.layer.bias.shape), (self.out_features,))
        self.assertEqual(
            tuple(self.layer.gate_scores.shape),
            (self.out_features, self.in_features),
        )
        self.assertEqual(self.layer.weight.shape, self.layer.gate_scores.shape)

    def test_parameters_registered(self) -> None:
        names = {n for n, _ in self.layer.named_parameters()}
        self.assertIn("weight", names)
        self.assertIn("bias", names)
        self.assertIn("gate_scores", names)

    def test_output_shape(self) -> None:
        x = torch.randn(4, self.in_features)
        y = self.layer(x)
        self.assertEqual(y.shape, (4, self.out_features))

    # ---------------------------------------------------------- gate bounds
    def test_gate_values_in_unit_interval(self) -> None:
        with torch.no_grad():
            g = self.layer.gates()
        self.assertTrue(torch.all(g > 0))
        self.assertTrue(torch.all(g < 1))

    # -------------------------------------------------- gradient propagation
    def test_gradient_flows_to_weight_and_gate_scores(self) -> None:
        """Both weight and gate_scores must receive non-zero gradients."""
        x = torch.randn(3, self.in_features)
        target = torch.randn(3, self.out_features)

        y = self.layer(x)
        loss = (y - target).pow(2).mean()
        loss.backward()

        for name in ("weight", "bias", "gate_scores"):
            p = getattr(self.layer, name)
            self.assertIsNotNone(p.grad, f"{name}.grad is None — not in graph")
            self.assertFalse(
                torch.all(p.grad == 0), f"{name}.grad is identically zero"
            )

    def test_gradient_direction_weight_matches_standard_linear(self) -> None:
        """With all gates at 1.0, this layer should behave like nn.Linear.

        In particular, the gradient on ``weight`` should match the gradient
        a plain linear layer would produce for the same input / target.
        """
        torch.manual_seed(42)
        in_f, out_f = 5, 3

        prunable = PrunableLinear(in_f, out_f, gate_init=50.0)  # sigmoid(50) ≈ 1
        standard = nn.Linear(in_f, out_f)
        # Copy the parameters across.
        with torch.no_grad():
            standard.weight.copy_(prunable.weight)
            standard.bias.copy_(prunable.bias)

        x = torch.randn(4, in_f)
        target = torch.randn(4, out_f)

        l1 = (prunable(x) - target).pow(2).mean()
        l1.backward()

        l2 = (standard(x) - target).pow(2).mean()
        l2.backward()

        # Outputs match (gate ≈ 1) and gradients point the same way.
        self.assertTrue(
            torch.allclose(prunable(x), standard(x), atol=1e-3),
            "outputs should match when gates ≈ 1",
        )
        self.assertTrue(
            torch.allclose(prunable.weight.grad, standard.weight.grad, atol=1e-3),
            "weight gradients should match a plain nn.Linear when gates ≈ 1",
        )

    # ------------------------------------------------ numerical gradcheck
    def test_numerical_gradcheck(self) -> None:
        """torch.autograd.gradcheck: finite differences vs. autograd grads."""
        layer = PrunableLinear(4, 3).double()
        x = torch.randn(2, 4, dtype=torch.double, requires_grad=True)

        def f(inp: torch.Tensor) -> torch.Tensor:
            return layer(inp)

        self.assertTrue(torch.autograd.gradcheck(f, (x,), atol=1e-5))

    # ---------------------------------------- zero gate => zero contribution
    def test_zero_gates_kill_weight_contribution(self) -> None:
        """If a gate → -∞, sigmoid(gate) → 0, so that column/row is dead."""
        layer = PrunableLinear(4, 3)
        with torch.no_grad():
            layer.gate_scores.fill_(-20.0)  # sigmoid(-20) ≈ 2e-9
            layer.bias.zero_()
        x = torch.randn(2, 4)
        y = layer(x)
        self.assertTrue(torch.allclose(y, torch.zeros_like(y), atol=1e-6))


class TestSparsityLoss(unittest.TestCase):
    def test_sparsity_loss_is_bounded(self) -> None:
        model = PrunableMLP(input_dim=32, hidden=(16, 8), num_classes=4)
        loss = sparsity_loss(model)
        # Mean of sigmoid values must live in (0, 1).
        self.assertGreater(loss.item(), 0.0)
        self.assertLess(loss.item(), 1.0)

    def test_sparsity_loss_gradient_reaches_all_gates(self) -> None:
        model = PrunableMLP(input_dim=32, hidden=(16, 8), num_classes=4)
        loss = sparsity_loss(model)
        loss.backward()
        for m in model.modules():
            if isinstance(m, PrunableLinear):
                self.assertIsNotNone(m.gate_scores.grad)
                self.assertFalse(torch.all(m.gate_scores.grad == 0))

    def test_sparsity_loss_decreases_when_gates_decrease(self) -> None:
        """Sanity check: smaller gate scores → smaller sparsity loss."""
        model = PrunableMLP(input_dim=32, hidden=(16, 8), num_classes=4)
        high = sparsity_loss(model).item()
        with torch.no_grad():
            for m in model.modules():
                if isinstance(m, PrunableLinear):
                    m.gate_scores.fill_(-5.0)
        low = sparsity_loss(model).item()
        self.assertLess(low, high)


class TestEndToEnd(unittest.TestCase):
    def test_one_training_step_updates_gate_scores(self) -> None:
        """A single optim step on CE + λ·sparsity must move gate_scores."""
        torch.manual_seed(0)
        model = PrunableMLP(input_dim=3 * 8 * 8, hidden=(32,), num_classes=4)
        before = {
            id(m): m.gate_scores.detach().clone()
            for m in model.modules()
            if isinstance(m, PrunableLinear)
        }
        x = torch.randn(8, 3, 8, 8)
        y = torch.randint(0, 4, (8,))

        opt = torch.optim.Adam(model.parameters(), lr=1e-2)
        opt.zero_grad()
        logits = model(x)
        loss = torch.nn.functional.cross_entropy(logits, y) + 0.1 * sparsity_loss(model)
        loss.backward()
        opt.step()

        moved = 0
        for m in model.modules():
            if isinstance(m, PrunableLinear):
                if not torch.allclose(m.gate_scores, before[id(m)]):
                    moved += 1
        self.assertGreater(moved, 0, "no gate_scores moved during optimisation")


if __name__ == "__main__":
    unittest.main(verbosity=2)

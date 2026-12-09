"""Exercise 006 acceptance tests. They intentionally fail until TODOs are done."""
from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from src.exercise2.src.dorrigo_learning.tensors.vectorized import (
    TensorMLP,
    affine_forward,
    stable_cross_entropy,
    train_step,
)


def test_affine_forward_shapes_and_broadcast():
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    weight = torch.tensor([[1.0, -2.0, 0.5], [3.0, 1.0, -1.0]])
    bias = torch.tensor([0.5, -0.5, 2.0])
    output = affine_forward(x, weight, bias)
    assert tuple(output.shape) == (2, 3)
    torch.testing.assert_close(output, x @ weight + bias)


def test_affine_gradients():
    x = torch.tensor([[2.0, 3.0]])
    weight = torch.tensor([[2.0], [-3.0]], requires_grad=True)
    bias = torch.tensor([1.0], requires_grad=True)
    output = affine_forward(x, weight, bias)
    output.sum().backward()
    torch.testing.assert_close(weight.grad, torch.tensor([[2.0], [3.0]]))
    torch.testing.assert_close(bias.grad, torch.tensor([1.0]))


def test_stable_cross_entropy_matches_pytorch():
    logits = torch.tensor([[2.0, 1.0, 0.1], [-1.5, 3.0, 2.0]], requires_grad=True)
    targets = torch.tensor([0, 2], dtype=torch.long)
    actual = stable_cross_entropy(logits, targets)
    torch.testing.assert_close(actual, F.cross_entropy(logits, targets))
    assert actual.ndim == 0


def test_stable_ce_gradients_match_pytorch():
    values = [[2.0, 1.0, 0.1], [-1.5, 3.0, 2.0]]
    logits1 = torch.tensor(values, dtype=torch.float64, requires_grad=True)
    logits2 = torch.tensor(values, dtype=torch.float64, requires_grad=True)
    targets = torch.tensor([0, 2], dtype=torch.long)
    stable_cross_entropy(logits1, targets).backward()
    F.cross_entropy(logits2, targets).backward()
    torch.testing.assert_close(logits1.grad, logits2.grad, rtol=1e-10, atol=1e-10)


def test_extreme_equal_logits_do_not_lose_loss():
    logits = torch.tensor([[1e16, 1e16, 1e16]], dtype=torch.float64, requires_grad=True)
    loss = stable_cross_entropy(logits, torch.tensor([0], dtype=torch.long))
    assert float(loss.item()) == pytest.approx(math.log(3.0), rel=1e-12)
    loss.backward()
    torch.testing.assert_close(logits.grad, torch.tensor([[-2/3, 1/3, 1/3]], dtype=torch.float64), atol=1e-12, rtol=1e-12)


def test_model_shapes_parameter_count_and_grad():
    model = TensorMLP(seed=11)
    assert sum(p.numel() for p in model.parameters()) == 51
    x = torch.randn((5, 2))
    logits = model(x)
    assert tuple(logits.shape) == (5, 3)
    assert logits.requires_grad
    assert logits.grad_fn is not None
    assert all(p.is_leaf and p.requires_grad for p in model.parameters())


def test_train_step_changes_parameters_and_leaves_finite_loss():
    model = TensorMLP(seed=11)
    x = torch.tensor([[-1.0, -1.0], [1.0, -1.0], [0.0, 1.0]])
    targets = torch.tensor([0, 1, 2], dtype=torch.long)
    before = [p.detach().clone() for p in model.parameters()]
    loss = train_step(model, x, targets, learning_rate=0.05)
    assert isinstance(loss, float) and math.isfinite(loss)
    assert any(not torch.equal(p.detach(), old) for p, old in zip(model.parameters(), before))
    assert all(torch.isfinite(p).all().item() for p in model.parameters())


def test_train_step_invalid_learning_rate():
    model = TensorMLP(seed=11)
    x = torch.randn((2, 2))
    targets = torch.tensor([0, 1], dtype=torch.long)
    for value in [0.0, -0.1, math.nan, math.inf]:
        with pytest.raises(ValueError):
            train_step(model, x, targets, learning_rate=value)


def test_no_grad_evaluation():
    model = TensorMLP(seed=11)
    x = torch.randn((3, 2))
    with torch.no_grad():
        logits = model(x)
        assert not logits.requires_grad
        assert logits.grad_fn is None

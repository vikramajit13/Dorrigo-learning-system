"""Exercise 005: stable softmax and multiclass cross-entropy using Value.

Implement the TODOs yourself. No NumPy, PyTorch, or high-level ML APIs.
"""
from __future__ import annotations

from collections.abc import Sequence

from .autograd import Value
import math

import math
from typing import Sequence


def softmax(logits: Sequence[float]) -> list[float]:
  """Compute a stable probability distribution from raw numeric logits."""
  if len(logits) < 2:
    raise ValueError("At least two logits are required for softmax.")

  clean_logits: list[float] = []
  for x in logits:
    if isinstance(x, bool) or not isinstance(x, (int, float)):
      raise ValueError("All logits must be numeric (int or float).")
    val = float(x)
    if not math.isfinite(val):
      raise ValueError("All logits must be finite numbers.")
    clean_logits.append(val)

  max_logit = max(clean_logits)
  exp_logits = [math.exp(x - max_logit) for x in clean_logits]
  total = sum(exp_logits)
  return [e / total for e in exp_logits]


def multiclass_cross_entropy_with_logits(
    batch_logits: Sequence[Sequence[Value]], targets: Sequence[int]
) -> Value:
  """Mean multiclass cross-entropy connected to every input Value logit."""
  if len(batch_logits) == 0:
    raise ValueError("Batch must be non-empty.")

  num_classes = len(batch_logits[0])
  if num_classes < 2:
    raise ValueError("Each row must have at least two logits (K >= 2).")
  if len(targets) != len(batch_logits):
    raise ValueError("Targets length must match batch size.")

  stable_losses: list[Value] = []

  for i, (row, target) in enumerate(zip(batch_logits, targets)):
    if len(row) != num_classes:
      raise ValueError(
          f"Row {i} does not have the same number of logits as the first row."
      )
    if (
        isinstance(target, bool)
        or not isinstance(target, int)
        or not (0 <= target < num_classes)
    ):
      raise ValueError(
          f"Target {target} at index {i} is out of range for"
          f" {num_classes} classes."
      )

    for logit in row:
      if not isinstance(logit, Value):
        raise ValueError("All logits must be Value instances.")
      if isinstance(logit.data, bool) or not isinstance(
          logit.data, (int, float)
      ):
        raise ValueError("All logit data must be numeric.")
      if not math.isfinite(float(logit.data)):
        raise ValueError("All logits must be finite numbers.")

    # Forward pass for this single example (1 scalar loss -> K logit parents)
    max_z = max(l.data for l in row)
    exp_logits = [math.exp(l.data - max_z) for l in row]
    sum_exp = sum(exp_logits)
    probs = [e / sum_exp for e in exp_logits]

    log_sum_exp = max_z + math.log(sum_exp)
    loss_val = log_sum_exp - row[target].data
    out = Value(loss_val, _children=tuple(row))

    def _backward(out=out, row=row, probs=probs, target=target):
      for j, logit in enumerate(row):
        grad_j = probs[j] - (1.0 if j == target else 0.0)
        logit.grad += out.grad * grad_j

    out._backward = _backward
    stable_losses.append(out)

  mean_loss = sum(stable_losses, Value(0.0)) * (1.0 / len(batch_logits))
  return mean_loss

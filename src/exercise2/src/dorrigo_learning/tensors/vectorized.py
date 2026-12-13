"""Exercise 006 — Tensor MLP and stable cross-entropy.

Implement the TODOs. Avoid torch.nn.Linear, torch.optim, and
F.cross_entropy in these implementation functions. The goal is to learn
what the high-level APIs are doing under the hood.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


def affine_forward(x: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
    """Return an affine layer output using one tensor matrix multiplication.

    Shapes: x [B, D], weight [D, H], bias [H] -> output [B, H].
    Must preserve autograd.
    """
    # TODO: validate dimensions / compatible shapes (optional but recommended).
    validate_shapes = (x.ndim == 2 and weight.ndim == 2 and bias.ndim == 1
                       and x.shape[1] == weight.shape[0] and weight.shape[1] == bias.shape[0])
    if not validate_shapes:
        raise ValueError("Incompatible shapes")

    # TODO: implement using matmul and broadcasting. No Python loop over rows.
    return x @ weight + bias


def stable_cross_entropy(logits: Tensor, targets: Tensor) -> Tensor:
    """Mean multiclass cross-entropy from raw logits, preserving autograd.

    Shapes: logits [B, K], targets [B] (torch.long) -> scalar.
    Do not call F.cross_entropy or use softmax then log.

    Hint: subtract each row maximum first; use logsumexp(centered_logits, dim=1),
    gather the centered target-class logit, then average.
    This order avoids catastrophic cancellation for extremely large logits.
    """
    # TODO: validate shapes, nonzero batch size and target indices.
    # TODO: implement stable CE using torch.logsumexp and gather.
    if (
            logits.ndim != 2
            or targets.ndim != 1
            or logits.shape[0] != targets.shape[0]
            or logits.shape[0] == 0
        ):
            raise ValueError("Incompatible shapes or empty batch")

    if targets.dtype != torch.long or (targets < 0).any() or (targets >= logits.shape[1]).any():
            raise ValueError("Target indices must be torch.long in [0, K-1]")

        # 2. Subtract row maximum for numerical stability (shape: [B, K])
    centered_logits = logits - logits.max(dim=1, keepdim=True).values

        # 3. Compute log-normalizer per row (shape: [B, 1])
    log_z = torch.logsumexp(centered_logits, dim=1, keepdim=True)

        # 4. Gather ONLY the target-class centered logit (shape: [B, 1])
    target_logits = centered_logits.gather(dim=1, index=targets.unsqueeze(1))

        # 5. Return mean negative log-likelihood (scalar)
    return (log_z - target_logits).mean()


class TensorMLP(nn.Module):
    """Small, manually parameterized 2 -> hidden -> 3 MLP.

    Uses torch.nn.Parameter, but intentionally no torch.nn.Linear.
    """

    def __init__(
        self,
        n_inputs: int = 2,
        n_hidden: int = 8,
        n_classes: int = 3,
        *,
        seed: int = 11,
    ) -> None:
        super().__init__()
        if min(n_inputs, n_hidden, n_classes) < 1:
            raise ValueError("All layer dimensions must be positive")
        if n_classes < 2:
            raise ValueError("At least two output classes are required")

        generator = torch.Generator(device="cpu").manual_seed(seed)
        self.w1 = nn.Parameter(
            torch.randn(n_inputs, n_hidden, generator=generator)
            * math.sqrt(2.0 / n_inputs)
        )
        self.b1 = nn.Parameter(torch.zeros(n_hidden))
        self.w2 = nn.Parameter(
            torch.randn(n_hidden, n_classes, generator=generator)
            * math.sqrt(1.0 / n_hidden)
        )
        self.b2 = nn.Parameter(torch.zeros(n_classes))

    def forward(self, x: Tensor) -> Tensor:
        """Return [B, n_classes] logits from [B, n_inputs] features."""
        # TODO: affine_forward -> relu -> affine_forward.
        # Do not apply softmax here: the loss expects raw logits.
        x = affine_forward(x, self.w1, self.b1)
        x = x.relu()
        x = affine_forward(x, self.w2, self.b2)
        return x

def train_step(
    model: TensorMLP,
    inputs: Tensor,
    targets: Tensor,
    *,
    learning_rate: float,
) -> float:
    """Update all parameters once using full-batch gradient descent.

    Return PRE-UPDATE loss for diagnostics. Evaluate the updated model
    with a separate no-grad forward pass when recording experiment metrics.
    """
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")

    model.zero_grad(set_to_none=True)
    logits = model(inputs)
    loss = stable_cross_entropy(logits, targets)
    loss.backward()
    with torch.no_grad():
        for p in model.parameters():
            if p.grad is not None:
                p.add_(p.grad, alpha=-learning_rate)
    return float(loss.item())

"""Exercise 007C/D — count-based and trainable neural bigram models."""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F


def count_bigrams(x: Tensor, y: Tensor, vocab_size: int) -> Tensor:
    """Return long count matrix [V,V], where counts[i,j] = # transitions i->j."""
    # TODO: validate shapes, dtype long, index range, vocab size >= 2.
    # Hint: torch.bincount(x*vocab_size + y, minlength=vocab_size**2).
    raise NotImplementedError("Exercise 007C: count_bigrams")


def smoothed_probabilities(counts: Tensor, alpha: float = 1.0) -> Tensor:
    """Return [V,V] conditional probabilities using add-alpha smoothing."""
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be finite and positive")
    # TODO: add alpha, divide each row by its row sum; use float64.
    raise NotImplementedError("Exercise 007C: smoothed_probabilities")


def mean_nll(probabilities: Tensor, x: Tensor, y: Tensor) -> float:
    """Mean negative log-likelihood on observed transitions."""
    # TODO: select probabilities[x,y], log, negative mean, return Python float.
    raise NotImplementedError("Exercise 007C: mean_nll")


class NeuralBigram(nn.Module):
    """One trainable logits row per preceding character. No hidden layers."""

    def __init__(self, vocab_size: int, *, seed: int = 11) -> None:
        super().__init__()
        if vocab_size < 2:
            raise ValueError("vocab_size must be >= 2")
        generator = torch.Generator(device="cpu").manual_seed(seed)
        self.transition_logits = nn.Parameter(
            0.01 * torch.randn(vocab_size, vocab_size, generator=generator)
        )

    def forward(self, tokens: Tensor) -> Tensor:
        """Map tokens [B] (long) to logits [B,V] via indexed row selection."""
        # TODO: one-hot matrix multiplication is optional to explore, but
        # the intended solution is direct indexing into transition_logits.
        raise NotImplementedError("Exercise 007D: NeuralBigram.forward")


def train_step(
    model: NeuralBigram,
    x: Tensor,
    y: Tensor,
    *,
    learning_rate: float,
) -> float:
    """Perform one minibatch SGD step, returning the pre-update loss."""
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    # TODO: zero_grad -> logits -> F.cross_entropy -> backward -> SGD under no_grad.
    raise NotImplementedError("Exercise 007D: train_step")


@torch.no_grad()
def generate(
    model: NeuralBigram,
    start_id: int,
    num_new_tokens: int,
    *,
    temperature: float = 1.0,
    seed: int = 11,
) -> list[int]:
    """Sample next tokens autoregressively. Includes start_id in returned sequence."""
    if num_new_tokens < 0:
        raise ValueError("num_new_tokens cannot be negative")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if not 0 <= start_id < model.transition_logits.shape[0]:
        raise ValueError("start_id is outside the vocabulary")
    # TODO: create torch.Generator(device='cpu') seeded with seed;
    # repeatedly take the previous token's logits [1,V], scale by
    # temperature, softmax over vocabulary and sample with torch.multinomial.
    # Return a list containing the start token and every generated token.
    raise NotImplementedError("Exercise 007D: generate")

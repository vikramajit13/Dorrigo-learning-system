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
    vocab_size_sq = vocab_size ** 2
    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("x and y must be 1D tensors")
    if x.shape[0] != y.shape[0]:
        raise ValueError("x and y must have the same length")
    if x.dtype != torch.long or y.dtype != torch.long:
        raise ValueError("x and y must be of dtype torch.long")
    if (x < 0).any() or (x >= vocab_size).any():
        raise ValueError("x contains indices out of range [0, vocab_size-1]")
    if (y < 0).any() or (y >= vocab_size).any():
        raise ValueError("y contains indices out of range [0, vocab_size-1]")
    counts_flat = torch.bincount(x * vocab_size + y, minlength=vocab_size_sq)
    counts = counts_flat.view(vocab_size, vocab_size)
    return counts
    #raise NotImplementedError("Exercise 007C: count_bigrams")


def smoothed_probabilities(counts: Tensor, alpha: float = 1.0) -> Tensor:
    """Return [V,V] conditional probabilities using add-alpha smoothing."""
    if not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be finite and positive")
    # TODO: add alpha, divide each row by its row sum; use float64.
    added_counts = counts.to(torch.float64) + alpha
    row_sums = added_counts.sum(dim=1, keepdim=True)
    probabilities = added_counts / row_sums
    return probabilities
    

def mean_nll(probabilities: Tensor, x: Tensor, y: Tensor) -> float:
    """Mean negative log-likelihood on observed transitions."""
    # TODO: select probabilities[x,y], log, negative mean, return Python float.
    if probabilities.ndim != 2:
        raise ValueError("probabilities must be a 2D tensor")
    if x.ndim != 1 or y.ndim != 1:
        raise ValueError("x and y must be 1D tensors")
    if x.shape[0] != y.shape[0]:
        raise ValueError("x and y must have the same length")
    if (x < 0).any() or (x >= probabilities.shape[0]).any():
        raise ValueError("x contains indices out of range [0, V-1]")
    if (y < 0).any() or (y >= probabilities.shape[1]).any():
        raise ValueError("y contains indices out of range [0, V-1]")
    selected_probs = probabilities[x, y]
    nll = -torch.log(selected_probs)
    mean_nll_value = nll.mean().item()
    return mean_nll_value   
    #raise NotImplementedError("Exercise 007C: mean_nll")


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
        self.transition_logits.requires_grad_(True)
        if tokens.ndim != 1:
            raise ValueError("tokens must be a 1D tensor")
        if tokens.dtype != torch.long:
            raise ValueError("tokens must be of dtype torch.long")
        if (tokens < 0).any() or (tokens >= self.transition_logits.shape[0]).any():
            raise ValueError("tokens contain indices out of range [0, V-1]")
        logits = self.transition_logits[tokens]
        return logits
        #raise NotImplementedError("Exercise 007D: NeuralBigram.forward")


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
    with torch.no_grad():
        model.zero_grad()
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        for param in model.parameters():
            if param.grad is not None:
                param.add_(param.grad, alpha=-learning_rate)
    sgd_loss = loss.item()
    return sgd_loss




@torch.no_grad()
def generate(
    model: NeuralBigram,
    start_id: int,
    num_new_tokens: int,
    *,
    temperature: float = 1.0,
    seed: int = 11,
) -> list[int]:

    vocab_size = model.transition_logits.shape[0]

    if num_new_tokens < 0:
        raise ValueError("num_new_tokens cannot be negative")

    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")

    if not 0 <= start_id < vocab_size:
        raise ValueError("start_id is outside the vocabulary")

    device = model.transition_logits.device
    generator = torch.Generator(device="cpu").manual_seed(seed)

    generated = [start_id]
    current_token = start_id

    for _ in range(num_new_tokens):

        # One input token, shape [1]
        token = torch.tensor(
            [current_token],
            dtype=torch.long,
            device=device,
        )

        # Model returns [1, V]; select [V]
        logits = model(token)[0]

        # Temperature-scaled next-token probabilities
        probabilities = F.softmax(
            logits / temperature,
            dim=-1,
        )

        # Sample on CPU using our seeded CPU generator
        next_token = torch.multinomial(
            probabilities.cpu(),
            num_samples=1,
            generator=generator,
        ).item()

        current_token = int(next_token)
        generated.append(current_token)

    return generated

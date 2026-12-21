"""Exercise 008: fixed-context character language models.

Implement the TODOs in order. Reuse CharTokenizer and split_corpus from 007.
No torch.nn.Embedding, torch.nn.Linear, or torch.optim in your solutions.
"""
from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F


def make_context_windows(
    ids: Sequence[int],
    context_length: int,
) -> tuple[Tensor, Tensor]:
    """Return x:[N,C], y:[N] of torch.long, N=len(ids)-C.

    Example: ids=[0,1,2,3,4], C=2
    x=[[0,1],[1,2],[2,3]], y=[2,3,4]
    Reject bool or non-integer C and sequences shorter than C+1.
    """
    # TODO (008A): build consecutive, aligned context/target examples.
    # Hint: torch.tensor(ids, dtype=torch.long).unfold(0, C+1, 1)
    if not isinstance(context_length, int) or isinstance(context_length, bool) or context_length < 1:
        raise ValueError("context_length must be a positive integer")
    if len(ids) < context_length + 1:
        raise ValueError("ids must contain at least context_length + 1 tokens")
    # Convert ids to a tensor
    ids_tensor = torch.tensor(ids, dtype=torch.long)
    # Use unfold to create context windows
    windows = ids_tensor.unfold(0, context_length + 1, 1)
    # Split into x and y
    x = windows[:, :-1]
    y = windows[:, -1]
    return x, y
    #raise NotImplementedError("Exercise 008A: make_context_windows")


def embedding_lookup(table: Tensor, token_ids: Tensor) -> Tensor:
    """Look up vectors from table [V,D] using tokens [B,C] -> [B,C,D].

    Validate shapes, torch.long token IDs and index ranges.
    IMPORTANT: preserve gradients to `table`; use direct tensor indexing.
    """
    # TODO (008B): you do NOT need one-hot encoding or nested loops.
    if table.ndim != 2:
        raise ValueError("table must be a 2D tensor")
    if token_ids.ndim != 2:
        raise ValueError("token_ids must be a 2D tensor")
    if token_ids.dtype != torch.long:
        raise ValueError("token_ids must be of dtype torch.long")
    if (token_ids < 0).any() or (token_ids >= table.shape[0]).any():
        raise ValueError("token_ids contain indices out of range [0, V-1]")
    # Use advanced indexing to look up embeddings
    embeddings = table[token_ids]
    return embeddings
   


class ContextMLP(nn.Module):
    """Character LM: embedding lookup -> flatten -> affine/ReLU -> logits.

    Embedding table [V,D], first affine weights [C*D,H], output [H,V].
    This model always sees exactly C previous characters; it has no attention.
    """

    def __init__(
        self,
        vocab_size: int,
        *,
        context_length: int = 4,
        embedding_dim: int = 16,
        hidden_dim: int = 64,
        seed: int = 11,
    ) -> None:
        super().__init__()
        if not isinstance(vocab_size, int) or isinstance(vocab_size, bool) or vocab_size < 2:
            raise ValueError("vocab_size must be an integer >= 2")
        for name, value in (
            ("context_length", context_length),
            ("embedding_dim", embedding_dim),
            ("hidden_dim", hidden_dim),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")

        generator = torch.Generator(device="cpu").manual_seed(seed)
        input_dim = context_length * embedding_dim
        self.context_length = context_length
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim

        # Prebuilt parameters; Part C focuses on composing the forward pass.
        self.embedding_table = nn.Parameter(
            0.2 * torch.randn(vocab_size, embedding_dim, generator=generator)
        )
        self.w1 = nn.Parameter(
            math.sqrt(2 / input_dim) * torch.randn(input_dim, hidden_dim, generator=generator)
        )
        self.b1 = nn.Parameter(torch.zeros(hidden_dim))
        self.w2 = nn.Parameter(
            math.sqrt(1 / hidden_dim) * torch.randn(hidden_dim, vocab_size, generator=generator)
        )
        self.b2 = nn.Parameter(torch.zeros(vocab_size))

    def forward(self, contexts: Tensor) -> Tensor:
        """Map contexts [B,C] to next-token logits [B,V].

        1) embedding_lookup(self.embedding_table, contexts): [B,C,D]
        2) flatten context and embedding dimensions: [B,C*D]
        3) x @ w1 + b1 -> ReLU -> x @ w2 + b2
        Do NOT apply softmax; cross_entropy expects raw logits.
        """
        # TODO (008C): validate contexts.shape == [B,context_length]
        # Hint: Tensor.reshape(B, -1) and F.relu(...).
        if contexts.ndim != 2 or contexts.shape[1] != self.context_length:
            raise ValueError(f"contexts must have shape [B, {self.context_length}]")
        embeddings = embedding_lookup(self.embedding_table, contexts)  # [B,C,D]
        flattened = embeddings.reshape(embeddings.shape[0], -1)  # [B, C*D]
        hidden = F.relu(flattened @ self.w1 + self.b1)  # [B,H]
        logits = hidden @ self.w2 + self.b2  # [B,V]
        return logits
        #raise NotImplementedError("Exercise 008C: ContextMLP.forward")


def train_step(
    model: ContextMLP,
    x: Tensor,
    y: Tensor,
    *,
    learning_rate: float,
) -> float:
    """One minibatch SGD step; return PRE-update cross-entropy.

    Use zero_grad(set_to_none=True), forward, F.cross_entropy, backward,
    and parameter updates in torch.no_grad().
    """
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    # TODO (008D): same discipline as 006 and 007.
    model.zero_grad(set_to_none=True)
    logits = model(x)
    loss = F.cross_entropy(logits, y)
    loss.backward()
    with torch.no_grad():
        for p in model.parameters():
            if p.grad is not None:
                p.add_(p.grad, alpha=-learning_rate)
    return float(loss.item())
    #raise NotImplementedError("Exercise 008D: train_step")


@torch.no_grad()
def generate(
    model: ContextMLP,
    prompt_ids: Sequence[int],
    num_new_tokens: int,
    *,
    temperature: float = 1.0,
    seed: int = 11,
) -> list[int]:
    """Generate tokens, returning original prompt plus sampled continuation.

    Require at least C prompt IDs; condition on LAST C tokens at each step.
    Model input is [1,C], and output is [1,V].
    Use a seeded CPU generator for portable reproducibility.
    """
    if not isinstance(num_new_tokens, int) or isinstance(num_new_tokens, bool) or num_new_tokens < 0:
        raise ValueError("num_new_tokens must be a non-negative integer")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if len(prompt_ids) < model.context_length:
        raise ValueError("prompt must contain at least context_length tokens")
    if any(not isinstance(i, int) or isinstance(i, bool) or not (0 <= i < model.vocab_size) for i in prompt_ids):
        raise ValueError("prompt contains invalid token IDs")
    # TODO (008E): for each generation step, create [1,C] from final C IDs,
    # compute [V] logits, divide by temperature, softmax, multinomial sample,
    # append. Your 007 generator is a useful reference.
    device = model.embedding_table.device
    generator = torch.Generator(device="cpu").manual_seed(seed)
    generated_ids = list(prompt_ids)
    for _ in range(num_new_tokens):
        context = torch.tensor([generated_ids[-model.context_length:]], dtype=torch.long, device=device)  # [1,C]
        logits = model(context).squeeze(0)  # [V]
        scaled_logits = logits / temperature
        probabilities = F.softmax(scaled_logits, dim=0)
        next_token_id = torch.multinomial(probabilities, num_samples=1, generator=generator).item()
        generated_ids.append(next_token_id)
    return generated_ids
    raise NotImplementedError("Exercise 008E: generate")

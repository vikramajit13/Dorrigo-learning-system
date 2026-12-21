"""Exercise 007B — contiguous text split and next-token prediction pairs."""
from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor


def split_corpus(text: str, train_fraction: float = 0.9) -> tuple[str, str]:
    """Split a corpus contiguously without overlap. Both parts need >= 2 chars."""
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be strictly between 0 and 1")
    cut = int(len(text) * train_fraction)
    if cut < 2 or len(text) - cut < 2:
        raise ValueError("Each split must have at least two characters")
    # TODO: return a train prefix and validation suffix, preserving every character.
    train_text = text[:cut]
    val_text = text[cut:]
    return train_text, val_text


def make_next_token_pairs(ids: Sequence[int]) -> tuple[Tensor, Tensor]:
    """Given [a,b,c], return long tensors inputs=[a,b], targets=[b,c]."""
    if len(ids) < 2:
        raise ValueError("At least two tokens are required")
    inputs = torch.tensor(ids[:-1], dtype=torch.long)
    targets = torch.tensor(ids[1:], dtype=torch.long)
    return inputs, targets

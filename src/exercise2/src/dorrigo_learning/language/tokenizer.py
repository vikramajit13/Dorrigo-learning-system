"""Exercise 007A — deterministic character-level tokenization."""
from __future__ import annotations

from collections.abc import Sequence


class CharTokenizer:
    def __init__(self, corpus: str) -> None:
        if not corpus:
            raise ValueError("Corpus must be non-empty")
        self.vocab: tuple[str, ...] = tuple(sorted(set(corpus)))
        self.stoi: dict[str, int] = {char: i for i, char in enumerate(self.vocab)}
        self.itos: dict[int, str] = {i: char for i, char in enumerate(self.vocab)}

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def encode(self, text: str) -> list[int]:
        """Convert characters to integer token IDs. Reject unknown characters."""
        # TODO: use self.stoi; raise ValueError for a character not in the vocabulary.
        raise NotImplementedError("Exercise 007A: encode")

    def decode(self, ids: Sequence[int]) -> str:
        """Convert IDs back to original characters. Reject invalid IDs."""
        # TODO: use self.itos; return the joined string.
        raise NotImplementedError("Exercise 007A: decode")

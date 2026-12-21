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
        ids = []

        for char in text:
            if char not in self.stoi:
                raise ValueError(
                    f"Character {char!r} not in vocabulary"
                )

            ids.append(self.stoi[char])

        return ids


    def decode(self, ids: Sequence[int]) -> str:
        chars = []

        for token_id in ids:
            if token_id not in self.itos:
                raise ValueError(
                    f"Token ID {token_id} not in vocabulary"
                )

            chars.append(self.itos[token_id])

        return "".join(chars)

            

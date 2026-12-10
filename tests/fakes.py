from collections.abc import Sequence

import numpy as np

from rag_lens.chunking.tokens import Token
from rag_lens.embeddings.base import Matrix


class TopicEmbedder:
    """Maps any text mentioning "cat" to [1, 0] and everything else to [0, 1]."""

    name = "topic-fake"

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed(self, texts: Sequence[str]) -> Matrix:
        self.calls.append(list(texts))
        return np.array(
            [[1.0, 0.0] if "cat" in text.lower() else [0.0, 1.0] for text in texts],
            dtype=np.float32,
        )

    def embed_queries(self, texts: Sequence[str]) -> Matrix:
        return self.embed(texts)


class PieceTokenizer:
    """Splits every word into two-character pieces, like a sub-word tokenizer would."""

    name = "pieces"

    def tokenize(self, text: str) -> list[Token]:
        tokens: list[Token] = []
        position = 0
        for word in text.split(" "):
            for offset in range(0, len(word), 2):
                start = position + offset
                tokens.append(
                    Token(word[offset : offset + 2], start, min(start + 2, position + len(word)))
                )
            position += len(word) + 1
        return tokens

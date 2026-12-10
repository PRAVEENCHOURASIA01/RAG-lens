from typing import Protocol, cast

import numpy as np
from numpy.typing import NDArray

from rag_lens.embeddings.base import Matrix, normalize_rows

Hits = list[tuple[int, float]]


class VectorIndex(Protocol):
    """Finds the stored vectors most similar to a query vector."""

    @property
    def name(self) -> str: ...

    @property
    def size(self) -> int: ...

    def search(
        self, query: NDArray[np.float32], k: int, allowed: set[int] | None = None
    ) -> Hits: ...


def cosine_similarity(a: NDArray[np.float32], b: NDArray[np.float32]) -> float:
    """cos(a, b) = a·b / (|a| |b|), and 0 when either vector is all zeros."""
    denominator = float(np.linalg.norm(a) * np.linalg.norm(b))
    return 0.0 if denominator == 0 else float(np.dot(a, b) / denominator)


def top_k(scores: NDArray[np.float32], k: int) -> Hits:
    """The k highest scores, best first; equal scores are ordered by position for determinism."""
    k = min(k, scores.shape[0])
    if k <= 0:
        return []
    kth_best = np.partition(-scores, k - 1)[k - 1]
    candidates = np.flatnonzero(-scores <= kth_best)
    order = np.lexsort((candidates, -scores[candidates]))[:k]
    return [(int(candidates[i]), float(scores[candidates[i]])) for i in order]


class NumpyIndex:
    """Brute force: compare the query with every stored vector using one matrix product."""

    name = "numpy"

    def __init__(self, vectors: Matrix) -> None:
        self.matrix = normalize_rows(vectors)

    @property
    def size(self) -> int:
        return int(self.matrix.shape[0])

    def scores(self, query: NDArray[np.float32]) -> NDArray[np.float32]:
        """Cosine similarity of the query with every stored vector."""
        unit_query = normalize_rows(query.reshape(1, -1))[0]
        return cast(NDArray[np.float32], (self.matrix @ unit_query).astype(np.float32))

    def search(self, query: NDArray[np.float32], k: int, allowed: set[int] | None = None) -> Hits:
        scores = self.scores(query)
        if allowed is None:
            return top_k(scores, k)
        positions = np.array(sorted(allowed), dtype=np.int64)
        return [(int(positions[i]), score) for i, score in top_k(scores[positions], k)]

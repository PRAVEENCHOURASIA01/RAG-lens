from itertools import pairwise

import numpy as np
from numpy.typing import NDArray

from rag_lens.chunking.models import Chunk
from rag_lens.chunking.sentence import pack_units, sentence_units
from rag_lens.chunking.spans import Span, build_chunks
from rag_lens.chunking.tokens import TokenIndex, Tokenizer
from rag_lens.embeddings.base import Embedder
from rag_lens.ingest.models import Document


def adjacent_distances(vectors: NDArray[np.float32]) -> NDArray[np.float64]:
    """Cosine distance between each unit's vector and the next unit's vector."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    unit_vectors = vectors / np.where(norms == 0, 1, norms)
    similarities = np.sum(unit_vectors[:-1] * unit_vectors[1:], axis=1)
    return (1.0 - similarities).astype(np.float64)


def breakpoints(distances: NDArray[np.float64], percentile: float) -> list[int]:
    """Positions where a new chunk starts: after every distance above the given percentile."""
    if distances.size == 0:
        return []
    threshold = float(np.percentile(distances, percentile))
    return [position + 1 for position, distance in enumerate(distances) if distance > threshold]


class SemanticChunker:
    """Start a new chunk where the meaning shifts: where adjacent sentences' embeddings diverge.

    Groups still longer than ``size`` tokens are packed sentence by sentence.
    """

    def __init__(self, size: int, percentile: float, tokenizer: Tokenizer, embedder: Embedder):
        self.size = size
        self.percentile = percentile
        self.tokenizer = tokenizer
        self.embedder = embedder

    @property
    def signature(self) -> str:
        return f"semantic-{self.size}-p{self.percentile:g}-{self.embedder.name}"

    def chunk(self, document: Document) -> list[Chunk]:
        index = TokenIndex(document.text, self.tokenizer)
        units = sentence_units(document.text, index, self.size)
        if not units:
            return []
        vectors = self.embedder.embed([document.text[start:end] for start, end in units])
        cuts = [0, *breakpoints(adjacent_distances(vectors), self.percentile), len(units)]
        spans: list[Span] = []
        for group_start, group_end in pairwise(cuts):
            group = units[group_start:group_end]
            for first, last in pack_units(group, index, self.size):
                spans.append(Span(group[first].start, group[last - 1].end))
        return build_chunks(document, self.signature, spans, index)

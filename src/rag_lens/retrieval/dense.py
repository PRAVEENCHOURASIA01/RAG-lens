import time

import numpy as np

from rag_lens.chunking.models import Chunk
from rag_lens.embeddings.base import Embedder, Matrix
from rag_lens.retrieval.models import ScoredChunk
from rag_lens.retrieval.vector import VectorIndex
from rag_lens.schema import StrictModel


class DenseTrace(StrictModel):
    """What happened inside one dense search, for the explainer."""

    query_text: str
    dimensions: int
    query_norm: float
    index_name: str
    index_size: int
    embed_ms: float
    search_ms: float


def chunk_embedding_text(chunk: Chunk, include_heading_path: bool) -> str:
    """The exact text that gets embedded for a chunk, optionally prefixed by its headings."""
    if include_heading_path and chunk.heading_path:
        return " > ".join(chunk.heading_path) + "\n\n" + chunk.text
    return chunk.text


class DenseRetriever:
    """Embed the query, then ask a vector index for the nearest chunks."""

    def __init__(
        self, chunks: list[Chunk], vectors: Matrix, index: VectorIndex, embedder: Embedder
    ) -> None:
        self.chunks = chunks
        self.vectors = vectors
        self.index = index
        self.embedder = embedder

    def retrieve(
        self, query: str, k: int, allowed: set[int] | None = None, as_document: bool = False
    ) -> tuple[list[ScoredChunk], DenseTrace]:
        """Embed the query and search. ``as_document`` embeds it like a passage (used by HyDE)."""
        started = time.perf_counter()
        embed = self.embedder.embed if as_document else self.embedder.embed_queries
        query_vector = embed([query])[0]
        embedded = time.perf_counter()
        hits = self.index.search(query_vector, k, allowed)
        finished = time.perf_counter()
        results = [
            ScoredChunk(chunk=self.chunks[position], score=score, rank=rank)
            for rank, (position, score) in enumerate(hits, start=1)
        ]
        trace = DenseTrace(
            query_text=query,
            dimensions=int(query_vector.shape[0]),
            query_norm=float(np.linalg.norm(query_vector)),
            index_name=self.index.name,
            index_size=self.index.size,
            embed_ms=(embedded - started) * 1000,
            search_ms=(finished - embedded) * 1000,
        )
        return results, trace

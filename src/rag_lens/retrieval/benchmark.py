import re
import statistics
import time
from collections.abc import Callable

import numpy as np
from pydantic import BaseModel

from rag_lens.chunking.models import Chunk
from rag_lens.embeddings.base import Matrix, normalize_rows
from rag_lens.retrieval.vector import NumpyIndex, VectorIndex

FIRST_SENTENCE = re.compile(r"[^.!?\n]{20,}[.!?]")


class IndexBenchmark(BaseModel):
    """Speed and agreement of one vector index against exact brute-force search."""

    dataset: str
    backend: str
    vectors: int
    dimensions: int
    queries: int
    k: int
    build_ms: float
    median_query_ms: float
    p95_query_ms: float
    recall_vs_exact: float


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(fraction * (len(ordered) - 1)))]


def benchmark_index(
    dataset: str,
    label: str,
    build: Callable[[Matrix], VectorIndex],
    vectors: Matrix,
    queries: Matrix,
    k: int,
) -> IndexBenchmark:
    """Build one index, time every query, and compare its top-k with exact search."""
    exact = NumpyIndex(vectors)
    truth = [{position for position, _ in exact.search(query, k)} for query in queries]
    started = time.perf_counter()
    index = build(vectors)
    build_ms = (time.perf_counter() - started) * 1000
    index.search(queries[0], k)
    durations: list[float] = []
    recalls: list[float] = []
    for query, expected in zip(queries, truth, strict=True):
        started = time.perf_counter()
        hits = index.search(query, k)
        durations.append((time.perf_counter() - started) * 1000)
        recalls.append(len({position for position, _ in hits} & expected) / len(expected))
    return IndexBenchmark(
        dataset=dataset,
        backend=label,
        vectors=int(vectors.shape[0]),
        dimensions=int(vectors.shape[1]),
        queries=int(queries.shape[0]),
        k=k,
        build_ms=round(build_ms, 2),
        median_query_ms=round(statistics.median(durations), 4),
        p95_query_ms=round(percentile(durations, 0.95), 4),
        recall_vs_exact=round(statistics.fmean(recalls), 4),
    )


def index_variants() -> dict[str, Callable[[Matrix], VectorIndex]]:
    """The index configurations compared by the benchmark, by label."""
    from rag_lens.retrieval.lance_index import LanceIndex

    return {
        "numpy": NumpyIndex,
        "lancedb-flat": lambda vectors: LanceIndex(vectors, "flat"),
        "lancedb-hnsw": lambda vectors: LanceIndex(vectors, "hnsw"),
        "lancedb-hnsw-refine10": lambda vectors: LanceIndex(vectors, "hnsw", refine_factor=10),
    }


def synthetic_vectors(count: int, dimensions: int, seed: int) -> Matrix:
    """Random unit vectors. They have no cluster structure, unlike real embeddings."""
    generator = np.random.default_rng(seed)
    return normalize_rows(generator.standard_normal((count, dimensions)).astype(np.float32))


def probe_queries(chunks: list[Chunk], count: int, seed: int) -> list[tuple[int, str]]:
    """Pick chunks at random and use one of their sentences as a query: (chunk position, text).

    These are sanity probes for speed and agreement, not an evaluation of retrieval quality.
    """
    candidates = [
        (position, match.group().strip())
        for position, chunk in enumerate(chunks)
        if (match := FIRST_SENTENCE.search(chunk.text))
    ]
    chosen = np.random.default_rng(seed).choice(
        len(candidates), size=min(count, len(candidates)), replace=False
    )
    return [candidates[int(position)] for position in chosen]

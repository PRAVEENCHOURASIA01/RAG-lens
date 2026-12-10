import time
from collections.abc import Callable

from pydantic import Field

from rag_lens.chunking.models import Chunk
from rag_lens.config import RetrievalSettings
from rag_lens.retrieval.bm25 import BM25Index
from rag_lens.retrieval.dense import DenseRetriever, DenseTrace
from rag_lens.retrieval.filters import allowed_positions
from rag_lens.retrieval.fusion import reciprocal_rank_fusion
from rag_lens.retrieval.models import ScoredChunk
from rag_lens.retrieval.rerank import PairScorer, RankChange, rerank
from rag_lens.retrieval.vector import Hits
from rag_lens.schema import StrictModel


class StageResult(StrictModel):
    """The ranked output of one pipeline stage and how long it took."""

    name: str
    results: list[ScoredChunk]
    milliseconds: float
    fused_ranks: dict[str, dict[str, int]] = Field(default_factory=dict)


class RetrievalTrace(StrictModel):
    """Everything that happened between the query and the final chunks."""

    query: str
    retriever: str
    query_terms: list[str]
    allowed_chunks: int | None
    dense: DenseTrace | None
    stages: list[StageResult]
    rank_changes: list[RankChange]
    total_milliseconds: float

    def stage(self, name: str) -> StageResult | None:
        return next((stage for stage in self.stages if stage.name == name), None)


def to_scored(chunks: list[Chunk], hits: Hits) -> list[ScoredChunk]:
    return [
        ScoredChunk(chunk=chunks[position], score=score, rank=rank)
        for rank, (position, score) in enumerate(hits, start=1)
    ]


def timed(function: Callable[[], list[ScoredChunk]]) -> tuple[list[ScoredChunk], float]:
    started = time.perf_counter()
    results = function()
    return results, (time.perf_counter() - started) * 1000


class RetrievalPipeline:
    """Dense and/or BM25 retrieval, optional Reciprocal Rank Fusion, optional reranking."""

    def __init__(
        self,
        settings: RetrievalSettings,
        chunks: list[Chunk],
        dense: DenseRetriever | None,
        bm25: BM25Index | None,
        reranker: PairScorer | None = None,
        rerank_top_n: int = 20,
    ) -> None:
        self.settings = settings
        self.chunks = chunks
        self.dense = dense
        self.bm25 = bm25
        self.reranker = reranker
        self.rerank_top_n = rerank_top_n
        self.positions = {chunk.chunk_id: position for position, chunk in enumerate(chunks)}

    def retrieve(self, query: str) -> tuple[list[ScoredChunk], RetrievalTrace]:
        started = time.perf_counter()
        allowed = allowed_positions(self.chunks, self.settings.allowed_source_prefixes)
        stages: list[StageResult] = []
        dense_trace = self._run_dense(query, allowed, stages)
        self._run_bm25(query, allowed, stages)
        candidates = self._combine(stages)
        final, changes = self._run_rerank(query, candidates, stages)
        trace = RetrievalTrace(
            query=query,
            retriever=self.settings.retriever,
            query_terms=self.bm25.analyzer.analyze(query) if self.bm25 else [],
            allowed_chunks=None if allowed is None else len(allowed),
            dense=dense_trace,
            stages=stages,
            rank_changes=changes,
            total_milliseconds=(time.perf_counter() - started) * 1000,
        )
        return final, trace

    def _run_dense(
        self, query: str, allowed: set[int] | None, stages: list[StageResult]
    ) -> DenseTrace | None:
        if self.settings.retriever not in {"dense", "hybrid"}:
            return None
        if self.dense is None:
            raise ValueError("Dense retrieval was requested but no dense retriever was built.")
        results, trace = self.dense.retrieve(query, self.settings.candidates_per_retriever, allowed)
        stages.append(
            StageResult(
                name="dense", results=results, milliseconds=trace.embed_ms + trace.search_ms
            )
        )
        return trace

    def _run_bm25(self, query: str, allowed: set[int] | None, stages: list[StageResult]) -> None:
        if self.settings.retriever not in {"bm25", "hybrid"}:
            return
        bm25 = self.bm25
        if bm25 is None:
            raise ValueError("BM25 retrieval was requested but no BM25 index was built.")
        results, milliseconds = timed(
            lambda: to_scored(
                self.chunks, bm25.search(query, self.settings.candidates_per_retriever, allowed)
            )
        )
        stages.append(StageResult(name="bm25", results=results, milliseconds=milliseconds))

    def _combine(self, stages: list[StageResult]) -> list[ScoredChunk]:
        if len(stages) == 1:
            return stages[0].results
        started = time.perf_counter()
        rankings = {
            stage.name: [self.positions[r.chunk.chunk_id] for r in stage.results]
            for stage in stages
        }
        fused = reciprocal_rank_fusion(rankings, k=self.settings.rrf_k)
        results = [
            ScoredChunk(chunk=self.chunks[hit.position], score=hit.score, rank=rank)
            for rank, hit in enumerate(fused, start=1)
        ]
        stages.append(
            StageResult(
                name="fusion",
                results=results,
                milliseconds=(time.perf_counter() - started) * 1000,
                fused_ranks={self.chunks[hit.position].chunk_id: hit.ranks for hit in fused},
            )
        )
        return results

    def _run_rerank(
        self, query: str, candidates: list[ScoredChunk], stages: list[StageResult]
    ) -> tuple[list[ScoredChunk], list[RankChange]]:
        top_k = self.settings.top_k
        if self.reranker is None:
            return candidates[:top_k], []
        reranker = self.reranker
        started = time.perf_counter()
        reranked, changes = rerank(query, candidates[: self.rerank_top_n], reranker, top_k)
        stages.append(
            StageResult(
                name="rerank", results=reranked, milliseconds=(time.perf_counter() - started) * 1000
            )
        )
        return reranked, changes

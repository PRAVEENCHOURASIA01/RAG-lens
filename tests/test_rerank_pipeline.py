from collections.abc import Sequence

import numpy as np

from fakes import TopicEmbedder
from helpers import make_document
from rag_lens.chunking.fixed import FixedSizeChunker
from rag_lens.chunking.models import Chunk
from rag_lens.chunking.tokens import RegexTokenizer
from rag_lens.config import RetrievalSettings
from rag_lens.retrieval.analyzer import Analyzer
from rag_lens.retrieval.bm25 import BM25Index
from rag_lens.retrieval.dense import DenseRetriever
from rag_lens.retrieval.filters import allowed_positions
from rag_lens.retrieval.lance_index import LanceIndex
from rag_lens.retrieval.models import ScoredChunk
from rag_lens.retrieval.pipeline import RetrievalPipeline
from rag_lens.retrieval.rerank import rerank
from rag_lens.retrieval.vector import NumpyIndex

TEXT = "dogs bark loudly here. cats purr softly here. birds sing at dawn. cat food is fish."


class LengthScorer:
    """Prefers longer texts, so its order is easy to predict by hand."""

    name = "length"

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        return [float(len(text)) for text in texts]


def corpus() -> list[Chunk]:
    first = FixedSizeChunker(size=5, overlap=0, tokenizer=RegexTokenizer()).chunk(
        make_document(TEXT)
    )
    second = FixedSizeChunker(size=50, overlap=0, tokenizer=RegexTokenizer()).chunk(
        make_document("a secret cat plan", doc_id="private/notes.md")
    )
    return first + second


def build(
    retriever: str, reranker: LengthScorer | None = None, prefixes: tuple[str, ...] = ()
) -> RetrievalPipeline:
    chunks = corpus()
    embedder = TopicEmbedder()
    vectors = embedder.embed([chunk.text for chunk in chunks])
    settings = RetrievalSettings.model_validate(
        {
            "retriever": retriever,
            "top_k": 3,
            "candidates_per_retriever": 4,
            "allowed_source_prefixes": prefixes,
        }
    )
    return RetrievalPipeline(
        settings,
        chunks,
        DenseRetriever(chunks, vectors, NumpyIndex(vectors), embedder),
        BM25Index([chunk.text for chunk in chunks], Analyzer()),
        reranker=reranker,
    )


def test_rerank_records_every_rank_change() -> None:
    chunks = corpus()
    candidates = [
        ScoredChunk(chunk=chunk, score=0.0, rank=i) for i, chunk in enumerate(chunks[:3], 1)
    ]
    lengths = [len(chunk.text) for chunk in chunks[:3]]
    reranked, changes = rerank("q", candidates, LengthScorer(), top_k=2)
    expected_order = sorted(range(3), key=lambda i: (-lengths[i], i))
    assert [r.chunk.chunk_id for r in reranked] == [chunks[i].chunk_id for i in expected_order[:2]]
    assert [(c.before, c.after) for c in changes] == [
        (i + 1, n + 1) for n, i in enumerate(expected_order)
    ]


def test_hybrid_pipeline_traces_every_stage() -> None:
    results, trace = build("hybrid", reranker=LengthScorer()).retrieve("cat")
    assert [stage.name for stage in trace.stages] == ["dense", "bm25", "fusion", "rerank"]
    assert len(results) == 3
    assert trace.query_terms == ["cat"]
    assert trace.dense is not None
    fusion = trace.stage("fusion")
    assert fusion is not None
    assert all(fusion.fused_ranks[r.chunk.chunk_id] for r in fusion.results)
    assert [change.after for change in trace.rank_changes][:3] == [1, 2, 3]


def test_single_retrievers_skip_fusion() -> None:
    _, dense_trace = build("dense").retrieve("cat")
    _, bm25_trace = build("bm25").retrieve("cat")
    assert [stage.name for stage in dense_trace.stages] == ["dense"]
    assert [stage.name for stage in bm25_trace.stages] == ["bm25"]


def test_source_filter_keeps_private_documents_out_of_every_stage() -> None:
    results, trace = build("hybrid", prefixes=("doc.md",)).retrieve("secret cat plan")
    assert trace.allowed_chunks == len(corpus()) - 1
    for stage in trace.stages:
        assert all(r.chunk.doc_id == "doc.md" for r in stage.results)
    assert all(r.chunk.doc_id == "doc.md" for r in results)


def test_allowed_positions_and_lancedb_prefilter() -> None:
    chunks = corpus()
    allowed = allowed_positions(chunks, ("private/",))
    assert allowed == {len(chunks) - 1}
    assert allowed_positions(chunks, ()) is None
    vectors = np.random.default_rng(0).standard_normal((len(chunks), 4)).astype(np.float32)
    assert [p for p, _ in LanceIndex(vectors).search(vectors[0], 3, allowed)] == [len(chunks) - 1]
    assert [p for p, _ in NumpyIndex(vectors).search(vectors[0], 3, allowed)] == [len(chunks) - 1]

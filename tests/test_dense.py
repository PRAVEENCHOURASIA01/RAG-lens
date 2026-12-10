import pytest

from fakes import TopicEmbedder
from helpers import make_document
from rag_lens.chunking.fixed import FixedSizeChunker
from rag_lens.chunking.tokens import RegexTokenizer
from rag_lens.retrieval.benchmark import benchmark_index, probe_queries, synthetic_vectors
from rag_lens.retrieval.dense import DenseRetriever, chunk_embedding_text
from rag_lens.retrieval.vector import NumpyIndex


def test_dense_retriever_ranks_and_traces() -> None:
    document = make_document("dogs bark loudly here. cats purr softly here. birds sing at dawn.")
    chunks = FixedSizeChunker(size=5, overlap=0, tokenizer=RegexTokenizer()).chunk(document)
    embedder = TopicEmbedder()
    vectors = embedder.embed([chunk.text for chunk in chunks])
    retriever = DenseRetriever(chunks, vectors, NumpyIndex(vectors), embedder)
    results, trace = retriever.retrieve("where is the cat", k=2)
    assert results[0].chunk.text.startswith("cats")
    assert [result.rank for result in results] == [1, 2]
    assert trace.dimensions == 2
    assert trace.query_norm == pytest.approx(1.0)
    assert trace.index_size == len(chunks)


def test_heading_path_prefix_is_optional() -> None:
    document = make_document("# Setup\n## Install\nrun uv sync")
    chunk = FixedSizeChunker(size=50, overlap=0, tokenizer=RegexTokenizer()).chunk(document)[0]
    assert chunk_embedding_text(chunk, include_heading_path=False) == chunk.text
    assert chunk_embedding_text(chunk, include_heading_path=True).startswith("Setup\n\n")


def test_exact_index_has_perfect_recall_against_itself() -> None:
    data = synthetic_vectors(200, 16, seed=3)
    queries = synthetic_vectors(10, 16, seed=4)
    row = benchmark_index("synthetic", "numpy", NumpyIndex, data, queries, k=5)
    assert row.recall_vs_exact == 1.0
    assert row.vectors == 200


def test_probe_queries_are_deterministic() -> None:
    document = make_document(
        "This is the first full sentence here. Another sentence follows it now."
    )
    chunks = FixedSizeChunker(size=6, overlap=0, tokenizer=RegexTokenizer()).chunk(document)
    assert probe_queries(chunks, 5, seed=1) == probe_queries(chunks, 5, seed=1)

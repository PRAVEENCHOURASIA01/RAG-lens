import numpy as np
import pytest

from rag_lens.config import EmbeddingSettings, RerankSettings
from rag_lens.embeddings.sentence_transformer import (
    ModelNotAvailableError,
    SentenceTransformerEmbedder,
)
from rag_lens.retrieval.rerank import CrossEncoderReranker, RerankerNotAvailableError

pytestmark = pytest.mark.model


@pytest.fixture(scope="module")
def embedder() -> SentenceTransformerEmbedder:
    try:
        return SentenceTransformerEmbedder(EmbeddingSettings())
    except ModelNotAvailableError:
        pytest.skip("Embedding model not downloaded; run: uv run rag-lens download-models")


def test_vectors_are_unit_length_and_deterministic(embedder: SentenceTransformerEmbedder) -> None:
    first = embedder.embed(["RAG retrieves chunks.", "Cats purr."])
    second = embedder.embed(["RAG retrieves chunks.", "Cats purr."])
    assert first.shape == (2, 384)
    assert np.linalg.norm(first, axis=1) == pytest.approx([1.0, 1.0], abs=1e-5)
    assert np.array_equal(first, second)


def test_related_text_scores_higher(embedder: SentenceTransformerEmbedder) -> None:
    documents = embedder.embed(["The server blocks reading .env files.", "Bananas are yellow."])
    query = embedder.embed_queries(["Which secret files are protected?"])[0]
    scores = documents @ query
    assert scores[0] > scores[1]


def test_model_tokenizer_offsets_point_into_the_text(embedder: SentenceTransformerEmbedder) -> None:
    text = "Use read_project_file now."
    tokens = embedder.tokenizer().tokenize(text)
    assert all(text[token.start : token.end] == token.text for token in tokens)
    assert len(tokens) > len(text.split())


@pytest.fixture(scope="module")
def reranker() -> CrossEncoderReranker:
    try:
        return CrossEncoderReranker(RerankSettings())
    except RerankerNotAvailableError:
        pytest.skip("Reranker not downloaded; run: uv run rag-lens download-models")


def test_cross_encoder_prefers_the_answering_passage(reranker: CrossEncoderReranker) -> None:
    scores = reranker.score(
        "Which files are blocked?",
        ["Bananas are yellow.", "The server blocks .env and *.key files."],
    )
    assert scores[1] > scores[0]
    assert reranker.score("q", []) == []

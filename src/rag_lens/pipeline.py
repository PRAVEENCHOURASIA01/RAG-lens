import time
from dataclasses import dataclass, field

import numpy as np

from rag_lens.chunking.factory import build_chunker
from rag_lens.chunking.models import Chunk
from rag_lens.chunking.tokens import RegexTokenizer, Tokenizer
from rag_lens.config import Settings
from rag_lens.embeddings.base import Matrix
from rag_lens.embeddings.cache import CachedEmbedder, EmbeddingCache
from rag_lens.embeddings.sentence_transformer import SentenceTransformerEmbedder
from rag_lens.generation.answerer import Answerer, ExtractiveAnswerer, LlmAnswerer
from rag_lens.generation.extractive import ExtractiveGenerator
from rag_lens.generation.ollama import OllamaGenerator
from rag_lens.ingest.models import Document
from rag_lens.ingest.store import DocumentStore
from rag_lens.query.transform import QueryTransformer
from rag_lens.rag import RagPipeline
from rag_lens.retrieval.analyzer import Analyzer, AnalyzerSettings
from rag_lens.retrieval.bm25 import BM25Index
from rag_lens.retrieval.dense import DenseRetriever, chunk_embedding_text
from rag_lens.retrieval.factory import build_vector_index
from rag_lens.retrieval.pipeline import RetrievalPipeline
from rag_lens.retrieval.rerank import CrossEncoderReranker


@dataclass
class EmbeddingModel:
    """The loaded model plus its disk-cached wrapper."""

    model: SentenceTransformerEmbedder
    cached: CachedEmbedder
    load_seconds: float


@dataclass
class IndexedCorpus:
    """Documents, their chunks and one vector per chunk, in the same order."""

    documents: list[Document]
    chunks: list[Chunk]
    vectors: Matrix
    signature: str
    timings: dict[str, float] = field(default_factory=dict)


def load_embedding_model(settings: Settings) -> EmbeddingModel:
    started = time.perf_counter()
    model = SentenceTransformerEmbedder(settings.embedding)
    cache = EmbeddingCache(settings.cache_dir / "embeddings.sqlite")
    return EmbeddingModel(model, CachedEmbedder(model, cache), time.perf_counter() - started)


def chunking_tokenizer(settings: Settings, model: EmbeddingModel | None) -> Tokenizer:
    if settings.chunking.tokenizer == "regex":
        return RegexTokenizer()
    if model is None:
        raise ValueError("The embedding-model tokenizer needs a loaded embedding model.")
    return model.model.tokenizer()


def chunk_documents(
    settings: Settings, documents: list[Document], model: EmbeddingModel | None
) -> tuple[list[Chunk], str]:
    chunker = build_chunker(
        settings.chunking,
        tokenizer=chunking_tokenizer(settings, model),
        embedder=model.cached if model else None,
    )
    chunks = [chunk for document in documents for chunk in chunker.chunk(document)]
    return chunks, chunker.signature


def build_indexed_corpus(settings: Settings, model: EmbeddingModel | None) -> IndexedCorpus:
    """Ingest, chunk and embed the corpus; unchanged files and texts come from the caches.

    With no model, chunks are built but not embedded, which is enough for BM25 alone.
    """
    timings: dict[str, float] = {}
    started = time.perf_counter()
    store = DocumentStore(settings.cache_dir)
    store.ingest(settings.corpus)
    documents = store.load_all()
    timings["ingest_s"] = time.perf_counter() - started
    started = time.perf_counter()
    chunks, signature = chunk_documents(settings, documents, model)
    timings["chunk_s"] = time.perf_counter() - started
    if model is None:
        return IndexedCorpus(
            documents, chunks, np.zeros((len(chunks), 0), np.float32), signature, timings
        )
    started = time.perf_counter()
    include_headings = settings.embedding.include_heading_path
    vectors = model.cached.embed([chunk_embedding_text(c, include_headings) for c in chunks])
    timings["embed_s"] = time.perf_counter() - started
    return IndexedCorpus(documents, chunks, vectors, signature, timings)


def count_truncated(texts: list[str], model: EmbeddingModel) -> int:
    """How many texts are longer than the model can read; their ends are silently dropped."""
    tokenizer = model.model.tokenizer()
    limit = model.model.max_tokens - 2
    return sum(1 for text in texts if len(tokenizer.tokenize(text)) > limit)


def build_dense_retriever(
    settings: Settings, corpus: IndexedCorpus, model: EmbeddingModel
) -> DenseRetriever:
    index = build_vector_index(settings.retrieval.vector_backend, corpus.vectors)
    return DenseRetriever(corpus.chunks, corpus.vectors, index, model.cached)


def build_analyzer(settings: Settings) -> Analyzer:
    retrieval = settings.retrieval
    return Analyzer(
        AnalyzerSettings(
            split_identifiers=retrieval.bm25_split_identifiers,
            remove_stopwords=retrieval.bm25_remove_stopwords,
            stem_plurals=retrieval.bm25_stem_plurals,
        )
    )


def build_bm25(settings: Settings, chunks: list[Chunk]) -> BM25Index:
    retrieval = settings.retrieval
    analyzer = build_analyzer(settings)
    include = settings.embedding.include_heading_path
    texts = [chunk_embedding_text(chunk, include) for chunk in chunks]
    return BM25Index(texts, analyzer, k1=retrieval.bm25_k1, b=retrieval.bm25_b)


def build_retrieval_pipeline(
    settings: Settings,
    corpus: IndexedCorpus,
    model: EmbeddingModel | None,
    reranker: CrossEncoderReranker | None = None,
) -> RetrievalPipeline:
    """Assemble the retrievers the settings ask for over an indexed corpus."""
    retriever = settings.retrieval.retriever
    started = time.perf_counter()
    bm25 = build_bm25(settings, corpus.chunks) if retriever in {"bm25", "hybrid"} else None
    corpus.timings["bm25_index_s"] = time.perf_counter() - started
    dense = None
    if retriever != "bm25":
        if model is None:
            raise ValueError(f"The {retriever} retriever needs the embedding model.")
        dense = build_dense_retriever(settings, corpus, model)
    return RetrievalPipeline(
        settings.retrieval,
        corpus.chunks,
        dense,
        bm25,
        reranker=reranker if settings.rerank.enabled else None,
        rerank_top_n=settings.rerank.top_n,
    )


def build_answerer(settings: Settings, analyzer: Analyzer) -> Answerer:
    generation = settings.generation
    if generation.provider == "ollama":
        return LlmAnswerer(OllamaGenerator(generation, settings.seed))
    return ExtractiveAnswerer(
        ExtractiveGenerator(
            analyzer, generation.extractive_max_sentences, generation.extractive_min_coverage
        )
    )


def build_rag_pipeline(
    settings: Settings,
    corpus: IndexedCorpus,
    model: EmbeddingModel | None,
    reranker: CrossEncoderReranker | None = None,
) -> RagPipeline:
    """Retrieval, context building, the chosen answerer and optional query transforms."""
    analyzer = build_analyzer(settings)
    needs_llm = settings.retrieval.multi_query or settings.retrieval.hyde
    transformer = (
        QueryTransformer(OllamaGenerator(settings.generation, settings.seed)) if needs_llm else None
    )
    return RagPipeline(
        settings,
        build_retrieval_pipeline(settings, corpus, model, reranker),
        build_answerer(settings, analyzer),
        RegexTokenizer(),
        analyzer,
        transformer,
    )

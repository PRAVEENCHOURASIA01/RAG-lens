import time
from dataclasses import dataclass, field

from rag_lens.chunking.factory import build_chunker
from rag_lens.chunking.models import Chunk
from rag_lens.chunking.tokens import RegexTokenizer, Tokenizer
from rag_lens.config import Settings
from rag_lens.embeddings.base import Matrix
from rag_lens.embeddings.cache import CachedEmbedder, EmbeddingCache
from rag_lens.embeddings.sentence_transformer import SentenceTransformerEmbedder
from rag_lens.ingest.models import Document
from rag_lens.ingest.store import DocumentStore
from rag_lens.retrieval.dense import DenseRetriever, chunk_embedding_text
from rag_lens.retrieval.factory import build_vector_index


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


def build_indexed_corpus(settings: Settings, model: EmbeddingModel) -> IndexedCorpus:
    """Ingest, chunk and embed the corpus; unchanged files and texts come from the caches."""
    timings: dict[str, float] = {}
    started = time.perf_counter()
    store = DocumentStore(settings.cache_dir)
    store.ingest(settings.corpus)
    documents = store.load_all()
    timings["ingest_s"] = time.perf_counter() - started
    started = time.perf_counter()
    chunks, signature = chunk_documents(settings, documents, model)
    timings["chunk_s"] = time.perf_counter() - started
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

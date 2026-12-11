from collections import OrderedDict
from typing import Any, Protocol

import numpy as np

from rag_lens.chunking.models import Chunk
from rag_lens.config import Settings
from rag_lens.embeddings.base import Matrix
from rag_lens.evaluation.experiments import apply_overrides
from rag_lens.evaluation.session import ModelCache
from rag_lens.ingest.models import Document
from rag_lens.ingest.store import DocumentStore
from rag_lens.pipeline import (
    EmbeddingModel,
    IndexedCorpus,
    build_indexed_corpus,
    build_rag_pipeline,
    chunk_documents,
)
from rag_lens.rag import RagPipeline

Overrides = dict[str, dict[str, Any]]

EDITABLE: dict[str, frozenset[str]] = {
    "chunking": frozenset({"strategy", "tokenizer", "chunk_size_tokens", "overlap_tokens"}),
    "embedding": frozenset({"include_heading_path"}),
    "retrieval": frozenset(
        {
            "retriever",
            "top_k",
            "candidates_per_retriever",
            "rrf_k",
            "bm25_split_identifiers",
            "bm25_remove_stopwords",
            "bm25_stem_plurals",
            "allowed_source_prefixes",
            "multi_query",
            "hyde",
        }
    ),
    "rerank": frozenset({"enabled", "top_n"}),
    "generation": frozenset(
        {
            "provider",
            "context_token_budget",
            "context_order",
            "injection_defense",
            "extractive_min_coverage",
            "extractive_max_sentences",
        }
    ),
}


def check_overrides(overrides: Overrides) -> None:
    """Reject any setting the browser may not change, such as paths or the Ollama URL."""
    for section, values in overrides.items():
        allowed = EDITABLE.get(section)
        if allowed is None:
            raise ValueError(f"settings section {section!r} cannot be changed from the UI")
        unknown = sorted(set(values) - allowed)
        if unknown:
            raise ValueError(f"{section}.{unknown[0]} cannot be changed from the UI")


def merge_overrides(*layers: Overrides) -> Overrides:
    """Combine override layers section by section; later layers win."""
    merged: Overrides = {}
    for layer in layers:
        for section, values in layer.items():
            merged[section] = merged.get(section, {}) | values
    return merged


def resolve_settings(base: Settings, overrides: Overrides) -> Settings:
    check_overrides(overrides)
    return apply_overrides(base, overrides)


def dense_settings(settings: Settings) -> Settings:
    """The same settings with a dense retriever, so the embedding model is loaded."""
    return apply_overrides(settings, {"retrieval": {"retriever": "dense"}})


class Bench(Protocol):
    """What the web app needs from the pipeline; tests supply a small fake."""

    base: Settings

    def documents(self) -> list[Document]: ...

    def chunk_document(self, settings: Settings, doc_id: str) -> tuple[Document, list[Chunk]]: ...

    def rag(self, settings: Settings) -> RagPipeline: ...

    def embedded_chunks(self, settings: Settings) -> tuple[list[Chunk], Matrix]: ...

    def embed_query(self, settings: Settings, question: str) -> Matrix: ...


class Workbench:
    """Builds and caches the real pipeline for each settings combination the UI asks for.

    Models are loaded once through a shared ``ModelCache``. Corpora and pipelines are kept in
    small least-recently-used caches, because each one holds every chunk and vector.
    """

    def __init__(self, base: Settings, cache_size: int = 6) -> None:
        self.base = base
        self.models = ModelCache()
        self.cache_size = cache_size
        self._documents: list[Document] | None = None
        self._corpora: OrderedDict[str, IndexedCorpus] = OrderedDict()
        self._pipelines: OrderedDict[str, RagPipeline] = OrderedDict()

    def documents(self) -> list[Document]:
        if self._documents is None:
            store = DocumentStore(self.base.cache_dir)
            store.ingest(self.base.corpus)
            self._documents = store.load_all()
        return self._documents

    def _model(self, settings: Settings) -> EmbeddingModel | None:
        return self.models.embedding(settings)

    def chunk_document(self, settings: Settings, doc_id: str) -> tuple[Document, list[Chunk]]:
        document = next((d for d in self.documents() if d.doc_id == doc_id), None)
        if document is None:
            raise KeyError(doc_id)
        chunks, _ = chunk_documents(settings, [document], self._model(settings))
        return document, chunks

    def _corpus(self, settings: Settings) -> IndexedCorpus:
        model = self._model(settings)
        key = "|".join(
            [
                settings.chunking.model_dump_json(),
                settings.embedding.model_dump_json(),
                str(model is not None),
            ]
        )
        if key not in self._corpora:
            self._corpora[key] = build_indexed_corpus(settings, model)
            if len(self._corpora) > self.cache_size:
                self._corpora.popitem(last=False)
        self._corpora.move_to_end(key)
        return self._corpora[key]

    def rag(self, settings: Settings) -> RagPipeline:
        key = settings.model_dump_json()
        if key not in self._pipelines:
            corpus = self._corpus(settings)
            self._pipelines[key] = build_rag_pipeline(
                settings, corpus, self._model(settings), self.models.reranker(settings)
            )
            if len(self._pipelines) > self.cache_size:
                self._pipelines.popitem(last=False)
        self._pipelines.move_to_end(key)
        return self._pipelines[key]

    def embedded_chunks(self, settings: Settings) -> tuple[list[Chunk], Matrix]:
        corpus = self._corpus(dense_settings(settings))
        return corpus.chunks, corpus.vectors

    def embed_query(self, settings: Settings, question: str) -> Matrix:
        model = self._model(dense_settings(settings))
        if model is None:
            raise ValueError("The embedding model is needed to place a query on the map.")
        vectors = model.cached.embed_queries([question])
        return np.asarray(vectors[0], dtype=np.float32)

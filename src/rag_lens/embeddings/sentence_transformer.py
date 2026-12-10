import os
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from rag_lens.chunking.tokens import Token
from rag_lens.config import EmbeddingSettings
from rag_lens.embeddings.base import Matrix

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


class ModelNotAvailableError(RuntimeError):
    """Raised when the model is not cached locally and downloading is not allowed."""


def load_model(settings: EmbeddingSettings) -> "SentenceTransformer":
    """Load a pinned model from the local cache, downloading only when explicitly allowed."""
    from sentence_transformers import SentenceTransformer

    try:
        return SentenceTransformer(
            settings.model_name,
            revision=settings.revision,
            device=settings.device,
            local_files_only=True,
        )
    except OSError as error:
        if not settings.allow_download:
            raise ModelNotAvailableError(
                f"{settings.model_name} is not downloaded. Run: uv run rag-lens download-models"
            ) from error
    return SentenceTransformer(
        settings.model_name, revision=settings.revision, device=settings.device
    )


class ModelTokenizer:
    """The embedding model's own sub-word tokenizer, exposing character offsets."""

    def __init__(self, model: "SentenceTransformer", model_name: str) -> None:
        self._tokenizer = model.tokenizer
        self.name = f"{model_name}-tokenizer"

    def tokenize(self, text: str) -> list[Token]:
        encoded = self._tokenizer(
            text, add_special_tokens=False, return_offsets_mapping=True, verbose=False
        )
        return [Token(text[start:end], start, end) for start, end in encoded["offset_mapping"]]


class SentenceTransformerEmbedder:
    """A local sentence-transformers model, pinned to one revision."""

    def __init__(self, settings: EmbeddingSettings) -> None:
        self.settings = settings
        self.model = load_model(settings)
        revision = (settings.revision or "latest")[:8]
        suffix = "" if settings.normalize else "-raw"
        self._name = f"{settings.model_name}@{revision}{suffix}"

    @property
    def name(self) -> str:
        return self._name

    @property
    def dimension(self) -> int:
        return int(self.model.get_sentence_embedding_dimension() or 0)

    @property
    def max_tokens(self) -> int:
        return int(self.model.max_seq_length or 0)

    def tokenizer(self) -> ModelTokenizer:
        return ModelTokenizer(self.model, self.settings.model_name)

    def _encode(self, texts: Sequence[str]) -> Matrix:
        vectors = self.model.encode(
            list(texts),
            batch_size=self.settings.batch_size,
            normalize_embeddings=self.settings.normalize,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32).reshape(len(texts), -1)

    def embed(self, texts: Sequence[str]) -> Matrix:
        return self._encode(texts)

    def embed_queries(self, texts: Sequence[str]) -> Matrix:
        return self._encode([self.settings.query_prefix + text for text in texts])

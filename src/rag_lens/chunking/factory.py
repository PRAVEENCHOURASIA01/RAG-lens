from rag_lens.chunking.fixed import FixedSizeChunker
from rag_lens.chunking.recursive import RecursiveChunker
from rag_lens.chunking.semantic import SemanticChunker
from rag_lens.chunking.sentence import SentenceChunker
from rag_lens.chunking.spans import Chunker
from rag_lens.chunking.tokens import RegexTokenizer, Tokenizer
from rag_lens.config import ChunkingSettings
from rag_lens.embeddings.base import Embedder


class EmbedderRequiredError(ValueError):
    """Raised when semantic chunking is requested without an embedding model."""


def build_chunker(
    settings: ChunkingSettings,
    tokenizer: Tokenizer | None = None,
    embedder: Embedder | None = None,
) -> Chunker:
    """Create the chunker named in the settings."""
    tokens = tokenizer or RegexTokenizer()
    size, overlap = settings.chunk_size_tokens, settings.overlap_tokens
    if settings.strategy == "fixed":
        return FixedSizeChunker(size, overlap, tokens)
    if settings.strategy == "recursive":
        return RecursiveChunker(size, tokens)
    if settings.strategy == "sentence":
        return SentenceChunker(size, overlap, tokens)
    if embedder is None:
        raise EmbedderRequiredError("Semantic chunking needs an embedding model.")
    return SemanticChunker(size, settings.semantic_breakpoint_percentile, tokens, embedder)

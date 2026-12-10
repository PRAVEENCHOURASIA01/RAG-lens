from rag_lens.chunking.models import Chunk
from rag_lens.schema import StrictModel


class ScoredChunk(StrictModel):
    """A chunk returned by a retriever, with its score and 1-based rank."""

    chunk: Chunk
    score: float
    rank: int

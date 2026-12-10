from statistics import mean, median

from pydantic import BaseModel

from rag_lens.chunking.models import Chunk


class ChunkStats(BaseModel):
    """Summary of one chunking run over a set of documents."""

    signature: str
    documents: int
    chunks: int
    min_tokens: int
    median_tokens: float
    mean_tokens: float
    max_tokens: int
    total_tokens: int
    seconds: float


def summarize(signature: str, chunks: list[Chunk], documents: int, seconds: float) -> ChunkStats:
    counts = [chunk.token_count for chunk in chunks] or [0]
    return ChunkStats(
        signature=signature,
        documents=documents,
        chunks=len(chunks),
        min_tokens=min(counts),
        median_tokens=median(counts),
        mean_tokens=round(mean(counts), 1),
        max_tokens=max(counts),
        total_tokens=sum(counts),
        seconds=round(seconds, 3),
    )

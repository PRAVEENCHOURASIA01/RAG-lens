import re
from typing import Literal

from pydantic import Field

from rag_lens.chunking.models import Chunk
from rag_lens.chunking.tokens import Tokenizer
from rag_lens.config import ContextOrder, InjectionDefense
from rag_lens.context.injection import injection_signals
from rag_lens.retrieval.models import ScoredChunk
from rag_lens.schema import StrictModel

WHITESPACE = re.compile(r"\s+")
DropReason = Literal["duplicate", "overlap", "budget", "injection"]


class ContextChunk(StrictModel):
    """A chunk placed in the context under a citation label such as ``C1``."""

    label: str
    chunk: Chunk
    retrieval_rank: int
    tokens: int
    flags: list[str] = Field(default_factory=list)


class DroppedChunk(StrictModel):
    chunk_id: str
    retrieval_rank: int
    reason: DropReason


class BuiltContext(StrictModel):
    """The chunks that fit, in prompt order, and why the others were left out."""

    chunks: list[ContextChunk]
    dropped: list[DroppedChunk]
    token_count: int
    budget: int
    order: ContextOrder

    def by_label(self) -> dict[str, ContextChunk]:
        return {item.label: item for item in self.chunks}


def overlap_ratio(chunk: Chunk, other: Chunk) -> float:
    """Share of ``chunk``'s characters that ``other`` also covers (same document only)."""
    if chunk.doc_id != other.doc_id:
        return 0.0
    shared = min(chunk.end, other.end) - max(chunk.start, other.start)
    return max(shared, 0) / max(chunk.end - chunk.start, 1)


def edges_order(items: list[ScoredChunk]) -> list[ScoredChunk]:
    """Best chunks at the start and the end, weakest in the middle: 1, 3, 5, ..., 6, 4, 2.

    Models tend to use information at the edges of a long context better than in the middle
    ("lost in the middle"); this order puts the strongest evidence where it is used best.
    """
    return items[0::2] + items[1::2][::-1]


def order_chunks(items: list[ScoredChunk], order: ContextOrder) -> list[ScoredChunk]:
    if order == "edges":
        return edges_order(items)
    if order == "document":
        return sorted(items, key=lambda item: (item.chunk.doc_id, item.chunk.start))
    return items


def build_context(
    results: list[ScoredChunk],
    tokenizer: Tokenizer,
    budget: int,
    order: ContextOrder = "rank",
    overlap_drop_ratio: float = 0.5,
    injection_defense: InjectionDefense = "none",
) -> BuiltContext:
    """Deduplicate, fit into the token budget in rank order, then order and label the chunks.

    Chunks are considered best first. A chunk is dropped if its text duplicates one already
    chosen, if more than ``overlap_drop_ratio`` of it is covered by a chosen chunk from the
    same document (overlapping windows), or if it does not fit in what is left of the budget.
    Smaller later chunks may still fit after a large one is skipped.

    ``injection_defense`` acts on chunks with instruction-like text: ``drop`` leaves them out,
    ``mark`` keeps them with their signals recorded so the prompt can label them.
    """
    chosen: list[tuple[ScoredChunk, int]] = []
    dropped: list[DroppedChunk] = []
    seen_texts: set[str] = set()
    used = 0
    flags: dict[str, list[str]] = {}
    for result in results:
        reason = _drop_reason(result, chosen, seen_texts, overlap_drop_ratio)
        signals = injection_signals(result.chunk.text) if injection_defense != "none" else []
        if reason is None and signals and injection_defense == "drop":
            reason = "injection"
        tokens = len(tokenizer.tokenize(result.chunk.text))
        if reason is None and used + tokens > budget:
            reason = "budget"
        if reason is not None:
            dropped.append(
                DroppedChunk(
                    chunk_id=result.chunk.chunk_id, retrieval_rank=result.rank, reason=reason
                )
            )
            continue
        chosen.append((result, tokens))
        flags[result.chunk.chunk_id] = signals
        seen_texts.add(WHITESPACE.sub(" ", result.chunk.text).strip())
        used += tokens
    tokens_by_id = {result.chunk.chunk_id: tokens for result, tokens in chosen}
    ordered = order_chunks([result for result, _ in chosen], order)
    return BuiltContext(
        chunks=[
            ContextChunk(
                label=f"C{position}",
                chunk=result.chunk,
                retrieval_rank=result.rank,
                tokens=tokens_by_id[result.chunk.chunk_id],
                flags=flags[result.chunk.chunk_id],
            )
            for position, result in enumerate(ordered, start=1)
        ],
        dropped=dropped,
        token_count=used,
        budget=budget,
        order=order,
    )


def _drop_reason(
    result: ScoredChunk,
    chosen: list[tuple[ScoredChunk, int]],
    seen_texts: set[str],
    overlap_drop_ratio: float,
) -> DropReason | None:
    if WHITESPACE.sub(" ", result.chunk.text).strip() in seen_texts:
        return "duplicate"
    if any(overlap_ratio(result.chunk, kept.chunk) > overlap_drop_ratio for kept, _ in chosen):
        return "overlap"
    return None

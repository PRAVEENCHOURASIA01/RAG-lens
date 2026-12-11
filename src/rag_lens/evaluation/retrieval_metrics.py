import math
from collections.abc import Sequence

from rag_lens.chunking.models import Chunk
from rag_lens.evaluation.dataset import EvidenceSpan


def coverage(chunk: Chunk, span: EvidenceSpan) -> float:
    """Fraction of the evidence span's characters that lie inside the chunk."""
    if chunk.doc_id != span.doc_id:
        return 0.0
    inside = min(chunk.end, span.end) - max(chunk.start, span.start)
    return max(inside, 0) / (span.end - span.start)


def is_relevant(chunk: Chunk, spans: Sequence[EvidenceSpan], min_coverage: float) -> bool:
    """A chunk is relevant when it holds at least ``min_coverage`` of some evidence span."""
    return any(coverage(chunk, span) >= min_coverage for span in spans)


def relevance_flags(
    ranked: Sequence[Chunk], spans: Sequence[EvidenceSpan], min_coverage: float
) -> list[bool]:
    return [is_relevant(chunk, spans, min_coverage) for chunk in ranked]


def hit_at_k(flags: Sequence[bool], k: int) -> float:
    """1 if any of the first k results is relevant, else 0."""
    return 1.0 if any(flags[:k]) else 0.0


def precision_at_k(flags: Sequence[bool], k: int) -> float:
    """Relevant results among the first k, divided by k (missing results count as misses)."""
    return sum(flags[:k]) / k


def reciprocal_rank(flags: Sequence[bool]) -> float:
    """1 / rank of the first relevant result, or 0 when none is relevant."""
    for rank, flag in enumerate(flags, start=1):
        if flag:
            return 1.0 / rank
    return 0.0


def dcg(gains: Sequence[float]) -> float:
    return sum(gain / math.log2(rank + 1) for rank, gain in enumerate(gains, start=1))


def ndcg_at_k(flags: Sequence[bool], k: int, relevant_in_corpus: int) -> float:
    """Binary-relevance nDCG@k; the ideal ranking puts every relevant corpus chunk first."""
    ideal = dcg([1.0] * min(k, relevant_in_corpus))
    if ideal == 0:
        return 0.0
    return dcg([1.0 if flag else 0.0 for flag in flags[:k]]) / ideal


def evidence_recall_at_k(
    ranked: Sequence[Chunk], spans: Sequence[EvidenceSpan], k: int, min_coverage: float
) -> float:
    """Fraction of evidence pieces found in the first k results.

    A piece is found when one of the first k chunks holds ``min_coverage`` of any of its
    locations.
    """
    pieces = {span.piece for span in spans}
    if not pieces:
        return 0.0
    found = {
        span.piece
        for span in spans
        if any(coverage(chunk, span) >= min_coverage for chunk in ranked[:k])
    }
    return len(found) / len(pieces)

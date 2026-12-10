from helpers import make_document
from rag_lens.chunking.models import Chunk
from rag_lens.chunking.tokens import RegexTokenizer
from rag_lens.context.builder import build_context, edges_order, overlap_ratio
from rag_lens.retrieval.models import ScoredChunk

DOCUMENT = make_document("alpha beta gamma delta epsilon zeta eta theta iota kappa")


def chunk(start: int, end: int, doc_id: str = "doc.md", text: str | None = None) -> Chunk:
    return Chunk(
        chunk_id=f"{doc_id}:{start}-{end}:{text}",
        doc_id=doc_id,
        strategy="test",
        index=0,
        text=text if text is not None else DOCUMENT.text[start:end],
        start=start,
        end=end,
        token_count=0,
        heading_path=(),
    )


def ranked(*chunks: Chunk) -> list[ScoredChunk]:
    return [ScoredChunk(chunk=c, score=1.0, rank=i) for i, c in enumerate(chunks, start=1)]


def test_overlap_ratio_by_hand() -> None:
    assert overlap_ratio(chunk(0, 10), chunk(5, 20)) == 0.5
    assert overlap_ratio(chunk(0, 10), chunk(0, 10, doc_id="other.md")) == 0.0


def test_duplicates_overlaps_and_budget_are_dropped_with_reasons() -> None:
    first = chunk(0, 16)
    duplicate = chunk(0, 16, doc_id="copy.md")
    overlapping = chunk(6, 22)
    large = chunk(23, 56)
    small = chunk(51, 56, doc_id="b.md")
    context = build_context(
        ranked(first, duplicate, overlapping, large, small), RegexTokenizer(), budget=5
    )
    assert [item.chunk.chunk_id for item in context.chunks] == [first.chunk_id, small.chunk_id]
    assert [(d.retrieval_rank, d.reason) for d in context.dropped] == [
        (2, "duplicate"),
        (3, "overlap"),
        (4, "budget"),
    ]
    assert context.token_count == 4
    assert [item.label for item in context.chunks] == ["C1", "C2"]


def test_edges_order_puts_the_best_at_both_ends() -> None:
    items = ranked(*(chunk(i, i + 1, doc_id=f"{i}.md") for i in range(6)))
    assert [item.rank for item in edges_order(items)] == [1, 3, 5, 6, 4, 2]


def test_document_order_and_labels_follow_the_prompt_order() -> None:
    later, earlier = chunk(30, 40), chunk(0, 5)
    context = build_context(ranked(later, earlier), RegexTokenizer(), 100, order="document")
    assert [(item.label, item.retrieval_rank) for item in context.chunks] == [("C1", 2), ("C2", 1)]

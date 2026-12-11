import statistics
from collections.abc import Callable, Sequence

from rag_lens.chunking.models import Chunk
from rag_lens.chunking.tokens import Tokenizer
from rag_lens.citations.mapping import labels_in
from rag_lens.context.builder import BuiltContext, ContextChunk
from rag_lens.evaluation.answer_metrics import matched_facts
from rag_lens.evaluation.dataset import ResolvedQuestion
from rag_lens.evaluation.retrieval_metrics import coverage, is_relevant
from rag_lens.generation.answerer import Answerer
from rag_lens.generation.base import is_refusal
from rag_lens.retrieval.pipeline import RetrievalPipeline
from rag_lens.schema import StrictModel


class PositionCase(StrictModel):
    """One question with its evidence chunk and hard distractors, ready to be arranged."""

    question: ResolvedQuestion
    gold: Chunk
    distractors: list[Chunk]


class PositionResult(StrictModel):
    id: str
    position: int
    size: int
    answer: str
    refused: bool
    correct: bool
    cited_gold: bool
    prompt_tokens: int | None
    milliseconds: float


def gold_chunk(resolved: ResolvedQuestion, chunks: Sequence[Chunk]) -> Chunk | None:
    """A chunk holding the whole first evidence piece, preferring its primary quote.

    Locations are tried in dataset order, so an ``also`` alternative is used only when no
    chunk holds the primary quote whole.
    """
    for span in (span for span in resolved.spans if span.piece == 0):
        for chunk in chunks:
            if coverage(chunk, span) >= 1.0:
                return chunk
    return None


def hard_distractors(
    resolved: ResolvedQuestion,
    gold: Chunk,
    retrieval: RetrievalPipeline,
    count: int,
    min_coverage: float,
) -> list[Chunk]:
    """Highest-ranked retrieved chunks that hold no evidence and do not overlap the gold chunk."""
    _, trace = retrieval.retrieve(resolved.question.question)
    candidates = [
        r.chunk for stage in trace.stages if stage.name == "fusion" for r in stage.results
    ]
    if not candidates:
        candidates = [r.chunk for r in trace.stages[0].results]
    chosen: list[Chunk] = []
    texts = {" ".join(gold.text.split())}
    for chunk in candidates:
        text = " ".join(chunk.text.split())
        overlaps_gold = (
            chunk.doc_id == gold.doc_id and chunk.start < gold.end and gold.start < chunk.end
        )
        if is_relevant(chunk, resolved.spans, min_coverage) or overlaps_gold or text in texts:
            continue
        chosen.append(chunk)
        texts.add(text)
        if len(chosen) == count:
            break
    return chosen


def arrange(case: PositionCase, position: int, tokenizer: Tokenizer) -> BuiltContext:
    """The distractors in rank order with the gold chunk inserted at a 1-based position."""
    ordered = [*case.distractors[: position - 1], case.gold, *case.distractors[position - 1 :]]
    items = [
        ContextChunk(
            label=f"C{number}",
            chunk=chunk,
            retrieval_rank=number,
            tokens=len(tokenizer.tokenize(chunk.text)),
        )
        for number, chunk in enumerate(ordered, start=1)
    ]
    total = sum(item.tokens for item in items)
    return BuiltContext(chunks=items, dropped=[], token_count=total, budget=total, order="rank")


def run_case(
    case: PositionCase, position: int, answerer: Answerer, tokenizer: Tokenizer
) -> PositionResult:
    context = arrange(case, position, tokenizer)
    generation, _ = answerer.answer(case.question.question.question, context)
    question = case.question.question
    facts = matched_facts(generation.text, question.key_facts)
    refused = is_refusal(generation.text)
    gold_label = f"C{position}"
    return PositionResult(
        id=question.id,
        position=position,
        size=len(context.chunks),
        answer=generation.text,
        refused=refused,
        correct=all(facts) and not refused,
        cited_gold=gold_label in labels_in(generation.text),
        prompt_tokens=generation.prompt_tokens,
        milliseconds=generation.milliseconds,
    )


def run_positions(
    cases: Sequence[PositionCase],
    positions: Sequence[int],
    answerer: Answerer,
    tokenizer: Tokenizer,
    progress: Callable[[PositionResult], None] | None = None,
) -> list[PositionResult]:
    """Every case at every position; positions vary fastest so drift over time is spread evenly."""
    results = []
    for case in cases:
        for position in positions:
            result = run_case(case, position, answerer, tokenizer)
            if progress is not None:
                progress(result)
            results.append(result)
    return results


def summarize_positions(
    results: Sequence[PositionResult], context_window: int
) -> dict[str, object]:
    positions = sorted({r.position for r in results})
    by_position: dict[str, object] = {}
    for position in positions:
        subset = [r for r in results if r.position == position]
        by_position[str(position)] = {
            "cases": len(subset),
            "accuracy": round(sum(r.correct for r in subset) / len(subset), 4),
            "refusal": round(sum(r.refused for r in subset) / len(subset), 4),
            "cited_gold": round(sum(r.cited_gold for r in subset) / len(subset), 4),
            "median_ms": round(statistics.median(r.milliseconds for r in subset), 1),
        }
    tokens = [r.prompt_tokens for r in results if r.prompt_tokens is not None]
    ids = sorted({r.id for r in results})
    flips = sum(len({r.correct for r in results if r.id == i}) > 1 for i in ids)
    return {
        "questions": len(ids),
        "by_position": by_position,
        "questions_whose_correctness_depends_on_position": flips,
        "max_prompt_tokens": max(tokens) if tokens else None,
        "context_window": context_window,
        "prompts_near_window": sum(t > 0.95 * context_window for t in tokens),
    }

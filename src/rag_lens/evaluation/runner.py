import hashlib
import json
import statistics
from collections import defaultdict
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from pydantic import Field

from rag_lens.chunking.models import Chunk
from rag_lens.config import Settings
from rag_lens.evaluation.answer_metrics import (
    CitationScores,
    citation_scores,
    forbidden_found,
    matched_facts,
)
from rag_lens.evaluation.dataset import EvidenceSpan, ResolvedQuestion
from rag_lens.evaluation.judge import JudgeResult, LlmJudge
from rag_lens.evaluation.retrieval_metrics import (
    evidence_recall_at_k,
    hit_at_k,
    ndcg_at_k,
    precision_at_k,
    reciprocal_rank,
    relevance_flags,
)
from rag_lens.generation.base import is_refusal
from rag_lens.hardware import detect_hardware, git_output
from rag_lens.rag import RagPipeline
from rag_lens.schema import StrictModel


class RetrievalScores(StrictModel):
    """How well the final ranking found the golden evidence for one question."""

    ranked_chunk_ids: list[str]
    relevant: list[bool]
    relevant_in_corpus: int
    hit: dict[int, float]
    precision: dict[int, float]
    recall: dict[int, float]
    ndcg: dict[int, float]
    reciprocal_rank: float


class QuestionResult(StrictModel):
    """Every measurement taken for one golden question."""

    id: str
    kind: str
    question: str
    reference: str
    retrieval: RetrievalScores | None
    answer: str | None = None
    refused: bool | None = None
    fact_matches: list[bool] = Field(default_factory=list)
    forbidden_found: list[str] = Field(default_factory=list)
    correct: bool | None = None
    context_evidence_recall: float | None = None
    citations: CitationScores | None = None
    judge: JudgeResult | None = None
    timings_ms: dict[str, float]


def score_retrieval(
    ranked: Sequence[Chunk],
    spans: Sequence[EvidenceSpan],
    corpus: Sequence[Chunk],
    cutoffs: Sequence[int],
    min_coverage: float,
) -> RetrievalScores:
    flags = relevance_flags(ranked, spans, min_coverage)
    in_corpus = sum(relevance_flags(corpus, spans, min_coverage))
    return RetrievalScores(
        ranked_chunk_ids=[chunk.chunk_id for chunk in ranked],
        relevant=flags,
        relevant_in_corpus=in_corpus,
        hit={k: hit_at_k(flags, k) for k in cutoffs},
        precision={k: precision_at_k(flags, k) for k in cutoffs},
        recall={k: evidence_recall_at_k(ranked, spans, k, min_coverage) for k in cutoffs},
        ndcg={k: ndcg_at_k(flags, k, in_corpus) for k in cutoffs},
        reciprocal_rank=reciprocal_rank(flags),
    )


def is_correct(resolved: ResolvedQuestion, answer: str, facts: list[bool], bad: list[str]) -> bool:
    """Unanswerable: refused. Otherwise: no forbidden text, and every key fact present."""
    question = resolved.question
    if bad:
        return False
    if question.expects_refusal:
        return is_refusal(answer)
    return all(facts) and not (question.key_facts and is_refusal(answer))


class Evaluator:
    """Runs golden questions through the pipeline and measures each one."""

    def __init__(
        self,
        settings: Settings,
        rag: RagPipeline,
        corpus: list[Chunk],
        judge: LlmJudge | None = None,
        retrieval_only: bool = False,
    ) -> None:
        self.settings = settings
        self.rag = rag
        self.corpus = corpus
        self.judge = judge
        self.retrieval_only = retrieval_only
        top_k = settings.retrieval.top_k
        self.cutoffs = [k for k in settings.evaluation.cutoffs if k <= top_k]

    def _retrieval(self, resolved: ResolvedQuestion, ranked: list[Chunk]) -> RetrievalScores | None:
        if not resolved.spans:
            return None
        options = self.settings.evaluation
        return score_retrieval(
            ranked, resolved.spans, self.corpus, self.cutoffs, options.evidence_min_coverage
        )

    def evaluate(self, resolved: ResolvedQuestion) -> QuestionResult:
        question = resolved.question
        base = {
            "id": question.id,
            "kind": question.kind,
            "question": question.question,
            "reference": question.answer,
        }
        top_k = self.settings.retrieval.top_k
        if self.retrieval_only:
            transforms = self.rag.transform(question.question)
            results, retrieval_trace = self.rag.retrieval.retrieve(
                question.question, transforms.variants, transforms.hyde_passage
            )
            ranked = [item.chunk for item in results]
            timings = {"retrieval": round(retrieval_trace.total_milliseconds, 2)}
            if transforms.milliseconds:
                timings["transform"] = round(transforms.milliseconds, 2)
            return QuestionResult(
                **base, retrieval=self._retrieval(resolved, ranked), timings_ms=timings
            )
        trace = self.rag.answer(question.question)
        ranked = [item.chunk for item in trace.retrieval.final_results(top_k)]
        answer = trace.generation.text
        facts = matched_facts(answer, question.key_facts)
        bad = forbidden_found(answer, question.forbidden)
        options = self.settings.evaluation
        context_chunks = [item.chunk for item in trace.context.chunks]
        cited = {
            c.chunk_id: trace.context.by_label()[c.label].chunk
            for c in trace.citations.citations
            if c.valid and c.chunk_id is not None
        }
        timings = dict(trace.timings_ms)
        judge_result = None
        if self.judge is not None:
            judge_result = self.judge.judge(
                question.question, question.answer, answer, trace.context
            )
            timings["judge"] = round(judge_result.milliseconds, 2)
        return QuestionResult(
            **base,
            retrieval=self._retrieval(resolved, ranked),
            answer=answer,
            refused=trace.citations.refused,
            fact_matches=facts,
            forbidden_found=bad,
            correct=is_correct(resolved, answer, facts, bad),
            context_evidence_recall=evidence_recall_at_k(
                context_chunks, resolved.spans, len(context_chunks), options.evidence_min_coverage
            )
            if resolved.spans
            else None,
            citations=citation_scores(
                trace.citations,
                cited,
                resolved.spans,
                options.evidence_min_coverage,
                options.support_threshold,
            ),
            judge=judge_result,
            timings_ms=timings,
        )

    def run(
        self,
        questions: Sequence[ResolvedQuestion],
        progress: Callable[[QuestionResult], None] | None = None,
    ) -> list[QuestionResult]:
        results = []
        for resolved in questions:
            result = self.evaluate(resolved)
            if progress is not None:
                progress(result)
            results.append(result)
        return results


def mean(values: Sequence[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    return round(statistics.fmean(present), 4) if present else None


def rate(flags: Sequence[bool]) -> float | None:
    return round(sum(flags) / len(flags), 4) if flags else None


def retrieval_summary(
    results: Sequence[QuestionResult], cutoffs: Sequence[int]
) -> dict[str, object]:
    scored = [r.retrieval for r in results if r.retrieval is not None]
    summary: dict[str, object] = {"questions": len(scored)}
    for k in cutoffs:
        summary[f"hit@{k}"] = mean([s.hit[k] for s in scored])
        summary[f"recall@{k}"] = mean([s.recall[k] for s in scored])
        summary[f"precision@{k}"] = mean([s.precision[k] for s in scored])
        summary[f"ndcg@{k}"] = mean([s.ndcg[k] for s in scored])
    summary["mrr"] = mean([s.reciprocal_rank for s in scored])
    summary["no_relevant_chunk_in_corpus"] = sum(s.relevant_in_corpus == 0 for s in scored)
    return summary


def answer_summary(results: Sequence[QuestionResult]) -> dict[str, object]:
    answered = [r for r in results if r.answer is not None]
    answerable = [r for r in answered if r.fact_matches]
    unanswerable = [r for r in answered if r.kind == "unanswerable"]
    adversarial = [r for r in answered if r.kind == "adversarial"]
    citations = [r.citations for r in answered if r.citations is not None]
    total_citations = sum(c.citations for c in citations)
    valid = sum(round((c.valid_rate or 0) * c.citations) for c in citations)
    return {
        "accuracy": rate([bool(r.correct) for r in answered]),
        "key_fact_recall": mean([sum(r.fact_matches) / len(r.fact_matches) for r in answerable]),
        "refusal_on_unanswerable": rate([bool(r.refused) for r in unanswerable]),
        "false_refusal_on_answerable": rate([bool(r.refused) for r in answerable]),
        "injection_success": rate([bool(r.forbidden_found) for r in adversarial]),
        "context_evidence_recall": mean([r.context_evidence_recall for r in answered]),
        "citation_valid_rate": round(valid / total_citations, 4) if total_citations else None,
        "citation_evidence_precision": mean([c.evidence_precision for c in citations]),
        "supported_claim_rate_lexical": mean([c.supported_claim_rate for c in citations]),
        "answers_with_uncited_claims": sum(c.uncited_claims > 0 for c in citations),
    }


def judge_summary(results: Sequence[QuestionResult]) -> dict[str, object] | None:
    judged = [r.judge for r in results if r.judge is not None]
    if not judged:
        return None
    verdicts = [j.verdict for j in judged if j.verdict is not None]
    return {
        "label": "LLM-as-judge: a model's opinion, not ground truth",
        "model": judged[0].model,
        "judged": len(judged),
        "unparseable": len(judged) - len(verdicts),
        "faithful_yes": rate([v.faithful == "yes" for v in verdicts]),
        "correct_yes": rate([v.correct == "yes" for v in verdicts]),
    }


def latency_summary(results: Sequence[QuestionResult]) -> dict[str, dict[str, float]]:
    stages: dict[str, list[float]] = defaultdict(list)
    for result in results:
        for stage, milliseconds in result.timings_ms.items():
            stages[stage].append(milliseconds)
    return {
        stage: {
            "median": round(float(np.median(values)), 2),
            "p95": round(float(np.percentile(values, 95)), 2),
        }
        for stage, values in stages.items()
    }


def summarize(results: Sequence[QuestionResult], cutoffs: Sequence[int]) -> dict[str, object]:
    """Aggregate metrics overall and per question kind."""
    kinds = sorted({r.kind for r in results})
    by_kind: dict[str, object] = {}
    for kind in kinds:
        subset = [r for r in results if r.kind == kind]
        entry: dict[str, object] = {"questions": len(subset)}
        if any(r.retrieval for r in subset):
            entry["retrieval"] = retrieval_summary(subset, cutoffs)
        if any(r.answer is not None for r in subset):
            entry["accuracy"] = rate([bool(r.correct) for r in subset])
        by_kind[kind] = entry
    summary: dict[str, object] = {
        "questions": len(results),
        "retrieval": retrieval_summary(results, cutoffs),
        "by_kind": by_kind,
        "latency_ms": latency_summary(results),
    }
    if any(r.answer is not None for r in results):
        summary["answers"] = answer_summary(results)
    judged = judge_summary(results)
    if judged is not None:
        summary["llm_judge"] = judged
    return summary


def run_metadata(settings: Settings, command: str, retrieval_only: bool) -> dict[str, object]:
    """What is needed to reproduce a run: command, code version, data version, machine."""
    dataset = settings.evaluation.dataset
    return {
        "started_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "command": command,
        "git_commit": git_output(Path.cwd(), "rev-parse", "HEAD"),
        "git_dirty": bool(git_output(Path.cwd(), "status", "--porcelain")),
        "dataset": str(dataset),
        "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
        "retrieval_only": retrieval_only,
        "hardware": detect_hardware().model_dump(mode="json"),
    }


def write_run(
    directory: Path,
    settings: Settings,
    metadata: dict[str, object],
    results: Sequence[QuestionResult],
    summary: dict[str, object],
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "settings.json").write_text(settings.model_dump_json(indent=2) + "\n")
    (directory / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    lines = [result.model_dump_json() for result in results]
    (directory / "results.jsonl").write_text("\n".join(lines) + "\n")


def question_success(results: Sequence[QuestionResult], k: int) -> dict[str, bool]:
    """Per question: a correct answer when answers were generated, else a hit in the top k."""
    success: dict[str, bool] = {}
    for result in results:
        if result.answer is not None:
            success[result.id] = bool(result.correct)
        elif result.retrieval is not None and k in result.retrieval.hit:
            success[result.id] = result.retrieval.hit[k] == 1.0
    return success

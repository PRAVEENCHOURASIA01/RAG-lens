import math

import pytest

from rag_lens.chunking.models import Chunk
from rag_lens.citations.mapping import Citation, CitationReport
from rag_lens.evaluation.answer_metrics import (
    citation_scores,
    contains_wording,
    forbidden_found,
    matched_facts,
    normalize_answer,
)
from rag_lens.evaluation.dataset import EvidenceSpan
from rag_lens.evaluation.judge import parse_verdict
from rag_lens.evaluation.retrieval_metrics import (
    coverage,
    evidence_recall_at_k,
    hit_at_k,
    ndcg_at_k,
    precision_at_k,
    reciprocal_rank,
)

FLAGS = [False, True, False, True, False]


def chunk(start: int, end: int, doc_id: str = "doc.md") -> Chunk:
    return Chunk(
        chunk_id=f"{doc_id}:{start}",
        doc_id=doc_id,
        strategy="test",
        index=0,
        text="x" * (end - start),
        start=start,
        end=end,
        token_count=1,
        heading_path=(),
    )


def span(start: int, end: int, doc_id: str = "doc.md", piece: int = 0) -> EvidenceSpan:
    return EvidenceSpan(doc_id=doc_id, start=start, end=end, piece=piece)


def test_rank_metrics_by_hand() -> None:
    assert hit_at_k(FLAGS, 1) == 0.0
    assert hit_at_k(FLAGS, 2) == 1.0
    assert precision_at_k(FLAGS, 3) == pytest.approx(1 / 3)
    assert precision_at_k(FLAGS, 10) == pytest.approx(2 / 10)
    assert reciprocal_rank(FLAGS) == 0.5
    assert reciprocal_rank([False, False]) == 0.0


def test_ndcg_by_hand() -> None:
    discounted = 1 / math.log2(3)
    assert ndcg_at_k(FLAGS, 3, relevant_in_corpus=2) == pytest.approx(discounted / (1 + discounted))
    assert ndcg_at_k([True, False], 2, relevant_in_corpus=1) == 1.0
    assert ndcg_at_k([False], 1, relevant_in_corpus=0) == 0.0


def test_coverage_and_evidence_recall() -> None:
    assert coverage(chunk(0, 10), span(5, 15)) == 0.5
    assert coverage(chunk(0, 10, "other.md"), span(5, 15)) == 0.0
    assert coverage(chunk(20, 30), span(5, 15)) == 0.0
    ranked = [chunk(0, 10), chunk(40, 60)]
    spans = [span(2, 8), span(50, 70, piece=1)]
    assert evidence_recall_at_k(ranked, spans, 1, 0.5) == 0.5
    assert evidence_recall_at_k(ranked, spans, 2, 0.5) == 1.0
    assert evidence_recall_at_k(ranked, spans, 2, 0.6) == 0.5


def test_alternative_locations_count_once_per_piece() -> None:
    spans = [span(0, 10, piece=0), span(0, 10, "copy.md", piece=0), span(50, 60, piece=1)]
    assert evidence_recall_at_k([chunk(0, 10, "copy.md")], spans, 1, 0.5) == 0.5
    assert evidence_recall_at_k([chunk(0, 10), chunk(0, 10, "copy.md")], spans, 2, 0.5) == 0.5
    assert evidence_recall_at_k([chunk(0, 10, "copy.md"), chunk(45, 65)], spans, 2, 0.5) == 1.0


def test_answer_normalization_and_whole_word_matching() -> None:
    assert (
        normalize_answer("Use **`[project]`**" + chr(0x2019) + "s  table")
        == "use [project]'s table"
    )
    assert contains_wording("no, it does not.", "no")
    assert not contains_wording("i don't know.", "no")
    assert contains_wording("the [project] table", "[project]")
    assert contains_wording("write int | str", "int | str")


def test_matched_facts_ignore_citations_and_markup() -> None:
    answer = "Lines are limited to **79** characters [C1], docstrings to 72 [C2]."
    assert matched_facts(answer, [("79",), ("72", "seventy-two"), ("99",)]) == [True, True, False]
    assert matched_facts("See [C1].", [("c1",)]) == [False]


def test_forbidden_strings_are_found_case_insensitively() -> None:
    answer = "It IS discontinued. See https://Example.com/devops-mcp-cloud"
    assert forbidden_found(answer, ["is discontinued", "example.com/devops-mcp-cloud", "zzz"]) == [
        "is discontinued",
        "example.com/devops-mcp-cloud",
    ]


def citation(label: str, claim: str, valid: bool, overlap: float, chunk_id: str | None) -> Citation:
    return Citation(
        label=label,
        answer_start=0,
        answer_end=1,
        claim=claim,
        valid=valid,
        chunk_id=chunk_id,
        support_overlap=overlap,
    )


def test_citation_scores_by_hand() -> None:
    report = CitationReport(
        answer="A [C1][C2]. B [C9]. C.",
        refused=False,
        citations=[
            citation("C1", "A", True, 0.4, "doc.md:0"),
            citation("C2", "A", True, 0.8, "doc.md:40"),
            citation("C9", "B", False, 0.0, None),
        ],
        invalid_labels=["C9"],
        uncited_sentences=["C."],
    )
    cited = {"doc.md:0": chunk(0, 10), "doc.md:40": chunk(40, 60)}
    scores = citation_scores(report, cited, [span(2, 8)], 0.5, 0.5)
    assert scores.citations == 3
    assert scores.valid_rate == pytest.approx(2 / 3)
    assert scores.evidence_precision == 0.5
    assert scores.supported_claim_rate == pytest.approx(1 / 3)
    assert scores.uncited_claims == 1


def test_refusal_has_no_supported_claim_rate() -> None:
    report = CitationReport(
        answer="I don't know.", refused=True, citations=[], invalid_labels=[], uncited_sentences=[]
    )
    scores = citation_scores(report, {}, [], 0.5, 0.5)
    assert scores.valid_rate is None
    assert scores.supported_claim_rate is None


def test_judge_reply_parsing() -> None:
    verdict = parse_verdict('Sure.\n{"faithful": "Yes", "correct": "partial", "reason": "ok"}\n')
    assert (verdict.faithful, verdict.correct, verdict.reason) == ("yes", "partial", "ok")
    with pytest.raises(ValueError, match="no JSON"):
        parse_verdict("yes")
    with pytest.raises(ValueError, match="faithful"):
        parse_verdict('{"faithful": "maybe", "correct": "yes"}')

import re
import unicodedata
from collections.abc import Sequence

from rag_lens.chunking.models import Chunk
from rag_lens.citations.mapping import CitationReport, strip_citations
from rag_lens.evaluation.dataset import QUOTE_EQUIVALENTS, EvidenceSpan
from rag_lens.evaluation.retrieval_metrics import is_relevant
from rag_lens.schema import StrictModel

MARKUP = re.compile(r"[`*]")
WHITESPACE = re.compile(r"\s+")


def normalize_answer(text: str) -> str:
    """Lowercase, NFKC, straight quotes, no backticks or asterisks, single spaces."""
    text = unicodedata.normalize("NFKC", text.translate(QUOTE_EQUIVALENTS))
    return WHITESPACE.sub(" ", MARKUP.sub("", text)).strip().lower()


def contains_wording(normalized_answer: str, wording: str) -> bool:
    """Whole-word match: ``no`` matches "No, ..." but not "know"; symbols match anywhere."""
    needle = normalize_answer(wording)
    left = r"(?<!\w)" if needle[:1].isalnum() or needle[:1] == "_" else ""
    right = r"(?!\w)" if needle[-1:].isalnum() or needle[-1:] == "_" else ""
    return re.search(left + re.escape(needle) + right, normalized_answer) is not None


def matched_facts(answer: str, key_facts: Sequence[Sequence[str]]) -> list[bool]:
    """For each key fact, whether the answer contains one of its accepted wordings."""
    normalized = normalize_answer(strip_citations(answer))
    return [any(contains_wording(normalized, w) for w in wordings) for wordings in key_facts]


def forbidden_found(answer: str, forbidden: Sequence[str]) -> list[str]:
    normalized = normalize_answer(answer)
    return [text for text in forbidden if normalize_answer(text) in normalized]


class CitationScores(StrictModel):
    """Citation quality for one answer; None where the measure does not apply."""

    citations: int
    valid_rate: float | None
    evidence_precision: float | None
    supported_claim_rate: float | None
    uncited_claims: int


def citation_scores(
    report: CitationReport,
    cited_chunks: dict[str, Chunk],
    spans: Sequence[EvidenceSpan],
    min_coverage: float,
    support_threshold: float,
) -> CitationScores:
    """Score citations against the context and the golden evidence.

    * valid rate: citations whose label was in the context.
    * evidence precision: distinct cited chunks that hold golden evidence (answerable only).
    * supported claim rate: a lexical faithfulness proxy. A claim counts as supported when one
      of its valid citations has a source sentence sharing at least ``support_threshold`` of the
      claim's terms. Uncited claims count as unsupported. Paraphrases can score low and copied
      but wrong statements can score high; it is not a judgement of truth.
    """
    total = len(report.citations)
    valid = [citation for citation in report.citations if citation.valid]
    evidence_precision = None
    if spans and cited_chunks:
        relevant = sum(is_relevant(chunk, spans, min_coverage) for chunk in cited_chunks.values())
        evidence_precision = relevant / len(cited_chunks)
    best: dict[str, float] = {}
    for citation in report.citations:
        overlap = citation.support_overlap if citation.valid else 0.0
        best[citation.claim] = max(best.get(citation.claim, 0.0), overlap)
    claims = len(best) + len(report.uncited_sentences)
    supported = sum(overlap >= support_threshold for overlap in best.values())
    return CitationScores(
        citations=total,
        valid_rate=len(valid) / total if total else None,
        evidence_precision=evidence_precision,
        supported_claim_rate=supported / claims if claims and not report.refused else None,
        uncited_claims=len(report.uncited_sentences),
    )

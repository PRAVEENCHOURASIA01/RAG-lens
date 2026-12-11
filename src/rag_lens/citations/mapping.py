import re

from rag_lens.chunking.segments import split_blocks, split_sentences, split_units
from rag_lens.chunking.spans import Span
from rag_lens.context.builder import BuiltContext, ContextChunk
from rag_lens.generation.base import is_refusal
from rag_lens.retrieval.analyzer import Analyzer
from rag_lens.schema import StrictModel

CITATION_GROUP = re.compile(r"\[\s*(C\d+(?:\s*[,;]\s*C\d+)*)\s*\]", re.IGNORECASE)
LABEL = re.compile(r"C\d+", re.IGNORECASE)
LEADING_CITATIONS = re.compile(r"(?:\s*\[\s*C\d+(?:\s*[,;]\s*C\d+)*\s*\])+", re.IGNORECASE)
MIN_CLAIM_LETTERS = 3


class Citation(StrictModel):
    """One cited label, where it appears in the answer, and what source text it points to."""

    label: str
    answer_start: int
    answer_end: int
    claim: str
    valid: bool
    chunk_id: str | None = None
    doc_id: str | None = None
    chunk_start: int | None = None
    chunk_end: int | None = None
    support_start: int | None = None
    support_end: int | None = None
    support_text: str | None = None
    support_overlap: float = 0.0


class CitationReport(StrictModel):
    """All citations in an answer plus the problems found with them."""

    answer: str
    refused: bool
    citations: list[Citation]
    invalid_labels: list[str]
    uncited_sentences: list[str]

    @property
    def cited_labels(self) -> list[str]:
        return list(dict.fromkeys(c.label for c in self.citations if c.valid))


def labels_in(text: str) -> list[str]:
    """Every chunk label cited in ``text``, in order, including grouped ones like ``[C1, C20]``."""
    return [
        normalize_label(raw)
        for group in CITATION_GROUP.finditer(text)
        for raw in LABEL.findall(group.group(1))
    ]


def normalize_label(raw: str) -> str:
    return raw.upper()


def strip_citations(text: str) -> str:
    return " ".join(CITATION_GROUP.sub(" ", text).split())


def answer_sentences(answer: str) -> list[tuple[int, int]]:
    """Sentence spans of the answer; citations written after a full stop join that sentence.

    Uses the same splitter as chunking, so ``.env`` or ``e.g.`` do not end a sentence.
    """
    spans: list[list[int]] = []
    for block in split_blocks(answer, Span(0, len(answer))):
        for start, end in split_units(answer, block):
            for sentence_start, sentence_end in split_sentences(answer, Span(start, end)):
                leading = LEADING_CITATIONS.match(answer, sentence_start)
                if leading and spans:
                    spans[-1][1] = leading.end()
                    sentence_start = leading.end()
                if answer[sentence_start:sentence_end].strip():
                    spans.append([sentence_start, sentence_end])
    return [(start, end) for start, end in spans]


def is_claim(text: str) -> bool:
    """A sentence worth a citation: not a refusal, and more than a list number or symbol."""
    return sum(character.isalpha() for character in text) >= MIN_CLAIM_LETTERS and not is_refusal(
        text
    )


def best_support(claim: str, item: ContextChunk, analyzer: Analyzer) -> tuple[Span, float]:
    """The sentence in the chunk sharing the largest share of the claim's terms.

    Returns its span in document coordinates and the share of claim terms it contains.
    """
    claim_terms = set(analyzer.analyze(claim))
    text = item.chunk.text
    best, best_overlap = Span(0, len(text)), 0.0
    for block in split_blocks(text, Span(0, len(text))):
        for start, end in split_units(text, block):
            terms = set(analyzer.analyze(text[start:end]))
            overlap = len(terms & claim_terms) / len(claim_terms) if claim_terms else 0.0
            if overlap > best_overlap:
                best, best_overlap = Span(start, end), overlap
    offset = item.chunk.start
    return Span(best.start + offset, best.end + offset), best_overlap


def map_citations(answer: str, context: BuiltContext, analyzer: Analyzer) -> CitationReport:
    """Parse ``[C1]``-style citations and resolve each to its chunk and supporting sentence.

    A label that is not in the context is reported as invalid; it may be invented by the model.
    A sentence with no citation is reported as uncited.
    """
    labels = context.by_label()
    citations: list[Citation] = []
    uncited: list[str] = []
    for sentence_start, sentence_end in answer_sentences(answer):
        sentence = answer[sentence_start:sentence_end]
        claim = strip_citations(sentence)
        groups = list(CITATION_GROUP.finditer(sentence))
        if not groups and is_claim(claim):
            uncited.append(claim)
        for group in groups:
            for raw in LABEL.findall(group.group(1)):
                label = normalize_label(raw)
                start, end = sentence_start + group.start(), sentence_start + group.end()
                citations.append(_resolve(label, claim, start, end, labels.get(label), analyzer))
    invalid = list(dict.fromkeys(c.label for c in citations if not c.valid))
    return CitationReport(
        answer=answer,
        refused=is_refusal(strip_citations(answer)),
        citations=citations,
        invalid_labels=invalid,
        uncited_sentences=uncited,
    )


def _resolve(
    label: str, claim: str, start: int, end: int, item: ContextChunk | None, analyzer: Analyzer
) -> Citation:
    if item is None:
        return Citation(label=label, answer_start=start, answer_end=end, claim=claim, valid=False)
    support, overlap = best_support(claim, item, analyzer)
    document_text_offset = item.chunk.start
    chunk_text = item.chunk.text
    return Citation(
        label=label,
        answer_start=start,
        answer_end=end,
        claim=claim,
        valid=True,
        chunk_id=item.chunk.chunk_id,
        doc_id=item.chunk.doc_id,
        chunk_start=item.chunk.start,
        chunk_end=item.chunk.end,
        support_start=support.start,
        support_end=support.end,
        support_text=chunk_text[
            support.start - document_text_offset : support.end - document_text_offset
        ],
        support_overlap=round(overlap, 4),
    )

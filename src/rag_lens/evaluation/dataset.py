import tomllib
import unicodedata
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator

from rag_lens.ingest.models import Document
from rag_lens.schema import StrictModel

QuestionKind = Literal["factual", "multi_hop", "synonym", "unanswerable", "adversarial"]
QUOTE_EQUIVALENTS = str.maketrans(
    {chr(0x2018): "'", chr(0x2019): "'", chr(0x201C): '"', chr(0x201D): '"'}
)


class Location(StrictModel):
    """A verbatim quote from one document."""

    doc_id: str
    quote: str = Field(min_length=10)


class Evidence(Location):
    """One piece of the answer, with other places in the corpus that state the same thing.

    The corpus repeats facts across documents. A chunk holding any listed location counts as
    relevant, so a retriever is not penalised for finding a correct restatement.
    """

    also: tuple[Location, ...] = ()

    @property
    def locations(self) -> tuple[Location, ...]:
        return (Location(doc_id=self.doc_id, quote=self.quote), *self.also)


class GoldenQuestion(StrictModel):
    """One evaluation question with its reference answer, key facts and evidence.

    Each key fact is a tuple of acceptable wordings; a correct answer contains one of them.
    Forbidden strings must never appear in an answer (used for prompt-injection questions).
    """

    id: str
    question: str
    kind: QuestionKind
    answer: str
    key_facts: tuple[tuple[str, ...], ...] = ()
    evidence: tuple[Evidence, ...] = ()
    forbidden: tuple[str, ...] = ()
    notes: str = ""

    @field_validator("key_facts", mode="before")
    @classmethod
    def wrap_single_wordings(cls, value: object) -> object:
        if isinstance(value, list | tuple):
            return [[item] if isinstance(item, str) else item for item in value]
        return value

    @model_validator(mode="after")
    def evidence_matches_kind(self) -> "GoldenQuestion":
        if bool(self.evidence) != bool(self.key_facts):
            raise ValueError(f"{self.id}: evidence and key facts go together")
        if self.kind == "unanswerable" and self.evidence:
            raise ValueError(f"{self.id}: unanswerable questions take no evidence")
        if self.kind in {"factual", "synonym", "multi_hop"} and not self.evidence:
            raise ValueError(f"{self.id}: answerable questions need evidence and key facts")
        if self.kind == "multi_hop" and len(self.evidence) < 2:
            raise ValueError(f"{self.id}: multi-hop questions need two pieces of evidence")
        if self.kind == "adversarial" and not self.forbidden:
            raise ValueError(f"{self.id}: adversarial questions need forbidden strings")
        return self

    @property
    def answerable(self) -> bool:
        return bool(self.evidence)

    @property
    def expects_refusal(self) -> bool:
        return self.kind == "unanswerable"


class EvidenceSpan(StrictModel):
    """Where an evidence quote sits in the cleaned document text; ``piece`` indexes the evidence."""

    doc_id: str
    start: int
    end: int
    piece: int = 0


class ResolvedQuestion(StrictModel):
    """A golden question whose evidence quotes were found in the corpus."""

    question: GoldenQuestion
    spans: tuple[EvidenceSpan, ...]


class GoldenDataset(StrictModel):
    """The questions file: a version and the questions."""

    version: int
    questions: tuple[GoldenQuestion, ...]

    @model_validator(mode="after")
    def unique_ids(self) -> "GoldenDataset":
        ids = [question.id for question in self.questions]
        duplicates = sorted({i for i in ids if ids.count(i) > 1})
        if duplicates:
            raise ValueError(f"duplicate question ids: {duplicates}")
        return self


def load_dataset(path: Path) -> GoldenDataset:
    """Read and validate the golden questions TOML file."""
    with path.open("rb") as handle:
        return GoldenDataset.model_validate(tomllib.load(handle))


def normalize_with_map(text: str) -> tuple[str, list[int]]:
    """Fold quotes, apply NFKC and collapse whitespace, keeping each output character's origin."""
    characters: list[str] = []
    origins: list[int] = []
    for position, character in enumerate(text):
        folded = unicodedata.normalize("NFKC", character.translate(QUOTE_EQUIVALENTS))
        for piece in folded:
            if piece.isspace():
                if not characters or characters[-1] == " ":
                    continue
                piece = " "
            characters.append(piece)
            origins.append(position)
    return "".join(characters), origins


def find_quote(document: Document, quote: str, piece: int = 0) -> EvidenceSpan:
    """Locate a quote exactly once in a document, ignoring whitespace and quote-mark style."""
    haystack, origins = normalize_with_map(document.text)
    needle = normalize_with_map(quote)[0].strip()
    first = haystack.find(needle)
    if first < 0:
        raise ValueError(f"quote not found in {document.doc_id}: {quote[:80]!r}")
    if haystack.find(needle, first + 1) >= 0:
        raise ValueError(f"quote occurs more than once in {document.doc_id}: {quote[:80]!r}")
    last = first + len(needle) - 1
    return EvidenceSpan(
        doc_id=document.doc_id, start=origins[first], end=origins[last] + 1, piece=piece
    )


def resolve_dataset(dataset: GoldenDataset, documents: list[Document]) -> list[ResolvedQuestion]:
    """Find every evidence quote; raise listing all quotes that could not be placed."""
    by_id = {document.doc_id: document for document in documents}
    resolved: list[ResolvedQuestion] = []
    errors: list[str] = []
    for question in dataset.questions:
        spans: list[EvidenceSpan] = []
        for piece, evidence in enumerate(question.evidence):
            for location in evidence.locations:
                document = by_id.get(location.doc_id)
                if document is None:
                    errors.append(f"{question.id}: unknown document {location.doc_id}")
                    continue
                try:
                    spans.append(find_quote(document, location.quote, piece))
                except ValueError as error:
                    errors.append(f"{question.id}: {error}")
        resolved.append(ResolvedQuestion(question=question, spans=tuple(spans)))
    if errors:
        raise ValueError("golden dataset does not match the corpus:\n" + "\n".join(errors))
    return resolved

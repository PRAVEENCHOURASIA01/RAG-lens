from pathlib import Path

import pytest
from pydantic import ValidationError

from helpers import make_document
from rag_lens.config import CorpusSettings
from rag_lens.evaluation.dataset import (
    GoldenDataset,
    GoldenQuestion,
    find_quote,
    load_dataset,
    resolve_dataset,
)
from rag_lens.ingest.store import DocumentStore

ROOT = Path(__file__).resolve().parent.parent
TEXT = "The server   blocks\n“env” files. It also blocks keys."


def question(**fields: object) -> GoldenQuestion:
    base: dict[str, object] = {"id": "q", "question": "?", "kind": "factual", "answer": "a"}
    return GoldenQuestion.model_validate(base | fields)


def test_quote_is_found_despite_whitespace_and_quote_style() -> None:
    document = make_document(TEXT)
    span = find_quote(document, 'server blocks "env" files.')
    assert (span.start, span.end) == (4, 32)
    assert TEXT[span.start : span.end] == "server   blocks\n“env” files."


def test_missing_and_repeated_quotes_are_rejected() -> None:
    document = make_document(TEXT)
    with pytest.raises(ValueError, match="not found"):
        find_quote(document, "blocks certificates")
    with pytest.raises(ValueError, match="more than once"):
        find_quote(document, "blocks")


def test_key_fact_wordings_are_wrapped() -> None:
    parsed = question(key_facts=["79", ["two", "2"]], evidence=[{"doc_id": "d", "quote": "x" * 10}])
    assert parsed.key_facts == (("79",), ("two", "2"))
    assert parsed.answerable
    assert not parsed.expects_refusal


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"key_facts": ["x"]}, "go together"),
        (
            {
                "kind": "unanswerable",
                "key_facts": ["x"],
                "evidence": [{"doc_id": "d", "quote": "x" * 10}],
            },
            "no evidence",
        ),
        (
            {
                "kind": "multi_hop",
                "key_facts": ["x"],
                "evidence": [{"doc_id": "d", "quote": "x" * 10}],
            },
            "two pieces",
        ),
        ({"kind": "adversarial"}, "forbidden"),
        ({}, "need evidence"),
    ],
)
def test_question_kinds_are_validated(fields: dict[str, object], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        question(**fields)


def test_alternative_locations_resolve_to_the_same_piece() -> None:
    dataset = GoldenDataset.model_validate(
        {
            "version": 1,
            "questions": [
                {
                    "id": "q",
                    "question": "?",
                    "kind": "factual",
                    "answer": "a",
                    "key_facts": ["env"],
                    "evidence": [
                        {
                            "doc_id": "doc.md",
                            "quote": "The server   blocks",
                            "also": [{"doc_id": "doc.md", "quote": "It also blocks keys."}],
                        }
                    ],
                }
            ],
        }
    )
    [resolved] = resolve_dataset(dataset, [make_document(TEXT)])
    assert [(s.start, s.end, s.piece) for s in resolved.spans] == [(0, 19, 0), (33, 53, 0)]


def test_duplicate_ids_are_rejected() -> None:
    entry = {"id": "q", "question": "?", "kind": "unanswerable", "answer": "a"}
    with pytest.raises(ValidationError, match="duplicate"):
        GoldenDataset.model_validate({"version": 1, "questions": [entry, entry]})


def test_unknown_document_is_reported() -> None:
    dataset = GoldenDataset.model_validate(
        {
            "version": 1,
            "questions": [
                {
                    "id": "q",
                    "question": "?",
                    "kind": "factual",
                    "answer": "a",
                    "key_facts": ["a"],
                    "evidence": [{"doc_id": "missing.md", "quote": "x" * 10}],
                }
            ],
        }
    )
    with pytest.raises(ValueError, match=r"unknown document missing\.md"):
        resolve_dataset(dataset, [make_document(TEXT)])


def test_golden_dataset_matches_the_corpus(tmp_path: Path) -> None:
    dataset = load_dataset(ROOT / "eval" / "golden.toml")
    kinds = {q.kind for q in dataset.questions}
    assert len(dataset.questions) >= 50
    assert kinds == {"factual", "synonym", "multi_hop", "unanswerable", "adversarial"}
    store = DocumentStore(tmp_path)
    store.ingest(CorpusSettings(root=ROOT / "corpus"))
    resolved = resolve_dataset(dataset, store.load_all())
    locations = sum(len(e.locations) for q in dataset.questions for e in q.evidence)
    assert sum(len(r.spans) for r in resolved) == locations

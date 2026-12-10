import re
from pathlib import Path

import pytest

from rag_lens.chunking.factory import build_chunker
from rag_lens.config import ChunkingSettings, CorpusSettings
from rag_lens.ingest.models import Document, DocumentFormat
from rag_lens.ingest.store import DocumentStore

CORPUS = Path(__file__).resolve().parent.parent / "corpus"
NON_SPACE = re.compile(r"\S")


@pytest.fixture(scope="module")
def documents(tmp_path_factory: pytest.TempPathFactory) -> list[Document]:
    store = DocumentStore(tmp_path_factory.mktemp("cache"))
    report = store.ingest(CorpusSettings(root=CORPUS))
    assert report.parsed == len(report.added) > 0
    return store.load_all()


def visible_characters(text: str) -> str:
    return "".join(NON_SPACE.findall(text))


def test_corpus_has_every_supported_format(documents: list[Document]) -> None:
    formats = {document.format for document in documents}
    assert {DocumentFormat.MARKDOWN, DocumentFormat.HTML, DocumentFormat.PDF} <= formats
    pdf = next(document for document in documents if document.format is DocumentFormat.PDF)
    assert len(pdf.pages) > 1
    assert all(document.text for document in documents)


@pytest.mark.parametrize("strategy", ["fixed", "recursive", "sentence"])
def test_chunks_are_exact_bounded_and_cover_the_text(
    documents: list[Document], strategy: str
) -> None:
    settings = ChunkingSettings.model_validate(
        {"strategy": strategy, "chunk_size_tokens": 128, "overlap_tokens": 0}
    )
    chunker = build_chunker(settings)
    for document in documents:
        chunks = chunker.chunk(document)
        assert len({chunk.chunk_id for chunk in chunks}) == len(chunks)
        for chunk in chunks:
            assert document.text[chunk.start : chunk.end] == chunk.text
            assert 0 < chunk.token_count <= 128
        covered = "".join(visible_characters(chunk.text) for chunk in chunks)
        assert covered == visible_characters(document.text)

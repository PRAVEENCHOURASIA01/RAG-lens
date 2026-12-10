from pathlib import Path

from rag_lens.config import CorpusSettings
from rag_lens.ingest.store import DocumentStore


def test_ingestion_only_parses_what_changed(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "a.md").write_text("# A\n\none")
    (corpus / "b.md").write_text("# B\n\ntwo")
    (corpus / "SOURCES.md").write_text("not indexed")
    (corpus / "image.png").write_bytes(b"\x89PNG")
    settings = CorpusSettings(root=corpus)
    store = DocumentStore(tmp_path / "cache")

    first = store.ingest(settings)
    assert first.added == ["a.md", "b.md"]

    second = store.ingest(settings)
    assert second.unchanged == ["a.md", "b.md"]
    assert second.parsed == 0

    (corpus / "a.md").write_text("# A\n\nchanged")
    (corpus / "b.md").unlink()
    (corpus / "c.md").write_text("# C")
    third = store.ingest(settings)
    assert (third.added, third.changed, third.removed) == (["c.md"], ["a.md"], ["b.md"])

    documents = store.load_all()
    assert [document.doc_id for document in documents] == ["a.md", "c.md"]
    assert documents[0].text.endswith("changed")
    assert len(list(store.directory.glob("*.json"))) == 3

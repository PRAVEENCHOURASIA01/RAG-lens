import hashlib
from pathlib import Path

import pytest
from fpdf import FPDF

from rag_lens.ingest.loaders import UnsupportedFormatError, load_document
from rag_lens.ingest.models import DocumentFormat


def write_pdf(path: Path, pages: list[str]) -> None:
    pdf = FPDF()
    pdf.set_title("Two pages")
    pdf.set_font("helvetica", size=12)
    for page_text in pages:
        pdf.add_page()
        pdf.multi_cell(0, 6, page_text)
    pdf.output(str(path))


def test_markdown_document_has_id_hash_title_and_sections(tmp_path: Path) -> None:
    source = tmp_path / "docs" / "guide.md"
    source.parent.mkdir()
    source.write_bytes(b"# Guide\r\n\r\nBody text.\r\n")
    document = load_document(source, tmp_path)
    assert document.doc_id == "docs/guide.md"
    assert document.format is DocumentFormat.MARKDOWN
    assert document.title == "Guide"
    assert document.text == "# Guide\n\nBody text."
    assert document.content_hash == hashlib.sha256(source.read_bytes()).hexdigest()
    assert document.heading_path_at(len(document.text) - 1) == ("Guide",)


def test_text_document_has_no_heading_path(tmp_path: Path) -> None:
    source = tmp_path / "notes.txt"
    source.write_text("# not markdown here\nplain")
    document = load_document(source, tmp_path)
    assert document.title == "notes"
    assert document.heading_path_at(5) == ()


def test_pdf_document_records_page_spans(tmp_path: Path) -> None:
    source = tmp_path / "two.pdf"
    write_pdf(source, ["Alpha page text.", "Beta page text."])
    document = load_document(source, tmp_path)
    assert document.title == "Two pages"
    assert [page.number for page in document.pages] == [1, 2]
    assert document.page_at(document.text.index("Alpha")) == 1
    assert document.page_at(document.text.index("Beta")) == 2
    first = document.pages[0]
    assert document.text[first.start : first.end] == "Alpha page text."


def test_unknown_suffix_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "data.csv"
    source.write_text("a,b")
    with pytest.raises(UnsupportedFormatError):
        load_document(source, tmp_path)

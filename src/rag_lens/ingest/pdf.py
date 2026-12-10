from pathlib import Path

from pypdf import PdfReader

from rag_lens.ingest.cleaning import clean_pdf_page
from rag_lens.ingest.models import PageSpan

PAGE_SEPARATOR = "\n\n"


def read_pdf(path: Path) -> tuple[str, tuple[PageSpan, ...], str | None]:
    """Extract cleaned text, per-page character spans and the title from a PDF."""
    reader = PdfReader(path)
    parts: list[str] = []
    pages: list[PageSpan] = []
    position = 0
    for number, page in enumerate(reader.pages, start=1):
        page_text = clean_pdf_page(page.extract_text() or "")
        if not page_text:
            continue
        if parts:
            parts.append(PAGE_SEPARATOR)
            position += len(PAGE_SEPARATOR)
        parts.append(page_text)
        pages.append(PageSpan(number=number, start=position, end=position + len(page_text)))
        position += len(page_text)
    title = reader.metadata.title if reader.metadata else None
    return "".join(parts), tuple(pages), title

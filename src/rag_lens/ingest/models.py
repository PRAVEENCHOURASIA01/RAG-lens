from bisect import bisect_right
from enum import StrEnum

from rag_lens.schema import StrictModel


class DocumentFormat(StrEnum):
    MARKDOWN = "markdown"
    TEXT = "text"
    HTML = "html"
    PDF = "pdf"


class Section(StrictModel):
    """A run of document text that sits under one heading path."""

    heading_path: tuple[str, ...]
    start: int
    end: int


class PageSpan(StrictModel):
    """The character range of one PDF page inside the document text."""

    number: int
    start: int
    end: int


class Document(StrictModel):
    """A cleaned source document. All offsets refer to positions in ``text``."""

    doc_id: str
    source_path: str
    format: DocumentFormat
    title: str
    text: str
    content_hash: str
    sections: tuple[Section, ...]
    pages: tuple[PageSpan, ...] = ()

    def heading_path_at(self, offset: int) -> tuple[str, ...]:
        """Return the heading path of the section that contains ``offset``."""
        position = bisect_right([section.start for section in self.sections], offset) - 1
        if position < 0:
            return ()
        return self.sections[position].heading_path

    def page_at(self, offset: int) -> int | None:
        """Return the 1-based PDF page that contains ``offset``, or None for non-PDF text."""
        if not self.pages:
            return None
        position = bisect_right([page.start for page in self.pages], offset) - 1
        return self.pages[max(position, 0)].number

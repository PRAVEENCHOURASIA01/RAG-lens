import hashlib
from pathlib import Path

from rag_lens.ingest.cleaning import normalize_text
from rag_lens.ingest.html import html_to_text
from rag_lens.ingest.models import Document, DocumentFormat, PageSpan, Section
from rag_lens.ingest.pdf import read_pdf
from rag_lens.ingest.structure import extract_sections

SUFFIX_FORMATS = {
    ".md": DocumentFormat.MARKDOWN,
    ".markdown": DocumentFormat.MARKDOWN,
    ".txt": DocumentFormat.TEXT,
    ".html": DocumentFormat.HTML,
    ".htm": DocumentFormat.HTML,
    ".pdf": DocumentFormat.PDF,
}


class UnsupportedFormatError(ValueError):
    """Raised when a file's suffix has no loader."""


def detect_format(path: Path) -> DocumentFormat:
    """Map a file suffix to a document format."""
    try:
        return SUFFIX_FORMATS[path.suffix.lower()]
    except KeyError as error:
        raise UnsupportedFormatError(f"No loader for {path.suffix!r} files: {path}") from error


def hash_bytes(content: bytes) -> str:
    """SHA-256 of the raw file bytes, used to detect changed files."""
    return hashlib.sha256(content).hexdigest()


def _extract(
    path: Path, file_format: DocumentFormat, raw: bytes
) -> tuple[str, tuple[PageSpan, ...], str | None]:
    if file_format is DocumentFormat.PDF:
        return read_pdf(path)
    decoded = raw.decode("utf-8", errors="replace")
    if file_format is DocumentFormat.HTML:
        return normalize_text(html_to_text(decoded)), (), None
    return normalize_text(decoded), (), None


def _sections(text: str, file_format: DocumentFormat) -> tuple[Section, ...]:
    if file_format in {DocumentFormat.MARKDOWN, DocumentFormat.HTML}:
        return extract_sections(text)
    return (Section(heading_path=(), start=0, end=len(text)),)


def _title(sections: tuple[Section, ...], metadata_title: str | None, path: Path) -> str:
    if metadata_title:
        return metadata_title
    for section in sections:
        if section.heading_path:
            return section.heading_path[0]
    return path.stem


def load_document(path: Path, corpus_root: Path) -> Document:
    """Load, clean and describe one file. ``doc_id`` is its path relative to the corpus root."""
    file_format = detect_format(path)
    raw = path.read_bytes()
    text, pages, metadata_title = _extract(path, file_format, raw)
    sections = _sections(text, file_format)
    return Document(
        doc_id=path.relative_to(corpus_root).as_posix(),
        source_path=path.as_posix(),
        format=file_format,
        title=_title(sections, metadata_title, path),
        text=text,
        content_hash=hash_bytes(raw),
        sections=sections,
        pages=pages,
    )

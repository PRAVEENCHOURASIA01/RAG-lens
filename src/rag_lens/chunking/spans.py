import hashlib
from typing import NamedTuple, Protocol

from rag_lens.chunking.models import Chunk
from rag_lens.chunking.tokens import TokenIndex
from rag_lens.ingest.models import Document


class Span(NamedTuple):
    start: int
    end: int


class Chunker(Protocol):
    """Splits one document into chunks."""

    @property
    def signature(self) -> str: ...

    def chunk(self, document: Document) -> list[Chunk]: ...


def trim(text: str, span: Span) -> Span | None:
    """Shrink a span so it neither starts nor ends with whitespace; None if nothing is left."""
    start, end = span
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return Span(start, end) if end > start else None


def token_windows(index: TokenIndex, span: Span, size: int, overlap: int = 0) -> list[Span]:
    """Cut a span into windows of at most ``size`` tokens, each sharing about ``overlap`` tokens.

    Window edges are moved back so they do not fall inside a word, which matters for sub-word
    tokenizers: a word cut in half is re-tokenized into more pieces than it had in place.
    """
    first, last = index.bounds(*span)
    tokens = index.tokens
    windows: list[Span] = []
    start = first
    while start < last:
        end = min(start + size, last)
        end = index.word_boundary_at_or_before(end, floor=start + 1)
        windows.append(Span(tokens[start].start, tokens[end - 1].end))
        if end == last:
            break
        next_start = max(end - overlap, start + 1)
        start = index.word_boundary_at_or_before(next_start, floor=start + 1)
    return windows


def chunk_id(document: Document, signature: str, span: Span) -> str:
    key = f"{document.content_hash}|{signature}|{span.start}|{span.end}"
    return hashlib.sha256(key.encode()).hexdigest()[:16]


def build_chunks(
    document: Document, signature: str, spans: list[Span], index: TokenIndex
) -> list[Chunk]:
    """Turn character spans into Chunk records with ids, token counts, headings and pages."""
    trimmed = [result for span in spans if (result := trim(document.text, span)) is not None]
    return [
        Chunk(
            chunk_id=chunk_id(document, signature, span),
            doc_id=document.doc_id,
            strategy=signature,
            index=position,
            text=document.text[span.start : span.end],
            start=span.start,
            end=span.end,
            token_count=index.count(span.start, span.end),
            heading_path=document.heading_path_at(span.start),
            page_start=document.page_at(span.start),
            page_end=document.page_at(span.end - 1),
        )
        for position, span in enumerate(trimmed)
    ]

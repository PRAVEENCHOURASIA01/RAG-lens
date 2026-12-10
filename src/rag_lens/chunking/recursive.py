from collections.abc import Callable

from rag_lens.chunking.models import Chunk
from rag_lens.chunking.segments import split_blocks, split_lines, split_units
from rag_lens.chunking.spans import Span, build_chunks, token_windows, trim
from rag_lens.chunking.tokens import TokenIndex, Tokenizer
from rag_lens.ingest.models import Document, Section
from rag_lens.ingest.structure import ATX_HEADING

Splitter = Callable[[str, Span], list[Span]]


def by_blocks(text: str, span: Span) -> list[Span]:
    return [Span(block.start, block.end) for block in split_blocks(text, span)]


def has_body(text: str, section: Section) -> bool:
    """True when a section holds more than its own heading line."""
    body = text[section.start : section.end].strip()
    first_line, _, rest = body.partition("\n")
    return bool(rest.strip()) or not ATX_HEADING.match(first_line)


def section_spans(document: Document) -> list[Span]:
    """Section spans, where a heading with no body joins the section that follows it."""
    spans: list[Span] = []
    pending_start: int | None = None
    for section in document.sections:
        start = section.start if pending_start is None else pending_start
        if has_body(document.text, section):
            spans.append(Span(start, section.end))
            pending_start = None
        else:
            pending_start = start
    if pending_start is not None:
        spans.append(Span(pending_start, len(document.text)))
    return spans


def by_units(text: str, span: Span) -> list[Span]:
    return [unit for block in split_blocks(text, span) for unit in split_units(text, block)]


class RecursiveChunker:
    """Split by structure, from coarse to fine, then merge neighbours back up to ``size`` tokens.

    Levels: section (never crossed), block (paragraph, list, table, code), sentence or list item,
    line, and finally fixed token windows for anything still too long.
    """

    def __init__(self, size: int, tokenizer: Tokenizer) -> None:
        self.size = size
        self.tokenizer = tokenizer
        self.levels: tuple[Splitter, ...] = (by_blocks, by_units, split_lines)

    @property
    def signature(self) -> str:
        return f"recursive-{self.size}"

    def chunk(self, document: Document) -> list[Chunk]:
        index = TokenIndex(document.text, self.tokenizer)
        spans: list[Span] = []
        for section in section_spans(document):
            spans.extend(self._split(document.text, section, 0, index))
        return build_chunks(document, self.signature, spans, index)

    def _split(self, text: str, span: Span, level: int, index: TokenIndex) -> list[Span]:
        trimmed = trim(text, span)
        if trimmed is None:
            return []
        if index.count(*trimmed) <= self.size:
            return [trimmed]
        if level >= len(self.levels):
            return token_windows(index, trimmed, self.size)
        pieces = self.levels[level](text, trimmed)
        refined = [part for piece in pieces for part in self._split(text, piece, level + 1, index)]
        return self._merge(refined, index)

    def _merge(self, spans: list[Span], index: TokenIndex) -> list[Span]:
        merged: list[Span] = []
        for span in spans:
            if merged and index.count(merged[-1].start, span.end) <= self.size:
                merged[-1] = Span(merged[-1].start, span.end)
            else:
                merged.append(span)
        return merged

import re
from enum import StrEnum
from typing import NamedTuple

from rag_lens.chunking.spans import Span
from rag_lens.ingest.structure import ATX_HEADING, CODE_FENCE, iter_lines

LIST_ITEM = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s")
SENTENCE_END = re.compile(r"[.!?][\"'\u201d\u2019)\]]*\s+")
SENTENCE_STARTERS = "\"'\u201c\u2018(`*[_"
ABBREVIATIONS = frozenset(
    {"e.g", "i.e", "etc", "vs", "mr", "mrs", "ms", "dr", "prof", "fig", "no", "cf", "al", "approx"}
)


class BlockKind(StrEnum):
    HEADING = "heading"
    CODE = "code"
    LIST = "list"
    TABLE = "table"
    PARAGRAPH = "paragraph"


class Block(NamedTuple):
    start: int
    end: int
    kind: BlockKind


def classify_line(line: str) -> BlockKind:
    if LIST_ITEM.match(line):
        return BlockKind.LIST
    if line.lstrip().startswith("|"):
        return BlockKind.TABLE
    return BlockKind.PARAGRAPH


class _BlockBuilder:
    def __init__(self) -> None:
        self.blocks: list[Block] = []
        self.start: int | None = None
        self.end = 0
        self.kind = BlockKind.PARAGRAPH

    def open(self, start: int, end: int, kind: BlockKind) -> None:
        self.close()
        self.start, self.end, self.kind = start, end, kind

    def extend(self, end: int) -> None:
        self.end = end

    def close(self) -> None:
        if self.start is not None:
            self.blocks.append(Block(self.start, self.end, self.kind))
        self.start = None


def split_blocks(text: str, span: Span) -> list[Block]:
    """Split a span into Markdown-style blocks: headings, fenced code, lists, tables, paragraphs."""
    builder = _BlockBuilder()
    inside_fence = False
    for line_start, line_end in iter_lines(text, span.start, span.end):
        line = text[line_start:line_end]
        if inside_fence:
            builder.extend(line_end)
            inside_fence = not CODE_FENCE.match(line)
            if not inside_fence:
                builder.close()
        elif CODE_FENCE.match(line):
            builder.open(line_start, line_end, BlockKind.CODE)
            inside_fence = True
        elif not line.strip():
            builder.close()
        elif ATX_HEADING.match(line):
            builder.open(line_start, line_end, BlockKind.HEADING)
            builder.close()
        else:
            _add_text_line(builder, line, line_start, line_end)
    builder.close()
    return builder.blocks


def _add_text_line(builder: _BlockBuilder, line: str, line_start: int, line_end: int) -> None:
    kind = classify_line(line)
    starts_new_kind = kind is not BlockKind.PARAGRAPH and kind is not builder.kind
    if builder.start is None or starts_new_kind:
        builder.open(line_start, line_end, kind)
    else:
        builder.extend(line_end)


def _starts_sentence(character: str) -> bool:
    return character.isupper() or character.isdigit() or character in SENTENCE_STARTERS


def _is_abbreviation(text: str, sentence_start: int, punctuation: int) -> bool:
    words = text[sentence_start:punctuation].split()
    if not words:
        return False
    word = words[-1].lower().lstrip("\"'([")
    return word in ABBREVIATIONS or (len(word) == 1 and word.isalpha())


def split_sentences(text: str, span: Span) -> list[Span]:
    """Split prose into sentences, skipping abbreviations such as "e.g." and initials."""
    sentences: list[Span] = []
    current = span.start
    for match in SENTENCE_END.finditer(text, span.start, span.end):
        following = match.end()
        if following >= span.end:
            break
        if not _starts_sentence(text[following]) or _is_abbreviation(text, current, match.start()):
            continue
        sentences.append(Span(current, match.end()))
        current = following
    sentences.append(Span(current, span.end))
    return sentences


def split_lines(text: str, span: Span) -> list[Span]:
    return [Span(start, end) for start, end in iter_lines(text, span.start, span.end)]


def split_list_items(text: str, span: Span) -> list[Span]:
    """Split a list into items; indented continuation lines stay with their item."""
    items: list[Span] = []
    for start, end in iter_lines(text, span.start, span.end):
        if items and not LIST_ITEM.match(text[start:end]):
            items[-1] = Span(items[-1].start, end)
        else:
            items.append(Span(start, end))
    return items


def split_units(text: str, block: Block) -> list[Span]:
    """The smallest pieces a block should be split into without breaking meaning."""
    span = Span(block.start, block.end)
    if block.kind in {BlockKind.HEADING, BlockKind.CODE}:
        return [span]
    if block.kind is BlockKind.LIST:
        return split_list_items(text, span)
    if block.kind is BlockKind.TABLE:
        return split_lines(text, span)
    return split_sentences(text, span)

import re
from collections.abc import Iterator

from rag_lens.ingest.models import Section

ATX_HEADING = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)[ \t#]*$")
CODE_FENCE = re.compile(r"^ {0,3}(```|~~~)")
INLINE_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
INLINE_MARKERS = re.compile(r"`|\*\*|(?<!\w)\*|\*(?!\w)")


def iter_lines(text: str, start: int = 0, end: int | None = None) -> Iterator[tuple[int, int]]:
    """Yield ``(line_start, line_end)`` offsets for each line, excluding the newline."""
    stop = len(text) if end is None else end
    position = start
    while position < stop:
        newline = text.find("\n", position, stop)
        line_end = stop if newline == -1 else newline
        yield position, line_end
        position = line_end + 1


def heading_title(raw: str) -> str:
    """Strip inline Markdown from a heading so it reads as plain text."""
    return INLINE_MARKERS.sub("", INLINE_LINK.sub(r"\1", raw)).strip()


def iter_headings(text: str) -> Iterator[tuple[int, int, str]]:
    """Yield ``(line_start, level, title)`` for ATX headings outside fenced code blocks."""
    inside_fence = False
    for line_start, line_end in iter_lines(text):
        line = text[line_start:line_end]
        if CODE_FENCE.match(line):
            inside_fence = not inside_fence
            continue
        if inside_fence:
            continue
        match = ATX_HEADING.match(line)
        if match:
            yield line_start, len(match.group(1)), heading_title(match.group(2))


def extract_sections(text: str) -> tuple[Section, ...]:
    """Partition the text into sections, one per Markdown heading, keeping the heading path."""
    boundaries: list[tuple[int, tuple[str, ...]]] = [(0, ())]
    stack: list[tuple[int, str]] = []
    for line_start, level, title in iter_headings(text):
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        boundaries.append((line_start, tuple(name for _, name in stack)))
    sections = []
    for position, (start, path) in enumerate(boundaries):
        end = boundaries[position + 1][0] if position + 1 < len(boundaries) else len(text)
        if end > start:
            sections.append(Section(heading_path=path, start=start, end=end))
    return tuple(sections) or (Section(heading_path=(), start=0, end=len(text)),)

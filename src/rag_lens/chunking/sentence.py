from rag_lens.chunking.models import Chunk
from rag_lens.chunking.segments import split_blocks, split_units
from rag_lens.chunking.spans import Span, build_chunks, token_windows
from rag_lens.chunking.tokens import TokenIndex, Tokenizer
from rag_lens.ingest.models import Document


def sentence_units(text: str, index: TokenIndex, max_tokens: int) -> list[Span]:
    """Sentences, list items, table rows and code blocks, each at most ``max_tokens`` tokens."""
    units: list[Span] = []
    for block in split_blocks(text, Span(0, len(text))):
        for unit in split_units(text, block):
            if index.count(*unit) > max_tokens:
                units.extend(token_windows(index, unit, max_tokens))
            else:
                units.append(unit)
    return units


def pack_units(units: list[Span], index: TokenIndex, size: int) -> list[tuple[int, int]]:
    """Greedily group consecutive units into ``[first, last)`` ranges of at most ``size`` tokens."""
    groups: list[tuple[int, int]] = []
    first = 0
    while first < len(units):
        last = first + 1
        while last < len(units) and index.count(units[first].start, units[last].end) <= size:
            last += 1
        groups.append((first, last))
        first = last
    return groups


class SentenceChunker:
    """Whole sentences packed up to ``size`` tokens, repeating trailing sentences as overlap."""

    def __init__(self, size: int, overlap: int, tokenizer: Tokenizer) -> None:
        self.size = size
        self.overlap = overlap
        self.tokenizer = tokenizer

    @property
    def signature(self) -> str:
        return f"sentence-{self.size}-{self.overlap}"

    def chunk(self, document: Document) -> list[Chunk]:
        index = TokenIndex(document.text, self.tokenizer)
        units = sentence_units(document.text, index, self.size)
        spans: list[Span] = []
        first = 0
        while first < len(units):
            last = first + 1
            while (
                last < len(units) and index.count(units[first].start, units[last].end) <= self.size
            ):
                last += 1
            spans.append(Span(units[first].start, units[last - 1].end))
            if last == len(units):
                break
            first = self._next_start(units, first, last, index)
        return build_chunks(document, self.signature, spans, index)

    def _next_start(self, units: list[Span], first: int, last: int, index: TokenIndex) -> int:
        candidate = last
        while (
            candidate - 1 > first
            and index.count(units[candidate - 1].start, units[last - 1].end) <= self.overlap
        ):
            candidate -= 1
        return candidate

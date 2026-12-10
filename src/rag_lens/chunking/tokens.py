import re
from bisect import bisect_left, bisect_right
from typing import NamedTuple, Protocol

WORD_OR_SYMBOL = re.compile(r"\w+|[^\w\s]")


class Token(NamedTuple):
    text: str
    start: int
    end: int


class Tokenizer(Protocol):
    """Splits text into tokens that keep their character offsets."""

    @property
    def name(self) -> str: ...

    def tokenize(self, text: str) -> list[Token]: ...


class RegexTokenizer:
    """Every run of letters/digits/underscore is a token, and so is every other visible symbol.

    This approximates, but is not, the sub-word tokenizer an embedding model uses.
    """

    name = "regex-word-symbol"

    def tokenize(self, text: str) -> list[Token]:
        return [Token(m.group(), m.start(), m.end()) for m in WORD_OR_SYMBOL.finditer(text)]


class TokenIndex:
    """Tokens of one text, with fast counting of the tokens inside any character span."""

    def __init__(self, text: str, tokenizer: Tokenizer) -> None:
        self.text = text
        self.tokens = tokenizer.tokenize(text)
        self._starts = [token.start for token in self.tokens]
        self._ends = [token.end for token in self.tokens]

    def bounds(self, start: int, end: int) -> tuple[int, int]:
        """Index range ``[first, last)`` of tokens lying fully inside ``[start, end)``."""
        first = bisect_left(self._starts, start)
        last = bisect_right(self._ends, end)
        return first, max(first, last)

    def count(self, start: int, end: int) -> int:
        first, last = self.bounds(start, end)
        return last - first

    def splits_word(self, position: int) -> bool:
        """True when the boundary before token ``position`` falls inside a word."""
        if position <= 0 or position >= len(self.tokens):
            return False
        before, after = self.tokens[position - 1], self.tokens[position]
        return (
            before.end == after.start
            and self.text[before.end - 1].isalnum()
            and self.text[after.start].isalnum()
        )

    def word_boundary_at_or_before(self, position: int, floor: int) -> int:
        """Move a token boundary back until it no longer splits a word, staying above ``floor``.

        Returns ``position`` unchanged when every boundary down to ``floor`` splits a word.
        """
        candidate = position
        while candidate > floor and self.splits_word(candidate):
            candidate -= 1
        return position if self.splits_word(candidate) else candidate

import re
import unicodedata

from rag_lens.schema import StrictModel

WORD = re.compile(r"[^\W_]+(?:[._'-][^\W_]+)*|_+[^\W_]+(?:_[^\W_]+)*", re.UNICODE)
IDENTIFIER_PART = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+")
STOPWORD_TEXT = """
a an and are as at be but by can do does for from has have how i if in into is it its
me my no not of on or our so such than that the their then there these they this to
was we were what when where which who why will with you your
"""
STOPWORDS = frozenset(STOPWORD_TEXT.split())


class AnalyzerSettings(StrictModel):
    split_identifiers: bool = True
    remove_stopwords: bool = True
    stem_plurals: bool = True


def stem_plural(term: str) -> str:
    """A deliberately tiny stemmer: only English plural endings ("files" -> "file")."""
    if len(term) > 4 and term.endswith("ies"):
        return term[:-3] + "y"
    if len(term) > 3 and term.endswith("s") and not term.endswith(("ss", "us", "is")):
        return term[:-1]
    return term


def identifier_parts(word: str) -> list[str]:
    """Split snake_case, camelCase, dotted and dashed names into their words."""
    return [part for piece in re.split(r"[._'-]+", word) for part in IDENTIFIER_PART.findall(piece)]


class Analyzer:
    """Turns text into the terms BM25 counts.

    Steps: Unicode NFKC normalization, word extraction, optional identifier splitting
    (``read_project_file`` also yields ``read``, ``project``, ``file``), lowercasing, optional
    stopword removal and optional plural stemming. The same analyzer must process both the
    documents and the query, or their terms will not match.
    """

    def __init__(self, settings: AnalyzerSettings | None = None) -> None:
        self.settings = settings or AnalyzerSettings()

    def _words(self, text: str) -> list[str]:
        words: list[str] = []
        for match in WORD.finditer(unicodedata.normalize("NFKC", text)):
            word = match.group()
            words.append(word.lower())
            parts = identifier_parts(word) if self.settings.split_identifiers else []
            if len(parts) > 1:
                words.extend(part.lower() for part in parts)
        return words

    def analyze(self, text: str) -> list[str]:
        terms = self._words(text)
        if self.settings.remove_stopwords:
            terms = [term for term in terms if term not in STOPWORDS]
        if self.settings.stem_plurals:
            terms = [stem_plural(term) for term in terms]
        return terms

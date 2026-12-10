import math
from collections import Counter
from collections.abc import Sequence

from rag_lens.retrieval.analyzer import Analyzer
from rag_lens.retrieval.vector import Hits
from rag_lens.schema import StrictModel


class TermContribution(StrictModel):
    """How much one query term added to one document's BM25 score, and why."""

    term: str
    term_frequency: int
    document_frequency: int
    idf: float
    contribution: float


class BM25Index:
    """Okapi BM25, written out in full.

    score(D, Q) = sum over distinct query terms t of
        idf(t) * tf(t, D) * (k1 + 1) / (tf(t, D) + k1 * (1 - b + b * |D| / avgdl))
    idf(t) = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))

    tf is how often t occurs in D, df how many documents contain t, N the number of documents,
    |D| the document's length in terms and avgdl the average length. k1 limits how much repeated
    terms help (saturation); b controls how strongly long documents are penalized.
    """

    def __init__(
        self, texts: Sequence[str], analyzer: Analyzer, k1: float = 1.5, b: float = 0.75
    ) -> None:
        self.analyzer = analyzer
        self.k1 = k1
        self.b = b
        self.term_counts = [Counter(analyzer.analyze(text)) for text in texts]
        self.lengths = [sum(counts.values()) for counts in self.term_counts]
        self.average_length = (sum(self.lengths) / len(self.lengths)) if self.lengths else 0.0
        self.postings: dict[str, list[tuple[int, int]]] = {}
        for position, counts in enumerate(self.term_counts):
            for term, frequency in counts.items():
                self.postings.setdefault(term, []).append((position, frequency))

    @property
    def size(self) -> int:
        return len(self.term_counts)

    def idf(self, term: str) -> float:
        document_frequency = len(self.postings.get(term, ()))
        return math.log(1 + (self.size - document_frequency + 0.5) / (document_frequency + 0.5))

    def term_score(self, term: str, frequency: int, length: int) -> float:
        if frequency == 0:
            return 0.0
        relative_length = length / self.average_length if self.average_length else 0.0
        denominator = frequency + self.k1 * (1 - self.b + self.b * relative_length)
        return self.idf(term) * frequency * (self.k1 + 1) / denominator

    def scores(self, query: str, allowed: set[int] | None = None) -> dict[int, float]:
        """BM25 score of every document that contains at least one query term."""
        totals: dict[int, float] = {}
        for term in dict.fromkeys(self.analyzer.analyze(query)):
            for position, frequency in self.postings.get(term, ()):
                if allowed is not None and position not in allowed:
                    continue
                contribution = self.term_score(term, frequency, self.lengths[position])
                totals[position] = totals.get(position, 0.0) + contribution
        return totals

    def search(self, query: str, k: int, allowed: set[int] | None = None) -> Hits:
        """Top-k documents by score; ties are broken by position, so results are deterministic."""
        ranked = sorted(self.scores(query, allowed).items(), key=lambda item: (-item[1], item[0]))
        return ranked[:k]

    def explain(self, query: str, position: int) -> list[TermContribution]:
        """Each distinct query term's share of one document's score."""
        counts = self.term_counts[position]
        return [
            TermContribution(
                term=term,
                term_frequency=counts.get(term, 0),
                document_frequency=len(self.postings.get(term, ())),
                idf=self.idf(term),
                contribution=self.term_score(term, counts.get(term, 0), self.lengths[position]),
            )
            for term in dict.fromkeys(self.analyzer.analyze(query))
        ]

import math

import pytest

from rag_lens.retrieval.analyzer import Analyzer, AnalyzerSettings
from rag_lens.retrieval.bm25 import BM25Index

PLAIN = Analyzer(
    AnalyzerSettings(split_identifiers=False, remove_stopwords=False, stem_plurals=False)
)
DOCUMENTS = ["cat cat dog", "dog", "bird"]


def index(k1: float = 1.5, b: float = 0.75) -> BM25Index:
    return BM25Index(DOCUMENTS, PLAIN, k1=k1, b=b)


def test_idf_by_hand() -> None:
    assert index().idf("cat") == pytest.approx(math.log(1 + 2.5 / 1.5))
    assert index().idf("dog") == pytest.approx(math.log(1 + 1.5 / 2.5))
    assert index().idf("absent") == pytest.approx(math.log(1 + 3.5 / 0.5))


def test_scores_by_hand() -> None:
    average_length = 5 / 3
    cat_norm = 1 - 0.75 + 0.75 * 3 / average_length
    expected_cat = math.log(8 / 3) * 2 * 2.5 / (2 + 1.5 * cat_norm)
    [(position, score)] = index().search("cat", k=3)
    assert position == 0
    assert score == pytest.approx(expected_cat)


def test_shorter_document_wins_when_term_frequency_is_equal() -> None:
    idf = math.log(1.6)
    short = idf * 2.5 / (1 + 1.5 * (0.25 + 0.75 * 1 / (5 / 3)))
    long = idf * 2.5 / (1 + 1.5 * (0.25 + 0.75 * 3 / (5 / 3)))
    hits = index().search("dog", k=3)
    assert [position for position, _ in hits] == [1, 0]
    assert [score for _, score in hits] == pytest.approx([short, long])


def test_without_length_normalisation_equal_tf_scores_tie() -> None:
    scores = index(b=0.0).scores("dog")
    assert scores[0] == pytest.approx(scores[1])


def test_term_frequency_saturates() -> None:
    bm25 = BM25Index(["x " * 1, "x " * 10, "x " * 100, "y"], PLAIN, k1=1.5, b=0.0)
    one, ten, hundred = (bm25.term_score("x", tf, 1) for tf in (1, 10, 100))
    assert one < ten < hundred < bm25.idf("x") * (1.5 + 1)


def test_scores_add_over_distinct_query_terms_and_explain_matches() -> None:
    bm25 = index()
    total = bm25.scores("cat dog dog")[0]
    parts = bm25.explain("cat dog dog", 0)
    assert [part.term for part in parts] == ["cat", "dog"]
    assert sum(part.contribution for part in parts) == pytest.approx(total)


def test_unknown_terms_and_filters() -> None:
    assert index().search("unicorn", k=3) == []
    assert [position for position, _ in index().search("dog", k=3, allowed={0, 2})] == [0]

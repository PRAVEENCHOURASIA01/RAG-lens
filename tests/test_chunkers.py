import numpy as np
import pytest

from fakes import PieceTokenizer, TopicEmbedder
from helpers import make_document
from rag_lens.chunking.factory import EmbedderRequiredError, build_chunker
from rag_lens.chunking.fixed import FixedSizeChunker
from rag_lens.chunking.recursive import RecursiveChunker
from rag_lens.chunking.semantic import SemanticChunker, adjacent_distances, breakpoints
from rag_lens.chunking.sentence import SentenceChunker
from rag_lens.chunking.tokens import RegexTokenizer
from rag_lens.config import ChunkingSettings

TOKENIZER = RegexTokenizer()
FOUR_SENTENCES = "Aa bb cc. Dd ee ff. Gg hh ii. Jj kk ll."


def chunk_texts(
    chunker: FixedSizeChunker | RecursiveChunker | SentenceChunker, text: str
) -> list[str]:
    return [chunk.text for chunk in chunker.chunk(make_document(text))]


def test_fixed_windows_share_overlap_tokens() -> None:
    chunker = FixedSizeChunker(size=3, overlap=1, tokenizer=TOKENIZER)
    assert chunk_texts(chunker, "a b c d e f g") == ["a b c", "c d e", "e f g"]


def test_fixed_without_overlap_keeps_the_short_tail() -> None:
    chunker = FixedSizeChunker(size=3, overlap=0, tokenizer=TOKENIZER)
    assert chunk_texts(chunker, "a b c d e f g") == ["a b c", "d e f", "g"]


def test_fixed_rejects_overlap_not_smaller_than_size() -> None:
    with pytest.raises(ValueError, match="overlap"):
        FixedSizeChunker(size=3, overlap=3, tokenizer=TOKENIZER)


def test_recursive_never_crosses_a_section_boundary() -> None:
    chunker = RecursiveChunker(size=50, tokenizer=TOKENIZER)
    chunks = chunker.chunk(make_document("# A\n\nOne two three.\n\n# B\n\nFour five."))
    assert [chunk.text for chunk in chunks] == ["# A\n\nOne two three.", "# B\n\nFour five."]
    assert [chunk.heading_path for chunk in chunks] == [("A",), ("B",)]


def test_recursive_falls_back_to_sentences_then_merges_up_to_size() -> None:
    chunker = RecursiveChunker(size=8, tokenizer=TOKENIZER)
    text = "One two three. Four five six. Seven eight nine."
    assert chunk_texts(chunker, text) == ["One two three. Four five six.", "Seven eight nine."]


def test_recursive_joins_a_heading_without_body_to_the_next_section() -> None:
    chunker = RecursiveChunker(size=50, tokenizer=TOKENIZER)
    chunks = chunker.chunk(make_document("# Parent\n## Child\nbody text"))
    assert [chunk.text for chunk in chunks] == ["# Parent\n## Child\nbody text"]


def test_sentence_chunks_repeat_trailing_sentences_as_overlap() -> None:
    chunker = SentenceChunker(size=8, overlap=4, tokenizer=TOKENIZER)
    assert chunk_texts(chunker, FOUR_SENTENCES) == [
        "Aa bb cc. Dd ee ff.",
        "Dd ee ff. Gg hh ii.",
        "Gg hh ii. Jj kk ll.",
    ]


def test_sentence_chunks_without_overlap() -> None:
    chunker = SentenceChunker(size=8, overlap=0, tokenizer=TOKENIZER)
    assert chunk_texts(chunker, FOUR_SENTENCES) == ["Aa bb cc. Dd ee ff.", "Gg hh ii. Jj kk ll."]


def test_semantic_distance_and_breakpoints_by_hand() -> None:
    vectors = np.array([[1, 0], [1, 0], [0, 1], [0, 1]], dtype=np.float32)
    distances = adjacent_distances(vectors)
    assert distances.tolist() == pytest.approx([0.0, 1.0, 0.0])
    assert breakpoints(distances, percentile=50) == [2]


def test_semantic_chunker_splits_where_the_topic_changes() -> None:
    chunker = SemanticChunker(100, 50.0, TOKENIZER, TopicEmbedder())
    chunks = chunker.chunk(make_document("Cats purr. Cats nap. Cars honk. Cars race."))
    assert [chunk.text for chunk in chunks] == ["Cats purr. Cats nap.", "Cars honk. Cars race."]
    assert chunker.signature == "semantic-100-p50-topic-fake"


def test_semantic_chunking_requires_an_embedder() -> None:
    with pytest.raises(EmbedderRequiredError):
        build_chunker(ChunkingSettings(strategy="semantic"))


def test_chunk_records_offsets_tokens_and_stable_ids() -> None:
    document = make_document("# T\n\nalpha beta gamma delta")
    chunker = FixedSizeChunker(size=4, overlap=0, tokenizer=TOKENIZER)
    first, second = chunker.chunk(document), chunker.chunk(document)
    assert [c.chunk_id for c in first] == [c.chunk_id for c in second]
    for chunk in first:
        assert document.text[chunk.start : chunk.end] == chunk.text
    assert [c.token_count for c in first] == [4, 2]


def test_windows_do_not_end_inside_a_word() -> None:
    chunker = FixedSizeChunker(size=2, overlap=0, tokenizer=PieceTokenizer())
    assert chunk_texts(chunker, "aa bbcc dd") == ["aa", "bbcc", "dd"]


def test_a_word_longer_than_a_window_is_still_cut() -> None:
    chunker = FixedSizeChunker(size=2, overlap=0, tokenizer=PieceTokenizer())
    assert chunk_texts(chunker, "aabbccdd") == ["aabb", "ccdd"]

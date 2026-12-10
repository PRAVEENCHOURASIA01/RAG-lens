from pathlib import Path

import numpy as np

from fakes import TopicEmbedder
from rag_lens.embeddings.cache import CachedEmbedder, EmbeddingCache


def test_each_distinct_text_is_embedded_once_and_survives_reopening(tmp_path: Path) -> None:
    inner = TopicEmbedder()
    cached = CachedEmbedder(inner, EmbeddingCache(tmp_path / "e.sqlite"))
    first = cached.embed(["a cat", "a dog", "a cat"])
    assert inner.calls == [["a cat", "a dog"]]
    assert (cached.hits, cached.misses) == (0, 2)
    assert first.tolist() == [[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]

    reopened = CachedEmbedder(inner, EmbeddingCache(tmp_path / "e.sqlite"))
    second = reopened.embed(["a dog", "a cat"])
    assert inner.calls == [["a cat", "a dog"]]
    assert reopened.hits == 2
    assert np.array_equal(second, first[[1, 0]])


def test_queries_are_never_served_from_the_cache(tmp_path: Path) -> None:
    inner = TopicEmbedder()
    cached = CachedEmbedder(inner, EmbeddingCache(tmp_path / "e.sqlite"))
    cached.embed(["a cat"])
    cached.embed_queries(["a cat"])
    cached.embed_queries(["a cat"])
    assert len(inner.calls) == 3


def test_models_do_not_share_cache_entries(tmp_path: Path) -> None:
    cache = EmbeddingCache(tmp_path / "e.sqlite")
    cache.put_many("model-a", {"k": np.ones(2, dtype=np.float32)})
    assert cache.get_many("model-b", ["k"]) == {}
    assert cache.count("model-a") == 1

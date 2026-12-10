import math

import numpy as np
import pytest

from rag_lens.retrieval.lance_index import LanceIndex, partitions_for
from rag_lens.retrieval.vector import NumpyIndex, cosine_similarity, top_k


def vectors(rows: list[list[float]]) -> np.ndarray:
    return np.array(rows, dtype=np.float32)


def test_cosine_similarity_by_hand() -> None:
    a, b = vectors([[1, 0]])[0], vectors([[1, 1]])[0]
    assert cosine_similarity(a, b) == pytest.approx(1 / math.sqrt(2))
    assert cosine_similarity(a, a * 5) == pytest.approx(1.0)
    assert cosine_similarity(a, vectors([[0, 0]])[0]) == 0.0


def test_brute_force_ranks_by_cosine_not_by_length() -> None:
    index = NumpyIndex(vectors([[1, 0], [0, 1], [10, 10]]))
    hits = index.search(vectors([[1, 0.1]])[0], k=3)
    assert [position for position, _ in hits] == [0, 2, 1]
    assert [score for _, score in hits] == pytest.approx(
        [1 / math.sqrt(1.01), 1.1 / (math.sqrt(2) * math.sqrt(1.01)), 0.1 / math.sqrt(1.01)]
    )


def test_top_k_breaks_ties_by_position_and_caps_k() -> None:
    scores = np.array([0.5, 0.9, 0.5, 0.9], dtype=np.float32)
    assert [position for position, _ in top_k(scores, 3)] == [1, 3, 0]
    assert len(top_k(scores, 10)) == 4
    assert top_k(scores, 0) == []


def clustered(
    seed: int, clusters: int = 8, per_cluster: int = 50, dimensions: int = 32
) -> np.ndarray:
    generator = np.random.default_rng(seed)
    centres = generator.standard_normal((clusters, dimensions))
    noise = 0.1 * generator.standard_normal((clusters * per_cluster, dimensions))
    return (np.repeat(centres, per_cluster, axis=0) + noise).astype(np.float32)


def test_lancedb_flat_matches_brute_force() -> None:
    data = clustered(seed=1)
    exact, lance = NumpyIndex(data), LanceIndex(data, "flat")
    for query in data[::40]:
        expected, found = exact.search(query, 5), lance.search(query, 5)
        assert [p for p, _ in found] == [p for p, _ in expected]
        assert [s for _, s in found] == pytest.approx([s for _, s in expected], abs=1e-5)


def test_lancedb_hnsw_finds_most_true_neighbours() -> None:
    data = clustered(seed=2)
    exact, lance = NumpyIndex(data), LanceIndex(data, "hnsw", refine_factor=10)
    recalls = []
    for query in data[::20]:
        truth = {p for p, _ in exact.search(query, 10)}
        recalls.append(len(truth & {p for p, _ in lance.search(query, 10)}) / 10)
    assert np.mean(recalls) >= 0.9


def test_ivf_partitions_scale_with_rows() -> None:
    assert [partitions_for(rows) for rows in (10, 4096, 100_000)] == [1, 1, 24]

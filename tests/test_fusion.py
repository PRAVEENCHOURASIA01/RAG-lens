import pytest

from rag_lens.retrieval.fusion import reciprocal_rank_fusion


def test_rrf_by_hand() -> None:
    fused = reciprocal_rank_fusion({"dense": [10, 20, 30], "bm25": [20, 40]}, k=60)
    assert [hit.position for hit in fused] == [20, 10, 40, 30]
    by_position = {hit.position: hit for hit in fused}
    assert by_position[20].score == pytest.approx(1 / 62 + 1 / 61)
    assert by_position[10].score == pytest.approx(1 / 61)
    assert by_position[40].score == pytest.approx(1 / 62)
    assert by_position[20].ranks == {"dense": 2, "bm25": 1}


def test_ties_prefer_the_better_single_rank_then_position() -> None:
    fused = reciprocal_rank_fusion({"a": [1, 2], "b": [3, 4]}, k=60)
    assert [hit.position for hit in fused] == [1, 3, 2, 4]


def test_smaller_k_rewards_top_ranks_more() -> None:
    rankings = {"a": [1, 2, 3], "b": [3, 2, 1]}
    assert reciprocal_rank_fusion(rankings, k=1)[-1].position == 2
    assert reciprocal_rank_fusion(rankings, k=1000)[0].position == 1

from rag_lens.schema import StrictModel


class FusedHit(StrictModel):
    """A position after fusion, with the rank it had in each input ranking (1-based)."""

    position: int
    score: float
    ranks: dict[str, int]


def reciprocal_rank_fusion(rankings: dict[str, list[int]], k: int = 60) -> list[FusedHit]:
    """Reciprocal Rank Fusion: score(d) = sum over rankings r of 1 / (k + rank_r(d)).

    Only ranks are used, never raw scores, so retrievers whose scores live on different scales
    (cosine similarity, BM25) can be combined. A larger ``k`` flattens the advantage of the top
    ranks. Ties are broken by the best single rank, then by position.
    """
    ranks: dict[int, dict[str, int]] = {}
    for name, positions in rankings.items():
        for rank, position in enumerate(positions, start=1):
            ranks.setdefault(position, {}).setdefault(name, rank)
    fused = [
        FusedHit(
            position=position,
            score=sum(1.0 / (k + rank) for rank in by_name.values()),
            ranks=by_name,
        )
        for position, by_name in ranks.items()
    ]
    return sorted(fused, key=lambda hit: (-hit.score, min(hit.ranks.values()), hit.position))

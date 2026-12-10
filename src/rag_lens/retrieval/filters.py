from collections.abc import Sequence

from rag_lens.chunking.models import Chunk


def allowed_positions(chunks: Sequence[Chunk], source_prefixes: Sequence[str]) -> set[int] | None:
    """Positions of chunks whose document starts with an allowed prefix; None means no filter.

    This stands in for access control: a user who may only read ``devops-mcp/`` gets
    ``("devops-mcp/",)``. The filter is applied before ranking (pre-filtering), so forbidden
    chunks can neither be returned nor take a top-k slot from an allowed one.
    """
    if not source_prefixes:
        return None
    return {
        position
        for position, chunk in enumerate(chunks)
        if chunk.doc_id.startswith(tuple(source_prefixes))
    }

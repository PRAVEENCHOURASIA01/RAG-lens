import tempfile
from pathlib import Path
from typing import cast

import lancedb
import numpy as np
import pyarrow as pa
from lancedb.index import IvfHnswSq
from lancedb.query import LanceVectorQueryBuilder
from numpy.typing import NDArray

from rag_lens.embeddings.base import Matrix, normalize_rows
from rag_lens.retrieval.vector import Hits

ROWS_PER_PARTITION = 4096
DEFAULT_NPROBES = 20


def partitions_for(rows: int) -> int:
    """Number of IVF clusters: about one per 4096 vectors, and at least one."""
    return max(1, rows // ROWS_PER_PARTITION)


def vectors_table(vectors: Matrix) -> pa.Table:
    unit = np.ascontiguousarray(normalize_rows(vectors))
    flat = pa.array(unit.ravel(), type=pa.float32())
    column = pa.FixedSizeListArray.from_arrays(flat, int(unit.shape[1]))
    return pa.table({"position": pa.array(np.arange(unit.shape[0]), pa.int64()), "vector": column})


class LanceIndex:
    """A LanceDB table of unit vectors searched by cosine distance.

    ``flat`` has no index, so LanceDB compares the query with every row (exact). ``hnsw`` builds
    an IVF_HNSW_SQ index: vectors are clustered (IVF), each cluster gets a navigable graph (HNSW)
    and vectors are compressed to 8-bit scalars (SQ), so results are approximate. ``nprobes`` is
    how many clusters are searched; ``refine_factor`` re-scores that many times ``k`` candidates
    with the full-precision vectors.
    """

    def __init__(
        self,
        vectors: Matrix,
        kind: str = "flat",
        directory: Path | None = None,
        nprobes: int = DEFAULT_NPROBES,
        refine_factor: int | None = None,
    ) -> None:
        if kind not in {"flat", "hnsw"}:
            raise ValueError(f"Unknown LanceDB index kind: {kind}")
        self._temporary = tempfile.TemporaryDirectory() if directory is None else None
        location = Path(self._temporary.name) if self._temporary else directory
        self.kind = kind
        self.name = f"lancedb-{kind}"
        self.nprobes = nprobes
        self.refine_factor = refine_factor
        self._rows = int(vectors.shape[0])
        connection = lancedb.connect(str(location))
        self._table = connection.create_table(
            "chunks", data=vectors_table(vectors), mode="overwrite"
        )
        if kind == "hnsw":
            config = IvfHnswSq(distance_type="cosine", num_partitions=partitions_for(self._rows))
            self._table.create_index("vector", config=config)

    @property
    def size(self) -> int:
        return self._rows

    def search(self, query: NDArray[np.float32], k: int, allowed: set[int] | None = None) -> Hits:
        if allowed is not None and not allowed:
            return []
        unit_query = normalize_rows(query.reshape(1, -1))[0]
        builder = cast(LanceVectorQueryBuilder, self._table.search(unit_query))
        request = builder.distance_type("cosine").limit(min(k, self._rows))
        if allowed is not None:
            positions = ", ".join(str(int(position)) for position in sorted(allowed))
            request = request.where(f"position IN ({positions})", prefilter=True)
        if self.kind == "hnsw":
            request = request.nprobes(self.nprobes)
            if self.refine_factor:
                request = request.refine_factor(self.refine_factor)
        rows = request.select(["position", "_distance"]).to_list()
        return [(int(row["position"]), 1.0 - float(row["_distance"])) for row in rows]

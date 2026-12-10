from pathlib import Path

from rag_lens.config import VectorBackend
from rag_lens.embeddings.base import Matrix
from rag_lens.retrieval.vector import NumpyIndex, VectorIndex


def build_vector_index(
    backend: VectorBackend, vectors: Matrix, directory: Path | None = None
) -> VectorIndex:
    """Create the vector index named in the settings."""
    if backend == "numpy":
        return NumpyIndex(vectors)
    from rag_lens.retrieval.lance_index import LanceIndex

    return LanceIndex(vectors, kind=backend.removeprefix("lancedb-"), directory=directory)

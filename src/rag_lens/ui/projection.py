from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from rag_lens.embeddings.base import Matrix

Points = NDArray[np.float64]


@dataclass(frozen=True)
class Pca:
    """A fitted principal component analysis: the mean, the axes and how much each explains."""

    mean: NDArray[np.float64]
    components: NDArray[np.float64]
    explained_ratio: tuple[float, ...]

    def project(self, vectors: Matrix) -> Points:
        centred = np.asarray(vectors, dtype=np.float64) - self.mean
        return np.asarray(centred @ self.components.T, dtype=np.float64)


def fit_pca(vectors: Matrix, dimensions: int = 2) -> Pca:
    """PCA from the covariance matrix: its top eigenvectors are the directions of most spread.

    Each axis is flipped so its largest coefficient is positive, which makes the picture the
    same on every run (an eigenvector and its negative are equally valid).
    """
    data = np.asarray(vectors, dtype=np.float64)
    if data.ndim != 2 or len(data) < 2:
        raise ValueError("PCA needs at least two vectors")
    mean = data.mean(axis=0)
    centred = data - mean
    covariance = centred.T @ centred / (len(data) - 1)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1][:dimensions]
    components = eigenvectors[:, order].T
    for row in components:
        if row[np.argmax(np.abs(row))] < 0:
            row *= -1
    total = float(eigenvalues.clip(min=0).sum())
    explained = tuple(float(eigenvalues[i]) / total if total > 0 else 0.0 for i in order)
    return Pca(mean, components, explained)


def nearest(vectors: Points, query: Points, count: int, metric: str) -> list[int]:
    """Indices of the ``count`` closest rows: by cosine similarity or by Euclidean distance."""
    if metric == "cosine":
        norms = np.linalg.norm(vectors, axis=1) * np.linalg.norm(query)
        similarity = vectors @ query / np.where(norms == 0, 1, norms)
        order = np.argsort(-similarity, kind="stable")
    else:
        order = np.argsort(np.linalg.norm(vectors - query, axis=1), kind="stable")
    return [int(i) for i in order[:count]]

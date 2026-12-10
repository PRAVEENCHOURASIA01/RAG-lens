import hashlib
import sqlite3
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from rag_lens.embeddings.base import Embedder, Matrix

SCHEMA = (
    "CREATE TABLE IF NOT EXISTS vectors ("
    "model TEXT NOT NULL, key TEXT NOT NULL, vector BLOB NOT NULL, PRIMARY KEY (model, key))"
)


def text_key(text: str, kind: str) -> str:
    return hashlib.sha256(f"{kind}\n{text}".encode()).hexdigest()


class EmbeddingCache:
    """Vectors on disk in SQLite, keyed by model name plus a hash of the exact input text."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._connection = sqlite3.connect(path)
        self._connection.execute(SCHEMA)

    def get_many(self, model: str, keys: Sequence[str]) -> dict[str, Matrix]:
        found: dict[str, Matrix] = {}
        query = "SELECT vector FROM vectors WHERE model = ? AND key = ?"
        for key in dict.fromkeys(keys):
            row = self._connection.execute(query, (model, key)).fetchone()
            if row is not None:
                found[key] = np.frombuffer(row[0], dtype=np.float32)
        return found

    def put_many(self, model: str, items: dict[str, Matrix]) -> None:
        self._connection.executemany(
            "INSERT OR REPLACE INTO vectors (model, key, vector) VALUES (?, ?, ?)",
            [(model, key, vector.astype(np.float32).tobytes()) for key, vector in items.items()],
        )
        self._connection.commit()

    def count(self, model: str) -> int:
        row = self._connection.execute("SELECT COUNT(*) FROM vectors WHERE model = ?", [model])
        return int(row.fetchone()[0])

    def close(self) -> None:
        self._connection.close()


class CachedEmbedder:
    """Wraps an embedder so that each distinct text is embedded at most once per model."""

    def __init__(self, inner: Embedder, cache: EmbeddingCache) -> None:
        self.inner = inner
        self.cache = cache
        self.hits = 0
        self.misses = 0

    @property
    def name(self) -> str:
        return self.inner.name

    def _cached(self, texts: Sequence[str], kind: str) -> Matrix:
        keys = [text_key(text, kind) for text in texts]
        found = self.cache.get_many(self.name, keys)
        missing = {key: text for key, text in zip(keys, texts, strict=True) if key not in found}
        self.hits += len(found)
        self.misses += len(missing)
        if missing:
            compute = self.inner.embed if kind == "document" else self.inner.embed_queries
            computed = compute(list(missing.values()))
            new_vectors = dict(zip(missing, computed, strict=True))
            self.cache.put_many(self.name, new_vectors)
            found.update(new_vectors)
        if not keys:
            return np.zeros((0, 0), dtype=np.float32)
        return np.vstack([found[key] for key in keys]).astype(np.float32)

    def embed(self, texts: Sequence[str]) -> Matrix:
        return self._cached(texts, "document")

    def embed_queries(self, texts: Sequence[str]) -> Matrix:
        return self._cached(texts, "query")

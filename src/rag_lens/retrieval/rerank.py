import os
from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol, cast

from rag_lens.config import RerankSettings
from rag_lens.retrieval.models import ScoredChunk
from rag_lens.schema import StrictModel

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


class RerankerNotAvailableError(RuntimeError):
    """Raised when the reranker is not cached locally and downloading is not allowed."""


class PairScorer(Protocol):
    """Scores how well each text answers the query, reading both together."""

    @property
    def name(self) -> str: ...

    def score(self, query: str, texts: Sequence[str]) -> list[float]: ...


class RankChange(StrictModel):
    """Where a chunk was before reranking and where it ended up (1-based)."""

    chunk_id: str
    before: int
    after: int
    score: float

    @property
    def moved(self) -> int:
        return self.before - self.after


def load_cross_encoder(settings: RerankSettings, allow_download: bool = False) -> "CrossEncoder":
    from sentence_transformers import CrossEncoder

    try:
        return cast(
            "CrossEncoder",
            CrossEncoder(
                settings.model_name,
                revision=settings.revision,
                device=settings.device,
                local_files_only=True,
            ),
        )
    except OSError as error:
        if not allow_download:
            raise RerankerNotAvailableError(
                f"{settings.model_name} is not downloaded. Run: uv run rag-lens download-models"
            ) from error
    model = CrossEncoder(settings.model_name, revision=settings.revision, device=settings.device)
    return cast("CrossEncoder", model)


class CrossEncoderReranker:
    """A cross-encoder reads query and chunk together in one pass, so it can judge relevance
    more precisely than comparing two separately computed vectors, at a much higher cost per
    chunk. Its scores are raw logits: higher is more relevant, and they are not probabilities.
    """

    def __init__(self, settings: RerankSettings, allow_download: bool = False) -> None:
        self.settings = settings
        self.model = load_cross_encoder(settings, allow_download)
        self._name = f"{settings.model_name}@{(settings.revision or 'latest')[:8]}"

    @property
    def name(self) -> str:
        return self._name

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        scores = self.model.predict(
            [(query, text) for text in texts],
            batch_size=self.settings.batch_size,
            show_progress_bar=False,
        )
        return [float(value) for value in scores]


def rerank(
    query: str, candidates: list[ScoredChunk], scorer: PairScorer, top_k: int
) -> tuple[list[ScoredChunk], list[RankChange]]:
    """Re-score candidates with the pair scorer and record every chunk's rank change."""
    scores = scorer.score(query, [candidate.chunk.text for candidate in candidates])
    order = sorted(range(len(candidates)), key=lambda i: (-scores[i], candidates[i].rank))
    changes = [
        RankChange(
            chunk_id=candidates[i].chunk.chunk_id,
            before=candidates[i].rank,
            after=new_rank,
            score=scores[i],
        )
        for new_rank, i in enumerate(order, start=1)
    ]
    reranked = [
        ScoredChunk(chunk=candidates[i].chunk, score=scores[i], rank=new_rank)
        for new_rank, i in enumerate(order[:top_k], start=1)
    ]
    return reranked, changes

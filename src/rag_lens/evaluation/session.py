from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from rag_lens.config import Settings
from rag_lens.evaluation.dataset import ResolvedQuestion, load_dataset, resolve_dataset
from rag_lens.evaluation.judge import LlmJudge
from rag_lens.evaluation.runner import (
    Evaluator,
    QuestionResult,
    run_metadata,
    summarize,
    write_run,
)
from rag_lens.generation.ollama import OllamaGenerator
from rag_lens.ingest.models import Document
from rag_lens.pipeline import (
    EmbeddingModel,
    build_indexed_corpus,
    build_rag_pipeline,
    count_truncated,
    load_embedding_model,
)
from rag_lens.retrieval.dense import chunk_embedding_text
from rag_lens.retrieval.rerank import CrossEncoderReranker


@dataclass
class ModelCache:
    """Loaded models shared between runs, so a suite loads each distinct model once."""

    embedding_models: dict[str, EmbeddingModel] = field(default_factory=dict)
    rerankers: dict[str, CrossEncoderReranker] = field(default_factory=dict)

    def embedding(self, settings: Settings) -> EmbeddingModel | None:
        needs_model = (
            settings.retrieval.retriever != "bm25"
            or settings.retrieval.hyde
            or settings.chunking.strategy == "semantic"
            or settings.chunking.tokenizer == "embedding-model"
        )
        if not needs_model:
            return None
        key = settings.embedding.model_dump_json()
        if key not in self.embedding_models:
            self.embedding_models[key] = load_embedding_model(settings)
        return self.embedding_models[key]

    def reranker(self, settings: Settings) -> CrossEncoderReranker | None:
        if not settings.rerank.enabled:
            return None
        key = settings.rerank.model_dump_json()
        if key not in self.rerankers:
            self.rerankers[key] = CrossEncoderReranker(settings.rerank)
        return self.rerankers[key]


@dataclass
class RunOutcome:
    directory: Path
    summary: dict[str, object]
    results: list[QuestionResult]
    chunks: int


def load_golden(settings: Settings, documents: list[Document]) -> list[ResolvedQuestion]:
    return resolve_dataset(load_dataset(settings.evaluation.dataset), documents)


def run_evaluation(
    settings: Settings,
    directory: Path,
    command: str,
    retrieval_only: bool,
    models: ModelCache,
    ids: Sequence[str] = (),
    progress: Callable[[QuestionResult], None] | None = None,
) -> RunOutcome:
    """Build the pipeline for ``settings``, score the golden questions and write the run."""
    model = models.embedding(settings)
    corpus = build_indexed_corpus(settings, model)
    questions = load_golden(settings, corpus.documents)
    if ids:
        questions = [q for q in questions if q.question.id in set(ids)]
    rag = build_rag_pipeline(settings, corpus, model, models.reranker(settings))
    judge = None
    if settings.evaluation.judge and not retrieval_only:
        judge_settings = settings.generation.model_copy(
            update={"ollama_model": settings.evaluation.judge_model}
        )
        judge = LlmJudge(OllamaGenerator(judge_settings, settings.seed))
    evaluator = Evaluator(settings, rag, corpus.chunks, judge, retrieval_only)
    metadata = run_metadata(settings, command, retrieval_only)
    metadata["chunks"] = len(corpus.chunks)
    metadata["chunking_signature"] = corpus.signature
    if model is not None:
        include = settings.embedding.include_heading_path
        texts = [chunk_embedding_text(chunk, include) for chunk in corpus.chunks]
        metadata["chunks_truncated_by_embedding_model"] = count_truncated(texts, model)
    metadata["question_ids"] = [q.question.id for q in questions]
    results = evaluator.run(questions, progress)
    summary = summarize(results, evaluator.cutoffs)
    write_run(directory, settings, metadata, results, summary)
    return RunOutcome(directory, summary, results, len(corpus.chunks))


def run_directory(settings: Settings, name: str) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    return settings.evaluation.runs_dir / f"{name}-{stamp}"

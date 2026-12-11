import tomllib
from pathlib import Path
from typing import Literal, Self

from pydantic import Field, model_validator

from rag_lens.schema import StrictModel

ChunkingStrategy = Literal["fixed", "recursive", "sentence", "semantic"]
RetrieverKind = Literal["dense", "bm25", "hybrid"]
VectorBackend = Literal["numpy", "lancedb-flat", "lancedb-hnsw"]
TokenizerKind = Literal["regex", "embedding-model"]
Device = Literal["cpu", "mps", "cuda"]
GenerationProvider = Literal["ollama", "extractive"]
ContextOrder = Literal["rank", "edges", "document"]
InjectionDefense = Literal["none", "drop", "mark"]


class CorpusSettings(StrictModel):
    root: Path = Path("corpus")
    include_suffixes: tuple[str, ...] = (".md", ".txt", ".html", ".htm", ".pdf")
    exclude_names: tuple[str, ...] = ("SOURCES.md",)


class ChunkingSettings(StrictModel):
    strategy: ChunkingStrategy = "recursive"
    tokenizer: TokenizerKind = "regex"
    chunk_size_tokens: int = Field(default=256, gt=0)
    overlap_tokens: int = Field(default=32, ge=0)
    semantic_breakpoint_percentile: float = Field(default=90.0, gt=0, lt=100)

    @model_validator(mode="after")
    def overlap_smaller_than_chunk(self) -> Self:
        if self.overlap_tokens >= self.chunk_size_tokens:
            raise ValueError("overlap_tokens must be smaller than chunk_size_tokens")
        return self


BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class EmbeddingSettings(StrictModel):
    model_name: str = "BAAI/bge-small-en-v1.5"
    revision: str | None = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
    device: Device = "cpu"
    batch_size: int = Field(default=32, gt=0)
    normalize: bool = True
    query_prefix: str = BGE_QUERY_PREFIX
    include_heading_path: bool = False
    allow_download: bool = False


class RetrievalSettings(StrictModel):
    retriever: RetrieverKind = "hybrid"
    vector_backend: VectorBackend = "numpy"
    candidates_per_retriever: int = Field(default=20, gt=0)
    top_k: int = Field(default=5, gt=0)
    rrf_k: int = Field(default=60, gt=0)
    bm25_k1: float = Field(default=1.5, ge=0)
    bm25_b: float = Field(default=0.75, ge=0, le=1)
    bm25_split_identifiers: bool = True
    bm25_remove_stopwords: bool = True
    bm25_stem_plurals: bool = True
    allowed_source_prefixes: tuple[str, ...] = ()
    multi_query: bool = False
    multi_query_count: int = Field(default=3, gt=0, le=10)
    hyde: bool = False

    @model_validator(mode="after")
    def top_k_within_candidates(self) -> Self:
        if self.top_k > self.candidates_per_retriever:
            raise ValueError("top_k must not exceed candidates_per_retriever")
        return self


class RerankSettings(StrictModel):
    enabled: bool = False
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    revision: str | None = "233902d25c440f23af6f7d6e94d2946bac0bee0a"
    device: Device = "cpu"
    top_n: int = Field(default=20, gt=0)
    batch_size: int = Field(default=16, gt=0)


class GenerationSettings(StrictModel):
    provider: GenerationProvider = "extractive"
    ollama_model: str = "gemma4:12b"
    ollama_url: str = "http://127.0.0.1:11434"
    context_token_budget: int = Field(default=1500, gt=0)
    context_order: ContextOrder = "rank"
    injection_defense: InjectionDefense = "none"
    overlap_drop_ratio: float = Field(default=0.5, gt=0, le=1)
    temperature: float = Field(default=0.0, ge=0)
    think: bool = False
    context_window: int = Field(default=8192, gt=0)
    max_answer_tokens: int = Field(default=512, gt=0)
    timeout_seconds: float = Field(default=180.0, gt=0)
    extractive_max_sentences: int = Field(default=3, gt=0)
    extractive_min_coverage: float = Field(default=0.5, ge=0, le=1)


class EvaluationSettings(StrictModel):
    dataset: Path = Path("eval/golden.toml")
    runs_dir: Path = Path("runs")
    cutoffs: tuple[int, ...] = (1, 3, 5)
    evidence_min_coverage: float = Field(default=0.5, gt=0, le=1)
    support_threshold: float = Field(default=0.5, gt=0, le=1)
    judge: bool = False
    judge_model: str = "gemma4:12b"


class Settings(StrictModel):
    """Every tunable choice in the pipeline, validated in one place."""

    seed: int = 13
    cache_dir: Path = Path(".cache")
    corpus: CorpusSettings = CorpusSettings()
    chunking: ChunkingSettings = ChunkingSettings()
    embedding: EmbeddingSettings = EmbeddingSettings()
    retrieval: RetrievalSettings = RetrievalSettings()
    rerank: RerankSettings = RerankSettings()
    generation: GenerationSettings = GenerationSettings()
    evaluation: EvaluationSettings = EvaluationSettings()


def load_settings(path: Path | None = None) -> Settings:
    """Load settings from a TOML file, or return the defaults when no path is given."""
    if path is None:
        return Settings()
    with path.open("rb") as handle:
        return Settings.model_validate(tomllib.load(handle))

from fakes import TopicEmbedder
from helpers import make_document
from rag_lens.chunking.fixed import FixedSizeChunker
from rag_lens.chunking.tokens import RegexTokenizer
from rag_lens.config import Settings
from rag_lens.generation.answerer import ExtractiveAnswerer, LlmAnswerer
from rag_lens.generation.extractive import ExtractiveGenerator
from rag_lens.query.transform import QueryTransformer
from rag_lens.rag import RagPipeline
from rag_lens.retrieval.analyzer import Analyzer
from rag_lens.retrieval.bm25 import BM25Index
from rag_lens.retrieval.dense import DenseRetriever
from rag_lens.retrieval.pipeline import RetrievalPipeline
from rag_lens.retrieval.vector import NumpyIndex
from test_generators import ScriptedGenerator

TEXT = "The cat sleeps on the mat. Dogs bark at night. The cat eats fish every day."


def pipeline(
    settings: Settings,
    answerer: LlmAnswerer | ExtractiveAnswerer,
    transformer: QueryTransformer | None = None,
) -> RagPipeline:
    chunks = FixedSizeChunker(size=8, overlap=0, tokenizer=RegexTokenizer()).chunk(
        make_document(TEXT)
    )
    embedder = TopicEmbedder()
    vectors = embedder.embed([c.text for c in chunks])
    retrieval = RetrievalPipeline(
        settings.retrieval,
        chunks,
        DenseRetriever(chunks, vectors, NumpyIndex(vectors), embedder),
        BM25Index([c.text for c in chunks], Analyzer()),
    )
    return RagPipeline(settings, retrieval, answerer, RegexTokenizer(), Analyzer(), transformer)


def settings(**retrieval: object) -> Settings:
    base = {"top_k": 2, "candidates_per_retriever": 3} | retrieval
    return Settings.model_validate({"retrieval": base})


def test_extractive_pipeline_answers_with_valid_citations_and_timings() -> None:
    answerer = ExtractiveAnswerer(ExtractiveGenerator(Analyzer()))
    trace = pipeline(settings(), answerer).answer("What does the cat eat?")
    assert "fish" in trace.generation.text
    assert trace.citations.invalid_labels == []
    assert trace.citations.citations
    assert trace.prompt is None
    assert set(trace.timings_ms) >= {"retrieval", "context", "generation", "citations", "total"}


def test_llm_pipeline_sends_the_built_context_and_flags_invented_labels() -> None:
    generator = ScriptedGenerator(["The cat eats fish [C1]. It flies [C7]."])
    trace = pipeline(settings(), LlmAnswerer(generator)).answer("What does the cat eat?")
    assert trace.prompt is not None
    assert all(f'id="{item.label}"' in trace.prompt.user for item in trace.context.chunks)
    assert trace.citations.invalid_labels == ["C7"]


def test_multi_query_and_hyde_add_traced_retrieval_stages() -> None:
    transformer = QueryTransformer(ScriptedGenerator(["cat meals\nfeline food", "Cats eat fish."]))
    answerer = ExtractiveAnswerer(ExtractiveGenerator(Analyzer()))
    trace = pipeline(
        settings(multi_query=True, hyde=True, multi_query_count=2), answerer, transformer
    ).answer("What does the cat eat?")
    names = [stage.name for stage in trace.retrieval.stages]
    assert names == [
        "dense",
        "bm25",
        "dense:q2",
        "bm25:q2",
        "dense:q3",
        "bm25:q3",
        "dense:hyde",
        "fusion",
    ]
    assert trace.retrieval.variants == ["cat meals", "feline food"]

import time

from rag_lens.chunking.tokens import Tokenizer
from rag_lens.citations.mapping import CitationReport, map_citations
from rag_lens.config import Settings
from rag_lens.context.builder import BuiltContext, build_context
from rag_lens.generation.answerer import Answerer
from rag_lens.generation.base import GenerationResult, Prompt
from rag_lens.query.transform import QueryTransformer, QueryTransforms
from rag_lens.retrieval.analyzer import Analyzer
from rag_lens.retrieval.pipeline import RetrievalPipeline, RetrievalTrace
from rag_lens.schema import StrictModel


class AnswerTrace(StrictModel):
    """One question's full journey: retrieval, context, prompt, answer and citations."""

    question: str
    transforms: QueryTransforms
    retrieval: RetrievalTrace
    context: BuiltContext
    prompt: Prompt | None
    generation: GenerationResult
    citations: CitationReport
    timings_ms: dict[str, float]


class RagPipeline:
    """Question in, cited answer out, with every intermediate result kept."""

    def __init__(
        self,
        settings: Settings,
        retrieval: RetrievalPipeline,
        answerer: Answerer,
        context_tokenizer: Tokenizer,
        analyzer: Analyzer,
        transformer: QueryTransformer | None = None,
    ) -> None:
        self.settings = settings
        self.retrieval = retrieval
        self.answerer = answerer
        self.context_tokenizer = context_tokenizer
        self.analyzer = analyzer
        self.transformer = transformer

    def transform(self, question: str) -> QueryTransforms:
        """Multi-query variants and a HyDE passage, when enabled; empty otherwise."""
        options = self.settings.retrieval
        if not (options.multi_query or options.hyde):
            return QueryTransforms()
        if self.transformer is None:
            raise ValueError("Multi-query and HyDE need a language model (Ollama).")
        return self.transformer.transform(
            question, options.multi_query, options.hyde, options.multi_query_count
        )

    def answer(self, question: str) -> AnswerTrace:
        timings: dict[str, float] = {}
        started = time.perf_counter()
        transforms = self.transform(question)
        timings["transform"] = transforms.milliseconds
        results, retrieval = self.retrieval.retrieve(
            question, transforms.variants, transforms.hyde_passage
        )
        timings["retrieval"] = retrieval.total_milliseconds
        step = time.perf_counter()
        generation_settings = self.settings.generation
        context = build_context(
            results,
            self.context_tokenizer,
            generation_settings.context_token_budget,
            generation_settings.context_order,
            generation_settings.overlap_drop_ratio,
            generation_settings.injection_defense,
        )
        timings["context"] = (time.perf_counter() - step) * 1000
        generation, prompt = self.answerer.answer(question, context)
        timings["generation"] = generation.milliseconds
        step = time.perf_counter()
        citations = map_citations(generation.text, context, self.analyzer)
        timings["citations"] = (time.perf_counter() - step) * 1000
        timings["total"] = (time.perf_counter() - started) * 1000
        return AnswerTrace(
            question=question,
            transforms=transforms,
            retrieval=retrieval,
            context=context,
            prompt=prompt,
            generation=generation,
            citations=citations,
            timings_ms={name: round(value, 2) for name, value in timings.items()},
        )

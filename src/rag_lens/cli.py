import argparse
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

from rag_lens.chunking.models import Chunk
from rag_lens.chunking.stats import ChunkStats, summarize
from rag_lens.chunking.tokens import RegexTokenizer
from rag_lens.config import Settings, load_settings
from rag_lens.evaluation.experiments import Variant, load_suite, run_suite
from rag_lens.evaluation.position import (
    PositionCase,
    PositionResult,
    gold_chunk,
    hard_distractors,
    run_positions,
    summarize_positions,
)
from rag_lens.evaluation.retrieval_metrics import is_relevant
from rag_lens.evaluation.runner import (
    QuestionResult,
    question_success,
    run_metadata,
)
from rag_lens.evaluation.session import ModelCache, load_golden, run_directory, run_evaluation
from rag_lens.generation.answerer import LlmAnswerer
from rag_lens.generation.ollama import OllamaGenerator
from rag_lens.hardware import detect_hardware
from rag_lens.ingest.models import Document
from rag_lens.ingest.store import DocumentStore
from rag_lens.pipeline import (
    build_indexed_corpus,
    build_rag_pipeline,
    build_retrieval_pipeline,
    chunk_documents,
    count_truncated,
    load_embedding_model,
)
from rag_lens.rag import AnswerTrace
from rag_lens.retrieval.benchmark import (
    IndexBenchmark,
    benchmark_index,
    index_variants,
    percentile,
    probe_queries,
    synthetic_vectors,
)
from rag_lens.retrieval.dense import chunk_embedding_text
from rag_lens.retrieval.models import ScoredChunk
from rag_lens.retrieval.pipeline import RetrievalPipeline, RetrievalTrace, StageResult
from rag_lens.retrieval.rerank import CrossEncoderReranker

STRATEGIES = ("fixed", "recursive", "sentence", "semantic")
BACKENDS = ("numpy", "lancedb-flat", "lancedb-hnsw")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rag-lens", description="Glass-box RAG toolkit.")
    parser.add_argument("--config", type=Path, default=None, help="TOML settings file.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("config", help="Print the validated settings as JSON.")
    commands.add_parser("hardware", help="Print the hardware this process runs on.")
    commands.add_parser("ingest", help="Parse new or changed corpus files into the cache.")
    commands.add_parser("download-models", help="Download the pinned embedding model once.")
    chunk_command = commands.add_parser("chunk", help="Chunk the corpus and print statistics.")
    chunk_command.add_argument("--strategy", choices=[*STRATEGIES, "all"])
    chunk_command.add_argument("--size", type=int, default=None)
    chunk_command.add_argument("--overlap", type=int, default=None)
    chunk_command.add_argument("--tokenizer", choices=["regex", "embedding-model"], default=None)
    chunk_command.add_argument("--doc", default=None, help="Print the chunks of one document.")
    commands.add_parser("index", help="Chunk and embed the corpus, using the caches.")
    search_command = commands.add_parser("search", help="Retrieve chunks for one query.")
    search_command.add_argument("query")
    search_command.add_argument("--k", type=int, default=None)
    search_command.add_argument("--backend", choices=BACKENDS, default=None)
    search_command.add_argument("--retriever", choices=["dense", "bm25", "hybrid"])
    search_command.add_argument("--rerank", action=argparse.BooleanOptionalAction, default=None)
    search_command.add_argument("--sources", nargs="+", help="Allowed document path prefixes.")
    search_command.add_argument("--show", type=int, default=5, help="Rows shown per stage.")
    search_command.add_argument("--explain", action="store_true", help="Show BM25 terms.")
    bench_command = commands.add_parser("bench-vectors", help="Compare vector indexes.")
    bench_command.add_argument("--queries", type=int, default=100)
    bench_command.add_argument("--k", type=int, default=10)
    bench_command.add_argument("--synthetic", default="10000,100000")
    commands.add_parser("tokens", help="Compare regex and embedding-model token counts.")
    ask_command = commands.add_parser("ask", help="Answer a question with citations.")
    ask_command.add_argument("question")
    ask_command.add_argument("--provider", choices=["ollama", "extractive"], default=None)
    ask_command.add_argument("--retriever", choices=["dense", "bm25", "hybrid"])
    ask_command.add_argument("--rerank", action=argparse.BooleanOptionalAction, default=None)
    ask_command.add_argument("--multi-query", action="store_true")
    ask_command.add_argument("--hyde", action="store_true")
    ask_command.add_argument("--order", choices=["rank", "edges", "document"], default=None)
    ask_command.add_argument("--show-prompt", action="store_true")
    ask_command.add_argument("--json", action="store_true", help="Print the full trace as JSON.")
    check_command = commands.add_parser("eval-check", help="Validate the golden dataset.")
    check_command.add_argument("--show", action="store_true", help="List every question.")
    eval_command = commands.add_parser("eval", help="Run the golden questions and score them.")
    eval_command.add_argument("--name", default=None, help="Run name; default: config file name.")
    eval_command.add_argument("--retrieval-only", action="store_true")
    eval_command.add_argument("--provider", choices=["ollama", "extractive"], default=None)
    eval_command.add_argument("--retriever", choices=["dense", "bm25", "hybrid"])
    eval_command.add_argument("--rerank", action=argparse.BooleanOptionalAction, default=None)
    eval_command.add_argument("--multi-query", action="store_true")
    eval_command.add_argument("--hyde", action="store_true")
    eval_command.add_argument("--order", choices=["rank", "edges", "document"], default=None)
    eval_command.add_argument("--judge", action="store_true", help="Add the optional LLM judge.")
    eval_command.add_argument("--ids", nargs="+", default=None, help="Only these question ids.")
    position_command = commands.add_parser(
        "position-test", help="Move the evidence chunk through a long context (lost in the middle)."
    )
    position_command.add_argument("--size", type=int, default=20, help="Chunks in the context.")
    position_command.add_argument("--positions", type=int, nargs="+", default=[1, 10, 20])
    position_command.add_argument("--kinds", nargs="+", default=["factual", "synonym"])
    position_command.add_argument("--limit", type=int, default=None)
    experiment_command = commands.add_parser("experiment", help="Run an experiment suite.")
    experiment_command.add_argument("suite", type=Path, help="Suite TOML file.")
    retrieval_bench = commands.add_parser("bench-retrieval", help="Time each retrieval stage.")
    retrieval_bench.add_argument("--queries", type=int, default=50)
    ui_command = commands.add_parser("ui", help="Start the explainer UI on 127.0.0.1.")
    ui_command.add_argument("--port", type=int, default=8700)
    ui_command.add_argument("--scenarios", type=Path, default=Path("configs/break-it.toml"))
    return parser


def with_overrides(settings: Settings, section: str, values: dict[str, object]) -> Settings:
    current = getattr(settings, section)
    updated = current.model_validate(current.model_dump() | values)
    return settings.model_copy(update={section: updated})


def run_ingest(settings: Settings) -> list[Document]:
    store = DocumentStore(settings.cache_dir)
    report = store.ingest(settings.corpus)
    print(
        f"added={len(report.added)} changed={len(report.changed)} "
        f"unchanged={len(report.unchanged)} removed={len(report.removed)} "
        f"parsed={report.parsed} seconds={report.seconds:.3f}"
    )
    for label, doc_ids in (
        ("added", report.added),
        ("changed", report.changed),
        ("removed", report.removed),
    ):
        for doc_id in doc_ids:
            print(f"  {label}: {doc_id}")
    return store.load_all()


def print_stats_table(rows: list[ChunkStats]) -> None:
    print("| strategy | docs | chunks | min | median | mean | max | seconds |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for row in rows:
        print(
            f"| {row.signature} | {row.documents} | {row.chunks} | {row.min_tokens} | "
            f"{row.median_tokens:g} | {row.mean_tokens:g} | {row.max_tokens} | {row.seconds} |"
        )


def print_document_chunks(chunks: list[Chunk], doc_id: str) -> None:
    for chunk in (chunk for chunk in chunks if chunk.doc_id == doc_id):
        heading = " > ".join(chunk.heading_path) or "(no heading)"
        print(f"--- [{chunk.index}] {chunk.chunk_id} chars {chunk.start}-{chunk.end}")
        print(f"    tokens={chunk.token_count} page={chunk.page_start} heading={heading}")
        print(chunk.text)


def chunk_overrides(options: argparse.Namespace, strategy: str) -> dict[str, object]:
    overrides: dict[str, object] = {"strategy": strategy}
    if options.size is not None:
        overrides["chunk_size_tokens"] = options.size
    if options.overlap is not None:
        overrides["overlap_tokens"] = options.overlap
    if options.tokenizer is not None:
        overrides["tokenizer"] = options.tokenizer
    return overrides


def run_chunk(settings: Settings, options: argparse.Namespace) -> None:
    documents = run_ingest(settings)
    chosen = options.strategy or settings.chunking.strategy
    strategies = STRATEGIES if chosen == "all" else (chosen,)
    needs_model = "semantic" in strategies or options.tokenizer == "embedding-model"
    model = load_embedding_model(settings) if needs_model else None
    rows: list[ChunkStats] = []
    for strategy in strategies:
        run_settings = with_overrides(settings, "chunking", chunk_overrides(options, strategy))
        started = time.perf_counter()
        chunks, signature = chunk_documents(run_settings, documents, model)
        rows.append(summarize(signature, chunks, len(documents), time.perf_counter() - started))
        if options.doc:
            print_document_chunks(chunks, options.doc)
    print_stats_table(rows)


def run_index(settings: Settings) -> None:
    model = load_embedding_model(settings)
    corpus = build_indexed_corpus(settings, model)
    norms = np.linalg.norm(corpus.vectors, axis=1)
    print(f"model={model.model.name} device={settings.embedding.device}")
    print(f"model_load_s={model.load_seconds:.2f}")
    print(f"chunks={len(corpus.chunks)} signature={corpus.signature}")
    print(f"vectors={corpus.vectors.shape} norm_min={norms.min():.4f} norm_max={norms.max():.4f}")
    print(f"cache_hits={model.cached.hits} cache_misses={model.cached.misses}")
    include = settings.embedding.include_heading_path
    texts = [chunk_embedding_text(chunk, include) for chunk in corpus.chunks]
    truncated = count_truncated(texts, model)
    print(f"truncated_by_model={truncated} (longer than {model.model.max_tokens - 2} model tokens)")
    print(" ".join(f"{name}={value:.3f}" for name, value in corpus.timings.items()))


def preview(text: str, width: int = 110) -> str:
    return " ".join(text.split())[:width]


def print_stage(stage: StageResult, shown: int) -> None:
    print(f"\n== {stage.name} ({stage.milliseconds:.2f} ms, {len(stage.results)} results)")
    for result in stage.results[:shown]:
        chunk = result.chunk
        ranks = stage.fused_ranks.get(chunk.chunk_id)
        origin = " ".join(f"{name}#{rank}" for name, rank in (ranks or {}).items())
        print(f"{result.rank:>3}. {result.score:9.4f}  {chunk.doc_id} {origin}")
        print(f"      [{' > '.join(chunk.heading_path)}] {preview(chunk.text)}")


def print_rank_changes(trace: RetrievalTrace, shown: int) -> None:
    if not trace.rank_changes:
        return
    print("\n== rank changes from reranking (before -> after)")
    for change in trace.rank_changes[:shown]:
        arrow = "up" if change.moved > 0 else "down" if change.moved < 0 else "same"
        print(
            f"  #{change.before:>2} -> #{change.after:>2}  {arrow} {abs(change.moved):>2}  "
            f"score={change.score:8.3f}  {change.chunk_id}"
        )


def print_bm25_explanation(
    pipeline: RetrievalPipeline, query: str, results: list[ScoredChunk]
) -> None:
    if pipeline.bm25 is None:
        return
    print("\n== BM25 term contributions for the final results")
    for result in results:
        position = pipeline.positions[result.chunk.chunk_id]
        parts = [
            f"{c.term}(tf={c.term_frequency},df={c.document_frequency},+{c.contribution:.2f})"
            for c in pipeline.bm25.explain(query, position)
            if c.term_frequency
        ]
        print(f"  #{result.rank} {result.chunk.doc_id}: {' '.join(parts) or 'no matching terms'}")


def search_settings(settings: Settings, options: argparse.Namespace) -> Settings:
    retrieval: dict[str, object] = {}
    if options.backend:
        retrieval["vector_backend"] = options.backend
    if options.retriever:
        retrieval["retriever"] = options.retriever
    if options.k:
        retrieval["top_k"] = options.k
    if options.sources:
        retrieval["allowed_source_prefixes"] = tuple(options.sources)
    settings = with_overrides(settings, "retrieval", retrieval)
    if options.rerank is not None:
        settings = with_overrides(settings, "rerank", {"enabled": options.rerank})
    return settings


def run_search(settings: Settings, options: argparse.Namespace) -> None:
    settings = search_settings(settings, options)
    needs_model = settings.retrieval.retriever != "bm25"
    model = load_embedding_model(settings) if needs_model else None
    reranker = CrossEncoderReranker(settings.rerank) if settings.rerank.enabled else None
    corpus = build_indexed_corpus(settings, model)
    pipeline = build_retrieval_pipeline(settings, corpus, model, reranker)
    results, trace = pipeline.retrieve(options.query)
    print(f"query: {trace.query}")
    print(
        f"retriever={trace.retriever} rerank={settings.rerank.enabled} "
        f"allowed_chunks={trace.allowed_chunks if trace.allowed_chunks is not None else 'all'}"
    )
    if trace.query_terms:
        print(f"BM25 query terms: {trace.query_terms}")
    if trace.dense:
        print(
            f"query embedding: dimensions={trace.dense.dimensions} "
            f"norm={trace.dense.query_norm:.4f}"
            f" embed_ms={trace.dense.embed_ms:.1f}"
        )
    for stage in trace.stages:
        print_stage(stage, options.show)
    print_rank_changes(trace, options.show)
    if options.explain:
        print_bm25_explanation(pipeline, options.query, results)
    print(f"\ntotal retrieval ms={trace.total_milliseconds:.1f}")


def print_benchmarks(rows: list[IndexBenchmark]) -> None:
    print(
        "| dataset | index | vectors | build ms | median query ms | p95 query ms "
        "| recall@k vs exact |"
    )
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    for row in rows:
        print(
            f"| {row.dataset} | {row.backend} | {row.vectors} | {row.build_ms} | "
            f"{row.median_query_ms} | {row.p95_query_ms} | {row.recall_vs_exact} |"
        )


def run_bench_vectors(settings: Settings, options: argparse.Namespace) -> None:
    model = load_embedding_model(settings)
    corpus = build_indexed_corpus(settings, model)
    probes = probe_queries(corpus.chunks, options.queries, settings.seed)
    queries = model.cached.embed_queries([text for _, text in probes])
    variants = index_variants()
    rows = [
        benchmark_index("corpus", label, build, corpus.vectors, queries, options.k)
        for label, build in variants.items()
    ]
    report_self_retrieval(corpus.vectors, queries, [position for position, _ in probes])
    dimensions = corpus.vectors.shape[1]
    for size in (int(value) for value in options.synthetic.split(",") if value):
        vectors = synthetic_vectors(size, dimensions, settings.seed)
        synthetic_queries = synthetic_vectors(options.queries, dimensions, settings.seed + 1)
        for label, build in variants.items():
            rows.append(
                benchmark_index("synthetic", label, build, vectors, synthetic_queries, options.k)
            )
    print_benchmarks(rows)


def report_self_retrieval(vectors: np.ndarray, queries: np.ndarray, sources: list[int]) -> None:
    from rag_lens.retrieval.vector import NumpyIndex

    index = NumpyIndex(vectors)
    ranks = []
    for query, source in zip(queries, sources, strict=True):
        positions = [position for position, _ in index.search(query, 10)]
        ranks.append(positions.index(source) + 1 if source in positions else None)
    at_1 = sum(1 for rank in ranks if rank == 1) / len(ranks)
    at_10 = sum(1 for rank in ranks if rank is not None) / len(ranks)
    print(f"self-retrieval probes={len(ranks)} source_at_1={at_1:.3f} source_in_top_10={at_10:.3f}")


def run_tokens(settings: Settings) -> None:
    documents = run_ingest(settings)
    model = load_embedding_model(settings)
    model_tokenizer = model.model.tokenizer()
    regex_tokenizer = RegexTokenizer()
    regex_total = sum(len(regex_tokenizer.tokenize(d.text)) for d in documents)
    model_total = sum(len(model_tokenizer.tokenize(d.text)) for d in documents)
    ratio = model_total / regex_total
    print(f"regex_tokens={regex_total} model_tokens={model_total} ratio={ratio:.3f}")
    limit = model.model.max_tokens - 2
    print(f"model_limit={model.model.max_tokens} (content limit {limit} after [CLS] and [SEP])")
    print("| chunking (regex sizes) | chunks | over model limit | max model tokens |")
    print("| --- | ---: | ---: | ---: |")
    for strategy in ("fixed", "recursive", "sentence"):
        for size in (256, 512):
            run_settings = with_overrides(
                settings,
                "chunking",
                {"strategy": strategy, "chunk_size_tokens": size, "overlap_tokens": size // 8},
            )
            chunks, signature = chunk_documents(run_settings, documents, None)
            include = settings.embedding.include_heading_path
            counts = [
                len(model_tokenizer.tokenize(chunk_embedding_text(c, include))) for c in chunks
            ]
            over = sum(1 for count in counts if count > limit)
            print(f"| {signature} | {len(chunks)} | {over} | {max(counts)} |")


def ask_settings(settings: Settings, options: argparse.Namespace) -> Settings:
    retrieval: dict[str, object] = {}
    if options.retriever:
        retrieval["retriever"] = options.retriever
    if options.multi_query:
        retrieval["multi_query"] = True
    if options.hyde:
        retrieval["hyde"] = True
    generation: dict[str, object] = {}
    if options.provider:
        generation["provider"] = options.provider
    if options.order:
        generation["context_order"] = options.order
    settings = with_overrides(settings, "retrieval", retrieval)
    settings = with_overrides(settings, "generation", generation)
    if options.rerank is not None:
        settings = with_overrides(settings, "rerank", {"enabled": options.rerank})
    return settings


def highlight(document_text: str, start: int, end: int, margin: int = 60) -> str:
    before = document_text[max(0, start - margin) : start]
    after = document_text[end : end + margin]
    return " ".join(f"...{before}>>>{document_text[start:end]}<<<{after}...".split())


def print_answer_trace(trace: AnswerTrace, documents: dict[str, str], show_prompt: bool) -> None:
    if trace.transforms.variants or trace.transforms.hyde_passage:
        print(f"query variants: {trace.transforms.variants}")
        if trace.transforms.hyde_passage:
            print(f"HyDE passage: {preview(trace.transforms.hyde_passage, 300)}")
    names = " -> ".join(stage.name for stage in trace.retrieval.stages)
    print(f"retrieval stages: {names}")
    context = trace.context
    print(
        f"\n== context ({context.token_count}/{context.budget} regex tokens, order={context.order})"
    )
    for item in context.chunks:
        heading = " > ".join(item.chunk.heading_path)
        print(
            f"  [{item.label}] retrieval #{item.retrieval_rank} {item.tokens} tok "
            f"{item.chunk.doc_id} [{heading}]"
        )
    for dropped in context.dropped:
        print(f"  dropped retrieval #{dropped.retrieval_rank}: {dropped.reason}")
    if show_prompt and trace.prompt:
        print(f"\n== system prompt\n{trace.prompt.system}\n\n== user prompt\n{trace.prompt.user}")
    generation = trace.generation
    print(
        f"\n== answer ({generation.model}, prompt_tokens={generation.prompt_tokens}, "
        f"completion_tokens={generation.completion_tokens})\n{generation.text}"
    )
    report = trace.citations
    print(f"\n== citations (refused={report.refused}, invalid={report.invalid_labels})")
    for citation in report.citations:
        doc_id, start, end = citation.doc_id, citation.support_start, citation.support_end
        if not citation.valid or doc_id is None or start is None or end is None:
            print(f"  [{citation.label}] INVALID: not in the context")
            continue
        span = highlight(documents[doc_id], start, end)
        print(
            f"  [{citation.label}] {citation.doc_id} chars {citation.support_start}-"
            f"{citation.support_end} overlap={citation.support_overlap}\n      {span}"
        )
    for sentence in report.uncited_sentences:
        print(f"  UNCITED: {sentence}")
    print(f"\ntimings ms: {trace.timings_ms}")


def run_ask(settings: Settings, options: argparse.Namespace) -> None:
    settings = ask_settings(settings, options)
    needs_model = settings.retrieval.retriever != "bm25" or settings.retrieval.hyde
    model = load_embedding_model(settings) if needs_model else None
    reranker = CrossEncoderReranker(settings.rerank) if settings.rerank.enabled else None
    corpus = build_indexed_corpus(settings, model)
    rag = build_rag_pipeline(settings, corpus, model, reranker)
    trace = rag.answer(options.question)
    if options.json:
        print(trace.model_dump_json(indent=2))
        return
    documents = {document.doc_id: document.text for document in corpus.documents}
    print(f"question: {trace.question}")
    print_answer_trace(trace, documents, options.show_prompt)


def run_eval_check(settings: Settings, options: argparse.Namespace) -> None:
    store = DocumentStore(settings.cache_dir)
    store.ingest(settings.corpus)
    documents = store.load_all()
    questions = load_golden(settings, documents)
    chunks, signature = chunk_documents(settings, documents, None)
    minimum = settings.evaluation.evidence_min_coverage
    kinds = Counter(q.question.kind for q in questions)
    spans = sum(len(q.spans) for q in questions)
    print(
        f"{len(questions)} questions, {spans} evidence quotes found: {dict(sorted(kinds.items()))}"
    )
    print(f"chunking {signature}: relevant = holds >= {minimum:.0%} of an evidence quote")
    print("per question: chunks holding each evidence piece (any of its locations)")
    missing = 0
    for resolved in questions:
        pieces = sorted({span.piece for span in resolved.spans})
        holding = [
            sum(
                is_relevant(c, [s for s in resolved.spans if s.piece == piece], minimum)
                for c in chunks
            )
            for piece in pieces
        ]
        missing += any(count == 0 for count in holding)
        if options.show or any(count == 0 for count in holding):
            flag = "  NO CHUNK HOLDS AN EVIDENCE QUOTE" if 0 in holding else ""
            print(f"  {resolved.question.id:<26} {resolved.question.kind:<12} {holding}{flag}")
    print(f"questions with an evidence quote no chunk holds: {missing}")


def eval_run_name(options: argparse.Namespace) -> str:
    if options.name:
        return str(options.name)
    return options.config.stem if options.config else "default"


def print_progress(result: QuestionResult) -> None:
    retrieval = result.retrieval
    hit = f"rr={retrieval.reciprocal_rank:.2f}" if retrieval else "rr=  - "
    verdict = {None: "    ", True: "PASS", False: "FAIL"}[result.correct]
    total = result.timings_ms.get("total", result.timings_ms.get("retrieval", 0.0))
    print(f"  {verdict} {result.id:<26} {result.kind:<12} {hit} {total:>9.0f} ms", flush=True)


def print_summary(summary: dict[str, object]) -> None:
    for section in ("retrieval", "answers", "llm_judge"):
        values = summary.get(section)
        if isinstance(values, dict):
            print(f"\n{section}:")
            for name, value in values.items():
                print(f"  {name:<32} {value}")
    by_kind = summary.get("by_kind")
    if isinstance(by_kind, dict):
        print("\nby kind:")
        for kind, entry in by_kind.items():
            if not isinstance(entry, dict):
                continue
            retrieval = entry.get("retrieval")
            parts = [f"questions={entry['questions']}"]
            if isinstance(retrieval, dict):
                last = max(int(name.split("@")[1]) for name in retrieval if name.startswith("hit@"))
                parts += [f"hit@{last}={retrieval[f'hit@{last}']}", f"mrr={retrieval['mrr']}"]
            if "accuracy" in entry:
                parts.append(f"accuracy={entry['accuracy']}")
            print(f"  {kind:<14} {' '.join(parts)}")
    print(f"\nlatency ms: {summary.get('latency_ms')}")


def run_eval(settings: Settings, options: argparse.Namespace) -> None:
    settings = ask_settings(settings, options)
    if options.judge:
        settings = with_overrides(settings, "evaluation", {"judge": True})
    command = "rag-lens " + " ".join(sys.argv[1:])
    outcome = run_evaluation(
        settings,
        run_directory(settings, eval_run_name(options)),
        command,
        options.retrieval_only,
        ModelCache(),
        options.ids or (),
        print_progress,
    )
    print_summary(outcome.summary)
    print(f"\nwrote {outcome.directory}")


def run_position_test(settings: Settings, options: argparse.Namespace) -> None:
    if max(options.positions) > options.size or min(options.positions) < 1:
        raise SystemExit("positions must lie between 1 and --size")
    settings = with_overrides(settings, "retrieval", {"retriever": "hybrid", "top_k": 5})
    settings = with_overrides(settings, "rerank", {"enabled": False})
    settings = with_overrides(settings, "generation", {"provider": "ollama"})
    models = ModelCache()
    model = models.embedding(settings)
    corpus = build_indexed_corpus(settings, model)
    retrieval = build_retrieval_pipeline(settings, corpus, model, None)
    minimum = settings.evaluation.evidence_min_coverage
    cases: list[PositionCase] = []
    skipped = 0
    for resolved in load_golden(settings, corpus.documents):
        question = resolved.question
        if question.kind not in options.kinds or len(question.evidence) != 1:
            continue
        gold = gold_chunk(resolved, corpus.chunks)
        if gold is None:
            skipped += 1
            continue
        distractors = hard_distractors(resolved, gold, retrieval, options.size - 1, minimum)
        if len(distractors) < options.size - 1:
            skipped += 1
            continue
        cases.append(PositionCase(question=resolved, gold=gold, distractors=distractors))
    cases = cases[: options.limit] if options.limit else cases
    print(
        f"{len(cases)} questions; {skipped} skipped "
        "(no chunk holds the whole quote, or too few hard distractors)"
    )
    answerer = LlmAnswerer(OllamaGenerator(settings.generation, settings.seed))

    def progress(result: PositionResult) -> None:
        mark = "PASS" if result.correct else ("REFUSED" if result.refused else "FAIL")
        print(
            f"  {result.id:<26} position {result.position:>2}  {mark:<7} "
            f"tokens={result.prompt_tokens} {result.milliseconds:>7.0f} ms",
            flush=True,
        )

    command = "rag-lens " + " ".join(sys.argv[1:])
    metadata = run_metadata(settings, command, False)
    results = run_positions(cases, options.positions, answerer, RegexTokenizer(), progress)
    summary = summarize_positions(results, settings.generation.context_window)
    directory = run_directory(settings, "position")
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (directory / "settings.json").write_text(settings.model_dump_json(indent=2) + "\n")
    (directory / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (directory / "results.jsonl").write_text("".join(r.model_dump_json() + "\n" for r in results))
    print(json.dumps(summary, indent=2))
    print(f"wrote {directory}")


def run_experiment(settings: Settings, options: argparse.Namespace) -> None:
    suite = load_suite(options.suite)
    root = run_directory(settings, suite.name)
    models = ModelCache()
    command = "rag-lens " + " ".join(sys.argv[1:])

    def run_variant(
        variant: Variant, variant_settings: Settings
    ) -> tuple[int, dict[str, object], dict[str, bool]]:
        print(f"== {variant.name}: {variant.description}", flush=True)
        outcome = run_evaluation(
            variant_settings,
            root / variant.name,
            command,
            suite.mode == "retrieval",
            models,
            suite.question_ids,
        )
        cutoffs = variant_settings.evaluation.cutoffs
        cutoff = max(k for k in cutoffs if k <= variant_settings.retrieval.top_k)
        return outcome.chunks, outcome.summary, question_success(outcome.results, cutoff)

    table = run_suite(suite, settings, run_variant)
    root.mkdir(parents=True, exist_ok=True)
    (root / "suite.toml").write_bytes(options.suite.read_bytes())
    report = f"# {suite.name}\n\n{suite.question}\n\nCommand: `{command}`\n\n{table}\n"
    (root / "comparison.md").write_text(report)
    print(f"\n{table}\n\nwrote {root}")


RETRIEVAL_VARIANTS = (
    ("dense", False),
    ("bm25", False),
    ("hybrid", False),
    ("hybrid", True),
)


def run_bench_retrieval(settings: Settings, options: argparse.Namespace) -> None:
    model = load_embedding_model(settings)
    reranker = CrossEncoderReranker(settings.rerank)
    corpus = build_indexed_corpus(settings, model)
    probes = probe_queries(corpus.chunks, options.queries, settings.seed)
    print(f"probes={len(probes)} chunks={len(corpus.chunks)} top_k={settings.retrieval.top_k}")
    print("| retriever | rerank | stage | median ms | p95 ms | source chunk in top k |")
    print("| --- | --- | --- | ---: | ---: | ---: |")
    for retriever, rerank_enabled in RETRIEVAL_VARIANTS:
        variant = with_overrides(settings, "retrieval", {"retriever": retriever})
        variant = with_overrides(variant, "rerank", {"enabled": rerank_enabled})
        pipeline = build_retrieval_pipeline(variant, corpus, model, reranker)
        pipeline.retrieve(probes[0][1])
        stage_times: dict[str, list[float]] = {}
        found = 0
        for position, text in probes:
            results, trace = pipeline.retrieve(text)
            found += any(r.chunk.chunk_id == corpus.chunks[position].chunk_id for r in results)
            for stage in trace.stages:
                stage_times.setdefault(stage.name, []).append(stage.milliseconds)
            stage_times.setdefault("total", []).append(trace.total_milliseconds)
        for stage_name, values in stage_times.items():
            share = f"{found / len(probes):.2f}" if stage_name == "total" else ""
            print(
                f"| {retriever} | {rerank_enabled} | {stage_name} | "
                f"{statistics.median(values):.2f} | {percentile(values, 0.95):.2f} | {share} |"
            )


def run_download(settings: Settings) -> None:
    model = load_embedding_model(with_overrides(settings, "embedding", {"allow_download": True}))
    print(f"ready: {model.model.name} dimensions={model.model.dimension}")
    reranker = CrossEncoderReranker(settings.rerank, allow_download=True)
    print(f"ready: {reranker.name}")


def run_ui(settings: Settings, options: argparse.Namespace) -> None:
    import uvicorn

    from rag_lens.ui.app import create_app
    from rag_lens.ui.scenarios import load_scenarios
    from rag_lens.ui.workbench import Workbench

    app = create_app(
        Workbench(settings), settings.evaluation.runs_dir, load_scenarios(options.scenarios)
    )
    print(f"RAG Lens UI on http://127.0.0.1:{options.port}/ (local only; Ctrl+C to stop)")
    uvicorn.run(app, host="127.0.0.1", port=options.port, log_level="warning")


def main(arguments: list[str] | None = None) -> int:
    """Entry point for the rag-lens command."""
    options = build_parser().parse_args(arguments)
    settings = load_settings(options.config)
    if options.command == "config":
        print(settings.model_dump_json(indent=2))
    elif options.command == "hardware":
        print(detect_hardware().model_dump_json(indent=2))
    elif options.command == "ingest":
        run_ingest(settings)
    elif options.command == "chunk":
        run_chunk(settings, options)
    elif options.command == "download-models":
        run_download(settings)
    elif options.command == "index":
        run_index(settings)
    elif options.command == "search":
        run_search(settings, options)
    elif options.command == "bench-vectors":
        run_bench_vectors(settings, options)
    elif options.command == "tokens":
        run_tokens(settings)
    elif options.command == "ask":
        run_ask(settings, options)
    elif options.command == "eval-check":
        run_eval_check(settings, options)
    elif options.command == "eval":
        run_eval(settings, options)
    elif options.command == "position-test":
        run_position_test(settings, options)
    elif options.command == "experiment":
        run_experiment(settings, options)
    elif options.command == "bench-retrieval":
        run_bench_retrieval(settings, options)
    elif options.command == "ui":
        run_ui(settings, options)
    return 0

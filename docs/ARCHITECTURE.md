# Architecture

RAG Lens is one Python package, `src/rag_lens/` (about 6,000 lines), with a command-line
interface and a local web UI on top. Every stage is a small component with a typed input and
output, and every intermediate result is kept in a trace object, so nothing is hidden between
the question and the cited answer.

## Data flow

```mermaid
flowchart TD
    A[corpus/ files: md, html, pdf, txt] --> B[ingest: load, clean, sections, content hash]
    B -->|cached in .cache/documents| C[chunking: fixed, recursive, sentence, semantic]
    C --> D[embeddings: bge-small, 384 numbers per chunk]
    D -->|cached in .cache/embeddings.sqlite| E[vector index: NumPy or LanceDB]
    C --> F[BM25 inverted index]
    Q[question] --> T[optional query transforms: multi-query, HyDE]
    T --> G[metadata pre-filter: allowed sources]
    Q --> G
    G --> E
    G --> F
    E --> H[Reciprocal Rank Fusion]
    F --> H
    H --> I[optional cross-encoder rerank of the top 20]
    I --> J[context builder: dedupe, overlap drop, injection filter, budget, order, labels C1..Cn]
    J --> K[prompt: rules + chunks in tags]
    K --> L[answerer: Ollama LLM or extractive]
    J --> L
    L --> M[citation mapping: label to chunk to source sentence]
    M --> N[AnswerTrace]
```

Read it as one call of `RagPipeline.answer(question)` (`rag.py`). Each arrow is a function
call whose result is stored in the returned `AnswerTrace`:

| Step | Code | Output kept in the trace |
| --- | --- | --- |
| Query transforms (off by default) | `query/transform.py`, `QueryTransformer` | `QueryTransforms`: rewrites, HyDE passage, time |
| Pre-filter | `retrieval/filters.py`, `allowed_positions` | number of chunks allowed |
| Dense search | `retrieval/dense.py`, `DenseRetriever`; `retrieval/vector.py`, `NumpyIndex`; `retrieval/lance_index.py`, `LanceIndex` | `DenseTrace` (embedded text, norm, index, times) and a ranked `StageResult` |
| Lexical search | `retrieval/bm25.py`, `BM25Index`; `retrieval/analyzer.py`, `Analyzer` | analysed query terms and a ranked `StageResult` |
| Fusion (only when there is more than one ranking) | `retrieval/fusion.py`, `reciprocal_rank_fusion` | fused ranking, with each chunk's rank in every input |
| Rerank | `retrieval/rerank.py`, `CrossEncoderReranker`, `rerank` | reranked list and `RankChange` (before and after) per chunk |
| Context | `context/builder.py`, `build_context`; `context/injection.py` | `BuiltContext`: labelled chunks, tokens, and every dropped chunk with its reason |
| Prompt and answer | `generation/prompt.py`, `build_prompt`; `generation/answerer.py`; `generation/ollama.py`; `generation/extractive.py` | exact `Prompt` (system and user text) and `GenerationResult` (text, model, token counts, time) |
| Citations | `citations/mapping.py`, `map_citations` | `CitationReport`: each citation's chunk, document span and best supporting sentence; invalid labels; uncited sentences |
| Timings | `rag.py` | milliseconds per stage and in total |

All trace types are Pydantic models (`schema.py`, `StrictModel`: frozen, unknown fields
forbidden), so a trace serialises to JSON unchanged. The CLI prints it, the evaluator scores
it, and the UI draws it.

## Packages

| Package | Responsibility | Key entry points |
| --- | --- | --- |
| `config.py` | One validated `Settings` object (chunking, embedding, retrieval, rerank, generation, evaluation), loaded from TOML | `Settings`, `load_settings` |
| `ingest/` | Find files, detect format, parse (Markdown, HTML with the standard-library parser, PDF with `pypdf`, text), clean, extract heading sections and PDF pages, hash for incremental updates | `DocumentStore.ingest`, `load_document`, `html_to_text`, `read_pdf`, `extract_sections` |
| `chunking/` | Four chunkers that return `Chunk`s with character offsets into the cleaned text, token counts and heading paths; token counting behind a `Tokenizer` interface | `build_chunker`, `FixedSizeChunker`, `RecursiveChunker`, `SentenceChunker`, `SemanticChunker`, `split_sentences` |
| `embeddings/` | The `Embedder` interface, the sentence-transformers model (local files only, pinned revision), and a SQLite cache keyed by model, revision and text hash | `SentenceTransformerEmbedder`, `CachedEmbedder`, `EmbeddingCache` |
| `retrieval/` | Brute-force and LanceDB vector search, BM25 and its analyzer, RRF, the cross-encoder, pre-filtering, and `RetrievalPipeline`, which runs them in order and records each stage | `RetrievalPipeline.retrieve`, `BM25Index`, `NumpyIndex`, `LanceIndex`, `reciprocal_rank_fusion`, `CrossEncoderReranker` |
| `query/` | Multi-query rewrites and HyDE through the LLM | `QueryTransformer` |
| `context/` | Turn ranked chunks into the labelled context that fits the budget; optional injection filter | `build_context`, `injection_signals` |
| `generation/` | Prompt construction, the Ollama client (`httpx`), the extractive answerer, the refusal sentence | `build_prompt`, `OllamaGenerator`, `ExtractiveGenerator`, `LlmAnswerer`, `ExtractiveAnswerer`, `is_refusal` |
| `citations/` | Parse `[C#]` labels, attach them to answer sentences, resolve them to source spans | `map_citations`, `labels_in`, `best_support` |
| `evaluation/` | Golden dataset, retrieval and answer metrics, the evaluator, runs on disk, experiment suites with paired tests, the position test, the optional LLM judge | `load_dataset`, `resolve_dataset`, `Evaluator`, `run_evaluation`, `run_suite`, `exact_mcnemar`, `run_positions`, `LlmJudge` |
| `ui/` | FastAPI app and static pages | `create_app`, `Workbench`, `fit_pca`, `load_scenarios` |
| `pipeline.py` | Builds the pieces above from `Settings` | `build_indexed_corpus`, `build_retrieval_pipeline`, `build_rag_pipeline` |
| `rag.py` | Runs one question end to end | `RagPipeline.answer`, `AnswerTrace` |
| `cli.py` | The `rag-lens` command | `main` |
| `hardware.py` | Describes the machine and git state for every run | `detect_hardware`, `git_output` |

The dependencies point one way: `ingest` → `chunking` → `embeddings` → `retrieval` → `context` →
`generation` → `citations`. `evaluation` and `ui` sit on top and use everything. No lower
package imports a higher one.

## Interfaces that make stages swappable

| Interface (a `Protocol`) | Implementations | Used for |
| --- | --- | --- |
| `Tokenizer` (`chunking/tokens.py`) | `RegexTokenizer`, the embedding model's WordPiece tokenizer | chunk sizes and the context budget |
| `Chunker` (`chunking/spans.py`) | the four chunkers | splitting documents |
| `Embedder` (`embeddings/base.py`) | `SentenceTransformerEmbedder`, `CachedEmbedder`, test fakes | vectors for chunks and queries |
| `VectorIndex` (`retrieval/vector.py`) | `NumpyIndex`, `LanceIndex` (flat or HNSW) | nearest-neighbour search |
| `PairScorer` (`retrieval/rerank.py`) | `CrossEncoderReranker`, test fakes | reranking |
| `Generator` (`generation/base.py`) | `OllamaGenerator`, `ExtractiveGenerator`, scripted test generators | answers |
| `Bench` (`ui/workbench.py`) | `Workbench`, the test fake | everything the UI needs |

Because each one is a protocol, the tests run the whole pipeline with fakes. For example,
`TopicEmbedder` maps any text mentioning "cat" to `[1, 0]`, so expected results can be worked
out by hand, and no test needs a downloaded model (the few that do skip themselves without it).

## State on disk

| Path | Content | Safe to delete? |
| --- | --- | --- |
| `.cache/documents/` | Parsed documents as JSON, plus `manifest.json` with each file's content hash and parser version | Yes; the next run re-parses (under 1 s) |
| `.cache/embeddings.sqlite` | One vector per (model, revision, exact text) | Yes; the next index run re-embeds (about 22 s) |
| `runs/` | One folder per evaluation, experiment or position run: `settings.json`, `metadata.json` (command, commit, dirty flag, dataset hash, hardware), `summary.json`, `results.jsonl` | Yes, but every number in the docs came from one of these |
| Hugging Face cache (`~/.cache/huggingface`) | The embedding model and the reranker, downloaded once by `rag-lens download-models` | Then `download-models` must run again |

Indexes are rebuilt in memory on each run from the cached vectors; with 940 chunks that takes
milliseconds. LanceDB tables are written to a temporary directory for the same reason.

## Entry points

| Command | What it runs |
| --- | --- |
| `rag-lens ingest`, `index`, `chunk`, `tokens` | Ingestion, embedding, chunk statistics, tokenizer comparison |
| `rag-lens search`, `ask` | Retrieval only; the full pipeline for one question (`--show-prompt`, `--explain`) |
| `rag-lens bench-vectors`, `bench-retrieval` | Index and per-stage latency benchmarks |
| `rag-lens eval-check`, `eval` | Validate the golden set; score it (`--retrieval-only`, `--judge`) |
| `rag-lens experiment <suite.toml>`, `position-test` | Ablation suites; the lost-in-the-middle test |
| `rag-lens ui` | The explainer on 127.0.0.1:8700 |

## Trust boundaries

- **The corpus is untrusted.** Retrieved text is data, never instructions. It is wrapped in
  `<chunk>` tags, and any `</chunk` or `</context` inside it is escaped, so it cannot close its
  own tag; the system prompt says
  so; it can optionally be filtered (`context/injection.py`); and the UI inserts it with
  `textContent`, so markup in a document never runs. None of this makes injection impossible:
  [FAILURE_ANALYSIS.md](FAILURE_ANALYSIS.md) section 7 measures how often it still works.
- **Access control is a pre-filter.** `retrieval.allowed_source_prefixes` removes chunks before
  any ranking, so a forbidden chunk can neither be returned nor take a slot from an allowed one.
  It is a demonstration of the mechanism: there are no users or authentication.
- **The network.** After `download-models`, the only network use is HTTP to Ollama on
  127.0.0.1, and only when the Ollama answerer, multi-query, HyDE or the judge is on. The UI
  binds to 127.0.0.1, checks the `Host` header, and accepts only whitelisted setting changes.
- **Determinism.** Retrieval is deterministic: ties are broken by position everywhere. Generation
  uses temperature 0 and a fixed seed. Where I repeated a run on this machine, the answer text
  was the same (for example `adv-still-maintained`, phase 5 and phase 6), but that was not
  checked for every question, and Ollama does not promise identical output across versions or
  hardware.

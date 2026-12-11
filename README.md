# RAG Lens

A glass-box Retrieval-Augmented Generation (RAG) system. Every stage of the pipeline (ingestion,
chunking, embeddings, dense and lexical search, fusion, reranking, context building, generation and
citations) can be inspected, swapped and measured against a golden dataset.

It runs locally. The default generator is an extractive, no-model mode, so the project works with no
model download and no paid API. A local LLM through [Ollama](https://ollama.com) is optional.

## Status

Work is done in phases; see [docs/PLAN.md](docs/PLAN.md). Phases 1 to 7 (setup, ingestion and
chunking, embeddings and vector search, BM25, fusion and reranking, generation with citations,
golden dataset and evaluation, experiments and failure analysis) are in place. Measured results,
from 63 hand-written questions on one machine, are in [docs/EVALUATION.md](docs/EVALUATION.md)
and [docs/FAILURE_ANALYSIS.md](docs/FAILURE_ANALYSIS.md); a full results summary with
limitations comes in phase 9.

## Quick start

```bash
uv sync
uv run rag-lens download-models
uv run rag-lens index
uv run rag-lens search "How do I stop the AI from reading files outside my project?"
uv run rag-lens search "walrus operator" --retriever bm25 --explain
uv run rag-lens search "Which files can the server never read?" --retriever hybrid --rerank
uv run rag-lens bench-retrieval
uv run rag-lens chunk --strategy all
uv run rag-lens bench-vectors
uv run rag-lens ask "Which files can the server never read?" --retriever hybrid --rerank
uv run rag-lens ask "Which files can the server never read?" --provider ollama --show-prompt
uv run rag-lens eval-check
uv run rag-lens eval --retrieval-only --retriever hybrid --rerank
uv run rag-lens experiment configs/experiments/retrievers.toml
uv run rag-lens position-test --limit 5
uv run pytest
```

`download-models` fetches the embedding model and the reranker once (about 450 MB on disk). Every other command works
offline. `--provider ollama` needs [Ollama](https://ollama.com) running with `gemma4:12b` pulled; the
default `extractive` answerer needs no language model. Tests that need a model or Ollama are skipped
when it is not available.

## Corpus

See [corpus/SOURCES.md](corpus/SOURCES.md) for every document, its origin and its licence.

## Licence

MIT. Corpus documents keep their own licences, listed in `corpus/SOURCES.md`.

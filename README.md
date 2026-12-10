# RAG Lens

A glass-box Retrieval-Augmented Generation (RAG) system. Every stage of the pipeline (ingestion,
chunking, embeddings, dense and lexical search, fusion, reranking, context building, generation and
citations) can be inspected, swapped and measured against a golden dataset.

It runs locally. The default generator is an extractive, no-model mode, so the project works with no
model download and no paid API. A local LLM through [Ollama](https://ollama.com) is optional.

## Status

Work is done in phases; see [docs/PLAN.md](docs/PLAN.md). Phases 1 to 3 (setup, ingestion and
chunking, embeddings and vector search) are in place. Retrieval quality has not been evaluated yet,
so this README reports no quality results.

## Quick start

```bash
uv sync
uv run rag-lens download-models
uv run rag-lens index
uv run rag-lens search "How do I stop the AI from reading files outside my project?"
uv run rag-lens chunk --strategy all
uv run rag-lens bench-vectors
uv run pytest
```

`download-models` fetches the embedding model (about 130 MB) once. Every other command works
offline. Tests that need the model are skipped when it is not downloaded.

## Corpus

See [corpus/SOURCES.md](corpus/SOURCES.md) for every document, its origin and its licence.

## Licence

MIT. Corpus documents keep their own licences, listed in `corpus/SOURCES.md`.

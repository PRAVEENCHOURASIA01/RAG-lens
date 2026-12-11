# RAG Lens

A glass-box Retrieval-Augmented Generation (RAG) system. Every stage of the pipeline (ingestion,
chunking, embeddings, dense and lexical search, fusion, reranking, context building, generation and
citations) can be inspected, swapped and measured against a golden dataset.

It runs locally. The default generator is an extractive, no-model mode, so the project works with no
model download and no paid API. A local LLM through [Ollama](https://ollama.com) is optional.

## Status

Work is done in phases; see [docs/PLAN.md](docs/PLAN.md). Phases 1 to 8 (setup, ingestion and
chunking, embeddings and vector search, BM25, fusion and reranking, generation with citations,
golden dataset and evaluation, experiments and failure analysis, explainer UI) are in place. Measured results,
from 63 hand-written questions on one machine, are in [docs/EVALUATION.md](docs/EVALUATION.md)
and [docs/FAILURE_ANALYSIS.md](docs/FAILURE_ANALYSIS.md); a full results summary with
limitations comes in phase 9.

## Explainer UI

```bash
uv run rag-lens ui
```

This opens a local web app at <http://127.0.0.1:8700/>, which shows every stage of the system:

- **Query trace:** what BM25 and the dense retriever return, how fusion and the reranker reorder
  them, which chunks fit in the context and why others were dropped, the exact prompt, and the
  source sentence behind each citation.
- **Chunk explorer:** one document chunked two ways side by side, with overlaps and gaps marked.
- **Embedding map:** a 2-D PCA projection of all chunk vectors, with a check of how many of a
  question's true nearest neighbours stay nearest in 2-D (on this corpus, often only 1 of 10).
- **Experiments:** every suite and evaluation run found in `runs/`, with the command, commit and
  hardware it came from.
- **Break it:** seven scenarios that each switch off one defence and run the same question with
  and without it (`configs/break-it.toml`).

The server listens on 127.0.0.1 only and rejects requests for any other host name. The pages load
nothing from other hosts and contain no analytics. The only outgoing connection is to Ollama on
127.0.0.1, and only when you choose the Ollama answerer. FastAPI installs the
`opentelemetry-api` package as a dependency. Without an OpenTelemetry SDK and exporter, which this
project does not install, it records and sends nothing. While the UI served queries, `lsof` showed
the server's only sockets were its own listener on 127.0.0.1:8700 and connections to Ollama on
127.0.0.1:11434. Requests are handled one at a time, so
while the local LLM answers (10 to 30 seconds), other pages wait. The browser can change only the
settings listed in `ui/workbench.py`, never file paths or the Ollama URL. Tested only in the
Chromium-based browser pane of the Claude desktop app on macOS; not tested in Safari, Firefox or
on Windows or Linux.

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
uv run rag-lens ui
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

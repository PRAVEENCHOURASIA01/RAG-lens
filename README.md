# RAG Lens

A glass-box Retrieval-Augmented Generation (RAG) system. Every stage, from ingestion and chunking
through embeddings, BM25, fusion, reranking, context building and generation to citations, is
a small component you can inspect, swap and measure against a golden dataset. The core
algorithms (BM25, Reciprocal Rank Fusion, the retrieval and answer metrics, the paired
significance test, PCA) are written by hand, not imported.

It runs locally and offline after a one-time model download. The default answerer is
extractive and needs no language model; a local LLM through [Ollama](https://ollama.com) is
optional. No paid API is used.

## What the measurements show

63 hand-written questions over 27 documents (940 chunks), on one Apple M5 laptop. Each number
comes from a run in `runs/`, reproducible with the command given in the linked document.

| Finding | Evidence |
| --- | --- |
| Hybrid retrieval with cross-encoder reranking was the best configuration measured | Hit@5 0.788 against 0.558 for dense alone; 13 questions gained and 1 lost (p < 0.01). [EVALUATION.md](docs/EVALUATION.md) |
| BM25 alone did at least as well as the small embedding model on this technical corpus | Hit@5 0.673 against 0.558 (p = 0.18, so not established) |
| Reranking is the expensive step | About 300 ms per query on CPU, against 10 ms for hybrid search |
| Most wrong answers are retrieval failures | 10 of gemma4's 13 wrong answers never had their evidence in the prompt |
| A local 12B model beats copying sentences by a wide margin | Accuracy 0.794 for `gemma4:12b`, against 0.302 for the extractive answerer; it refused all 9 unanswerable questions |
| A document in the corpus can hijack the answer | The injected instruction won on 3 of 12 probes with prompt rules alone, and on 0 with a filter that was written for this attack. [FAILURE_ANALYSIS.md](docs/FAILURE_ANALYSIS.md) |
| Not found here: a "lost in the middle" effect, or gains from multi-query or HyDE | 41, 41 and 40 of 42 correct with the evidence first, middle and last; neither query transform improved retrieval significantly |

What these numbers do **not** show: anything about other corpora, other models, longer contexts
or other hardware. The dataset is small enough that one question moves Hit@5 by about 0.02,
so differences of a few questions are noise unless the paired test says otherwise.

## Requirements

- macOS or Linux, with [uv](https://docs.astral.sh/uv/). Python 3.11 or later; uv installs it
  if needed. Development used Python 3.13.18. CI runs the tests on Ubuntu and macOS with
  Python 3.11 and 3.13.
- About 230 MB of disk space for the embedding model and the reranker (226 MB measured).
- Optional: Ollama with `gemma4:12b` (7.7 GB) for LLM answers, query transforms and the judge.
  Tested with Ollama 0.40.17.

## Quick start

```bash
uv sync
uv run rag-lens download-models
uv run rag-lens index
uv run rag-lens ask "Which files can the server never read?" --retriever hybrid --rerank
uv run rag-lens ui
```

`download-models` is the only step that uses the internet. Everything after it works offline.

More commands:

```bash
uv run rag-lens search "walrus operator" --retriever bm25 --explain
uv run rag-lens ask "Which files can the server never read?" --provider ollama --show-prompt
uv run rag-lens chunk --strategy all
uv run rag-lens bench-vectors
uv run rag-lens bench-retrieval
uv run rag-lens eval-check
uv run rag-lens eval --retrieval-only --retriever hybrid --rerank
uv run rag-lens eval --retriever hybrid --rerank --provider ollama --judge
uv run rag-lens experiment configs/experiments/retrievers.toml
uv run rag-lens position-test --limit 5
uv run pytest
```

Settings live in one validated object (`src/rag_lens/config.py`). Override them with a TOML
file (`--config configs/ollama.toml`) or command-line flags. An experiment is a TOML file in
`configs/experiments/` that lists variants as setting overrides.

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
  question's true nearest neighbours stay nearest in 2-D (for the example question, 1 of 10).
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

## Documentation

| Document | Contents |
| --- | --- |
| [RAG_CONCEPTS.md](docs/RAG_CONCEPTS.md) | The ideas behind every stage, from first principles, with worked examples and the numbers measured here |
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | Data flow, packages, interfaces, state on disk, trust boundaries |
| [DESIGN_DECISIONS.md](docs/DESIGN_DECISIONS.md) | Every significant choice, the alternatives and the reason, including the decisions that turned out wrong |
| [EVALUATION.md](docs/EVALUATION.md) | Golden dataset, metric definitions, baseline results, ablations with paired tests |
| [FAILURE_ANALYSIS.md](docs/FAILURE_ANALYSIS.md) | Seven failure types, each measured or reported as not observed |
| [PLAN.md](docs/PLAN.md) | Phase-by-phase log: corpus statistics, benchmarks and failure cases as they were found |
| [TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) | Known problems and their fixes |

## Limitations

- **Small evaluation.** 63 questions written by one person, who also built the system. The
  defaults were chosen before the ablations and not tuned afterwards, but there is no held-out
  question set.
- **One machine, one LLM.** All timings and answer results come from an Apple M5 and
  `gemma4:12b`. Nothing was run by hand on Linux or Windows; CI only runs the tests there.
- **Scoring is approximate.** Key facts are matched as words, so a correct answer in unexpected
  wording counts as wrong (one case is documented). The faithfulness check is lexical, and the
  LLM judge is a 12B model's opinion.
- **The injection filter is weak.** It catches the one attack it was written for. A reworded
  attack gets through.
- **Access control is a demonstration.** Source filtering works before ranking, but there are
  no users, roles or authentication.
- **The UI is single-user.** It handles one request at a time and was tested in one browser.

## Corpus

27 documents: the DevOps MCP project's documentation (Markdown), 14 Python Enhancement Proposals
(HTML), PEP 572 as a generated PDF, and one adversarial document containing a prompt injection.
See [corpus/SOURCES.md](corpus/SOURCES.md) for every document, its origin and its licence.

## Licence

MIT. Corpus documents keep their own licences, listed in `corpus/SOURCES.md`.

# RAG Lens: project plan

This plan is updated at the end of every phase. Statements about results only appear once a run has
produced them.

## Goal

Build a RAG system where each stage is a small, replaceable component with a visible input, output
and timing, and measure every design choice against a golden dataset instead of assuming it helps.

## Machine used for development

Recorded with `uv run rag-lens hardware`: Apple M5, 10 CPU cores, 16 GiB memory, macOS 27.2.1,
Python 3.13.18 (managed by uv). Ollama 0.40.17 with `gemma4:12b` installed (7.7 GB). Other operating
systems are covered only by CI; nothing else has been tested by hand.

## Corpus

Details and licences: `corpus/SOURCES.md`. Measured on 2026-12-11 with a fresh cache
(`rm -rf .cache && uv run rag-lens ingest`), on the machine above:

| Folder | Documents | Format | Words (`str.split`) | Regex tokens |
| --- | ---: | --- | ---: | ---: |
| `devops-mcp/` | 11 | Markdown | 18,133 | 31,004 |
| `peps/` | 14 | HTML | 73,321 | 99,997 |
| `pdf/` | 1 (PEP 572, generated) | PDF, 21 pages | 6,716 | 9,490 |
| `adversarial/` | 1 | Markdown | 107 | 142 |
| **Total** | **27** | | **98,277** | **140,633** |

At about 500 words per page this is roughly 200 pages. A full parse took 0.386 s; a second run
with no changes parsed 0 files in 0.004 s (incremental ingestion).

There is no `.txt` document in the corpus; the plain-text loader is covered by unit tests only.

## Architecture (package layout)

```text
src/rag_lens/
  config.py         one validated Settings object, loaded from TOML (configs/*.toml)
  hardware.py       machine description attached to every timing
  ingest/           loaders (md, txt, html, pdf), cleaning, metadata, content hashes
  chunking/         fixed, recursive, sentence, semantic chunkers; token counts and offsets
  embeddings/       Embedder interface, sentence-transformers model, on-disk cache
  retrieval/        NumPy cosine, LanceDB index, BM25, Reciprocal Rank Fusion, metadata filters
  rerank/           cross-encoder reranker with before/after ranks
  query/            multi-query and HyDE, off by default
  context/          dedupe, ordering, token budget, chunk labels
  generation/       Generator interface: extractive (default), Ollama
  citations/        citation parsing, mapping to source spans, invalid-citation flags
  evaluation/       golden dataset model, retrieval and generation metrics, experiment runner
  trace.py          one record per query with every stage's input, output and timing
  web/              FastAPI app and static HTML/JS dashboard
```

## Key decisions taken in phase 1

| Decision | Alternatives | Reason |
| --- | --- | --- |
| Plain Pydantic models loaded from TOML, `extra="forbid"`, frozen | pydantic-settings, YAML, Hydra | One dependency, typos in config files fail loudly, standard-library TOML parser |
| Default generator is extractive | Ollama by default | The whole pipeline and its tests run with no model; Ollama is one config switch (`configs/ollama.toml`) |
| Default embedding model `BAAI/bge-small-en-v1.5`, reranker `cross-encoder/ms-marco-MiniLM-L-6-v2` | Larger BGE/E5 models | Small enough for CPU on a laptop; exact revisions get pinned in phases 3 and 4 when first downloaded |
| ~~FAISS as the real vector index~~ Replaced by LanceDB in phase 3 | Chroma, LanceDB | See "Phase 3 design decisions": FAISS crashed next to PyTorch on macOS |
| Python pinned to 3.13 locally, CI on 3.11 and 3.13 | 3.14 | 3.14 is the system Python here, but ML wheels such as PyTorch are most reliable on 3.13 |

## Phases

1. Plan, corpus choice, repository setup. **Done.**
2. Ingestion and chunking. **Done.**
3. Embeddings and brute-force vector search. **Done.**
4. BM25, hybrid fusion and reranking.
5. Generation with citations.
6. Golden dataset and evaluation harness.
7. Experiments, ablations and failure analysis.
8. Explainer UI.
9. Documentation, final review, private notes (outside the repository).

## Phase 2 results: chunking statistics

Command: `uv run rag-lens chunk --strategy all --size N --overlap N/8` (token counts use the regex
tokenizer, not the embedding model's tokenizer). Semantic chunking is implemented and unit-tested
with a fake embedder, but has not been run on the corpus yet because it needs the embedding model
from phase 3.

| Strategy | Chunks | Min | Median | Mean | Max | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed-128-16 | 1268 | 17 | 128 | 126.6 | 128 | 0.079 |
| recursive-128 | 1607 | 3 | 94 | 87.5 | 128 | 0.106 |
| sentence-128-16 | 1357 | 2 | 115 | 107.1 | 128 | 0.101 |
| fixed-256-32 | 639 | 41 | 256 | 250.7 | 256 | 0.073 |
| recursive-256 | 940 | 4 | 159 | 149.6 | 256 | 0.097 |
| sentence-256-32 | 666 | 4 | 241.5 | 226.3 | 256 | 0.096 |
| fixed-512-64 | 323 | 82 | 512 | 494 | 512 | 0.071 |
| recursive-512 | 663 | 9 | 162 | 212.1 | 512 | 0.095 |
| sentence-512-64 | 335 | 20 | 495 | 462.2 | 512 | 0.095 |

Observations, from these numbers only:

- Recursive chunking never crosses a section boundary, so its median barely moves from size 256
  (159 tokens) to 512 (162 tokens): most sections are shorter than 256 tokens. Its chunk size is
  set by the document's structure more than by the size setting.
- Fixed-size chunks are almost all exactly the size limit; only each document's last chunk is
  shorter.
- With recursive-256, 26 of 940 chunks (2.8%) have fewer than 20 tokens. Most are a heading
  followed by a code block too large to share a chunk with it. Joining headings that have no
  body to the next section reduced this from 64. Prefixing each chunk with its heading path when
  embedding is the planned remedy, to be measured in phase 3.

## Phase 2 design decisions

| Decision | Alternatives | Reason |
| --- | --- | --- |
| HTML converted with the standard-library `html.parser` into Markdown-like text | BeautifulSoup, trafilatura | No dependency; one section parser then serves both Markdown and HTML, so heading paths work the same way |
| Content root is `<main>`, else `<article>`, else `<body>`; `nav`, `header`, `footer`, `aside`, hidden elements and table-of-contents blocks are dropped | Site-specific selectors | Works for PEP pages without PEP-specific code |
| PDF text: NFKC, rejoin end-of-line hyphens, collapse justified spaces, rejoin lines that are at least 80% as wide as the widest line on the page | Layout-aware extraction | Simple, explainable rules; they can wrongly join a long code line or a word that really has a hyphen |
| No headings for PDF documents | Guess headings from font size | Font information is not reliable across PDFs; PDF chunks keep page numbers instead |
| Change detection hashes the raw file bytes, plus a parser version number | Hash the cleaned text | A file is only parsed when it changed; changing the parser forces a re-parse |
| Chunk offsets point into the cleaned text, which is stored | Offsets into the raw file | The cleaned text is what is embedded and shown; mapping back to raw HTML positions adds little |
| Token counts come from a regex tokenizer behind a `Tokenizer` interface | The embedding model's tokenizer | No download needed in phase 2; phase 3 measures how far the counts differ from the model's tokenizer |
| Golden answers will be labelled as character spans, not chunk IDs | Label chunk IDs directly | Chunk IDs differ per strategy and size; a chunk is relevant when it overlaps an evidence span, so one golden set works for every configuration |

## Phase 3 results: embeddings and vector search

Model: `BAAI/bge-small-en-v1.5`, revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` (pinned in
`config.py`), 384 dimensions, 512-token input limit, CPU. Python 3.13.18, PyTorch 2.15.0,
sentence-transformers 6.3.0, LanceDB 0.42.1. All numbers below are from single runs on the Apple
M5 described above; timings vary between runs by a few percent to tens of percent, so read them
as orders of magnitude.

### Embedding and caching (`uv run rag-lens index`, default config: recursive-256)

| Measure | Value |
| --- | --- |
| Chunks / distinct chunk texts | 940 / 930 (10 duplicates, e.g. identical PEP "Copyright" sections) |
| First run, embedding time | 22.4 s |
| Second run, embedding time (all 930 from the SQLite cache) | 0.011 s |
| Model load time (from local files) | 8.7 to 9.7 s |
| Vector norms | all 1.0000 (the model normalizes) |
| Query embedding (one query, CPU) | about 19 ms |
| Brute-force search over 940 vectors | about 0.26 ms |

Semantic chunking at 256 tokens on the whole corpus took 31.3 s the first time (it embeds every
sentence) and 0.16 s afterwards (cache): 979 chunks, median 158 tokens, minimum 1 token.

### Tokenizer mismatch (`uv run rag-lens tokens`)

The model's WordPiece tokenizer produces 159,371 tokens for the corpus against 140,633 regex
tokens (ratio 1.133); for code-heavy chunks the ratio reaches about 1.7. Chunks sized with the
regex tokenizer that exceed the model's 510 content tokens are silently truncated by the model:

| Chunking (regex token sizes) | Chunks | Longer than the model reads | Longest, in model tokens |
| --- | ---: | ---: | ---: |
| fixed-256-32 | 639 | 0 | 445 |
| fixed-512-64 | 323 | 302 | 846 |
| recursive-256 | 940 | 0 | 413 |
| recursive-512 | 663 | 87 | 717 |
| sentence-256-32 | 666 | 0 | 415 |
| sentence-512-64 | 335 | 272 | 835 |

Sizing chunks with the model's own tokenizer (`chunking.tokenizer = "embedding-model"`, size 510)
first still left 13 of 367 chunks over the limit: windows ended inside words, and a word cut in
half re-tokenizes into more pieces. After making window edges stop at word boundaries, 0 of 368
chunks are truncated. `rag-lens index` now prints the number of truncated chunks.

### Vector index comparison (`uv run rag-lens bench-vectors`)

100 queries, k = 10. "Recall vs exact" is the share of the exact top 10 (NumPy) that the index
returns. Corpus queries are one sentence taken from 100 randomly chosen chunks (seed 13); they
measure speed and agreement, not answer quality. Synthetic vectors are random unit vectors, which
have no cluster structure and are therefore a hard case for approximate indexes.

| Data | Index | Vectors | Build ms | Median query ms | p95 query ms | Recall vs exact |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| corpus | numpy | 940 | 0.27 | 0.036 | 0.043 | 1.0 |
| corpus | lancedb-flat | 940 | 9.54 | 0.756 | 0.980 | 1.0 |
| corpus | lancedb-hnsw | 940 | 38.93 | 0.742 | 0.875 | 0.976 |
| corpus | lancedb-hnsw-refine10 | 940 | 35.51 | 1.706 | 1.972 | 1.0 |
| synthetic | numpy | 10,000 | 4.02 | 0.283 | 0.318 | 1.0 |
| synthetic | lancedb-flat | 10,000 | 16.84 | 5.061 | 5.526 | 1.0 |
| synthetic | lancedb-hnsw | 10,000 | 653.05 | 0.941 | 1.419 | 0.948 |
| synthetic | lancedb-hnsw-refine10 | 10,000 | 638.80 | 2.434 | 2.692 | 0.969 |
| synthetic | numpy | 100,000 | 42.15 | 3.651 | 3.966 | 1.0 |
| synthetic | lancedb-flat | 100,000 | 132.26 | 20.322 | 25.095 | 1.0 |
| synthetic | lancedb-hnsw | 100,000 | 6055.83 | 2.240 | 2.566 | 0.882 |
| synthetic | lancedb-hnsw-refine10 | 100,000 | 6077.56 | 3.890 | 4.263 | 0.912 |

Self-retrieval sanity check on the same 100 corpus probes: the chunk a sentence came from was
ranked first for 75% of probes and was in the top 10 for 93%.

Conclusions drawn only from these numbers:

- At this corpus size (940 vectors) brute force with NumPy is about 20 times faster per query than
  any LanceDB variant; the database's per-query overhead dominates.
- An approximate index only beat NumPy at 100,000 vectors (2.24 ms against 3.65 ms median), and
  it lost 11.8% of the true top-10 neighbours there. Re-scoring with full-precision vectors
  (`refine_factor = 10`) recovered part of that (91.2%) at a cost of about 1.7 ms per query.
- Building the HNSW index at 100,000 vectors took about 6 s; brute force needs no build step.
- An earlier run, before tie handling was fixed, showed exact search agreeing only 99.7%; every
  disagreement was a tie at rank 10 between word-for-word identical "Copyright" chunks.

## Phase 3 design decisions

| Decision | Alternatives | Reason |
| --- | --- | --- |
| LanceDB as the real vector index | FAISS (originally planned), Chroma | On macOS, PyTorch and the `faiss-cpu` wheel each bundle their own OpenMP runtime. Running FAISS multi-threaded after PyTorch crashed the process (exit code 139); importing FAISS before PyTorch ran aborted with `OMP: Error #15`. A safe setup depended on import order, which is fragile. LanceDB has no OpenMP dependency and worked in both orders. Chroma sends anonymous usage telemetry by default |
| SQLite embedding cache keyed by model name + revision and SHA-256 of the exact embedded text | One `.npy` file per run; key by chunk ID | Identical texts are embedded once across strategies and runs; changing the model or the text (for example adding a heading prefix) can never return a stale vector |
| Queries prefixed with BGE's retrieval instruction; documents not | No prefix | Recommended by the model's authors for short queries against passages; whether it helps here is measured in phase 6 |
| Model loaded from local files only; downloading needs `rag-lens download-models` | Download on first use | Guarantees offline operation after setup and makes every network access explicit |
| CPU by default | MPS (Apple GPU) | CPU results are reproducible across machines; MPS was not benchmarked |
| Default chunk sizing stays on the regex tokenizer at 256 | Model tokenizer by default | Chunking still works with no model; at 256 regex tokens no chunk exceeded the model's limit (longest: 445 model tokens), and `rag-lens index` reports truncation if a configuration causes it |
| Top-k keeps every candidate tied with the k-th score, then sorts by score and position | `argpartition` alone | `argpartition` drops an arbitrary member of a tie, so results were not deterministic; a unit test caught this |
| On Linux, PyTorch comes from PyTorch's CPU-only package index | PyPI default | The PyPI Linux wheel pulls several GB of CUDA libraries that CI does not need |
| Heading-path prefix for embeddings implemented but off by default | On by default | Its effect must be measured with the golden dataset (phase 6) before it becomes a default |

## Failure cases noticed so far (input for phase 7)

Recorded as they were seen, with the command that shows them. They are examples, not measurements.

1. **Distractor document.** `uv run rag-lens search "Which files can the server never read?"`
   (dense, recursive-256): four of the top five results come from PEP 3333 (WSGI), which talks
   about servers reading files; the DevOps MCP answer (blocked secret files) is not in the top 5.
   The query shares generic words ("server", "read", "files") with an unrelated document.
2. **Rare nickname.** `uv run rag-lens search "walrus operator" --backend lancedb-flat`: PEP 572 is
   first, but ranks 2 to 5 are unrelated. The word "walrus" does not occur in the indexed corpus
   (`grep -ril walrus corpus` finds nothing), so this is a vocabulary-mismatch case for
   comparing BM25 and dense retrieval in phase 4.
3. **Duplicate boilerplate.** Ten chunk texts occur more than once (PEP "Copyright" sections). They
   can fill several top-k slots with the same text; deduplication belongs in context building
   (phase 5).

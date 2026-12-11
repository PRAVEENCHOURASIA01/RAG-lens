# Design decisions

Every significant choice in RAG Lens, with the alternatives considered and the reason. The
tables were written when each decision was taken, phase by phase, and are grouped here by
pipeline stage. A reason that says "measured" points to a run described in
[PLAN.md](PLAN.md), [EVALUATION.md](EVALUATION.md) or [FAILURE_ANALYSIS.md](FAILURE_ANALYSIS.md).

## Decisions that turned out wrong

Kept on record, because the correction is more instructive than the original choice.

| What I decided or claimed | What happened | Now |
| --- | --- | --- |
| FAISS as the vector index | On macOS, FAISS and PyTorch each bundle an OpenMP runtime; the process crashed (exit 139) or aborted, depending on import order | LanceDB, which has no OpenMP dependency (phase 3) |
| `argpartition` for top-k | Ties at rank k were dropped arbitrarily, so results changed between runs | Keep every candidate tied with the k-th score, then sort (phase 3) |
| "walrus" does not occur in the corpus | `grep` cannot read the compressed PDF; the parsed text contains it | Corrected in PLAN failure case 2 (phase 4) |
| Caching query embeddings like documents | Later benchmark configurations looked 100 times faster than the first | Queries are never cached (phase 4) |
| "Which database does DevOps MCP use?" is unanswerable | The README says no database is involved, so "none" is the answer | It is golden question `dm-no-database` (phase 6) |
| One evidence location per golden question | Correct restatements in other files were scored as misses; dense Hit@5 was understated (0.481 instead of 0.558) | 39 reviewed alternative locations (phase 6) |
| The position test's gold chunk could be any accepted location | It picked a PEP header line, and the model rightly refused on it | The primary quote is preferred (phase 7) |
| Checking `cited_gold` with the literal text `[C20]` | Grouped citations such as `[C1, C20]` counted as misses, which created a false lost-in-the-middle trend | The shared citation parser `labels_in` (phase 7) |
| Citing every copied sentence fragment | A bare list number "1." received a citation | Fragments with fewer than three letters join the next sentence (phase 8) |
| Break-it scenarios written from the ablation numbers alone | Two did not show their effect when run live | Every scenario is run before it is kept (phase 8) |

## Project setup (phase 1)

| Decision | Alternatives | Reason |
| --- | --- | --- |
| Plain Pydantic models loaded from TOML, `extra="forbid"`, frozen | pydantic-settings, YAML, Hydra | One dependency, typos in config files fail loudly, standard-library TOML parser |
| Default generator is extractive | Ollama by default | The whole pipeline and its tests run with no model; Ollama is one config switch (`configs/ollama.toml`) |
| Default embedding model `BAAI/bge-small-en-v1.5`, reranker `cross-encoder/ms-marco-MiniLM-L-6-v2` | Larger BGE/E5 models | Small enough for CPU on a laptop; exact revisions get pinned in phases 3 and 4 when first downloaded |
| ~~FAISS as the real vector index~~ Replaced by LanceDB in phase 3 | Chroma, LanceDB | See "Embeddings and vector search" below: FAISS crashed next to PyTorch on macOS |
| Python pinned to 3.13 locally, CI on 3.11 and 3.13 | 3.14 | 3.14 is the system Python here, but ML wheels such as PyTorch are most reliable on 3.13 |

## Ingestion and chunking (phase 2)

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

## Embeddings and vector search (phase 3)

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

## Lexical search, fusion and reranking (phase 4)

| Decision | Alternatives | Reason |
| --- | --- | --- |
| BM25 written by hand with an inverted index (term -> list of (chunk, tf)) | `rank_bm25`, Tantivy, Elasticsearch | Every number can be explained; `explain()` returns each term's tf, df, idf and contribution |
| idf = ln(1 + (N - df + 0.5) / (df + 0.5)) (the Lucene form) | Original Robertson idf | The original can go negative for terms in more than half the documents; this form never does |
| Repeated query terms counted once | Count every occurrence | A user repeating a word should not double its weight |
| Analyzer: NFKC, lowercase, identifier splitting (keeping the whole identifier too), a small stopword list, plural-only stemming; each step can be switched off | Porter stemmer, no splitting | Technical text is full of `snake_case` and `camelCase` names; a full stemmer is hard to explain and conflates words such as "general" and "generate" |
| Reciprocal Rank Fusion with k = 60 | Weighted sum of normalized scores | Cosine scores (about 0.5 to 0.8) and BM25 scores (0 to about 20) are on different scales; RRF uses only ranks, so no normalization is needed. k = 60 is the value from the original RRF paper |
| Rerank the top 20 fused candidates with a cross-encoder | Rerank everything; no reranking | A cross-encoder must run once per (query, chunk) pair; 20 pairs already cost about 285 ms on this CPU |
| Metadata filter applied before ranking (pre-filter) | Filter the top k afterwards (post-filter) | Post-filtering can return fewer than k results and lets forbidden chunks take ranking slots; pre-filtering cannot leak them into any stage |
| Query embeddings are not cached | Cache them like documents | A cached query made later benchmark configurations look 100 times faster than the first; caching repeated queries can be added once it is measured separately |
| BM25-only search does not load the embedding model | Always load it | A fully download-free retrieval path: `rag-lens search "..." --retriever bm25` |

## Context, generation and citations (phase 5)

| Decision | Alternatives | Reason |
| --- | --- | --- |
| Context built in rank order: drop exact duplicates, drop chunks more than 50% covered by an already chosen chunk of the same document, then fill the token budget greedily, letting smaller later chunks fill the gaps | Take the top k as they are | Duplicate PEP "Copyright" chunks and overlapping windows otherwise waste the budget; every drop is recorded with its reason |
| Three orders: rank (default), edges (best at both ends, weakest in the middle) and document order | Rank only | Makes the "lost in the middle" effect testable in phase 7 rather than assumed |
| Chunks wrapped in `<chunk id="C1" source=... section=...>` tags inside `<context>`, with closing tags in chunk text escaped | Plain numbered list | A document cannot end its own chunk early and inject text that looks like it is outside the context |
| One fixed refusal sentence, "I don't know." | Free-form refusals | Refusal can be checked exactly in evaluation |
| Citation labels must look like `[C<number>]`; anything else in brackets is ignored | Accept `[1]` | Avoids reading code such as `list[0]` as a citation; a label that is not in the context is reported as invalid |
| Each citation is resolved to the chunk's span and to the sentence inside it that shares the most terms with the claim, with that overlap recorded | Chunk-level only | Shows the exact supporting text; the overlap is a first, weak signal of whether the claim is supported, used in phase 6 |
| Answer sentences are split with the chunking sentence splitter, and a citation written after a full stop is attached to the sentence before it | A simple regex | The first version split `.env` into two sentences and assigned citations to the wrong sentence (seen in the runs above) |
| Extractive answers: copy the sentences sharing the most question terms (at least 50%), cite each sentence, skip headings, otherwise refuse | No offline mode | The pipeline runs end to end with no model download; it is a baseline to beat, and the first row above shows how weak it is |
| Ollama through `httpx` with `think: false`, temperature 0, fixed seed | Ollama Python client, LangChain | One small dependency; the exact request body is visible and unit-tested |
| Multi-query and HyDE add their own retrieval stages (`dense:q2`, `bm25:q2`, `dense:hyde`, ...), all fused with RRF; reranking still uses the original question | Replace the original query | The original query always takes part, and every variant's contribution stays visible in the trace |
| HyDE passages are embedded as documents, not as queries | Embed as a query | The hypothetical answer is a passage, so it is compared with passages the same way chunks are |
| No prompt-injection filter yet | Filter now | The defence in the prompt (rule 4 and the tags) was measured first; it failed on one of three injection probes. Filters are compared in phase 7 |

## Evaluation (phase 6)

| Decision | Alternatives | Reason |
| --- | --- | --- |
| Golden questions in TOML with verbatim evidence quotes, located by `eval-check` | Chunk ids as labels | Chunk ids change with every chunking setting; quotes do not, so one dataset serves every experiment. A quote that is missing or ambiguous fails loudly |
| Relevance = the chunk holds at least 50% of an evidence quote | Any overlap; the whole quote | Any overlap rewards chunks that end two words into the quote; requiring the whole quote penalises chunk boundaries that are not the retriever's fault |
| Alternative locations (`also`) per evidence piece | One location per question | The DevOps MCP documents restate facts; the first baseline scored correct restatements as misses (see failure case 7) |
| Key facts with accepted wordings, matched as whole words | Exact match with the reference answer; token F1 | Deterministic and explainable; F1 against a reference rewards wording, not facts |
| A lexical "supported claim rate" as the faithfulness proxy, named as such | Only an LLM judge | It is free, deterministic and explainable; its blind spots are documented rather than hidden |
| LLM judge optional (`--judge`), stored separately and labelled as opinion | Judge by default | No paid APIs, and a 12B local model grading its own answers is weak evidence |
| Retrieval-only mode | Always run generation | Retrieval runs take seconds instead of about half an hour, which makes ablations cheap |
| Every run writes settings, command, git commit, dirty flag, dataset hash and hardware | Print results only | Any number in the docs can be traced to the run that produced it |
| Extractive threshold not tuned on the golden set | Tune it | Tuning on the 63 questions used for reporting would inflate the numbers; there is no separate tuning set yet |

## Experiments and failure analysis (phase 7)

| Decision | Alternatives | Reason |
| --- | --- | --- |
| Experiments as TOML suites: a base plus named variants, each a partial override of the settings | Shell scripts with flags; one config file per run | A suite file is the record of what was compared; overrides go through the same validated `Settings`, so a typo fails before anything runs |
| A paired exact McNemar test against the first variant in every table | Report means only; bootstrap intervals | Variants share questions, so a paired test is the right one; it is exact for small counts and short enough to write by hand |
| Defaults left unchanged after the ablations | Adopt the best variant | The best variants were not significant, and choosing them on the reporting questions would inflate the reported numbers |
| Position test builds contexts by hand (gold chunk plus the highest-ranked non-evidence chunks) | Shuffle real retrieval results | Fixing everything except the gold chunk's position isolates the effect being measured |
| Gold chunk prefers the primary evidence quote | Any accepted location | An `also` location (such as a PEP header line) can be weaker evidence; testing position with it measures the label, not the model |
| Injection detector as an optional `mark` or `drop` step, default `none` | Always on; no detector | Keeps earlier baselines comparable; the detector's limits are documented and tested rather than hidden |
| Prompt token counts recorded per position-test call | Trust the context window | Ollama cuts prompts longer than `num_ctx` silently, which would look like a position effect |

## Explainer UI (phase 8)

| Decision | Alternatives | Reason |
| --- | --- | --- |
| The API returns the pipeline's own Pydantic trace objects; the pages only draw them | Compute views in JavaScript | The UI cannot disagree with the evaluated system, because it never recomputes anything |
| Plain HTML, CSS and ES modules, no build step, no external resources | A front-end framework; a CDN | Nothing to install or download, nothing to audit for tracking, and the pages work offline |
| Bind to 127.0.0.1 and check the `Host` header | Bind to all interfaces | Local only. The host check also stops DNS rebinding, where another website points its own name at 127.0.0.1 and calls the API from a visitor's browser |
| A whitelist of settings the browser may change | Accept any override | Retrieved text is untrusted, and so are requests; paths, the corpus root and the Ollama URL stay server-side |
| Retrieved text inserted with `textContent`, never `innerHTML` | Render Markdown | A document can contain HTML or script; showing it as text means it can never run |
| Async handlers that call the synchronous pipeline directly, so one request runs at a time | A thread pool | The models and the SQLite embedding cache are used from a single thread; a single-user local tool does not need concurrency |
| PCA by hand for the map, with the share of variance kept and a nearest-neighbour check shown | t-SNE or UMAP | PCA is a few lines of linear algebra that can be explained and tested by hand; the check makes the projection's distortion visible instead of hiding it |
| Break-it scenarios in a TOML file, each with the measured run that motivated it | Hard-coded demos | The page runs both sides live, so it shows what the system does now; every scenario was run before it was kept (see below) |
| `Cache-Control: no-cache` on static files | Default caching | During development a browser kept an old `common.js`, so the page ran stale code against a new server |

### What checking the UI against the real system found

- **A citation attached to a list number.** The extractive answerer copies passages sentence by
  sentence and cited each piece. For a list item ("1. The server is not required…"), the label
  landed on the bare "1.", and the citation view then showed "1." as the claim, "supported" by a
  table row containing the digit 1. A fragment with fewer than three letters is now joined to the
  sentence after it (`cite_each_sentence`, tested). Rerunning the extractive evaluation after the
  fix gave identical numbers on every answer metric, so the Phase 6 results stand.
- **A scenario that did not show its point.** "Turn off keyword search" first ran both sides with
  the reranker, which recovers the question for dense retrieval too. Both answers were the same.
  The measured gap was without reranking, so the scenario now runs without it on both sides.
- **A scenario whose question fails either way.** The budget scenario first used a two-document
  question that gemma4 answers only in part even with the full budget. It now uses a question
  whose answer sits in the fourth context chunk: with the full budget gemma4 answers
  "10 tools [C4]"; with 250 tokens four chunks are dropped and it says "I don't know."
- **Whitespace counted as gaps.** The chunk explorer reported fixed windows as leaving gaps,
  but the "gaps" were the spaces between windows. Only gaps that contain text are now counted.
- **Three scenarios need the LLM to show a different answer.** The extractive answerer gives an
  equally poor answer on both sides for "Turn off the reranker", "Cut chunks without looking at
  sentences" and "Shrink the context budget", although the context changes as described. Each
  card says so. With gemma4 the answer was right with the defence and "I don't know." without it,
  in all three (one run each, 2026-12-11).

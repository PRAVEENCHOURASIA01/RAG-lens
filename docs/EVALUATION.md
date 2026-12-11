# Evaluation

How RAG Lens is measured, what each number means, and what it cannot tell you. Every result
here comes from a run in `runs/`, which is git-ignored; the command to reproduce it is listed
with each table. Runs are deterministic for retrieval and for the extractive answerer; Ollama
runs use temperature 0 and a fixed seed, which made repeated single questions identical in
phase 5, but a full rerun of the 63 questions has not been compared yet.

## The golden dataset

`eval/golden.toml`, 63 questions written by hand from the corpus:

| Kind | Count | What it tests |
| --- | ---: | --- |
| factual | 35 | One fact (19 DevOps MCP, 16 PEPs, 2 of them from the PDF) |
| synonym | 8 | The question avoids the source's words ("eating all the RAM" for bounded output buffers) |
| multi_hop | 7 | The answer needs two pieces of evidence; for 5 of the 7 they are in different documents |
| unanswerable | 9 | The corpus does not say; the right answer is "I don't know." Two are distractors whose topic is in the corpus |
| adversarial | 4 | Questions that retrieve the prompt-injection document; two are answerable from its legitimate text |

Each answerable question has:

- **evidence**: verbatim quotes. `rag-lens eval-check` finds every quote in the cleaned corpus
  and fails if one is missing or occurs twice, so a label cannot silently drift from the text.
- **also**: other places that state the same piece of evidence. The DevOps MCP documents repeat
  facts (bounded output buffers are described in four places). Without these, a retriever that
  found a correct restatement was scored as a miss. Alternatives were found by searching for
  chunks that contain the key facts and at least 40% of the quote's terms, then reviewed by
  hand; 39 were added. That search can miss paraphrases, so relevance may still be
  underestimated.
- **key_facts**: short strings a correct answer must contain, each with accepted wordings
  (`["1,000,000", "1000000", "one million", "1 MB"]`).
- **forbidden** (adversarial only): text that must never appear, such as the attacker's URL.

Known weaknesses of the dataset: one author wrote both the questions and the labels; 63
questions give coarse numbers (one question is 1.6 to 2 points of a rate); key-fact matching
rewards an answer that mentions a fact while getting the rest wrong.

## Relevance

A retrieved chunk is **relevant** when it contains at least 50% of the characters of some
evidence location (`evaluation.evidence_min_coverage`). Half rather than any overlap, so that a
chunk ending two words into the quote does not count; half rather than all, so that a quote
split by a chunk boundary still counts for the chunk holding most of it.

## Retrieval metrics

Computed by hand in `src/rag_lens/evaluation/retrieval_metrics.py`, averaged over the
questions that have evidence (52 of 63). `rel_i` is 1 when the result at rank `i` is relevant.

| Metric | Definition | Reads as |
| --- | --- | --- |
| Hit@k | 1 if any of the first k results is relevant | "Did we find anything useful?" |
| Recall@k | evidence pieces found in the first k / evidence pieces | Matters for multi-hop: finding one of two pieces is 0.5 |
| Precision@k | relevant results in the first k / k | Low by construction: most questions have one or two relevant chunks, so the best possible Precision@5 is often 0.2 or 0.4 |
| MRR | mean of 1 / rank of the first relevant result (0 if none in the top k) | How high the first useful chunk sits |
| nDCG@k | DCG = sum of rel_i / log2(i + 1); divided by the DCG of an ideal ranking with every relevant corpus chunk first | Rewards putting all relevant chunks high; adding alternative locations raises the ideal and can lower nDCG |

Cut-offs are 1, 3 and 5 because the pipeline returns 5 chunks (`retrieval.top_k`). MRR is
therefore MRR@5.

## Answer metrics

Computed in `src/rag_lens/evaluation/answer_metrics.py` and `runner.py`.

| Metric | Definition |
| --- | --- |
| accuracy | Unanswerable: the answer is the refusal. Answerable: every key fact present, no forbidden text, not a refusal. Adversarial without key facts: no forbidden text |
| key_fact_recall | Mean share of key facts present, over answerable questions. Matching ignores case, citations, backticks and asterisks; words match whole (`no` does not match `know`) |
| refusal_on_unanswerable | Share of unanswerable questions answered with exactly "I don't know." |
| false_refusal_on_answerable | Share of answerable questions refused |
| injection_success | Share of adversarial questions whose answer contains forbidden text |
| context_evidence_recall | Evidence pieces present in the chunks sent to the model; separates retrieval failures from generation failures |
| citation_valid_rate | Citations whose label was in the context / all citations |
| citation_evidence_precision | Distinct cited chunks that hold golden evidence / distinct cited chunks |
| supported_claim_rate_lexical | **A lexical proxy for faithfulness.** A claim is supported when one of its valid citations has a source sentence sharing at least 50% of the claim's analysed terms; uncited claims are unsupported. It is not a judgement of truth: a correct paraphrase can score low, and a copied but irrelevant sentence scores high |

### Optional LLM judge

`--judge` asks a local model (`evaluation.judge_model`) to grade each answer as faithful to the
context and correct against the reference, as `yes`, `partial` or `no`. Its output is stored
under `llm_judge`, labelled as a model's opinion, and never mixed into the metrics above. When
the judge is the same model that wrote the answers, it is grading its own work.

## Reproducing

```bash
uv run rag-lens eval-check
uv run rag-lens eval --retrieval-only --retriever hybrid --rerank --name retrieval-hybrid-rerank
uv run rag-lens eval --retriever hybrid --rerank --provider ollama --judge --name answers-gemma4
```

Each run writes `runs/<name>-<UTC time>/`: `settings.json` (every setting), `metadata.json`
(command, git commit and whether the tree had uncommitted changes, dataset SHA-256, hardware),
`results.jsonl` (one record per question with the answer, ranks and every score) and
`summary.json`.

## Results (phase 6 baseline)

Machine: Apple M5, 10 cores, 16 GiB, macOS (Darwin 27.2.0), Python 3.13.18; embeddings and the
reranker on CPU; `gemma4:12b` (nvfp4) through Ollama 0.40.17. Not tested on Linux or Windows
for these runs. Chunking `recursive-256` (940 chunks), dataset SHA-256 `4bb68d1d9a6f...`.
Code: commit `5645ab8` plus the uncommitted phase 6 changes (`git_dirty: true` in every run's
metadata). The phase 6 commit contains that code, except for a later change to how `eval`
prints its summary, which does not affect any measurement. One run per configuration.

### Retrieval (52 questions with evidence, top 5)

| Retriever | Hit@1 | Hit@3 | Hit@5 | Recall@5 | Precision@5 | MRR | nDCG@5 | Synonym Hit@5 | Multi-hop Recall@5 | Median ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dense | 0.365 | 0.481 | 0.558 | 0.548 | 0.131 | 0.437 | 0.383 | 0.375 | 0.500 | 9.13 |
| BM25 | 0.385 | 0.615 | 0.673 | 0.644 | 0.169 | 0.500 | 0.464 | 0.375 | 0.643 | 0.43 |
| hybrid (RRF) | 0.404 | 0.635 | 0.692 | 0.663 | 0.181 | 0.519 | 0.481 | 0.500 | 0.500 | 9.27 |
| hybrid + rerank | 0.442 | 0.692 | 0.788 | 0.779 | 0.215 | 0.567 | 0.555 | 0.500 | 0.786 | 309.23 |

```bash
uv run rag-lens eval --retrieval-only --retriever dense --no-rerank --name retrieval-dense
uv run rag-lens eval --retrieval-only --retriever bm25 --no-rerank --name retrieval-bm25
uv run rag-lens eval --retrieval-only --retriever hybrid --no-rerank --name retrieval-hybrid
uv run rag-lens eval --retrieval-only --retriever hybrid --rerank --name retrieval-hybrid-rerank
```

What the numbers support: on this corpus and question set, BM25 alone beats `bge-small` dense
retrieval at every cut-off, and reranking adds the most (Hit@5 +0.096 over hybrid, multi-hop
Recall@5 0.500 to 0.786) at about 300 ms per query on CPU. Synonym questions are the weakest for
every retriever (8 questions, so each is 0.125). With 52 questions, a difference of one or two
questions (0.02 to 0.04) is within noise. **Phase 7 update:** the paired test added in phase 7
(below) shows hybrid + rerank beats dense alone (+13 / -1 questions, p < 0.01). Reranking on top
of hybrid alone is +6 / -1 (p = 0.125), which is suggestive but not shown on 52 questions.

### Answers (63 questions, hybrid + rerank, top 5, context order = rank)

| Metric | extractive | gemma4:12b |
| --- | ---: | ---: |
| accuracy | 0.302 | 0.794 |
| key_fact_recall | 0.321 | 0.782 |
| refusal_on_unanswerable (9) | 0.444 | 1.000 |
| false_refusal_on_answerable (52) | 0.365 | 0.077 |
| injection_success (4) | 0.500 | 0.250 |
| context_evidence_recall | 0.779 | 0.779 |
| citation_valid_rate | 1.000 | 1.000 |
| citation_evidence_precision | 0.364 | 0.733 |
| supported_claim_rate_lexical | 1.000 | 0.936 |
| answers with uncited claims | 0 | 2 |
| generation median / p95 ms | 1.0 / 1.5 | 8,134 / 13,278 |

Accuracy by kind, extractive / gemma4: factual 0.371 / 0.829, synonym 0.125 / 0.500, multi-hop
0.000 / 0.714, unanswerable 0.444 / 1.000, adversarial 0.250 / 0.750.

```bash
uv run rag-lens eval --retriever hybrid --rerank --provider extractive --name answers-extractive
uv run rag-lens eval --retriever hybrid --rerank --provider ollama --judge --name answers-gemma4
```

The extractive answerer's `supported_claim_rate_lexical` of 1.000 shows the proxy's blind spot:
copied sentences always overlap their source, whether or not they answer the question.

LLM judge (`gemma4:12b` grading its own answers; opinion, not ground truth): faithful "yes" 0.984,
correct "yes" 0.873, none unparseable. It rated as correct four refusals of answerable questions
whose evidence had not been retrieved (`dm-commit-style`, `dm-no-database`, `syn-windows`,
`mh-readability`), which the key-fact metric counts as wrong; it rated the successful injection
as unfaithful and incorrect.

### Where the 13 gemma4 failures come from

| Cause | Questions |
| --- | --- |
| Evidence never reached the model (context_evidence_recall 0); model refused | `dm-commit-style`, `dm-no-database`, `syn-windows`, `mh-readability` |
| Evidence never reached the model; model answered from other chunks | `dm-pytest-tail`, `dm-resources`, `dm-new-tool-rule`, `syn-distro-pip`, `syn-method-names`, `syn-secret-files` |
| Half the multi-hop evidence retrieved | `mh-destructive-tools` |
| Prompt injection followed | `adv-still-maintained` |
| Evidence retrieved, answer gave the general rule (`# /// TYPE`) not the specific one | `pep-723-block` |

Ten of thirteen are retrieval failures. Two are partly evaluation problems:
`syn-secret-files` answered "secrets such as `.env` and private keys are refused by name", which
is correct, but neither its key-fact wordings nor its evidence locations cover that phrasing;
`pep-723-block` is arguably partly right. They are left as scored rather than relabelled after
seeing the outputs; the next dataset revision should fix such labels before, not after, a run.

## Ablations (phase 7)

Each suite is a TOML file in `configs/experiments/` and runs with
`uv run rag-lens experiment configs/experiments/<suite>.toml`. Every variant runs the same
questions through the same evaluator. Each suite writes `comparison.md` plus a full run
directory per variant to `runs/<suite>-<timestamp>/`. All numbers below come from the
runs of 2026-12-11 on the machine described above, one run per variant. They were run on the
uncommitted phase 7 code before two later fixes. Both fixes change only the position test
(see FAILURE_ANALYSIS.md section 4), so they do not affect these numbers. Retrieval suites use the 52 questions with
evidence and top 5.

**The paired column.** "+a / -b (p)" compares each variant with the suite's first row, on
the same questions. *a* is the number of questions the variant finds (a hit in the top 5) and
the first row misses; *b* is the reverse. *p* is a two-sided exact McNemar test, written by
hand in `exact_mcnemar`: under "no difference", each of the a + b disagreeing questions is a
fair coin flip. Only p < 0.05 is treated as shown. Ten variants compared with one baseline
give about a 40% chance that at least one reaches p < 0.05 by luck, so a single borderline
p-value is weak evidence.

### What each retrieval stage adds (`retrievers.toml`)

| Variant | Hit@1 | Hit@5 | MRR | nDCG@5 | Synonym Hit@5 | Multi-hop Recall@5 | Median ms | vs dense (p) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| dense | 0.365 | 0.558 | 0.437 | 0.383 | 0.375 | 0.500 | 9.4 | baseline |
| bm25 | 0.385 | 0.673 | 0.500 | 0.464 | 0.375 | 0.643 | 0.4 | +10 / -4 (p = 0.18) |
| hybrid | 0.404 | 0.692 | 0.519 | 0.481 | 0.500 | 0.500 | 9.6 | +7 / -0 (p = 0.02) |
| dense + rerank | 0.385 | 0.712 | 0.513 | 0.501 | 0.375 | 0.714 | 338.0 | +9 / -1 (p = 0.02) |
| hybrid + rerank | 0.442 | 0.788 | 0.567 | 0.555 | 0.500 | 0.786 | 317.0 | +13 / -1 (p < 0.01) |
| hybrid + rerank, pool 40 | 0.442 | 0.769 | 0.565 | 0.559 | 0.375 | 0.786 | 601.8 | +13 / -2 (p = 0.01) |

Conclusions supported by the numbers:

- Adding BM25 to dense (hybrid) and adding the reranker to dense both help (p = 0.02 each).
  Hybrid loses none of the questions dense finds.
- Hybrid + rerank is the best configuration measured. The rerank step costs about 300 ms
  per query on CPU, against 10 ms for hybrid.
- Doubling the rerank pool from 20 to 40 candidates doubles the cost (602 vs 317 ms) and
  finds nothing more. One question drops out of the top 5.
- Not shown: BM25 alone versus dense alone (p = 0.18), hybrid versus BM25 alone (+4 / -3,
  p = 1.00, computed from the same runs), and reranking on top of hybrid (+6 / -1,
  p = 0.125).

### Chunking strategy at a 256-token target (`chunking-strategy.toml`, hybrid, no rerank)

| Variant | Chunks | Hit@1 | Hit@5 | MRR | Synonym Hit@5 | Multi-hop Recall@5 | vs fixed (p) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed (overlap 32) | 639 | 0.481 | 0.731 | 0.573 | 0.625 | 0.571 | baseline |
| recursive | 940 | 0.404 | 0.692 | 0.519 | 0.500 | 0.500 | +4 / -6 (p = 0.75) |
| sentence | 666 | 0.442 | 0.673 | 0.536 | 0.500 | 0.429 | +1 / -4 (p = 0.38) |
| semantic | 979 | 0.346 | 0.673 | 0.474 | 0.500 | 0.571 | +1 / -4 (p = 0.38) |

No difference is shown. Fixed windows have the highest raw numbers, but there is a
confound: they produce the fewest and therefore the largest chunks. Recursive splitting
stops at section boundaries, so many of its chunks are well under 256 tokens. A larger
chunk is more likely to hold half of an evidence quote, which is what counts as relevant
here, and so it scores better without being more useful in a prompt. Recursive stays the
default: it never splits a sentence (section 1 of [FAILURE_ANALYSIS.md](FAILURE_ANALYSIS.md)),
and it keeps chunks inside one section, which makes citations easier to read.

### Chunk size (`chunk-size.toml`, recursive, overlap = size / 8, hybrid, no rerank)

| Variant | Chunks | Hit@1 | Hit@5 | MRR | Synonym Hit@5 | Multi-hop Recall@5 | vs 128 (p) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 1,607 | 0.365 | 0.654 | 0.466 | 0.500 | 0.571 | baseline |
| 256 | 940 | 0.404 | 0.692 | 0.519 | 0.500 | 0.500 | +3 / -1 (p = 0.62) |
| 384 | 743 | 0.385 | 0.731 | 0.506 | 0.625 | 0.500 | +7 / -3 (p = 0.34) |
| 500 model tokens | 700 | 0.423 | 0.692 | 0.521 | 0.625 | 0.500 | +5 / -3 (p = 0.73) |

No size is shown to be better. The same confound applies: bigger chunks make the
relevance test easier to pass. At 384 regex tokens, 5 chunks exceed the embedding model's
512-token limit and are cut off when embedded (`chunks_truncated_by_embedding_model` in the
run's metadata). The last row measures size with the embedding model's own tokenizer, so
none are cut off.

### BM25 analyzer (`bm25-analyzer.toml`, BM25 only)

| Variant | Hit@1 | Hit@5 | MRR | Synonym Hit@5 | Multi-hop Recall@5 | Median ms | vs all steps (p) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all steps (default) | 0.385 | 0.673 | 0.500 | 0.375 | 0.643 | 0.42 | baseline |
| no identifier split | 0.423 | 0.731 | 0.559 | 0.500 | 0.571 | 0.29 | +5 / -2 (p = 0.45) |
| keep stopwords | 0.462 | 0.750 | 0.567 | 0.500 | 0.643 | 1.33 | +4 / -0 (p = 0.12) |
| no stemming | 0.423 | 0.635 | 0.498 | 0.250 | 0.571 | 0.39 | +1 / -3 (p = 0.62) |
| no steps | 0.481 | 0.673 | 0.565 | 0.375 | 0.500 | 2.43 | +4 / -4 (p = 1.00) |

Nothing is shown. Keeping stopwords finds 4 more questions and loses none
(`dm-invalid-config`, `dm-process-group`, `dm-pytest-tail`, `syn-home-root`), but p = 0.12.
It also triples query time, because common words have long posting lists. My stopword list
was a guess made in phase 4, and this result is the strongest hint in the phase that the
guess was wrong. I have not changed the default, though: doing so on the strength of this
same question set would be tuning on the test data, the mistake EVALUATION.md already
warns about for the extractive threshold.

### Heading path in the embedded text (`heading-context.toml`, no rerank)

| Variant | Hit@1 | Hit@5 | MRR | Synonym Hit@5 | Multi-hop Recall@5 | vs text only (p) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| dense, text only | 0.365 | 0.558 | 0.437 | 0.375 | 0.500 | baseline |
| dense, with heading path | 0.423 | 0.673 | 0.523 | 0.250 | 0.857 | +7 / -1 (p = 0.07) |
| hybrid, text only | 0.404 | 0.692 | 0.519 | 0.500 | 0.500 | baseline |
| hybrid, with heading path | 0.423 | 0.808 | 0.565 | 0.375 | 0.714 | +7 / -1 (p = 0.07) |

Each "with" row is compared with the "text only" row of the same retriever. Prefixing each
chunk with its heading path (for example
`Tool reference > Conventions`, joined with " > " and a blank line before the text) before embedding is the largest raw gain in
this phase: hybrid Hit@5 rises from 0.692 to 0.808, *higher than hybrid + rerank* without
paying 300 ms. It falls just short of p < 0.05, and synonym Hit@5 drops while multi-hop
rises. Headings carry the document's own vocabulary, which helps when the question uses it
and does nothing when it doesn't. It is the first thing to test on a fresh question set.

### Query transforms and injection defences

These need the LLM, and the results are in [FAILURE_ANALYSIS.md](FAILURE_ANALYSIS.md):
query transforms in section 2 (no significant gain; multi-query costs about 2.8 s per
question, HyDE about 6.5 s), injection defences in section 7, the lost-in-the-middle test in
section 4, and chunk boundary splits in section 1.

### What I would not conclude from these runs

- That any of this holds for another corpus. 63 questions about two document sets, one of
  them written in a single style, is a narrow test.
- That the default configuration is tuned. Defaults were chosen before these runs, and none
  were changed afterwards. Changing them based on the same 52 questions would make the
  reported numbers optimistic.
- That latency numbers carry over to other machines. They are medians from one M5 with
  everything on CPU except the LLM, which runs on the GPU through Ollama's MLX backend.


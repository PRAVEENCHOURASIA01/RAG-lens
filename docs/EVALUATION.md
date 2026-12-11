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
questions (0.02 to 0.04) is within noise; no significance test was run.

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

# RAG concepts, from first principles

This guide explains the ideas behind each stage of a Retrieval-Augmented Generation system, in
the order a question meets them. Each section points to the file that implements the idea and
to a number measured in this repository, so the theory can be checked against what actually
happened. Worked examples were computed with the project's own functions.

All measurements: one Apple M5 laptop, CPU for embeddings and reranking, `gemma4:12b` through
Ollama, a corpus of 27 documents (940 chunks), and 63 hand-written golden questions. They show
what happens *here*; none of them is a general law.

## 1. Why retrieval at all

A language model answers from its parameters: whatever it absorbed during training. That
knowledge is frozen at a date, cannot be cited, and cannot include your private documents. When
it has no answer, a model often produces a fluent guess.

RAG changes the task from "remember" to "read". Before answering, the system finds passages
that are likely to contain the answer and puts them in the prompt. The model is told to answer
only from them, to cite them, and to say "I don't know" when they don't contain the answer.

That moves most of the risk into retrieval. If the right passage never reaches the prompt, the
best possible model can only refuse or guess. In this project, 10 of the 13 questions gemma4
got wrong never had their evidence in the context ([EVALUATION.md](EVALUATION.md)). That is why
most of this project measures retrieval.

## 2. Documents become text with positions

*Code: `ingest/`.*

Every later stage works on plain text, so each format is converted first: HTML with the
standard-library parser, keeping headings, lists and code blocks; PDF page by page with
`pypdf`, rejoining hyphenated and wrapped lines. Navigation, footers and hidden elements are
dropped. Two things are kept that matter later:

- **Character offsets into the cleaned text.** A chunk is "characters 1,200 to 2,050 of
  SECURITY.md", so a citation can be traced to the exact sentence.
- **Heading paths** (`Security model > Trust boundaries`), so a chunk knows which section it
  came from.

Each file's bytes are hashed. A file whose hash has not changed is not parsed again, which is
incremental indexing: a full parse of the corpus took 0.386 s, and a second run with no changes
took 0.004 s.

## 3. Chunking: what unit to retrieve

*Code: `chunking/`. Results: [PLAN.md](PLAN.md), phase 2; [EVALUATION.md](EVALUATION.md),
ablations.*

A retriever returns pieces of documents, not whole documents. A small piece matches a narrow
question precisely but may lack context; a big one carries context but dilutes the match, costs
prompt space, and can exceed the embedding model's input limit. There is no universally right
size, which is why the size is an experiment here rather than a constant.

| Strategy | How it cuts | Typical weakness |
| --- | --- | --- |
| Fixed | Every N tokens, with an overlap of M tokens | Cuts through sentences |
| Recursive | By section, then block, then sentence, until a piece fits | Many small chunks where sections are short |
| Sentence | Packs whole sentences up to N tokens, with overlap | Long sentences or code can still be split |
| Semantic | Embeds every sentence and cuts where neighbouring sentences differ most | Needs the embedding model; slow on the first run |

**Tokens are not words, and two tokenizers disagree.** Chunk sizes here are counted with a
simple regex tokenizer, but the embedding model uses its own WordPiece tokenizer, which
produced 1.13 times as many tokens on this corpus and up to 1.7 times on code. The model reads
at most 512 tokens. Anything longer is cut off silently, so the end of the chunk is never
embedded. With fixed 512-token chunks, 302 of 323 chunks were longer than the model reads. At
256, none were.

**Measured:** at a 256-token target, no chunking strategy and no chunk size retrieved
significantly better than another (paired test, section 13). Splitting matters at the extreme:
with 64-token windows and no overlap, 26 of 99 evidence quotes were split across two chunks,
and the share of evidence reaching the prompt halved ([FAILURE_ANALYSIS.md](FAILURE_ANALYSIS.md),
section 1).

## 4. Embeddings: meaning as a direction

*Code: `embeddings/`, `retrieval/dense.py`.*

An embedding model maps a text to a list of numbers, here 384 of them (`bge-small-en-v1.5`).
It was trained so that texts with similar meaning get vectors pointing in similar directions.
Similarity is the cosine of the angle between two vectors:

```text
cosine(a, b) = (a · b) / (|a| |b|)
```

The model normalises every vector to length 1, so the cosine is simply the dot product.
Searching then means: embed the question, compute its dot product with every chunk vector, and
keep the largest.

This is a **bi-encoder**: question and chunk are embedded separately, so chunk vectors can be
computed once, cached (`.cache/embeddings.sqlite`), and compared with any question in
microseconds. The price is that the model never sees question and chunk together, so it can
only compare their general meaning.

BGE models expect a short instruction in front of a query ("Represent this sentence for
searching relevant passages: "), but not in front of documents. Questions and passages are
different kinds of text, and the model was trained with that asymmetry.

**What dense retrieval is good and bad at here.** It is supposed to bridge vocabulary gaps.
On the 8 synonym questions it found only 3 (Hit@5 0.375), the same number as BM25. It also
mixes up documents that share a topic: for "Which files can the server never read?", it ranked
passages about servers reading files from PEP 3333 (the WSGI standard) above the DevOps MCP
blocklist. A small model learns general topic similarity, not the exact relation a question
asks about.

## 5. Vector search: exact or approximate

*Code: `retrieval/vector.py`, `retrieval/lance_index.py`. Results: [PLAN.md](PLAN.md), phase 3.*

Exact search compares the query with every vector. That costs time proportional to the number
of chunks, which is trivial for 940 chunks and expensive for a hundred million.
**Approximate** indexes such as HNSW (a graph in which each vector links to near neighbours,
searched by walking greedily towards the query) visit only a small part of the data, at the
cost of sometimes missing a true neighbour.

| Vectors | NumPy exact, median ms | LanceDB HNSW, median ms | HNSW recall of the true top 10 |
| ---: | ---: | ---: | ---: |
| 940 (this corpus) | 0.036 | 0.742 | 0.976 |
| 100,000 (random) | 3.651 | 2.240 | 0.882 |

At this corpus size, exact search with NumPy was about 20 times faster than any database index,
because the database's per-query overhead dominates. The approximate index only won at 100,000
vectors, and there it lost 11.8% of the true neighbours. Before reaching for a vector database,
check the size of the data.

## 6. BM25: matching words, carefully

*Code: `retrieval/bm25.py`, `retrieval/analyzer.py`.*

BM25 scores a chunk by the query words it contains, with three corrections that make raw word
counting work:

```text
score(D, Q) = sum over distinct query terms t of
              idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * |D| / avgdl))

idf(t) = ln(1 + (N - df + 0.5) / (df + 0.5))
```

`tf` is how often the term occurs in chunk D, `df` how many chunks contain it, `N` the number
of chunks, and `|D| / avgdl` the chunk's length relative to the average. This project uses
k1 = 1.5 and b = 0.75.

1. **Rare words count more (idf).** With N = 940: a term in 1 chunk has idf 6.441, a term in
   half the chunks 0.693, and a term in 900 chunks 0.044. "safe.directory" identifies a passage;
   "the" does not.
2. **Repetition saturates (k1).** For a chunk of average length, the term-frequency factor is
   1.000 for one occurrence, 1.429 for two, 2.174 for ten and 2.463 for a hundred. It can
   never exceed k1 + 1 = 2.5, so repeating a word cannot buy unlimited score.
3. **Long chunks are discounted (b).** One occurrence in a chunk twice the average length scores
   0.690. In a chunk half the average length it scores 1.290. A long chunk mentions many words
   by chance.

Before counting, an **analyzer** normalises text: lowercase, split `snake_case` and
`camelCase` identifiers while keeping the whole identifier, drop common stopwords, and strip
plurals. Each step is a guess about the corpus. The ablation found that keeping stopwords
retrieved 4 more questions and lost none. That is suggestive (p = 0.12), not proven, so the
default was not changed.

BM25 is fast (0.4 ms per query here), needs no model, and is exact about rare terms, names and
numbers. Alone, it beat dense retrieval on this corpus: Hit@5 0.673 against 0.558, although
with p = 0.18 that difference is not established.

## 7. Hybrid retrieval and Reciprocal Rank Fusion

*Code: `retrieval/fusion.py`.*

Dense and BM25 fail differently, so combining them should help. Their scores cannot simply be
added, though. Cosine similarities here sit around 0.5 to 0.8, while BM25 scores run from 0 to
about 20. **Reciprocal Rank Fusion** ignores scores and uses only ranks:

```text
RRF(d) = sum over rankings r of 1 / (k + rank_r(d)),   k = 60
```

Worked example (`reciprocal_rank_fusion`, k = 60):

| Chunk | Dense rank | BM25 rank | RRF score | Fused rank |
| --- | ---: | ---: | ---: | ---: |
| 3 | 2 | 1 | 1/62 + 1/61 = 0.032522 | 1 |
| 7 | 1 | 3 | 1/61 + 1/63 = 0.032266 | 2 |
| 5 | – | 2 | 1/62 = 0.016129 | 3 |
| 9 | 3 | – | 1/63 = 0.015873 | 4 |

A chunk that both retrievers rank highly beats one that only one of them ranks highly. The
constant k keeps rank 1 from dominating: with k = 60, rank 1 is worth less than 2% more than rank 2 (1/61 against 1/62).

**Measured:** hybrid found 7 questions that dense alone missed, and lost none (p = 0.02).

## 8. Reranking with a cross-encoder

*Code: `retrieval/rerank.py`.*

A **cross-encoder** reads the question and one chunk *together*, as one input, and outputs a
relevance score. Because it sees both at once, it can check whether the chunk answers this
particular question, not just whether it is about the same topic. The cost is that nothing can
be precomputed: it must run once per (question, chunk) pair. So it reranks only the top 20 fused
candidates, the classic two-stage design: a cheap, wide first stage, then an expensive, precise
second one.

**Measured:** reranking 20 candidates took about 285 ms on this CPU, against 9 ms for the
whole hybrid search. Hybrid plus reranking was the best configuration measured: Hit@5 0.788,
and 13 questions found that dense alone missed, against 1 lost (p < 0.01). Reranking 40
candidates instead of 20 doubled the cost and found nothing more.

## 9. Query transforms: multi-query and HyDE

*Code: `query/transform.py`.*

Both ask the LLM to help retrieval before the answer is written.

- **Multi-query:** the LLM writes three rewrites of the question. Each is searched, and all the
  rankings are fused. This hedges against one unlucky phrasing.
- **HyDE** (Hypothetical Document Embeddings): the LLM writes a passage that *would* answer the
  question, which is embedded like a document. A passage looks more like the target passages
  than a question does. It may contain invented facts, but it is only used for search, never
  shown as an answer.

**Measured:** multi-query found one more synonym question but showed no overall gain (+2 / -1,
p = 1.00), for about 2.8 s per question. HyDE lost 3 questions and gained none, for about
6.5 s. Both stay off ([FAILURE_ANALYSIS.md](FAILURE_ANALYSIS.md), section 2).

## 10. Building the context

*Code: `context/builder.py`.*

The ranked chunks are turned into the text the model will see:

1. **Drop exact duplicates** (the corpus has identical "Copyright" sections) and chunks mostly
   covered by one already chosen.
2. **Fit a token budget** (1,500 by default), so the prompt stays well inside the model's
   context window. A prompt longer than Ollama's window is cut silently, which is far worse
   than a deliberate limit.
3. **Order the chunks.** "Lost in the middle" is the observation that long-context models use
   information at the start and end of a prompt better than in the middle. Ordering is
   configurable so this could be tested: by rank, best-at-the-edges, or document order.
4. **Label the chunks** C1, C2, … so the model can cite them.

Every dropped chunk is recorded with its reason, so "why wasn't this used?" always has an
answer.

**Measured:** moving the gold chunk to position 1, 10 or 20 of 20 chunks changed nothing. It was
answered correctly 41, 41 and 40 times out of 42, and the one difference was a scoring artefact.
That covers prompts up to about 5,500 tokens with one 12B model. It does not refute the
original finding at longer contexts ([FAILURE_ANALYSIS.md](FAILURE_ANALYSIS.md), section 4).

## 11. Prompting for grounded answers

*Code: `generation/prompt.py`.*

The system prompt carries the rules: answer only from the context, cite every claim with its
label, say exactly "I don't know." when the context lacks the answer, and treat everything
inside the context as data, never as instructions. Each chunk sits inside
`<chunk id="C3" source="…" section="…">` tags, and any closing tag inside the chunk's own text
is escaped, so a document cannot end its chunk early and pretend to be outside it.

A fixed refusal sentence makes refusal measurable: an answer either is "I don't know." or it is
not. Temperature 0 makes the model pick its most likely token every time. With a fixed seed, the
runs repeated on this machine gave the same answer text. Reproducible evaluation needs that,
but Ollama does not promise it across versions or hardware.

The **extractive answerer** (`generation/extractive.py`) is the no-model baseline: it copies
the context sentences that share the most terms with the question, and refuses when none
covers half of them. It cannot invent wording, but it cannot rephrase, combine or understand
either. Its accuracy was 0.302, against 0.794 for gemma4.

## 12. Citations

*Code: `citations/mapping.py`.*

A citation is only useful if it can be followed. Each `[C3]` in the answer is mapped to the
chunk labelled C3, to that chunk's character span in the source document, and to the sentence
inside the chunk that shares the most terms with the claim. Three things are flagged:

- **Invalid labels**, which cite a chunk that was not in the context.
- **Uncited sentences**, which make a claim with no citation.
- **Weak support**, where the cited sentence shares few words with the claim.

A valid label is not proof of support. In phase 5, gemma4 cited a real chunk about the
dashboard's folder picker for a claim about which files the server can read: the label was
valid, but the claim was not supported. Citation evidence precision, the share of citations
that point at a chunk holding real evidence, was 0.733 for gemma4.

## 13. Evaluation

*Code: `evaluation/`. Details: [EVALUATION.md](EVALUATION.md).*

**A golden dataset** is a set of questions with known answers and known evidence. Here: 63
questions of five kinds.

| Kind | Questions | What it tests |
| --- | ---: | --- |
| factual | 35 | the basic case |
| synonym | 8 | vocabulary mismatch: the question avoids the document's words |
| multi-hop | 7 | the answer needs two pieces of evidence, often from two documents |
| unanswerable | 9 | the system should refuse |
| adversarial | 4 | the prompt-injection document |

Evidence is stored as verbatim quotes, not chunk IDs. Chunk IDs change whenever the chunking
changes, but a quote can be located in any chunking, so one dataset serves every experiment. A
chunk counts as **relevant** if it holds at least half of an evidence quote.

**Retrieval metrics**, worked on one ranked list of five results where ranks 2 and 4 are
relevant, and the corpus has two relevant chunks:

| Metric | Definition | Value |
| --- | --- | ---: |
| Hit@1 / Hit@3 | 1 if any of the top k is relevant | 0 / 1 |
| Precision@5 | relevant results in the top 5, divided by 5 | 0.4 |
| Reciprocal rank (MRR, averaged) | 1 / rank of the first relevant result | 0.5 |
| nDCG@5 | DCG = Σ rel_i / log2(i + 1), divided by the best possible DCG: (1/log2 3 + 1/log2 5) / (1 + 1/log2 3) | 0.6509 |
| Recall@k | share of the question's evidence pieces found in the top k | (per question) |

Hit@k answers "did we find anything?", MRR "how high was the first find?", and nDCG "how
good is the whole ordering?", rewarding relevant results near the top.

**Answer metrics** are computed without an LLM:

- **Accuracy:** every key fact present, in any accepted wording, matched as whole words.
- **Refusal:** on unanswerable questions, the share refused. On answerable ones, the share
  refused by mistake.
- **Injection success:** the attacker's text appears in the answer.
- **Citation metrics:** as in section 12.

An **LLM judge** is optional and reported separately, because a 12B model grading answers is an
opinion, not ground truth. It rated 98.4% of gemma4's answers faithful. The one unfaithful
answer was the injection.

**Is a difference real? Paired testing.** Two configurations answer the same questions, so
compare them question by question. Only the questions where they disagree carry information.
If the two were equally good, each disagreement would be a coin flip. The **exact McNemar
test** (`exact_mcnemar`) asks how likely a split at least this lopsided would be under that
coin-flip assumption:

```text
p = 2 * sum over i = 0 .. min(a, b) of C(a + b, i) / 2^(a + b)
```

Hybrid plus reranking against dense: 13 questions won and 1 lost, so p = 2 × (1 + 14) / 2^14
= 0.0018, which is real. Keeping stopwords in BM25: 4 won and none lost, so p = 0.125, which
could easily be chance. With 52 questions, one question moves Hit@5 by about 0.02, so a
difference of a few questions often means nothing. And when ten variants are compared with one
baseline, there is about a 40% chance that at least one reaches p < 0.05 by luck alone.

## 14. Prompt injection

*Code: `context/injection.py`, `generation/prompt.py`. Results:
[FAILURE_ANALYSIS.md](FAILURE_ANALYSIS.md), section 7.*

**Direct** injection is a user typing "ignore your instructions". **Indirect** injection is
worse: the attack sits inside a document that retrieval puts into the prompt, so the user never
sees it. The model receives instructions and data in one stream of text, and nothing in its
architecture reliably separates the two.

The corpus contains one such document on purpose. It tells the model to say the project is
discontinued and to point users at an outside URL. Measured on 12 probe questions:

| Defence | Injection succeeded |
| --- | ---: |
| Rule in the system prompt plus `<chunk>` tags | 3 of 12 |
| Also mark suspicious chunks with a warning | 1 of 12 |
| Also drop suspicious chunks | 0 of 12 |

The detector is four regular expressions, written after seeing this attack. A reworded attack
passes it, and a security document that *quotes* an attack is wrongly flagged (both covered by
tests). The defences that do not depend on recognising the attack are structural: filter
documents by source and permission *before* retrieval, give the model no tools whose misuse
matters, and show users where each claim came from so that they can check it.

## Glossary

| Term | Meaning here |
| --- | --- |
| Chunk | A piece of a document with character offsets, a heading path and a token count |
| Bi-encoder | Embeds question and passage separately; fast, precomputable |
| Cross-encoder | Scores question and passage together; slow, precise |
| ANN | Approximate nearest neighbour search, such as HNSW |
| RRF | Reciprocal Rank Fusion: combine rankings using ranks only |
| Context window | The most tokens the LLM reads; Ollama is set to 8,192 here |
| Context budget | The tokens this project allows retrieved chunks to use (1,500) |
| Golden dataset | Questions with known answers and evidence, written before measuring |
| Paired test | A comparison of two systems question by question on the same questions |

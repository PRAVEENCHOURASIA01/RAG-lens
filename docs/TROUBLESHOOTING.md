# Troubleshooting

## `ModelNotAvailableError: BAAI/bge-small-en-v1.5 is not downloaded`

The embedding model is only loaded from local files. Download it once:

```bash
uv run rag-lens download-models
```

It is stored in the Hugging Face cache (`~/.cache/huggingface/hub`), about 275 MB on disk.

## The process dies with exit code 139, or prints `OMP: Error #15`

This happened during development when FAISS and PyTorch were used in the same process on macOS:
each ships its own OpenMP runtime. The project no longer uses FAISS (see `docs/DESIGN_DECISIONS.md`,
"Embeddings and vector search"). If you add a library that bundles OpenMP, test it after PyTorch has run a
model, in both import orders.

## The first `rag-lens index` is slow

The first run embeds every chunk (about 22 s for the corpus on an Apple M5 CPU). Vectors are cached
in `.cache/embeddings.sqlite`, so later runs only embed new or changed text. Loading the model
still takes about 9 s per command.

## `truncated_by_model` is above 0

Some chunks are longer than the model's input limit, and their ends are not embedded. Use smaller
chunks, or size chunks with the model's tokenizer:

```toml
[chunking]
tokenizer = "embedding-model"
chunk_size_tokens = 510
```

## `rag-lens ui`: address already in use

Another program is using port 8700. Start the UI on another port with
`uv run rag-lens ui --port 8701`.

## The UI answers "503: Ollama is not reachable"

The Ollama answerer, multi-query and HyDE need Ollama running with `gemma4:12b`. Start it
(`ollama serve`), or choose the extractive answerer, which needs no language model.

## The first request in the UI takes 10 seconds or more

The first request with new settings loads the embedding model and the reranker, then builds the
index for those chunking settings. That takes several seconds; embeddings come from the disk cache
after the first `rag-lens index`. Later requests with the same settings reuse everything. Changing
the chunking settings builds a new index, and the six most recent ones are kept in memory.

## A page in the UI looks out of date after an update

The server tells browsers to revalidate every static file, but a page opened before that change
may still hold an old copy. Reload the page while bypassing the cache (Shift+Reload in most
browsers).

## Resetting all caches

```bash
rm -rf .cache
```

Parsed documents and embeddings are rebuilt on the next run.

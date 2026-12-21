# LangChain Document QA

[![Tests](https://github.com/Stormynubee/langchain-document-qa/actions/workflows/tests.yml/badge.svg)](https://github.com/Stormynubee/langchain-document-qa/actions/workflows/tests.yml)

A Retrieval-Augmented Generation (RAG) CLI query tool built in 2023 using LangChain concepts, implemented directly with Python's standard library and `pypdf`.

## Capabilities
- Loads text, Markdown, and PDF documents (PDF extraction via `pypdf`)
- Recursively splits text into overlapping chunks on paragraph, line, sentence, and word boundaries
- Builds an in-memory vector index using deterministic local hashing embeddings (word, bigram, and character trigram features) with cosine similarity
- Retrieves the top matching chunks for a question without needing an API key or network access
- Answers questions with OpenAI chat completions (default `gpt-3.5-turbo`) grounded in the retrieved context when `OPENAI_API_KEY` is set
- Falls back to printing the retrieved context when no API key is configured, or when `--retrieve-only` is passed
- Accepts custom embedders through `VectorStore(embedder=...)`

## How it works
1. `loader.load_document` reads text or PDF files into plain text.
2. `splitter.split_text` recursively breaks documents into overlapping chunks.
3. `vector_store.VectorStore` embeds chunks and ranks them against a query with cosine similarity.
4. `query.DocumentQA` ties loading, indexing, retrieval, and answer generation together.
5. `query.py` exposes the pipeline as a command-line tool.

## Project layout
```text
loader.py             document loading (text and PDF)
splitter.py           recursive character text splitter
vector_store.py       hashing embedder and cosine-similarity vector store
query.py              RAG pipeline, OpenAI client, and CLI
tests/                unit, pipeline, client, and CLI tests
requirements.txt      runtime dependencies
requirements-dev.txt  test tooling
```

## Setup

```bash
pip install -r requirements.txt
```

## Usage

```bash
python query.py document.pdf -q "What does the document say about X?"
python query.py notes.txt report.pdf -q "Summarize the findings" -k 4
python query.py notes.txt -q "What is the capital of France?" --retrieve-only
```

CLI options:
- `documents`: one or more text or PDF files to index
- `-q, --question`: question to answer
- `-k, --top-k`: number of chunks to retrieve (default: 4)
- `--chunk-size`: maximum characters per chunk (default: 500)
- `--chunk-overlap`: characters of overlap between chunks (default: 50)
- `--model`: OpenAI chat model (default: `gpt-3.5-turbo`, also configurable via `OPENAI_MODEL`)
- `--retrieve-only`: print retrieved context without calling OpenAI

Environment variables:
- `OPENAI_API_KEY`: enables generated answers via the OpenAI Chat Completions API
- `OPENAI_BASE_URL`: optional API base URL override (default: `https://api.openai.com/v1`)

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

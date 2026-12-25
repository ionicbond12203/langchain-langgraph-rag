# Verification report

Date: 2026-12-25

## Scope

The source tree implements the first complete CLI-oriented delivery of Phases 1–8: configuration and CLI, PDF/TXT/Markdown/DOCX ingestion, academic-section-aware chunking, LM Studio Qwen3 embedding adapter, persistent Chroma storage and embedding contract, incremental/duplicate-aware indexing, dense + BM25 hybrid retrieval with LangChain weighted RRF, CPU Cross-Encoder reranking, LangGraph `StateGraph` orchestration, OpenRouter answer generation with metadata-derived citations, and labeled retrieval/faithfulness evaluation. FastAPI Phase 9 is optional and intentionally not included.

This report separates tests of project logic from tests against the actual framework packages. These results are not interchangeable.

## Package/API compatibility review

Reviewed against the current official LangChain reference, LM Studio API documentation, Sentence Transformers CrossEncoder API and PyPI metadata on 2026-12-25. The selected dependency constraints in `pyproject.toml` include:

| Package | Constraint in project | Current package/API observation | Use |
|---|---|---|---|
| `langchain` | `>=1.0,<2.0` | 1.7.1 | Framework integration |
| `langchain-core` | `>=1.8.3,<2.0` | 1.9.6 | Document, Embedding, Retriever, CrossEncoder interfaces |
| `langgraph` | `>=1.0,<2.0` | 1.3.6 | Typed `StateGraph` |
| `langchain-openai` | `>=1.0,<2.0` | 1.8.11 | OpenAI-compatible LM Studio Embedding transport |
| `langchain-openrouter` | `>=0.3.1,<0.4` | 0.3.1 | Official `ChatOpenRouter` integration |
| `langchain-chroma` | `>=1.1,<2.0` | 1.2.0 | Persistent Chroma VectorStore |
| `langchain-classic` | `>=1.1.0,<2.0` | 1.1.0 | `EnsembleRetriever` RRF and `CrossEncoderReranker` |
| `langchain-text-splitters` | `>=1.0,<2.0` | 1.x release line | `RecursiveCharacterTextSplitter` |
| `chromadb` | `>=1.0,<2.0` | 1.5.9 | Local persistent vector storage |
| `pydantic-settings` | `>=2.5,<3.0` | 2.16.4 | Environment-backed config |
| `sentence-transformers` (optional) | `>=6.3,<7.0` | 6.3.0 | Local CPU Cross-Encoder |
| `rank-bm25` | `>=0.2,<1.0` | 0.2.2 | BM25Okapi ranking implementation |
| `python-docx` | `>=1.1,<2.0` | 1.2.0 | DOCX extraction |
| `PyMuPDF` | `>=1.24,<2.0` | 1.26.x stable line | Local PDF text extraction |

The PyMuPDF constraint deliberately remains below 2.0 to avoid an unvalidated major-version transition; code uses the recommended `import pymupdf` namespace. The PyTorch source is explicitly mapped to the official CPU wheel index via uv and inference explicitly sets `device="cpu"`; CUDA and Intel Arc acceleration are not assumed.

### API decisions checked

- `ChatOpenRouter` is provided by `langchain-openrouter`; official reference documents `model`, `api_key`, `base_url`, `timeout` in milliseconds, `max_retries`, `app_url`, `app_title`, and `with_structured_output`.
- `OpenAIEmbeddings` supports `base_url`, `chunk_size`, `max_retries`, `request_timeout`, `check_embedding_ctx_length=False`, and extra `encoding_format="float"` model args for OpenAI-compatible endpoints. LM Studio serves the compatible `/v1/embeddings` route.
- `Chroma` comes from `langchain_chroma`; the implementation uses `persist_directory`, `get`, `add_documents`, `update_documents`, `delete`, and `as_retriever`.
- `EnsembleRetriever` comes from `langchain_classic.retrievers.ensemble`; it implements weighted reciprocal-rank fusion. The code does not duplicate the RRF algorithm.
- `CrossEncoderReranker` comes from `langchain_classic.retrievers.document_compressors.cross_encoder_rerank`; its model implements LangChain Core `BaseCrossEncoder.score`.
- The BGE reranker default is `BAAI/bge-reranker-v2-m3`; Sentence Transformers documents CPU device, max length, batch prediction, cache folder and revision parameters.

These are documentation/PyPI compatibility checks, not an executable dependency-resolution or integration test. The lock/resolver limitation below still applies.

## Available execution environment

- Container OS: Linux
- Available interpreter: CPython 3.13.5
- Target project runtime: Windows 11 x64 / CPython 3.11
- `uv`: 0.10.0
- Network: Python 3.11 runtime acquisition and package downloads could not complete because the execution container could not resolve/reach package hosts
- Real external services: LM Studio and OpenRouter were not configured or called
- Real LangChain / LangGraph / Chroma packages: not installed in this container

The project intentionally declares `requires-python = ">=3.11,<3.12"`. The available 3.13 interpreter is not a supported substitute for the requested 3.11 runtime. The optional reranking extra pins `torch` to the official PyTorch CPU wheel index using uv and uses Sentence Transformers 6.3+; this avoids resolving a CUDA build for the CPU baseline.

## Commands run and results

| Check | Result | Qualification |
|---|---:|---|
| Full logical suite | **76 passed** | Executed with temporary LangChain / LangGraph / Chroma / rank-bm25 interface stubs in `/tmp/rag_test_stubs`, not shipped in the project |
| Settings/constants tests | **25 passed** | Executed against installed real Pydantic / pydantic-settings / pytest |
| Loader tests | **4 passed** | Executed with real PyMuPDF 1.26.7 and python-docx; LangChain `Document` type was stubbed |
| `python -m compileall -q src scripts tests` | Passed | Syntax compilation only |
| `pyproject.toml` parsed with `tomllib` | Passed | TOML syntax only |
| `uv lock --offline --no-python-downloads` | Not completed | No CPython 3.11 interpreter available in managed installs or search path |
| `uv sync` / real package installation | Not completed | Python runtime acquisition and package network access unavailable |
| Ruff lint/format | Not run | Ruff could not be installed in the network-isolated container |
| Windows Python 3.11 validation | Not run | Target OS/runtime unavailable inside the container |
| Real LangChain / LangGraph / Chroma integration | Not run | Framework dependencies are not installed |
| Real LM Studio / OpenRouter / Cross-Encoder inference | Not run | Requires target machine, local LM Studio model, API key, package install and reranker model download |

### Exact logical test command

Temporary compatibility stubs are stored outside the project and were deliberately not packaged:

```bash
PYTHONPATH="/tmp/rag_test_stubs:src" python -m pytest -q
```

Latest result: `76 passed`.

Settings-only tests were run without LangChain stubs:

```bash
python -m pytest -q tests/test_settings.py tests/test_constants.py
```

Latest result: `25 passed`.

Loader tests use real PyMuPDF/python-docx and only stub the LangChain `Document` type:

```bash
PYTHONPATH="/tmp/rag_test_stubs:src" python -m pytest -q tests/test_loaders.py
```

Latest result: `4 passed`.

The logical suite includes tests for one-document BM25 retrieval, lazy reranker loading when the application is created before any files are indexed, and short-circuiting Chroma search when the index is empty.

## Why `uv.lock` is not included

A lockfile must be generated by uv's dependency resolver for the project's actual supported Python/platform range. The available interpreter was Python 3.13, while this project explicitly targets Python 3.11. Attempting `uv lock --offline --no-python-downloads` failed because no Python 3.11 interpreter was available. The online attempt to acquire CPython 3.11 was blocked by unavailable network/DNS. A manually invented or partially resolved `uv.lock` would create a false reproducibility guarantee, so no placeholder lockfile is included.

Generate the real lockfile on the target Windows machine after extracting the project:

```powershell
uv python pin 3.11
uv sync --extra rerank --group dev
```

Commit the generated `uv.lock` and use `uv sync --locked --extra rerank --group dev` for subsequent reproducible installations.

## Mandatory target-machine acceptance checks

1. Install dependencies with uv and generate `uv.lock`.
2. Run `uv run pytest`, `uv run ruff check .`, and `uv run ruff format --check .` against the actual installed packages.
3. Start LM Studio, load `text-embedding-qwen3-embedding-8b`, then run `uv run rag-smoke`. Confirm query/document vector dimensions match.
4. Ingest the example Markdown file, close the process, restart and query again to verify Chroma persistence.
5. Run `uv run rag-smoke --reranker` to download/load BGE Reranker v2 M3 and measure CPU inference latency on the actual laptop.
6. Set `OPENROUTER_API_KEY` in `.env`, then run `uv run rag-smoke --llm` and a full `rag-query` question. This creates real OpenRouter requests and may incur usage charges.
7. Run the labeled evaluation dataset twice with identical index/configuration and compare Recall@K, Precision@K, MRR, nDCG@K and reranker ordering. Only report quality improvements when the measured dataset supports them.

## Known deliberate scope limits

- No OCR for scanned/image-only PDFs. Files without a text layer fail with a clear extraction error.
- No Parent–Child retrieval in the first baseline. Add it only when the fixed evaluation set shows a context-completeness problem.
- No FastAPI in this CLI-first delivery. Phase 9 is optional and should follow target-machine end-to-end acceptance.
- The answer gate checks candidate count and an optional calibrated reranker score, then asks OpenRouter for a structured semantic answerability assessment of the exact retrieved context. A failed validator call stops generation; an insufficient assessment can trigger bounded query rewriting. This classifier is fallible and cannot mathematically prove semantic entailment. Structured claim citations are restricted to retrieved chunk IDs, and source/page metadata is never generated by the model; LLM-as-judge faithfulness is an estimate, not a proof.

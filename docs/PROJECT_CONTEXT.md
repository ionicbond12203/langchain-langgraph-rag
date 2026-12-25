# Project Context (compact handoff note)

Last updated: 2026-12-25

This file is the short operational summary for continuing development after a context reset. Read this before changing architecture or dependencies; use `README.md`, `architecture.md`, and `verification-report.md` for the complete details.

## Project target

- Windows 11 x64, CPython 3.11, PowerShell 7, `uv`.
- Local-only embeddings: LM Studio at `http://localhost:1234/v1`, model `text-embedding-qwen3-embedding-8b`.
- Chat model: OpenRouter at `https://openrouter.ai/api/v1`, model `qwen/qwen4-35b-a3b`.
- Local persistent vector store: Chroma.
- Retrieval: Chroma dense + `rank-bm25` through a small LangChain `BaseRetriever` adapter + LangChain Classic `EnsembleRetriever` weighted RRF.
- Reranking: Sentence Transformers `BAAI/bge-reranker-v2-m3`, explicitly CPU, through LangChain Core `BaseCrossEncoder` and Classic `CrossEncoderReranker`.
- Orchestration: real LangGraph `StateGraph`, typed state, explicit conditional edges.
- Evaluation: Recall@K, Precision@K, MRR, binary nDCG@K, context relevance precision, optional LLM-as-judge faithfulness; JSON/CSV/Markdown reports.

## Source layout

`src/rag_app/` contains `application.py`, `config/`, `ingestion/`, `embeddings/`, `vectorstore/`, `retrieval/`, `graph/`, `llm/`, `prompts/`, `evaluation/`, and `utils/`. Entry points are `rag-doctor`, `rag-smoke`, `rag-ingest`, `rag-query`, and `rag-evaluate`. Tests are under `tests/`. API service (FastAPI) is deliberately not included: it was an optional Phase 9, not required by the core CLI RAG target.

## Important invariants

1. Never send document/query embeddings to a cloud provider. `LMStudioQwen3Embeddings` must use a loopback URL and Qwen3 `Instruct: ...\nQuery: ...` prefix only for queries; documents remain unprefixed.
2. Never mix Chroma embeddings across model, endpoint, query instruction, vector dimension, collection, or distance metric. `embedding_contract.json` is required for any existing non-empty collection; mismatch fails closed.
3. Preserve citation provenance from Document metadata. PDF page numbers are 1-based; never invent page numbers for TXT/MD/DOCX.
4. RRF must remain LangChain Classic `EnsembleRetriever`; do not hand-code RRF. The BM25 adapter only bridges mature `rank-bm25` to LangChain.
5. Cross-Encoder inference remains `device="cpu"`. Do not assume Intel Arc / CUDA support.
6. Generation must stop if semantic evidence validation fails, retrieved evidence is insufficient, or the answer claims cite unknown chunk IDs.
7. Keep `.env`, `.venv`, `data/documents/` private source files, Chroma runtime files, manifest/contract, local model cache, and evaluation reports out of Git.
8. Do not claim an accuracy improvement without rerunning the same labeled evaluation dataset and comparing its metrics.

## Current implementation checkpoint

- Phases 1–8 have a first complete source implementation: ingest, chunk, embeddings adapter, Chroma, incremental dedup/update/delete, hybrid search/RRF, CPU reranker adapter, LangGraph evidence-gated answer flow, OpenRouter and citation filtering, repeatable evaluation, CLI, examples, tests, and docs.
- Optional FastAPI Phase 9 is not implemented.
- Git history is included in the release archive. Branch `backup/pre-final-review` preserves commit `1c52d05` from before the final review fixes; the release commit on `master` includes those fixes.
- Review fixes: (a) sparse retrieval preserves matching terms in a one-document corpus while excluding unknown terms to avoid rank-bm25 IDF key errors; (b) an enabled reranker is loaded lazily if the app is created with an empty index and documents are ingested later in the same process; (c) an empty index short-circuits before Chroma search; (d) minimum evidence count must be at least one; (e) identical-source alias deletion rebinds citation metadata to a surviving alias.

## Local verification boundary

The available coding container is Linux / CPython 3.13.5; the project correctly declares `requires-python = ">=3.11,<3.12"`. `uv` is available, but network/DNS access prevents downloading Python 3.11 and resolving packages. The real LangChain/LangGraph/Chroma packages are not installed in the container. Therefore:

- A temporary compatibility-stub run can validate project logic only; it is not a real framework integration test.
- Latest recorded checks: logical suite 76 passed under temporary compatibility stubs; real-Pydantic Settings/constants 25 passed; real PyMuPDF/python-docx loaders 4 passed with only LangChain Document stubbed. See `docs/verification-report.md` for exact qualifications.
- `uv.lock` is intentionally absent; never create a fake lock. Generate it on the target Windows host with `uv python pin 3.11` and `uv sync --extra rerank --group dev`.
- Windows 3.11, actual LangChain package API interactions, real Chroma disk persistence, real LM Studio embeddings, OpenRouter calls/structured output, model download and CPU latency remain target-machine acceptance tests.

## Remaining acceptance work

The source package and Git release checkpoint are prepared. On the target Windows 11 / Python 3.11 machine:

1. Run `uv python pin 3.11` and `uv sync --extra rerank --group dev` to resolve dependencies and generate `uv.lock`.
2. Run `uv run pytest`, `uv run ruff check .`, and `uv run ruff format --check .` with the actual dependency environment.
3. Start LM Studio and verify Qwen3 embeddings with `uv run rag-smoke`; ingest the sample note, restart, and query to prove persistent Chroma retrieval.
4. Verify local CPU reranking with `uv run rag-smoke --reranker` and OpenRouter structured output with `uv run rag-smoke --llm` (the latter may incur API usage).
5. Copy the example evaluation data, label relevant chunks/sources for your own corpus, run `uv run rag-evaluate`, and compare metrics before/after tuning. Do not report improvements without measurements.

## Git recovery

- Inspect: `git status --short --branch`, `git log --oneline --decorate -10`.
- Back up before risky work: `git branch backup/<topic>`.
- Discard an uncommitted file edit: `git restore -- path/to/file`.
- Revert a committed change safely: `git revert <commit>`.
- Full workflow: `docs/git-workflow.md`.

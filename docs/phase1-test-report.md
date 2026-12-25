# Implementation and verification report

## Source implementation status

The Phase 1 scaffold has been extended with the requested first-version modules:

- PDF / TXT / Markdown / DOCX loaders and page/source metadata.
- Academic section-aware chunking using LangChain `RecursiveCharacterTextSplitter`.
- LM Studio Qwen3 `Embeddings` adapter with Query Instruction, batch control, and vector-dimension validation.
- Persistent `langchain-chroma` store, embedding contract, incremental ingestion manifest, duplicate detection, update and delete operations.
- Chroma dense retrieval, `rank-bm25` sparse retrieval adapter, LangChain `EnsembleRetriever` RRF, metadata filters, and candidate limits.
- Optional local CPU multilingual Cross-Encoder adapter implementing LangChain Core `BaseCrossEncoder`.
- Real LangGraph `StateGraph` with bounded query rewrite, retrieval, reranking, context assembly, evidence gate, grounded generation, and final response nodes.
- OpenRouter `ChatOpenAI` integration with timeout/retry configuration, Pydantic structured claims, and chunk-ID-based citation validation.
- Labeled evaluation metrics, optional LLM faithfulness judge, JSON/CSV/Markdown reports.
- CLI commands: `rag-doctor`, `rag-smoke`, `rag-ingest`, `rag-query`, `rag-evaluate`.

## Local execution facts

| Check | Result | Notes |
|---|---|---|
| `python -m compileall -q src scripts tests` | Passed | Python 3.13.5; syntax compilation only |
| `python -m pytest -q tests/test_settings.py tests/test_constants.py` | 16 passed (latest rerun before final validation) | Pydantic/config/constants tests |
| Expanded full test suite | Not executable in this container | Required LangChain/Chroma/Graph packages are not installed |
| `uv sync --python /usr/bin/python3.13 --group dev` | Blocked | PyPI DNS/network resolution failed while fetching `python-docx` package metadata |
| `uv.lock` | Not generated | Deliberately not fabricated; must be created by successful `uv sync` on the target connected Python 3.11 machine |
| Windows 11 + Python 3.11 | Not tested here | Container is Linux + Python 3.13.5 |
| LM Studio API | Not tested here | Requires the user's local LM Studio server/model |
| OpenRouter API | Not tested here | Requires the user's API key and network access |
| Chroma persistence restart | Not tested here | Requires dependencies and an embedding endpoint |
| Hugging Face reranker download / CPU latency | Not tested here | Requires optional `rerank` extra and model download |

The expanded integration test files are included in `tests/`, and are intended to execute after dependencies are installed. They have **not** been represented as passing in this report.

## Required target-machine verification

From Windows PowerShell in the project root:

```powershell
uv python pin 3.11
uv sync --extra rerank --group dev
Copy-Item .env.example .env
# Set OPENROUTER_API_KEY in .env
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run rag-doctor
uv run rag-smoke
uv run rag-smoke --llm
```

Then index a representative PDF corpus, run queries, restart Python, and query again to confirm Chroma persistence. Complete the labeled evaluation dataset before claiming any retrieval improvement.

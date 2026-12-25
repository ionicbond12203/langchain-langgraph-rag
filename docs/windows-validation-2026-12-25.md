# Windows Validation Record - 2026-12-25

## Environment

- Operating system: Windows 11
- Python: CPython 3.11.15
- Terminal: PowerShell
- Project version: 0.3.0 at the time of the recorded run

## Successful checks

- The environment diagnostic completed configuration validation.
- LM Studio returned HTTP 200 for query and document embedding requests.
- Both embedding requests produced vectors with 4096 dimensions.
- OpenRouter returned HTTP 200 for the configured Qwen model.
- The minimal chat request returned OK.

## Issues identified

- One settings test compared the Windows string representation of Path with a POSIX path. The assertion now uses Path.as_posix().
- Ruff reported lint and formatting changes in the initial release. Re-run Ruff on the target machine after updating.

## Verification boundary

The recorded smoke tests establish that the local embedding endpoint and OpenRouter chat endpoint were reachable. They do not establish full Chroma persistence, document ingestion, LangGraph integration, reranker inference, or end-to-end RAG correctness.

Run the full local acceptance suite after updating:

~~~powershell
uv sync --locked --extra rerank --group dev
uv run pytest
uv run ruff check .
uv run ruff format --check .
python scripts/check_english_content.py
uv run rag-smoke
uv run rag-smoke --llm
uv run rag-smoke --reranker
~~~

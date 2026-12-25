# LangChain + LangGraph RAG

A modular, local-first Retrieval-Augmented Generation (RAG) application built with Python, LangChain, and LangGraph.

- Local document and query embeddings: Qwen3 Embedding 8B through LM Studio.
- Cloud answer generation: Qwen through OpenRouter.
- Persistent vector database: Chroma.
- Retrieval: dense search, BM25, and weighted reciprocal-rank fusion.
- Reranking: multilingual BGE Cross-Encoder on CPU.
- Orchestration: LangGraph StateGraph with evidence validation.
- Evaluation: Recall@K, Precision@K, MRR, nDCG@K, context relevance, and optional answer faithfulness.

The project does not use Ollama or a cloud embedding provider. Python 3.11 is the supported runtime.

## Repository language policy

All repository documentation, source code, comments, tests, examples, configuration, and commit-facing project text must be written in English. Multilingual behavior tests may construct non-Latin input with Unicode escape sequences so source files remain English-only.

Run the repository language check before committing:

~~~powershell
python scripts/check_english_content.py
~~~

## Architecture

~~~text
PDF / TXT / Markdown / DOCX
          |
          v
PyMuPDF / python-docx / UTF-8 loaders
          |
          v
Academic section-aware chunking
          |
          v
LM Studio: Qwen3 Embedding 8B
          |
          v
Persistent local Chroma collection
          |
          +-- Dense retrieval -------------------+
          |                                      |
          +-- BM25 retrieval --------------------+
                                                 v
                              LangChain EnsembleRetriever (RRF)
                                                 |
                                                 v
                              BGE multilingual Cross-Encoder (CPU)
                                                 |
                                                 v
                               Context assembly and evidence gate
                                                 |
                                                 v
                                      LangGraph StateGraph
                                                 |
                                                 v
                              OpenRouter ChatOpenRouter (Qwen)
                                                 |
                                                 v
                              Evidence-bound answer and citations
~~~

## Requirements

- Windows 11 x64
- Python 3.11 x64
- PowerShell 7
- Visual Studio Code
- uv
- LM Studio with the Qwen3 Embedding model loaded and its local server listening at http://localhost:1234/v1
- An OpenRouter API key

## Installation

Run these commands from the project root in PowerShell:

~~~powershell
uv python pin 3.11
uv sync --locked --extra rerank --group dev
Copy-Item .env.example .env
~~~

Set the OpenRouter API key in .env:

~~~dotenv
OPENROUTER_API_KEY=your_openrouter_api_key
~~~

The rerank extra installs Sentence Transformers and the official PyTorch CPU build. The Cross-Encoder explicitly uses CPU inference; CUDA and Intel Arc acceleration are not assumed.

Never commit .env, local documents, Chroma runtime data, model caches, or evaluation reports. These paths are excluded by .gitignore.

## Environment defaults

| Setting | Default |
|---|---|
| LM Studio base URL | http://localhost:1234/v1 |
| Embedding model | text-embedding-qwen3-embedding-8b |
| OpenRouter base URL | https://openrouter.ai/api/v1 |
| Chat model | qwen/qwen4-35b-a3b |
| Chroma storage | storage/chroma/ |
| Reranker | BAAI/bge-reranker-v2-m3 |
| Reranker device | cpu |

## CLI usage

Check the environment:

~~~powershell
uv run rag-doctor
~~~

Check the local embedding endpoint:

~~~powershell
uv run rag-smoke
~~~

Check OpenRouter connectivity:

~~~powershell
uv run rag-smoke --llm
~~~

Check local CPU reranking:

~~~powershell
uv run rag-smoke --reranker
~~~

Ingest documents:

~~~powershell
uv run rag-ingest .\data\documents
~~~

Ask a question:

~~~powershell
uv run rag-query "What are the main findings in the indexed papers?"
~~~

Run the evaluation dataset:

~~~powershell
uv run rag-evaluate --dataset .\data\evaluation\evaluation_dataset.json --k 5
~~~

## Testing and quality checks

~~~powershell
uv run pytest
uv run ruff check .
uv run ruff format --check .
python scripts/check_english_content.py
~~~

Unit tests do not call LM Studio or OpenRouter. Smoke tests make live service requests. The OpenRouter smoke test may incur API usage.

## Citations and evidence handling

The application derives source filenames, document IDs, chunk IDs, and PDF page numbers from retrieved document metadata. The LLM cannot create new source metadata. Claims may cite only chunk IDs present in the retrieved context. When the evidence gate finds insufficient support, answer generation is skipped and the application reports the evidence shortfall.

PDF page numbers are one-based. TXT, Markdown, and DOCX files do not receive fabricated PDF page numbers.

## Evaluation

Use a fixed, manually labeled evaluation dataset for meaningful retrieval comparisons. The report includes retrieval rankings before and after reranking, Recall@K, Precision@K, MRR, binary nDCG@K, context relevance precision, and optional LLM-as-judge faithfulness. Do not claim a quality improvement unless the same dataset and configuration demonstrate it.

## Known limitations

- Scanned/image-only PDFs are not OCR-processed.
- Parent-child retrieval is not enabled in the initial baseline.
- FastAPI is intentionally excluded; it remains an optional future phase.
- A model-based evidence assessment is fallible and is not a formal proof of entailment.
- Cross-Encoder CPU latency must be measured on the target laptop.

## Project structure

~~~text
src/rag_app/
  config/
  ingestion/
  embeddings/
  vectorstore/
  retrieval/
  graph/
  llm/
  prompts/
  evaluation/
  utils/
scripts/
tests/
docs/
data/
storage/
~~~

See docs/architecture.md for architecture details, docs/verification-report.md for the test boundary, and docs/PROJECT_CONTEXT.md for the maintenance handoff.

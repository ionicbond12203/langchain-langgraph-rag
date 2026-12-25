# Source file index

This index links the complete first-party source tree file by file. Generated/runtime files and secrets are not included.

## Application source

- [`src/rag_app/__init__.py`](../src/rag_app/__init__.py)
- [`src/rag_app/application.py`](../src/rag_app/application.py)
- [`src/rag_app/cli.py`](../src/rag_app/cli.py)
- [`src/rag_app/config/__init__.py`](../src/rag_app/config/__init__.py)
- [`src/rag_app/config/constants.py`](../src/rag_app/config/constants.py)
- [`src/rag_app/config/settings.py`](../src/rag_app/config/settings.py)
- [`src/rag_app/embeddings/__init__.py`](../src/rag_app/embeddings/__init__.py)
- [`src/rag_app/embeddings/lm_studio.py`](../src/rag_app/embeddings/lm_studio.py)
- [`src/rag_app/evaluation/__init__.py`](../src/rag_app/evaluation/__init__.py)
- [`src/rag_app/evaluation/metrics.py`](../src/rag_app/evaluation/metrics.py)
- [`src/rag_app/evaluation/runner.py`](../src/rag_app/evaluation/runner.py)
- [`src/rag_app/graph/__init__.py`](../src/rag_app/graph/__init__.py)
- [`src/rag_app/graph/edges.py`](../src/rag_app/graph/edges.py)
- [`src/rag_app/graph/nodes.py`](../src/rag_app/graph/nodes.py)
- [`src/rag_app/graph/state.py`](../src/rag_app/graph/state.py)
- [`src/rag_app/graph/workflow.py`](../src/rag_app/graph/workflow.py)
- [`src/rag_app/ingestion/__init__.py`](../src/rag_app/ingestion/__init__.py)
- [`src/rag_app/ingestion/chunking.py`](../src/rag_app/ingestion/chunking.py)
- [`src/rag_app/ingestion/loaders.py`](../src/rag_app/ingestion/loaders.py)
- [`src/rag_app/ingestion/pipeline.py`](../src/rag_app/ingestion/pipeline.py)
- [`src/rag_app/llm/__init__.py`](../src/rag_app/llm/__init__.py)
- [`src/rag_app/llm/openrouter.py`](../src/rag_app/llm/openrouter.py)
- [`src/rag_app/prompts/__init__.py`](../src/rag_app/prompts/__init__.py)
- [`src/rag_app/prompts/rag_prompts.py`](../src/rag_app/prompts/rag_prompts.py)
- [`src/rag_app/retrieval/__init__.py`](../src/rag_app/retrieval/__init__.py)
- [`src/rag_app/retrieval/dense.py`](../src/rag_app/retrieval/dense.py)
- [`src/rag_app/retrieval/hybrid.py`](../src/rag_app/retrieval/hybrid.py)
- [`src/rag_app/retrieval/reranker.py`](../src/rag_app/retrieval/reranker.py)
- [`src/rag_app/retrieval/sparse.py`](../src/rag_app/retrieval/sparse.py)
- [`src/rag_app/utils/__init__.py`](../src/rag_app/utils/__init__.py)
- [`src/rag_app/utils/logging.py`](../src/rag_app/utils/logging.py)
- [`src/rag_app/vectorstore/__init__.py`](../src/rag_app/vectorstore/__init__.py)
- [`src/rag_app/vectorstore/chroma.py`](../src/rag_app/vectorstore/chroma.py)

## CLI scripts

- [`scripts/evaluate.py`](../scripts/evaluate.py)
- [`scripts/ingest.py`](../scripts/ingest.py)
- [`scripts/query.py`](../scripts/query.py)

## Automated tests

- [`tests/conftest.py`](../tests/conftest.py)
- [`tests/test_application.py`](../tests/test_application.py)
- [`tests/test_chunking.py`](../tests/test_chunking.py)
- [`tests/test_constants.py`](../tests/test_constants.py)
- [`tests/test_embeddings.py`](../tests/test_embeddings.py)
- [`tests/test_evaluation_metrics.py`](../tests/test_evaluation_metrics.py)
- [`tests/test_evaluation_runner.py`](../tests/test_evaluation_runner.py)
- [`tests/test_graph_edges.py`](../tests/test_graph_edges.py)
- [`tests/test_graph_nodes.py`](../tests/test_graph_nodes.py)
- [`tests/test_graph_workflow.py`](../tests/test_graph_workflow.py)
- [`tests/test_ingestion_pipeline.py`](../tests/test_ingestion_pipeline.py)
- [`tests/test_loaders.py`](../tests/test_loaders.py)
- [`tests/test_openrouter.py`](../tests/test_openrouter.py)
- [`tests/test_reranker.py`](../tests/test_reranker.py)
- [`tests/test_settings.py`](../tests/test_settings.py)
- [`tests/test_sparse_retrieval.py`](../tests/test_sparse_retrieval.py)
- [`tests/test_vectorstore_chroma.py`](../tests/test_vectorstore_chroma.py)

## Documentation

- [`docs/PROJECT_CONTEXT.md`](../docs/PROJECT_CONTEXT.md)
- [`docs/SOURCE_FILES.md`](../docs/SOURCE_FILES.md)
- [`docs/architecture.md`](../docs/architecture.md)
- [`docs/git-workflow.md`](../docs/git-workflow.md)
- [`docs/verification-report.md`](../docs/verification-report.md)

## Examples and evaluation data

- [`data/evaluation/evaluation_dataset.example.json`](../data/evaluation/evaluation_dataset.example.json)
- [`data/examples/rag_retrieval_notes.md`](../data/examples/rag_retrieval_notes.md)

## Root project files

- [`pyproject.toml`](../pyproject.toml)
- [`.python-version`](../.python-version)
- [`.env.example`](../.env.example)
- [`.gitignore`](../.gitignore)
- [`README.md`](../README.md)


## Repository language check

- [scripts/check_english_content.py](../scripts/check_english_content.py)
- [tests/test_repository_language.py](../tests/test_repository_language.py)
- [CHANGELOG.md](../CHANGELOG.md)
- [docs/windows-validation-2026-12-25.md](windows-validation-2026-12-25.md)

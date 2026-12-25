# Changelog

## 0.3.1 - 2026-12-25

- Fix the Windows-specific reranker cache path assertion by using Path.as_posix().
- Replace all CJK ideographs in repository documentation, source code, test descriptions, and user-facing fallback messages.
- Preserve multilingual tokenizer coverage with Unicode-escaped test inputs.
- Add a repository language scanner and regression test.
- Update the project version and the uv lockfile project metadata.
- Record Windows smoke-test evidence for LM Studio Qwen3 Embeddings and OpenRouter chat completion.
- Keep full framework integration and target-machine test reruns as acceptance requirements.

## 0.3.0 - 2026-12-25

- Add document ingestion, academic section-aware chunking, local embeddings, persistent Chroma storage, hybrid retrieval, reranking, LangGraph orchestration, OpenRouter generation, citations, and evaluation.

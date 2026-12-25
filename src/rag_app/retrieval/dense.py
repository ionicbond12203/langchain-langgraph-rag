"""Dense retriever factory based on the Chroma vector store retriever."""

from __future__ import annotations

from typing import Any

from rag_app.vectorstore.chroma import ChromaStore


def build_dense_retriever(
    store: ChromaStore,
    *,
    top_k: int,
    metadata_filter: dict[str, Any] | None = None,
    similarity_threshold: float | None = None,
):
    """Create the official LangChain VectorStoreRetriever backed by Chroma."""
    return store.as_retriever(
        k=top_k,
        metadata_filter=metadata_filter,
        score_threshold=similarity_threshold,
    )

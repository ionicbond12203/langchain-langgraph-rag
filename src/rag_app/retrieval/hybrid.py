"""Hybrid Dense + BM25 retrieval with LangChain's weighted RRF implementation."""

from __future__ import annotations

from typing import Any

from langchain_classic.retrievers.ensemble import EnsembleRetriever

from rag_app.config.settings import Settings
from rag_app.retrieval.dense import build_dense_retriever
from rag_app.retrieval.sparse import BM25LangChainRetriever
from rag_app.vectorstore.chroma import ChromaStore


def build_hybrid_retriever(
    store: ChromaStore,
    settings: Settings,
    *,
    metadata_filter: dict[str, Any] | None = None,
) -> EnsembleRetriever:
    """Build the weighted RRF retriever from independently configurable candidates."""
    dense = build_dense_retriever(
        store,
        top_k=settings.dense_top_k,
        metadata_filter=metadata_filter,
        similarity_threshold=settings.similarity_threshold,
    )
    sparse = BM25LangChainRetriever(
        documents=store.all_documents(),
        k=settings.bm25_top_k,
        metadata_filter=metadata_filter,
    )
    return EnsembleRetriever(
        retrievers=[dense, sparse],
        weights=[settings.dense_weight, settings.bm25_weight],
        c=settings.rrf_constant,
        id_key="chunk_id",
    )

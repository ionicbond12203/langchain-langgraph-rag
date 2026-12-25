"""Conditional routing functions for the RAG graph."""

from __future__ import annotations

from typing import Literal

from rag_app.graph.state import RAGState


def route_after_retrieval(
    state: RAGState,
    max_rewrites: int,
) -> Literal["rerank", "rewrite", "final"]:
    """Rerank any candidates, retry an empty result, and stop on infrastructure errors."""
    if state.get("retrieval_error"):
        return "final"
    if state.get("retrieved_docs"):
        return "rerank"
    if int(state.get("rewrite_attempts", 0)) < max_rewrites:
        return "rewrite"
    return "final"


def route_after_evidence(
    state: RAGState,
    max_rewrites: int,
) -> Literal["generate", "rewrite", "final"]:
    """Retry retrieval when evidence is insufficient, unless a component failed."""
    if state.get("evidence_sufficient", False):
        return "generate"
    if (
        state.get("retrieval_error")
        or state.get("reranking_error")
        or state.get("evidence_validation_error")
    ):
        return "final"
    if int(state.get("rewrite_attempts", 0)) < max_rewrites:
        return "rewrite"
    return "final"

"""Conditional routing functions for the RAG graph."""

from __future__ import annotations

from typing import Literal

from rag_app.graph.state import RAGState


def route_after_retrieval(state: RAGState, max_rewrites: int) -> Literal["rerank", "rewrite", "final"]:
    if state.get("retrieved_docs"):
        return "rerank"
    if int(state.get("rewrite_attempts", 0)) < max_rewrites:
        return "rewrite"
    return "final"


def route_after_evidence(state: RAGState) -> Literal["generate", "final"]:
    return "generate" if state.get("evidence_sufficient", False) else "final"

"""Typed state schema shared by the LangGraph RAG workflow."""

from __future__ import annotations

from typing import Any, NotRequired, TypedDict

from langchain_core.documents import Document


class RAGState(TypedDict):
    query: str
    search_query: NotRequired[str]
    query_analysis: NotRequired[dict[str, Any]]
    rewrite_attempts: NotRequired[int]
    retrieval_attempts: NotRequired[int]
    retrieved_docs: NotRequired[list[Document]]
    reranked_docs: NotRequired[list[Document]]
    context_docs: NotRequired[list[Document]]
    context: NotRequired[str]
    evidence_sufficient: NotRequired[bool]
    evidence_validation_error: NotRequired[str]
    evidence_validation: NotRequired[dict[str, Any]]
    answer: NotRequired[str]
    claims: NotRequired[list[dict[str, Any]]]
    citations: NotRequired[list[dict[str, Any]]]
    generation_error: NotRequired[str]
    retrieval_error: NotRequired[str]
    reranking_error: NotRequired[str]
    final_status: NotRequired[str]
    metadata_filter: NotRequired[dict[str, Any] | None]
    diagnostics: NotRequired[dict[str, Any]]

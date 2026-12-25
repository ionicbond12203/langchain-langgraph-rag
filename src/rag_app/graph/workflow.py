"""LangGraph StateGraph composition for the modular RAG workflow."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from langgraph.graph import END, START, StateGraph

from rag_app.config.settings import Settings
from rag_app.graph.edges import route_after_evidence, route_after_retrieval
from rag_app.graph.nodes import (
    analyze_query_node,
    assemble_context_node,
    final_response_node,
    generate_answer_node,
    rerank_node,
    retrieve_node,
    rewrite_query_node,
    validate_evidence_node,
)
from rag_app.graph.state import RAGState


def build_rag_graph(
    *,
    settings: Settings,
    retriever: Any,
    llm: Any,
    reranker: Any | None,
    allow_query_rewrites: bool = True,
    has_documents: Callable[[], bool] | None = None,
):
    """Compile a real LangGraph StateGraph with explicit nodes and conditional edges."""
    graph = StateGraph(RAGState)
    graph.add_node("query_analysis", analyze_query_node)
    graph.add_node(
        "query_rewriting",
        lambda state: rewrite_query_node(state, llm, settings.max_query_rewrites),
    )
    graph.add_node(
        "retrieval",
        lambda state: retrieve_node(
            state, retriever, settings.hybrid_candidate_k, has_documents
        ),
    )
    graph.add_node(
        "reranking",
        lambda state: rerank_node(state, reranker, settings.final_top_k),
    )
    graph.add_node(
        "context_assembly",
        lambda state: assemble_context_node(state, settings.max_context_characters),
    )
    graph.add_node(
        "evidence_validation",
        lambda state: validate_evidence_node(
            state, reranker, settings.min_evidence_documents, llm
        ),
    )
    graph.add_node("answer_generation", lambda state: generate_answer_node(state, llm))
    graph.add_node("final_response", final_response_node)

    graph.add_edge(START, "query_analysis")
    graph.add_edge("query_analysis", "retrieval")
    # Rewriting is meaningful only if an LLM is configured. Ingestion-only graph
    # construction keeps the path deterministic and does not repeat an unchanged query.
    max_rewrites = (
        settings.max_query_rewrites
        if llm is not None and allow_query_rewrites
        else 0
    )
    graph.add_conditional_edges(
        "retrieval",
        lambda state: route_after_retrieval(state, max_rewrites),
        {"rerank": "reranking", "rewrite": "query_rewriting", "final": "final_response"},
    )
    graph.add_edge("query_rewriting", "retrieval")
    graph.add_edge("reranking", "context_assembly")
    graph.add_edge("context_assembly", "evidence_validation")
    graph.add_conditional_edges(
        "evidence_validation",
        lambda state: route_after_evidence(state, max_rewrites),
        {
            "generate": "answer_generation",
            "rewrite": "query_rewriting",
            "final": "final_response",
        },
    )
    graph.add_edge("answer_generation", "final_response")
    graph.add_edge("final_response", END)
    return graph.compile()

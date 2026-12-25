"""Pure-ish LangGraph node functions; external services are injected explicitly."""

from __future__ import annotations

import logging
from typing import Any

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from rag_app.config.constants import NO_EVIDENCE_ANSWER
from rag_app.graph.state import RAGState
from rag_app.prompts.rag_prompts import (
    ANSWER_HUMAN,
    ANSWER_SYSTEM,
    QUERY_REWRITE_SYSTEM,
)

logger = logging.getLogger(__name__)


class AnswerClaim(BaseModel):
    statement: str = Field(description="One factual statement supported by the supplied evidence")
    evidence_chunk_ids: list[str] = Field(
        min_length=1,
        description="Exact chunk_id values from the supplied evidence that support this statement",
    )


class AnswerDraft(BaseModel):
    claims: list[AnswerClaim] = Field(default_factory=list)


def analyze_query_node(state: RAGState) -> dict[str, Any]:
    query = state["query"].strip()
    if not query:
        raise ValueError("Question cannot be blank")
    return {
        "search_query": query,
        "rewrite_attempts": 0,
        "retrieval_attempts": 0,
        "query_analysis": {
            "character_count": len(query),
            "word_count": len(query.split()),
            "language_hint": "CJK" if any("\u3400" <= char <= "\u9fff" for char in query) else "Latin",
        },
    }


def rewrite_query_node(state: RAGState, llm: Any, max_rewrites: int) -> dict[str, Any]:
    attempts = int(state.get("rewrite_attempts", 0))
    if llm is None or attempts >= max_rewrites:
        return {"rewrite_attempts": attempts + 1}
    prompt = ChatPromptTemplate.from_messages(
        [("system", QUERY_REWRITE_SYSTEM), ("human", "Original user question:\n{query}")]
    )
    try:
        response = (prompt | llm).invoke({"query": state["query"]})
        rewritten = str(response.content).strip().strip('"')
        if rewritten:
            logger.info("Query rewritten for a retry")
            return {"search_query": rewritten, "rewrite_attempts": attempts + 1}
    except Exception as exc:  # Keep the original query if query rewriting is rate-limited/unavailable.
        logger.warning("Query rewrite failed; retaining original query: %s", exc)
    return {"rewrite_attempts": attempts + 1}


def retrieve_node(state: RAGState, retriever: Any, candidate_k: int) -> dict[str, Any]:
    try:
        documents = retriever.invoke(state.get("search_query", state["query"]))
        return {
            "retrieved_docs": list(documents)[:candidate_k],
            "retrieval_attempts": int(state.get("retrieval_attempts", 0)) + 1,
            "retrieval_error": "",
        }
    except Exception as exc:
        logger.exception("Retrieval failed")
        return {
            "retrieved_docs": [],
            "retrieval_attempts": int(state.get("retrieval_attempts", 0)) + 1,
            "retrieval_error": str(exc),
        }


def rerank_node(state: RAGState, reranker: Any, final_top_k: int) -> dict[str, Any]:
    documents = state.get("retrieved_docs", [])
    if not documents:
        return {"reranked_docs": []}
    if reranker is None:
        return {"reranked_docs": documents[:final_top_k]}
    return {"reranked_docs": reranker.rerank(state.get("search_query", state["query"]), documents)}


def assemble_context_node(state: RAGState, max_characters: int) -> dict[str, Any]:
    documents = state.get("reranked_docs", [])
    context_docs: list[Document] = []
    blocks: list[str] = []
    consumed = 0
    for document in documents:
        metadata = document.metadata
        chunk_id = str(metadata.get("chunk_id", ""))
        source = str(metadata.get("source_filename", "unknown source"))
        page_value = metadata.get("page_number")
        page = f" | PDF page {page_value}" if page_value else ""
        header = f"[chunk_id={chunk_id} | source={source}{page}]"
        block = f"{header}\n{document.page_content.strip()}"
        remaining = max_characters - consumed
        if remaining <= 0:
            break
        if len(block) > remaining:
            if remaining < 120:
                break
            block = block[:remaining]
        blocks.append(block)
        context_docs.append(document)
        consumed += len(block) + 2
    return {"context_docs": context_docs, "context": "\n\n".join(blocks)}


def validate_evidence_node(state: RAGState, reranker: Any, min_documents: int) -> dict[str, Any]:
    documents = state.get("context_docs", [])
    sufficient = len(documents) >= min_documents
    if sufficient and reranker is not None:
        sufficient = reranker.score_sufficient(documents)
    return {"evidence_sufficient": sufficient}


def generate_answer_node(state: RAGState, llm: Any) -> dict[str, Any]:
    if llm is None:
        return {"generation_error": "OpenRouter LLM is not configured"}
    prompt = ChatPromptTemplate.from_messages(
        [("system", ANSWER_SYSTEM), ("human", ANSWER_HUMAN)]
    )
    try:
        structured_llm = llm.with_structured_output(AnswerDraft)
        draft = (prompt | structured_llm).invoke(
            {"question": state["query"], "context": state.get("context", "")}
        )
        if not isinstance(draft, AnswerDraft):
            draft = AnswerDraft.model_validate(draft)

        docs_by_id = {
            str(document.metadata.get("chunk_id")): document
            for document in state.get("context_docs", [])
            if document.metadata.get("chunk_id")
        }
        claims: list[dict[str, Any]] = []
        citation_map: dict[str, dict[str, Any]] = {}
        for claim in draft.claims:
            valid_ids = [chunk_id for chunk_id in claim.evidence_chunk_ids if chunk_id in docs_by_id]
            if not valid_ids:
                continue
            claim_citations = []
            for chunk_id in valid_ids:
                document = docs_by_id[chunk_id]
                metadata = document.metadata
                citation = {
                    "chunk_id": chunk_id,
                    "source_filename": str(metadata.get("source_filename", "unknown source")),
                    "page_number": metadata.get("page_number"),
                }
                citation_map[chunk_id] = citation
                claim_citations.append(citation)
            claims.append({"statement": claim.statement, "citations": claim_citations})

        if not claims:
            return {
                "claims": [],
                "citations": [],
                "generation_error": "The model did not return claims tied to retrieved evidence.",
            }
        rendered_claims = []
        for claim in claims:
            refs = []
            for citation in claim["citations"]:
                page = citation["page_number"]
                refs.append(
                    f"{citation['source_filename']}, p. {page}"
                    if page is not None
                    else citation["source_filename"]
                )
            rendered_claims.append(f"{claim['statement']} ({'; '.join(dict.fromkeys(refs))})")
        return {
            "claims": claims,
            "citations": list(citation_map.values()),
            "answer": "\n\n".join(rendered_claims),
            "generation_error": "",
        }
    except Exception as exc:
        logger.exception("OpenRouter answer generation failed")
        return {"generation_error": str(exc), "answer": "", "claims": [], "citations": []}


def final_response_node(state: RAGState) -> dict[str, Any]:
    if state.get("answer"):
        return {"final_status": "answered"}
    if state.get("generation_error"):
        return {
            "answer": (
                "Answer generation failed. Check the OpenRouter API key, model availability, "
                "network connection, or rate-limit status. No unsupported answer was generated."
            ),
            "final_status": "generation_error",
        }
    if state.get("retrieval_error"):
        return {
            "answer": f"Retrieval failed: {state['retrieval_error']}",
            "final_status": "retrieval_error",
        }
    return {"answer": NO_EVIDENCE_ANSWER, "citations": [], "claims": [], "final_status": "insufficient_evidence"}

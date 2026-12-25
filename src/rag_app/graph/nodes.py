"""Pure-ish LangGraph node functions; external services are injected explicitly."""

from __future__ import annotations

import logging
from typing import Any, Literal

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from rag_app.config.constants import NO_EVIDENCE_ANSWER, NO_EVIDENCE_ANSWER_ZH
from rag_app.graph.state import RAGState
from rag_app.prompts.rag_prompts import (
    ANSWER_HUMAN,
    ANSWER_SYSTEM,
    EVIDENCE_VALIDATION_HUMAN,
    EVIDENCE_VALIDATION_SYSTEM,
    QUERY_REWRITE_SYSTEM,
)

logger = logging.getLogger(__name__)


def _no_evidence_answer(query: str) -> str:
    """Return a fixed evidence-shortfall message in the query's broad language family."""
    if any("\u3400" <= char <= "\u9fff" for char in query):
        return NO_EVIDENCE_ANSWER_ZH
    return NO_EVIDENCE_ANSWER


class AnswerClaim(BaseModel):
    statement: str = Field(min_length=1, description="One factual statement supported by the supplied evidence")
    claim_type: Literal["direct_evidence", "reasonable_inference"] = Field(
        description=(
            "Use direct_evidence when the source explicitly states the claim; use "
            "reasonable_inference when the claim is a cautious conclusion drawn from cited passages."
        )
    )
    evidence_chunk_ids: list[str] = Field(
        min_length=1,
        description="Exact chunk_id values from the supplied evidence that support this statement",
    )


class AnswerDraft(BaseModel):
    claims: list[AnswerClaim] = Field(default_factory=list)


class EvidenceAssessment(BaseModel):
    sufficient: bool = Field(
        description="True only if these passages provide enough direct evidence to answer the exact question"
    )
    rationale: str = Field(description="Brief evidence-based reason for the decision")
    missing_information: list[str] = Field(
        default_factory=list,
        description="Important facts needed to answer that are absent or unclear in the passages",
    )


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


def retrieve_node(
    state: RAGState,
    retriever: Any,
    candidate_k: int,
    has_documents: Any | None = None,
) -> dict[str, Any]:
    # Avoid calling Chroma at all for an empty collection. Some vector-store/client
    # versions raise on query() when a collection has no vectors; this is a normal
    # user state, not a retrieval infrastructure failure.
    if has_documents is not None and not has_documents():
        return {
            "retrieved_docs": [],
            "retrieval_attempts": int(state.get("retrieval_attempts", 0)) + 1,
            "retrieval_error": "",
        }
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
    """Rerank candidates; fail closed if the configured reranker errors at runtime."""
    documents = state.get("retrieved_docs", [])
    if not documents:
        return {"reranked_docs": [], "reranking_error": ""}
    if reranker is None:
        return {"reranked_docs": documents[:final_top_k], "reranking_error": ""}
    try:
        ranked = reranker.rerank(state.get("search_query", state["query"]), documents)
        return {"reranked_docs": ranked[:final_top_k], "reranking_error": ""}
    except Exception as exc:
        logger.exception("Cross-Encoder reranking failed")
        return {"reranked_docs": [], "reranking_error": str(exc)}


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
        body = document.page_content.strip()
        block = f"{header}\n{body}"
        remaining = max_characters - consumed
        if remaining <= 0:
            break
        truncated = len(block) > remaining
        if truncated:
            # Keep the provenance header intact and ensure the Document objects
            # passed to generation match the exact content visible in the prompt.
            available_body = remaining - len(header) - 1
            if available_body < 1:
                break
            body = body[:available_body].rstrip()
            if not body:
                break
            block = f"{header}\n{body}"
        blocks.append(block)
        context_docs.append(
            Document(
                page_content=body,
                metadata={**metadata, "context_truncated": truncated},
            )
        )
        consumed += len(block) + 2
    return {"context_docs": context_docs, "context": "\n\n".join(blocks)}


def validate_evidence_node(
    state: RAGState, reranker: Any, min_documents: int, llm: Any
) -> dict[str, Any]:
    """Apply count/score gates, then ask the configured LLM to audit answerability.

    This is a conservative model-based gate, not a formal entailment proof. The answer
    generator still receives only the exact context shown to this validator.
    """
    documents = state.get("context_docs", [])
    if len(documents) < min_documents:
        return {
            "evidence_sufficient": False,
            "evidence_validation": {"rationale": "Too few retrieved context documents", "missing_information": []},
            "evidence_validation_error": "",
        }
    if reranker is not None and not reranker.score_sufficient(documents):
        return {
            "evidence_sufficient": False,
            "evidence_validation": {"rationale": "Reranker score gate was not met", "missing_information": []},
            "evidence_validation_error": "",
        }
    if llm is None:
        return {
            "evidence_sufficient": False,
            "evidence_validation_error": "OpenRouter is required for semantic evidence validation",
        }

    prompt = ChatPromptTemplate.from_messages(
        [("system", EVIDENCE_VALIDATION_SYSTEM), ("human", EVIDENCE_VALIDATION_HUMAN)]
    )
    try:
        validator = llm.with_structured_output(EvidenceAssessment, method="function_calling")
        assessment = (prompt | validator).invoke(
            {"question": state["query"], "context": state.get("context", "")}
        )
        if not isinstance(assessment, EvidenceAssessment):
            assessment = EvidenceAssessment.model_validate(assessment)
        return {
            "evidence_sufficient": assessment.sufficient,
            "evidence_validation": assessment.model_dump(),
            "evidence_validation_error": "",
        }
    except Exception as exc:
        logger.exception("Semantic evidence validation failed")
        return {
            "evidence_sufficient": False,
            "evidence_validation_error": str(exc),
        }


def generate_answer_node(state: RAGState, llm: Any) -> dict[str, Any]:
    if llm is None:
        return {"generation_error": "OpenRouter LLM is not configured"}
    prompt = ChatPromptTemplate.from_messages(
        [("system", ANSWER_SYSTEM), ("human", ANSWER_HUMAN)]
    )
    try:
        structured_llm = llm.with_structured_output(AnswerDraft, method="function_calling")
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
            claims.append(
                {
                    "statement": claim.statement,
                    "claim_type": claim.claim_type,
                    "citations": claim_citations,
                }
            )

        if not claims:
            return {
                "answer": _no_evidence_answer(state["query"]),
                "claims": [],
                "citations": [],
                "generation_error": "",
                "final_status": "insufficient_evidence",
            }
        is_cjk = any("\u3400" <= char <= "\u9fff" for char in state["query"])
        claim_labels = (
            {"direct_evidence": "Direct evidence", "reasonable_inference": "Reasonable inference"}
            if is_cjk
            else {"direct_evidence": "Direct evidence", "reasonable_inference": "Reasoned inference"}
        )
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
            label = claim_labels[claim["claim_type"]]
            rendered_claims.append(
                f"[{label}] {claim['statement']} ({'; '.join(dict.fromkeys(refs))})"
            )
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
    if state.get("final_status") == "insufficient_evidence" and state.get("answer"):
        return {"final_status": "insufficient_evidence"}
    if state.get("answer"):
        return {"final_status": "answered"}
    if state.get("reranking_error"):
        return {
            "answer": (
                "Evidence ranking failed. The system stopped rather than generating an answer "
                "from candidates that were not successfully reranked. Check the local reranker."
            ),
            "final_status": "reranking_error",
            "citations": [],
            "claims": [],
        }
    if state.get("evidence_validation_error"):
        return {
            "answer": (
                "Evidence validation failed. The system stopped rather than generating an answer "
                "without a successful evidence check. Check the OpenRouter API key, model, network, "
                "or rate limits."
            ),
            "final_status": "evidence_validation_error",
            "citations": [],
            "claims": [],
        }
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
    return {
        "answer": _no_evidence_answer(state.get("query", "")),
        "citations": [],
        "claims": [],
        "final_status": "insufficient_evidence",
    }

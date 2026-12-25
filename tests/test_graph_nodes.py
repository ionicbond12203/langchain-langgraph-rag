from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from rag_app.graph.nodes import (
    AnswerClaim,
    AnswerDraft,
    EvidenceAssessment,
    assemble_context_node,
    final_response_node,
    generate_answer_node,
    rerank_node,
    validate_evidence_node,
)


class FakeStructuredLLM:
    def __init__(self, draft: AnswerDraft):
        self.draft = draft

    def with_structured_output(self, schema, *, method):
        assert schema is AnswerDraft
        assert method == "function_calling"
        return RunnableLambda(lambda _messages: self.draft)


def test_answer_generation_discards_unretrieved_chunk_ids_and_uses_metadata_citations():
    evidence = Document(
        page_content="The method uses reciprocal rank fusion.",
        metadata={
            "chunk_id": "retrieved-123",
            "source_filename": "paper.pdf",
            "page_number": 7,
        },
    )
    draft = AnswerDraft(
        claims=[
            AnswerClaim(
                statement="The method uses reciprocal rank fusion.",
                claim_type="direct_evidence",
                evidence_chunk_ids=["retrieved-123", "invented-999"],
            )
        ]
    )

    result = generate_answer_node(
        {"query": "Which method is used?", "context": "Evidence", "context_docs": [evidence]},
        FakeStructuredLLM(draft),
    )

    assert result["generation_error"] == ""
    assert len(result["citations"]) == 1
    assert result["citations"][0] == {
        "chunk_id": "retrieved-123",
        "source_filename": "paper.pdf",
        "page_number": 7,
    }
    assert "paper.pdf, p. 7" in result["answer"]
    assert "Direct evidence" in result["answer"]
    assert result["claims"][0]["claim_type"] == "direct_evidence"
    assert "invented-999" not in result["answer"]


def test_context_assembly_adds_source_and_pdf_page_labels():
    document = Document(
        page_content="Evidence text",
        metadata={"chunk_id": "chunk-1", "source_filename": "study.pdf", "page_number": 4},
    )
    result = assemble_context_node({"reranked_docs": [document]}, max_characters=1000)
    assert "chunk_id=chunk-1" in result["context"]
    assert "source=study.pdf" in result["context"]
    assert "PDF page 4" in result["context"]
    assert len(result["context_docs"]) == 1
    assert result["context_docs"][0].page_content == document.page_content
    assert result["context_docs"][0].metadata["context_truncated"] is False


class FailingReranker:
    def rerank(self, _query, _documents):
        raise RuntimeError("local model unavailable")


def test_reranker_runtime_error_fails_closed():
    document = Document(page_content="candidate", metadata={"chunk_id": "c1"})
    result = rerank_node(
        {"query": "question", "retrieved_docs": [document]},
        FailingReranker(),
        final_top_k=3,
    )
    assert result["reranked_docs"] == []
    assert "local model unavailable" in result["reranking_error"]

    final = final_response_node(result)
    assert final["final_status"] == "reranking_error"
    assert final["citations"] == []


def test_answer_generation_returns_insufficient_evidence_when_no_claim_is_grounded():
    draft = AnswerDraft(
        claims=[
            AnswerClaim(
                statement="An unsupported statement.",
                claim_type="reasonable_inference",
                evidence_chunk_ids=["not-in-context"],
            )
        ]
    )
    result = generate_answer_node(
        {"query": "What happened?", "context": "Evidence", "context_docs": []},
        FakeStructuredLLM(draft),
    )

    assert result["final_status"] == "insufficient_evidence"
    assert result["citations"] == []
    assert result["generation_error"] == ""
    assert "insufficient" in result["answer"].lower()
    assert final_response_node(result)["final_status"] == "insufficient_evidence"


def test_context_truncation_keeps_provenance_header_and_matches_prompt_content():
    document = Document(
        page_content="Evidence content " * 30,
        metadata={"chunk_id": "chunk-long", "source_filename": "long.pdf", "page_number": 3},
    )

    result = assemble_context_node({"reranked_docs": [document]}, max_characters=110)

    context_document = result["context_docs"][0]
    assert context_document.metadata["context_truncated"] is True
    assert len(result["context"]) <= 110
    assert "chunk_id=chunk-long" in result["context"]
    assert context_document.page_content in result["context"]
    assert len(context_document.page_content) < len(document.page_content)


class FakeEvidenceLLM:
    def __init__(self, assessment: EvidenceAssessment):
        self.assessment = assessment

    def with_structured_output(self, schema, *, method):
        assert schema is EvidenceAssessment
        assert method == "function_calling"
        return RunnableLambda(lambda _messages: self.assessment)


def test_evidence_validation_uses_strict_structured_llm_assessment():
    evidence = Document(
        page_content="RRF combines dense and sparse rankings.",
        metadata={"chunk_id": "rrf-1", "source_filename": "notes.md"},
    )
    assessment = EvidenceAssessment(
        sufficient=True,
        rationale="The passage directly explains the requested mechanism.",
        missing_information=[],
    )
    result = validate_evidence_node(
        {
            "query": "How does RRF work?",
            "context": "RRF combines dense and sparse rankings.",
            "context_docs": [evidence],
        },
        reranker=None,
        min_documents=1,
        llm=FakeEvidenceLLM(assessment),
    )

    assert result["evidence_sufficient"] is True
    assert result["evidence_validation"]["rationale"].startswith("The passage directly")
    assert result["evidence_validation_error"] == ""


def test_evidence_validation_rejects_topically_related_but_insufficient_context():
    evidence = Document(
        page_content="The paper discusses retrieval.",
        metadata={"chunk_id": "retrieval-1", "source_filename": "notes.md"},
    )
    assessment = EvidenceAssessment(
        sufficient=False,
        rationale="The passage does not state the evaluation results.",
        missing_information=["Evaluation results"],
    )
    result = validate_evidence_node(
        {
            "query": "What were the evaluation results?",
            "context": "The paper discusses retrieval.",
            "context_docs": [evidence],
        },
        reranker=None,
        min_documents=1,
        llm=FakeEvidenceLLM(assessment),
    )

    assert result["evidence_sufficient"] is False
    assert result["evidence_validation"]["missing_information"] == ["Evaluation results"]


def test_evidence_validation_fails_closed_when_openrouter_fails():
    evidence = Document(page_content="candidate", metadata={"chunk_id": "c1"})

    class BrokenLLM:
        def with_structured_output(self, *_args, **_kwargs):
            raise RuntimeError("rate limited")

    result = validate_evidence_node(
        {"query": "question", "context": "candidate", "context_docs": [evidence]},
        reranker=None,
        min_documents=1,
        llm=BrokenLLM(),
    )

    assert result["evidence_sufficient"] is False
    assert "rate limited" in result["evidence_validation_error"]
    assert final_response_node(result)["final_status"] == "evidence_validation_error"


def test_no_evidence_response_is_english_for_multilingual_question():
    cjk_question = "\u9019\u7bc7\u8ad6\u6587\u7684\u4e3b\u8981\u767c\u73fe\u662f\u4ec0\u9ebc\uff1f"
    result = final_response_node({"query": cjk_question})
    assert result["final_status"] == "insufficient_evidence"
    assert "evidence" in result["answer"].lower()

from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from rag_app.graph.nodes import AnswerClaim, AnswerDraft, assemble_context_node, generate_answer_node


class FakeStructuredLLM:
    def __init__(self, draft: AnswerDraft):
        self.draft = draft

    def with_structured_output(self, schema):
        assert schema is AnswerDraft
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
    assert result["context_docs"] == [document]

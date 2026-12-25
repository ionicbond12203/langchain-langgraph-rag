from langchain_core.documents import Document

from rag_app.ingestion.chunking import SectionAwareChunker


def test_academic_sections_are_detected_and_metadata_preserved():
    source = Document(
        page_content=(
            "Abstract\nThis paper studies retrieval augmentation.\n\n"
            "1. Introduction\nRetrieval systems combine indexes and language models.\n\n"
            "2 Related Work\nEarlier systems use sparse and dense ranking."
        ),
        metadata={
            "document_id": "doc-1",
            "source_filename": "paper.pdf",
            "document_type": "pdf",
            "page_number": 2,
        },
    )
    chunks = SectionAwareChunker(chunk_size=80, chunk_overlap=10).split_documents([source])

    headings = {chunk.metadata["section_heading"] for chunk in chunks}
    assert {"abstract", "introduction", "related work"}.issubset(headings)
    assert all(chunk.metadata["source_filename"] == "paper.pdf" for chunk in chunks)
    assert all(chunk.metadata["page_number"] == 2 for chunk in chunks)
    assert all(chunk.metadata["chunk_id"] for chunk in chunks)


def test_ordinary_document_falls_back_to_general_section():
    source = Document(
        page_content="A plain technical note without academic headings. " * 10,
        metadata={"document_id": "doc-2", "source_filename": "note.txt", "document_type": "txt"},
    )
    chunks = SectionAwareChunker(chunk_size=60, chunk_overlap=8).split_documents([source])
    assert chunks
    assert all(chunk.metadata["section_heading"] == "General" for chunk in chunks)


def test_academic_materials_and_methods_heading_is_normalized():
    source = Document(
        page_content="Materials and Methods\nWe evaluated the proposed method.",
        metadata={"document_id": "doc-3", "source_filename": "paper.pdf"},
    )
    chunks = SectionAwareChunker(chunk_size=120, chunk_overlap=10).split_documents([source])
    assert chunks
    assert chunks[0].metadata["section_heading"] == "methodology"


def test_academic_section_heading_carries_across_pdf_page_boundary():
    first_page = Document(
        page_content="Abstract\nThis is the abstract.\n\n1. Introduction\nThe introduction begins.",
        metadata={"document_id": "paper-1", "source_filename": "paper.pdf", "page_number": 1},
    )
    second_page = Document(
        page_content="The introduction continues on the next PDF page without repeating its heading.",
        metadata={"document_id": "paper-1", "source_filename": "paper.pdf", "page_number": 2},
    )

    chunks = SectionAwareChunker(chunk_size=200, chunk_overlap=20).split_documents(
        [first_page, second_page]
    )

    continued = [chunk for chunk in chunks if chunk.metadata["page_number"] == 2]
    assert continued
    assert all(chunk.metadata["section_heading"] == "introduction" for chunk in continued)

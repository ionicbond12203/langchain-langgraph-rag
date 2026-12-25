"""Tests for shared ingestion constants."""

from rag_app.config.constants import ACADEMIC_SECTION_HEADINGS, SUPPORTED_DOCUMENT_EXTENSIONS


def test_supported_document_extensions_cover_requested_formats() -> None:
    assert {".pdf", ".txt", ".md", ".docx"} == SUPPORTED_DOCUMENT_EXTENSIONS


def test_academic_section_names_are_normalized() -> None:
    assert "abstract" in ACADEMIC_SECTION_HEADINGS
    assert "related work" in ACADEMIC_SECTION_HEADINGS
    assert "limitations" in ACADEMIC_SECTION_HEADINGS

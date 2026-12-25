from pathlib import Path

import fitz
from docx import Document as DocxFile

from rag_app.ingestion.loaders import load_file


def test_txt_loader_retains_source_metadata(tmp_path: Path):
    path = tmp_path / "notes.txt"
    path.write_text("Local RAG uses indexed evidence.", encoding="utf-8")
    document_id, docs = load_file(path)
    assert len(docs) == 1
    assert docs[0].metadata["document_id"] == document_id
    assert docs[0].metadata["source_filename"] == "notes.txt"
    assert docs[0].metadata["document_type"] == "txt"
    assert docs[0].metadata["page_number"] is None


def test_pdf_loader_preserves_one_based_page_number(tmp_path: Path):
    path = tmp_path / "paper.pdf"
    with fitz.open() as pdf:
        page = pdf.new_page()
        page.insert_text((72, 72), "First page evidence")
        pdf.save(path)
    _, docs = load_file(path)
    assert len(docs) == 1
    assert docs[0].metadata["page_number"] == 1
    assert "First page evidence" in docs[0].page_content


def test_docx_loader_preserves_heading_metadata(tmp_path: Path):
    path = tmp_path / "report.docx"
    docx = DocxFile()
    docx.add_heading("Methodology", level=1)
    docx.add_paragraph("The experiment used a retrieval pipeline.")
    docx.save(path)
    _, docs = load_file(path)
    assert docs
    assert docs[0].metadata["document_type"] == "docx"
    assert docs[0].metadata["section_heading"] == "Methodology"

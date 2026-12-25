from pathlib import Path

import pymupdf as fitz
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


def test_docx_loader_keeps_tables_in_document_order(tmp_path: Path):
    path = tmp_path / "ordered.docx"
    docx = DocxFile()
    docx.add_heading("Methodology", level=1)
    docx.add_paragraph("Text before the table.")
    table = docx.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Dataset"
    table.cell(0, 1).text = "Training split"
    docx.add_paragraph("Text after the table.")
    docx.save(path)

    _, docs = load_file(path)
    combined = "\n".join(doc.page_content for doc in docs)
    assert combined.index("Text before the table.") < combined.index("Dataset")
    assert combined.index("Dataset") < combined.index("Text after the table.")

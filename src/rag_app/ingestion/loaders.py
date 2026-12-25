"""Local document loaders with stable source and page metadata.

PDF extraction uses PyMuPDF directly because the current LangChain loader catalogue
marks the old community PyMuPDFLoader package as unmaintained. Text/Markdown use the
standard library, and DOCX uses python-docx. All loaders return LangChain Documents.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import pymupdf as fitz
from docx import Document as DocxFile
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph
from langchain_core.documents import Document

from rag_app.config.constants import SUPPORTED_DOCUMENT_EXTENSIONS

logger = logging.getLogger(__name__)


def calculate_file_sha256(path: Path) -> str:
    """Return SHA-256 of the original file bytes."""
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for block in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _base_metadata(path: Path, document_id: str, page_number: int | None) -> dict[str, object]:
    return {
        "document_id": document_id,
        "source_filename": path.name,
        "source_path": str(path.resolve()),
        "document_type": path.suffix.lower().lstrip("."),
        "page_number": page_number,
        "section_heading": "",
    }


def load_pdf(path: Path, document_id: str) -> list[Document]:
    """Load a PDF one page per Document and preserve 1-based PDF page numbers."""
    documents: list[Document] = []
    try:
        with fitz.open(path) as pdf:
            for page_index, page in enumerate(pdf, start=1):
                text = page.get_text("text").strip()
                if not text:
                    logger.debug("Skipping text-empty PDF page %s in %s", page_index, path.name)
                    continue
                documents.append(
                    Document(
                        page_content=text,
                        metadata=_base_metadata(path, document_id, page_index),
                    )
                )
    except Exception as exc:
        raise ValueError(f"Could not extract PDF '{path}': {exc}") from exc
    return documents


def load_text(path: Path, document_id: str) -> list[Document]:
    """Load UTF-8 text/Markdown as a single source Document."""
    text = path.read_text(encoding="utf-8-sig").strip()
    if not text:
        return []
    return [
        Document(page_content=text, metadata=_base_metadata(path, document_id, None))
    ]


def load_docx(path: Path, document_id: str) -> list[Document]:
    """Load DOCX blocks in document order and retain Heading styles as metadata."""
    try:
        word_doc = DocxFile(path)
    except Exception as exc:
        raise ValueError(f"Could not open DOCX '{path}': {exc}") from exc

    current_heading = ""
    sections: list[tuple[str, list[str]]] = []
    body: list[str] = []

    for child in word_doc.element.body.iterchildren():
        if child.tag == qn("w:p"):
            paragraph = Paragraph(child, word_doc)
            text = paragraph.text.strip()
            if not text:
                continue
            style_name = (paragraph.style.name if paragraph.style else "").lower()
            if style_name.startswith("heading"):
                if body:
                    sections.append((current_heading, body))
                current_heading = text
                body = [text]
            else:
                body.append(text)
        elif child.tag == qn("w:tbl"):
            table = Table(child, word_doc)
            table_lines = [
                " | ".join(cell.text.strip() for cell in row.cells)
                for row in table.rows
                if any(cell.text.strip() for cell in row.cells)
            ]
            body.extend(table_lines)

    if body:
        sections.append((current_heading, body))

    return [
        Document(
            page_content="\n".join(lines).strip(),
            metadata={
                **_base_metadata(path, document_id, None),
                "section_heading": heading,
            },
        )
        for heading, lines in sections
        if "\n".join(lines).strip()
    ]


def load_file(path: str | Path) -> tuple[str, list[Document]]:
    """Load one supported local file and return its raw-byte hash and documents."""
    file_path = Path(path).expanduser().resolve()
    if not file_path.exists() or not file_path.is_file():
        raise FileNotFoundError(f"Document does not exist or is not a file: {file_path}")
    extension = file_path.suffix.lower()
    if extension not in SUPPORTED_DOCUMENT_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_DOCUMENT_EXTENSIONS))
        raise ValueError(f"Unsupported extension '{extension}'. Supported: {supported}")

    document_id = calculate_file_sha256(file_path)
    if extension == ".pdf":
        documents = load_pdf(file_path, document_id)
    elif extension in {".txt", ".md"}:
        documents = load_text(file_path, document_id)
    else:
        documents = load_docx(file_path, document_id)

    if not documents:
        raise ValueError(f"No extractable text found in document: {file_path.name}")
    return document_id, documents

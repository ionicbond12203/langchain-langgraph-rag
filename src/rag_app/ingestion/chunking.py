"""Academic-section-aware chunking built on LangChain text splitters."""

from __future__ import annotations

from collections.abc import Iterable
import hashlib
import re

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


_HEADING_ALIASES = {
    "method": "methodology",
    "methods": "methodology",
    "materials and methods": "methodology",
    "experimental setup": "experiments",
    "experiment": "experiments",
    "evaluation": "experiments",
    "result": "results",
    "limitation": "limitations",
    "conclusion and future work": "conclusion",
    "conclusions": "conclusion",
}
_HEADING_PATTERN = re.compile(
    r"^\s{0,3}(?:#{1,6}\s*)?(?:(?:\d+(?:\.\d+)*|[IVXLC]+)[.)]?\s+)?"
    r"(?P<title>abstract|introduction|related\s+work|literature\s+review|background|"
    r"methodology|methods?|materials\s+and\s+methods|experimental\s+setup|evaluation|"
    r"experiments?|results?|discussion|limitations?|conclusions?(?:\s+and\s+future\s+work)?|references)"
    r"\s*[:.]?\s*$",
    re.IGNORECASE,
)


def _canonical_heading(line: str) -> str | None:
    match = _HEADING_PATTERN.match(line.strip())
    if not match:
        return None
    normalized = re.sub(r"\s+", " ", match.group("title").lower()).strip()
    return _HEADING_ALIASES.get(normalized, normalized)


def _section_segments(text: str, fallback_heading: str) -> list[tuple[str, str]]:
    """Split text at recognized academic headings while retaining heading text."""
    segments: list[tuple[str, list[str]]] = []
    current_heading = fallback_heading or "General"
    lines: list[str] = []
    recognized_any = False

    for line in text.splitlines():
        heading = _canonical_heading(line)
        if heading:
            recognized_any = True
            if lines:
                segments.append((current_heading, lines))
            current_heading = heading
            lines = [line.strip()]
        else:
            lines.append(line)

    if lines:
        segments.append((current_heading, lines))

    # When no academic headings were found, preserve the document's explicit section label.
    if not recognized_any and fallback_heading:
        return [(fallback_heading, text.splitlines())]
    return [(heading, body) for heading, body in segments if "\n".join(body).strip()]


class SectionAwareChunker:
    """Split LangChain Documents, retaining normalized source metadata on every chunk."""

    def __init__(
        self,
        chunk_size: int = 1100,
        chunk_overlap: int = 160,
        section_aware: bool = True,
    ) -> None:
        if chunk_size < 1 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("Require chunk_size >= 1 and 0 <= chunk_overlap < chunk_size")
        self.section_aware = section_aware
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            add_start_index=True,
            separators=["\n\n", "\n", ". ", "。", "! ", "? ", " ", ""],
        )

    def split_documents(self, documents: Iterable[Document]) -> list[Document]:
        chunks: list[Document] = []
        # PDF loaders emit one Document per page. Carry the last recognized heading
        # across page boundaries so a section continued on the next page is not
        # mislabeled as "General" merely because its heading appeared on page N-1.
        active_headings: dict[str, str] = {}
        for source_doc in documents:
            text = source_doc.page_content.strip()
            if not text:
                continue
            document_id = str(source_doc.metadata.get("document_id", ""))
            explicit_heading = str(source_doc.metadata.get("section_heading") or "").strip()
            fallback_heading = explicit_heading or active_headings.get(document_id, "General")
            if self.section_aware:
                segments = _section_segments(text, fallback_heading)
            else:
                segments = [(fallback_heading, text.splitlines())]

            if segments:
                active_headings[document_id] = segments[-1][0]

            for section_index, (heading, lines) in enumerate(segments):
                section_text = "\n".join(lines).strip()
                if not section_text:
                    continue
                section_identity = (
                    f"{source_doc.metadata.get('document_id', '')}:"
                    f"{source_doc.metadata.get('page_number', '')}:"
                    f"{heading}:{section_index}"
                )
                section_id = hashlib.sha256(section_identity.encode()).hexdigest()[:24]
                split_docs = self.splitter.create_documents(
                    [section_text],
                    metadatas=[
                        {
                            **source_doc.metadata,
                            "section_heading": heading,
                            "section_id": section_id,
                        }
                    ],
                )
                for local_index, chunk in enumerate(split_docs):
                    start_index = int(chunk.metadata.pop("start_index", 0))
                    global_index = len(chunks)
                    chunk_id = hashlib.sha256(
                        (
                            f"{source_doc.metadata.get('document_id', '')}|{source_doc.metadata.get('page_number')}|"
                            f"{heading}|{start_index}|{global_index}|{chunk.page_content}"
                        ).encode()
                    ).hexdigest()
                    chunk.metadata.update(
                        {
                            "chunk_id": chunk_id,
                            "chunk_index": global_index,
                            "section_chunk_index": local_index,
                            "section_heading": heading,
                        }
                    )
                    chunks.append(chunk)
        return chunks

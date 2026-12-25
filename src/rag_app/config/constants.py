"""Shared document and academic-paper constants."""

from typing import Final

SUPPORTED_DOCUMENT_EXTENSIONS: Final[frozenset[str]] = frozenset({".pdf", ".txt", ".md", ".docx"})

ACADEMIC_SECTION_HEADINGS: Final[tuple[str, ...]] = (
    "abstract",
    "introduction",
    "related work",
    "background",
    "methodology",
    "methods",
    "experiments",
    "results",
    "discussion",
    "limitations",
    "conclusion",
    "references",
)

NO_EVIDENCE_ANSWER_ZH: Final[str] = (
    "目前已索引的文件未提供足夠且直接相關的證據，無法可靠回答這個問題。"
    "請加入相關資料，或調整問題後再試。"
)

NO_EVIDENCE_ANSWER: Final[str] = (
    "I cannot answer this reliably from the currently indexed documents. "
    "The retrieved evidence is missing or insufficient. Please add relevant source material "
    "or refine the question."
)

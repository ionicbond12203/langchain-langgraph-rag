"""CPU Cross-Encoder reranking via LangChain's documented compressor and base interface."""

from __future__ import annotations

import logging
from pathlib import Path

from langchain_classic.retrievers.document_compressors.cross_encoder_rerank import (
    CrossEncoderReranker,
)
from langchain_core.cross_encoders import BaseCrossEncoder
from langchain_core.documents import Document

from rag_app.config.settings import Settings

logger = logging.getLogger(__name__)


class SentenceTransformerCrossEncoder(BaseCrossEncoder):
    """Thin adapter from Sentence Transformers CrossEncoder to LangChain Core."""

    def __init__(
        self,
        model_name: str,
        *,
        device: str = "cpu",
        max_length: int = 512,
        batch_size: int = 8,
        cache_folder: Path | None = None,
        revision: str | None = None,
    ) -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RuntimeError(
                "Cross-Encoder dependencies are not installed. Run: uv sync --extra rerank --group dev"
            ) from exc
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.client = CrossEncoder(
            model_name,
            device=device,
            max_length=max_length,
            cache_folder=str(cache_folder) if cache_folder else None,
            revision=revision,
        )
        logger.info("Loaded local reranker %s on %s", model_name, device)

    def score(self, text_pairs: list[tuple[str, str]]) -> list[float]:
        if not text_pairs:
            return []
        scores = self.client.predict(
            text_pairs,
            convert_to_numpy=True,
            show_progress_bar=False,
            batch_size=self.batch_size,
        )
        return [float(score) for score in scores]


class CrossEncoderRerankerService:
    """Select final candidates through LangChain CrossEncoderReranker.

    The normal path delegates ordering to the official LangChain compressor. If a
    model-specific raw score threshold is configured, scores are requested through the
    same BaseCrossEncoder interface and candidates are filtered fail-closed.
    """

    def __init__(self, settings: Settings, model: BaseCrossEncoder | None = None) -> None:
        self.settings = settings
        self.model = model or SentenceTransformerCrossEncoder(
            settings.reranker_model,
            device=settings.reranker_device,
            max_length=settings.reranker_max_length,
            batch_size=settings.reranker_batch_size,
            cache_folder=settings.reranker_cache_dir,
            revision=settings.reranker_revision,
        )
        self.compressor = CrossEncoderReranker(model=self.model, top_n=settings.final_top_k)
        self._last_scores: dict[str, float] = {}

    def rerank(self, query: str, documents: list[Document]) -> list[Document]:
        if not documents:
            self._last_scores = {}
            return []

        if self.settings.reranker_min_score is None:
            ordered = list(self.compressor.compress_documents(documents, query))
            self._last_scores = {}
            return [
                Document(
                    page_content=document.page_content,
                    metadata={**document.metadata, "reranker_rank": rank},
                )
                for rank, document in enumerate(ordered, start=1)
            ]

        pairs = [(query, document.page_content) for document in documents]
        scores = self.model.score(pairs)
        if len(scores) != len(documents):
            raise RuntimeError(
                "Cross-Encoder returned a score count inconsistent with candidate count"
            )
        scored = sorted(zip(documents, scores, strict=True), key=lambda item: item[1], reverse=True)
        self._last_scores = {
            str(document.metadata.get("chunk_id", index)): float(score)
            for index, (document, score) in enumerate(scored)
        }
        selected: list[Document] = []
        for rank, (document, score) in enumerate(scored, start=1):
            if score < self.settings.reranker_min_score:
                continue
            selected.append(
                Document(
                    page_content=document.page_content,
                    metadata={
                        **document.metadata,
                        "reranker_score": float(score),
                        "reranker_rank": rank,
                    },
                )
            )
            if len(selected) >= self.settings.final_top_k:
                break
        return selected

    def score_sufficient(self, documents: list[Document]) -> bool:
        if len(documents) < self.settings.min_evidence_documents:
            return False
        threshold = self.settings.reranker_min_score
        if threshold is None:
            return True
        scores = [
            self._last_scores.get(str(document.metadata.get("chunk_id", "")), float("-inf"))
            for document in documents
        ]
        return bool(scores) and max(scores) >= threshold

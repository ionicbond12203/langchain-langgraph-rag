"""Qwen3 Embeddings adapter for LM Studio's OpenAI-compatible local endpoint."""

from __future__ import annotations

import logging
from collections.abc import Sequence

from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings

from rag_app.config.settings import Settings

logger = logging.getLogger(__name__)


class LMStudioQwen3Embeddings(Embeddings):
    """Wrap LangChain OpenAIEmbeddings and add Qwen3's query-only task instruction.

    Document text is sent without an instruction. Queries use the model-card format:
    ``Instruct: {instruction}\nQuery: {query}``. OpenAIEmbeddings handles the OpenAI
    compatible request/retry protocol; this adapter adds explicit batching and dimension checks.
    """

    def __init__(self, settings: Settings, client: OpenAIEmbeddings | None = None) -> None:
        self.model_name = settings.lm_studio_embedding_model
        self.base_url = settings.lm_studio_base_url
        self.batch_size = settings.embedding_batch_size
        self.query_instruction = settings.embedding_query_instruction.strip()
        self.expected_dimension = settings.embedding_expected_dimension
        self.dimension: int | None = settings.embedding_expected_dimension
        self._client = client or OpenAIEmbeddings(
            model=settings.lm_studio_embedding_model,
            base_url=settings.lm_studio_base_url,
            api_key=settings.lm_studio_api_key.get_secret_value(),
            chunk_size=settings.embedding_batch_size,
            max_retries=settings.lm_studio_max_retries,
            request_timeout=settings.lm_studio_timeout_seconds,
            check_embedding_ctx_length=False,
            model_kwargs={"encoding_format": "float"},
        )

    def _validate_vectors(
        self, vectors: Sequence[Sequence[float]], expected_count: int
    ) -> list[list[float]]:
        if len(vectors) != expected_count:
            raise RuntimeError(
                f"LM Studio returned {len(vectors)} vectors for {expected_count} inputs"
            )
        normalized: list[list[float]] = []
        for vector in vectors:
            values = [float(value) for value in vector]
            if not values:
                raise RuntimeError("LM Studio returned an empty embedding vector")
            if self.dimension is None:
                self.dimension = len(values)
            if len(values) != self.dimension:
                raise RuntimeError(
                    f"Embedding dimension mismatch: expected {self.dimension}, received {len(values)}"
                )
            normalized.append(values)
        return normalized

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document texts in bounded batches; no query instruction is prepended."""
        if not texts:
            return []
        result: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            vectors = self._client.embed_documents(batch)
            result.extend(self._validate_vectors(vectors, len(batch)))
        return result

    def embed_query(self, text: str) -> list[float]:
        """Embed one user query using the official Qwen3 instruction/query prefix."""
        query = text.strip()
        if not query:
            raise ValueError("Query text cannot be blank")
        formatted_query = f"Instruct: {self.query_instruction}\nQuery: {query}"
        vector = self._client.embed_query(formatted_query)
        return self._validate_vectors([vector], 1)[0]

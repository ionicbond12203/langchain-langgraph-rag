"""Persistent local Chroma store and embedding-contract validation."""

from __future__ import annotations

import json
import logging
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document

from rag_app.config.settings import Settings
from rag_app.embeddings.lm_studio import LMStudioQwen3Embeddings

logger = logging.getLogger(__name__)


class ChromaStore:
    """Own a persistent Chroma collection and guard model/dimension compatibility."""

    def __init__(self, settings: Settings, embeddings: LMStudioQwen3Embeddings) -> None:
        self.settings = settings
        self.embeddings = embeddings
        self.persist_directory = settings.chroma_persist_directory
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.contract_path = settings.embedding_contract_path
        self._validate_existing_contract()
        self.vectorstore = Chroma(
            collection_name=settings.chroma_collection_name,
            embedding_function=embeddings,
            persist_directory=str(self.persist_directory),
            collection_metadata={"hnsw:space": "cosine"},
        )

    def _validate_existing_contract(self) -> None:
        if not self.contract_path.exists():
            return
        try:
            contract = json.loads(self.contract_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Could not read embedding contract {self.contract_path}: {exc}") from exc
        indexed_model = contract.get("model_name")
        indexed_base_url = contract.get("base_url")
        indexed_instruction = contract.get("query_instruction")
        identity_mismatches = []
        if indexed_model and indexed_model != self.embeddings.model_name:
            identity_mismatches.append(f"model index={indexed_model!r}, configured={self.embeddings.model_name!r}")
        if indexed_base_url and indexed_base_url != self.embeddings.base_url:
            identity_mismatches.append(
                f"base_url index={indexed_base_url!r}, configured={self.embeddings.base_url!r}"
            )
        if indexed_instruction and indexed_instruction != self.embeddings.query_instruction:
            identity_mismatches.append("Qwen3 query instruction differs from the stored embedding contract")
        if identity_mismatches:
            details = "; ".join(identity_mismatches)
            raise RuntimeError(
                f"Embedding contract mismatch ({details}). Restore the original settings or rebuild the index."
            )
        indexed_dimension = contract.get("dimension")
        if indexed_dimension:
            if self.embeddings.expected_dimension and indexed_dimension != self.embeddings.expected_dimension:
                raise RuntimeError(
                    f"Configured embedding dimension {self.embeddings.expected_dimension} does not match "
                    f"the index dimension {indexed_dimension}."
                )
            self.embeddings.expected_dimension = int(indexed_dimension)
            self.embeddings.dimension = int(indexed_dimension)

    def persist_embedding_contract(self) -> None:
        """Persist model identity and detected dimension after successful embedding writes."""
        dimension = self.embeddings.dimension
        if dimension is None:
            logger.debug("Embedding dimension not detected yet; contract write deferred")
            return
        self.contract_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "model_name": self.embeddings.model_name,
            "base_url": self.embeddings.base_url,
            "dimension": dimension,
            "query_instruction": self.embeddings.query_instruction,
        }
        temp_path = self.contract_path.with_suffix(self.contract_path.suffix + ".tmp")
        temp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        temp_path.replace(self.contract_path)

    def add_documents(self, documents: list[Document], ids: list[str]) -> list[str] | None:
        if not documents:
            return []
        if len(documents) != len(ids):
            raise ValueError("documents and ids must have the same length")
        # Chroma metadata supports primitive scalars. Drop None values at the storage boundary.
        cleaned_docs = [
            Document(
                page_content=doc.page_content,
                metadata={key: value for key, value in doc.metadata.items() if value is not None},
            )
            for doc in documents
        ]
        result = self.vectorstore.add_documents(documents=cleaned_docs, ids=ids)
        self.persist_embedding_contract()
        return result

    def update_documents(self, documents: list[Document], ids: list[str]) -> None:
        """Update document text/metadata through the public Chroma integration API."""
        if len(documents) != len(ids):
            raise ValueError("documents and ids must have the same length")
        if not documents:
            return
        cleaned_docs = [
            Document(
                page_content=doc.page_content,
                metadata={key: value for key, value in doc.metadata.items() if value is not None},
            )
            for doc in documents
        ]
        self.vectorstore.update_documents(ids=ids, documents=cleaned_docs)
        self.persist_embedding_contract()

    def delete(self, ids: list[str] | None = None, where: dict[str, Any] | None = None) -> None:
        self.vectorstore.delete(ids=ids, where=where)

    def as_retriever(
        self,
        *,
        k: int,
        metadata_filter: dict[str, Any] | None = None,
        score_threshold: float | None = None,
    ):
        search_kwargs: dict[str, Any] = {"k": k}
        if metadata_filter:
            search_kwargs["filter"] = metadata_filter
        if score_threshold is not None:
            search_kwargs["score_threshold"] = score_threshold
            return self.vectorstore.as_retriever(
                search_type="similarity_score_threshold", search_kwargs=search_kwargs
            )
        return self.vectorstore.as_retriever(search_type="similarity", search_kwargs=search_kwargs)

    def all_documents(self) -> list[Document]:
        """Read the current collection for rebuilding the in-memory sparse index."""
        response = self.vectorstore.get(include=["documents", "metadatas"])
        contents = response.get("documents") or []
        metadatas = response.get("metadatas") or []
        return [
            Document(page_content=content or "", metadata=metadata or {})
            for content, metadata in zip(contents, metadatas, strict=False)
            if content
        ]

    def close(self) -> None:
        """Chroma persists writes automatically; kept for lifecycle symmetry."""
        return None

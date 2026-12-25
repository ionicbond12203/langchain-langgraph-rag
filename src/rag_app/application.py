"""Application composition root for ingestion, indexing, and graph-backed querying."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rag_app.config.settings import Settings, get_settings
from rag_app.embeddings.lm_studio import LMStudioQwen3Embeddings
from rag_app.graph.workflow import build_rag_graph
from rag_app.ingestion.chunking import SectionAwareChunker
from rag_app.ingestion.pipeline import IngestionPipeline
from rag_app.llm.openrouter import build_chat_model
from rag_app.retrieval.hybrid import build_hybrid_retriever
from rag_app.retrieval.reranker import CrossEncoderRerankerService
from rag_app.vectorstore.chroma import ChromaStore


@dataclass
class RAGApplication:
    """Container for the shared dependencies of one RAG application process."""

    settings: Settings
    embeddings: LMStudioQwen3Embeddings
    store: ChromaStore
    ingestion: IngestionPipeline
    retriever: Any
    llm: Any
    reranker: Any | None
    graph: Any
    metadata_filter: dict[str, Any] | None = None

    @classmethod
    def create(
        cls,
        settings: Settings | None = None,
        *,
        metadata_filter: dict[str, Any] | None = None,
        enable_llm: bool = True,
        enable_reranker: bool | None = None,
    ) -> "RAGApplication":
        config = settings or get_settings()
        embeddings = LMStudioQwen3Embeddings(config)
        store = ChromaStore(config, embeddings)
        chunker = SectionAwareChunker(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            section_aware=config.academic_section_aware,
        )
        ingestion = IngestionPipeline(store, chunker, config.index_manifest_path)
        retriever = build_hybrid_retriever(store, config, metadata_filter=metadata_filter)
        llm = build_chat_model(config) if enable_llm else None

        has_documents = store.has_documents()
        use_reranker = config.reranker_enabled if enable_reranker is None else enable_reranker
        # Avoid downloading/loading a large local model when the persistent index is empty.
        reranker = CrossEncoderRerankerService(config) if use_reranker and has_documents else None
        graph = build_rag_graph(
            settings=config,
            retriever=retriever,
            llm=llm,
            reranker=reranker,
            allow_query_rewrites=has_documents,
        )
        return cls(
            settings=config,
            embeddings=embeddings,
            store=store,
            ingestion=ingestion,
            retriever=retriever,
            llm=llm,
            reranker=reranker,
            graph=graph,
            metadata_filter=metadata_filter,
        )

    def evaluation_metadata(self) -> dict[str, Any]:
        """Return non-secret configuration needed to reproduce an evaluation run."""
        return {
            "embedding_model": self.settings.lm_studio_embedding_model,
            "embedding_base_url": self.settings.lm_studio_base_url,
            "chroma_collection": self.settings.chroma_collection_name,
            "chunk_size_characters": self.settings.chunk_size,
            "chunk_overlap_characters": self.settings.chunk_overlap,
            "academic_section_aware": self.settings.academic_section_aware,
            "dense_top_k": self.settings.dense_top_k,
            "bm25_top_k": self.settings.bm25_top_k,
            "hybrid_candidate_k": self.settings.hybrid_candidate_k,
            "final_top_k": self.settings.final_top_k,
            "dense_weight": self.settings.dense_weight,
            "bm25_weight": self.settings.bm25_weight,
            "rrf_constant": self.settings.rrf_constant,
            "similarity_threshold": self.settings.similarity_threshold,
            "reranker_enabled": self.reranker is not None,
            "reranker_model": self.settings.reranker_model if self.reranker else None,
            "reranker_device": self.settings.reranker_device if self.reranker else None,
            "reranker_min_score": self.settings.reranker_min_score,
            "llm_model": self.settings.openrouter_model if self.llm else None,
        }

    def query(self, question: str) -> dict[str, Any]:
        """Run a user query through the compiled LangGraph and persist detected dimension."""
        if not question.strip():
            raise ValueError("Question cannot be blank")
        result = self.graph.invoke({"query": question})
        self.store.persist_embedding_contract()
        return result

    def refresh_retrievers(self) -> None:
        """Rebuild the in-memory BM25 index after ingestion changes the document corpus."""
        self.retriever = build_hybrid_retriever(
            self.store, self.settings, metadata_filter=self.metadata_filter
        )
        self.graph = build_rag_graph(
            settings=self.settings,
            retriever=self.retriever,
            llm=self.llm,
            reranker=self.reranker,
            allow_query_rewrites=self.store.has_documents(),
        )

    def ingest_path(self, path: str | Path, *, recursive: bool = True):
        target = Path(path)
        if target.is_dir():
            results = self.ingestion.ingest_directory(target, recursive=recursive)
        else:
            results = [self.ingestion.ingest_file(target)]
        if any(result.status in {"indexed", "duplicate"} for result in results):
            self.refresh_retrievers()
        return results

    def delete_path(self, path: str | Path) -> bool:
        """Delete an indexed source and rebuild the in-memory hybrid retriever."""
        deleted = self.ingestion.delete_document(path)
        if deleted:
            self.refresh_retrievers()
        return deleted

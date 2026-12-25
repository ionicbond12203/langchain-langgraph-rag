from __future__ import annotations

import json
from pathlib import Path

import pytest
from langchain_core.documents import Document

from rag_app.config.settings import Settings
from rag_app.vectorstore import chroma as chroma_module
from rag_app.vectorstore.chroma import ChromaStore


class FakeEmbeddings:
    model_name = "text-embedding-qwen3-embedding-8b"
    base_url = "http://localhost:1234/v1"
    query_instruction = "retrieve relevant passages"
    expected_dimension = None
    dimension = 3


class FakeChroma:
    registry: dict[str, dict[str, tuple[str, dict]]] = {}

    def __init__(self, *, collection_name, persist_directory, **kwargs):
        del kwargs
        self.collection = f"{Path(persist_directory)}::{collection_name}"
        self.registry.setdefault(self.collection, {})

    def get(self, *, limit=None, include=None):
        del include
        items = list(self.registry[self.collection].items())
        if limit is not None:
            items = items[:limit]
        return {
            "ids": [key for key, _ in items],
            "documents": [value[0] for _, value in items],
            "metadatas": [value[1] for _, value in items],
        }

    def add_documents(self, *, documents, ids):
        for document_id, document in zip(ids, documents, strict=True):
            self.registry[self.collection][document_id] = (
                document.page_content,
                document.metadata,
            )
        return ids

    def update_documents(self, *, ids, documents):
        self.add_documents(documents=documents, ids=ids)

    def delete(self, *, ids=None, where=None):
        del where
        for document_id in ids or []:
            self.registry[self.collection].pop(document_id, None)

    def as_retriever(self, **kwargs):
        return kwargs


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        chroma_persist_directory=tmp_path / "chroma",
        embedding_contract_path=tmp_path / "embedding_contract.json",
    )


def test_embedding_contract_persists_and_reloads_dimension(tmp_path, monkeypatch):
    monkeypatch.setattr(chroma_module, "Chroma", FakeChroma)
    FakeChroma.registry.clear()
    settings = _settings(tmp_path)
    store = ChromaStore(settings, FakeEmbeddings())
    store.add_documents(
        [Document(page_content="local evidence", metadata={"chunk_id": "c1"})],
        ids=["c1"],
    )

    contract = json.loads(settings.embedding_contract_path.read_text(encoding="utf-8"))
    assert contract["dimension"] == 3
    assert contract["distance_metric"] == "cosine"

    second_embeddings = FakeEmbeddings()
    second_embeddings.dimension = None
    second_store = ChromaStore(settings, second_embeddings)
    assert second_embeddings.expected_dimension == 3
    assert second_store.has_documents() is True


def test_existing_collection_without_contract_fails_closed(tmp_path, monkeypatch):
    monkeypatch.setattr(chroma_module, "Chroma", FakeChroma)
    FakeChroma.registry.clear()
    settings = _settings(tmp_path)
    store = ChromaStore(settings, FakeEmbeddings())
    store.add_documents(
        [Document(page_content="old vector", metadata={"chunk_id": "old"})],
        ids=["old"],
    )
    settings.embedding_contract_path.unlink()

    with pytest.raises(RuntimeError, match="contract is missing"):
        ChromaStore(settings, FakeEmbeddings())


def test_embedding_contract_rejects_changed_query_instruction(tmp_path, monkeypatch):
    monkeypatch.setattr(chroma_module, "Chroma", FakeChroma)
    FakeChroma.registry.clear()
    settings = _settings(tmp_path)
    store = ChromaStore(settings, FakeEmbeddings())
    store.add_documents(
        [Document(page_content="local evidence", metadata={"chunk_id": "c1"})],
        ids=["c1"],
    )

    changed = FakeEmbeddings()
    changed.query_instruction = "a different task"
    with pytest.raises(RuntimeError, match="query instruction differs"):
        ChromaStore(settings, changed)


def test_incomplete_embedding_contract_fails_closed(tmp_path, monkeypatch):
    monkeypatch.setattr(chroma_module, "Chroma", FakeChroma)
    FakeChroma.registry.clear()
    settings = _settings(tmp_path)
    store = ChromaStore(settings, FakeEmbeddings())
    store.add_documents(
        [Document(page_content="local evidence", metadata={"chunk_id": "c1"})],
        ids=["c1"],
    )

    contract = json.loads(settings.embedding_contract_path.read_text(encoding="utf-8"))
    contract.pop("query_instruction")
    settings.embedding_contract_path.write_text(json.dumps(contract), encoding="utf-8")

    with pytest.raises(RuntimeError, match="contract is incomplete"):
        ChromaStore(settings, FakeEmbeddings())


def test_all_documents_uses_stable_chunk_id_order(tmp_path, monkeypatch):
    monkeypatch.setattr(chroma_module, "Chroma", FakeChroma)
    FakeChroma.registry.clear()
    store = ChromaStore(_settings(tmp_path), FakeEmbeddings())
    store.add_documents(
        [
            Document(page_content="second", metadata={"chunk_id": "b"}),
            Document(page_content="first", metadata={"chunk_id": "a"}),
        ],
        ids=["b", "a"],
    )

    assert [doc.metadata["chunk_id"] for doc in store.all_documents()] == ["a", "b"]

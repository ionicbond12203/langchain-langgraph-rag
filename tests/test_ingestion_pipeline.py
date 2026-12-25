from pathlib import Path

from rag_app.ingestion.chunking import SectionAwareChunker
from rag_app.ingestion.pipeline import IngestionPipeline


class FakeStore:
    def __init__(self):
        self.documents = {}
        self.persist_count = 0

    def add_documents(self, documents, ids):
        self.documents.update(dict(zip(ids, documents, strict=True)))
        return ids

    def update_documents(self, documents, ids):
        self.documents.update(dict(zip(ids, documents, strict=True)))

    def delete(self, ids=None, where=None):
        for item in ids or []:
            self.documents.pop(item, None)

    def persist_embedding_contract(self):
        self.persist_count += 1


def test_duplicate_update_and_delete_are_incremental(tmp_path: Path):
    source = tmp_path / "knowledge.md"
    manifest = tmp_path / "storage" / "manifest.json"
    store = FakeStore()
    pipeline = IngestionPipeline(
        store,
        SectionAwareChunker(chunk_size=80, chunk_overlap=10),
        manifest,
    )

    source.write_text("Retrieval evidence is ranked by reciprocal rank fusion.", encoding="utf-8")
    first = pipeline.ingest_file(source)
    second = pipeline.ingest_file(source)
    assert first.status == "indexed"
    assert second.status == "unchanged"
    assert len(store.documents) == first.chunk_count

    old_ids = set(store.documents)
    source.write_text("The updated document describes a new ingestion pipeline.", encoding="utf-8")
    updated = pipeline.ingest_file(source)
    assert updated.status == "indexed"
    assert not old_ids.intersection(store.documents)

    assert pipeline.delete_document(source) is True
    assert store.documents == {}
    assert pipeline.delete_document(source) is False


def test_duplicate_alias_rebinds_citations_when_canonical_source_is_deleted(tmp_path: Path):
    canonical = tmp_path / "original.md"
    alias = tmp_path / "copy.md"
    manifest = tmp_path / "storage" / "manifest.json"
    canonical.write_text("Identical source content for one shared index.", encoding="utf-8")
    alias.write_bytes(canonical.read_bytes())

    store = FakeStore()
    pipeline = IngestionPipeline(
        store,
        SectionAwareChunker(chunk_size=80, chunk_overlap=10),
        manifest,
    )

    first = pipeline.ingest_file(canonical)
    duplicate = pipeline.ingest_file(alias)
    assert first.status == "indexed"
    assert duplicate.status == "duplicate"
    assert len(store.documents) == first.chunk_count
    assert {doc.metadata["source_filename"] for doc in store.documents.values()} == {"original.md"}

    assert pipeline.delete_document(canonical) is True
    assert len(store.documents) == first.chunk_count
    assert {doc.metadata["source_filename"] for doc in store.documents.values()} == {"copy.md"}

    assert pipeline.delete_document(alias) is True
    assert store.documents == {}

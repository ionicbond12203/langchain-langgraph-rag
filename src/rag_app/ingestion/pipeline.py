"""Incremental, duplicate-aware local document ingestion."""

from __future__ import annotations

import json
import logging
import os
import tempfile
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from rag_app.ingestion.chunking import SectionAwareChunker
from rag_app.ingestion.loaders import load_file

if TYPE_CHECKING:
    from rag_app.vectorstore.chroma import ChromaStore

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IngestionResult:
    source_filename: str
    document_id: str
    chunk_count: int
    status: str


class IngestionPipeline:
    """Load, section-split, deduplicate and index files with an atomic manifest."""

    def __init__(
        self, vector_store: ChromaStore, chunker: SectionAwareChunker, manifest_path: Path
    ):
        self.vector_store = vector_store
        self.chunker = chunker
        self.manifest_path = manifest_path
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        self.manifest = self._load_manifest()

    def _load_manifest(self) -> dict[str, dict]:
        if not self.manifest_path.exists():
            return {"sources": {}, "documents": {}}
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or not isinstance(data.get("sources"), dict):
                raise ValueError("invalid manifest schema")
            data.setdefault("documents", {})
            return data
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            raise RuntimeError(
                f"Could not read ingestion manifest '{self.manifest_path}': {exc}"
            ) from exc

    def _save_manifest(self) -> None:
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(
            prefix=f"{self.manifest_path.name}.", suffix=".tmp", dir=self.manifest_path.parent
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(self.manifest, handle, ensure_ascii=False, indent=2)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_name, self.manifest_path)
        except Exception:
            with suppress(OSError):
                os.unlink(temp_name)
            raise

    def ingest_file(self, path: str | Path) -> IngestionResult:
        file_path = Path(path).expanduser().resolve()
        document_id, source_docs = load_file(file_path)
        source_key = str(file_path).casefold()
        old_document_id = self.manifest["sources"].get(source_key)

        if old_document_id == document_id:
            record = self.manifest["documents"].get(document_id, {})
            return IngestionResult(
                file_path.name, document_id, len(record.get("chunk_ids", [])), "unchanged"
            )

        # A content-identical file already indexed from another path is an alias, not a new vector set.
        existing_record = self.manifest["documents"].get(document_id)
        if existing_record:
            self.manifest["sources"][source_key] = document_id
            aliases = existing_record.setdefault("source_aliases", {})
            aliases[source_key] = str(file_path)
            self._remove_old_reference_if_unused(source_key, old_document_id)
            self._save_manifest()
            return IngestionResult(
                file_path.name,
                document_id,
                len(existing_record.get("chunk_ids", [])),
                "duplicate",
            )

        chunks = self.chunker.split_documents(source_docs)
        if not chunks:
            raise ValueError(f"Chunking produced no content for {file_path.name}")

        # Write new vectors first. The manifest is committed only after Chroma confirms the add.
        chunk_ids = [str(chunk.metadata["chunk_id"]) for chunk in chunks]
        self.vector_store.add_documents(chunks, ids=chunk_ids)
        self.manifest["sources"][source_key] = document_id
        self.manifest["documents"][document_id] = {
            "source_filename": file_path.name,
            "source_path": str(file_path),
            "chunk_ids": chunk_ids,
            "file_sha256": document_id,
            "source_aliases": {source_key: str(file_path)},
        }
        self._remove_old_reference_if_unused(source_key, old_document_id)
        self._save_manifest()
        self.vector_store.persist_embedding_contract()
        logger.info("Indexed %s (%s chunks)", file_path.name, len(chunks))
        return IngestionResult(file_path.name, document_id, len(chunks), "indexed")

    def _remove_old_reference_if_unused(self, source_key: str, old_document_id: str | None) -> None:
        """Remove an old source alias and keep canonical citation metadata valid.

        Identical files share a single set of vectors. If the canonical path is removed
        while another alias remains, rebind source metadata to a surviving file instead
        of leaving citations pointing at a deleted filename.
        """
        if not old_document_id:
            return

        old_record = self.manifest["documents"].get(old_document_id)
        if old_record is None:
            return

        aliases = old_record.setdefault("source_aliases", {})
        aliases.pop(source_key, None)
        remaining_keys = [
            key
            for key, doc_id in self.manifest["sources"].items()
            if doc_id == old_document_id and key != source_key
        ]
        if remaining_keys:
            canonical_path = str(old_record.get("source_path", "")).casefold()
            if canonical_path != source_key:
                return

            # Use the original-cased path, not the case-folded manifest lookup key.
            replacement_path = next(
                (
                    Path(aliases[key])
                    for key in remaining_keys
                    if key in aliases and Path(aliases[key]).is_file()
                ),
                None,
            )
            if replacement_path is None:
                logger.warning(
                    "All duplicate source aliases for document %s are missing; removing orphaned vectors",
                    old_document_id,
                )
                for key in remaining_keys:
                    self.manifest["sources"].pop(key, None)
                self.manifest["documents"].pop(old_document_id, None)
                old_ids = old_record.get("chunk_ids", [])
                if old_ids:
                    self.vector_store.delete(ids=old_ids)
                return

            _, source_docs = load_file(replacement_path)
            replacement_chunks = self.chunker.split_documents(source_docs)
            replacement_ids = [str(chunk.metadata["chunk_id"]) for chunk in replacement_chunks]
            expected_ids = old_record.get("chunk_ids", [])
            if replacement_ids != expected_ids:
                raise RuntimeError(
                    "Duplicate source alias no longer produces the original chunk IDs; "
                    "the vector metadata was not rebound. Re-ingest the surviving source."
                )
            self.vector_store.update_documents(replacement_chunks, replacement_ids)
            old_record["source_path"] = str(replacement_path.resolve())
            old_record["source_filename"] = replacement_path.name
            old_record["source_aliases"] = {
                key: aliases[key] for key in remaining_keys if key in aliases
            }
            return

        self.manifest["documents"].pop(old_document_id, None)
        old_ids = old_record.get("chunk_ids", [])
        if old_ids:
            self.vector_store.delete(ids=old_ids)

    def ingest_directory(
        self, directory: str | Path, recursive: bool = True
    ) -> list[IngestionResult]:
        root = Path(directory).expanduser().resolve()
        if not root.exists() or not root.is_dir():
            raise NotADirectoryError(root)
        iterator = root.rglob("*") if recursive else root.glob("*")
        results: list[IngestionResult] = []
        for path in sorted(p for p in iterator if p.is_file()):
            try:
                # load_file provides the authoritative extension validation and detailed error.
                results.append(self.ingest_file(path))
            except ValueError as exc:
                if path.suffix.lower() in {".pdf", ".txt", ".md", ".docx"}:
                    raise
                logger.debug("Skipping unsupported file %s: %s", path, exc)
        return results

    def delete_document(self, path: str | Path) -> bool:
        """Delete a source by its absolute path; shared identical-content aliases are retained."""
        source_key = str(Path(path).expanduser().resolve()).casefold()
        document_id = self.manifest["sources"].pop(source_key, None)
        if not document_id:
            return False
        self._remove_old_reference_if_unused(source_key, document_id)
        self._save_manifest()
        return True

    def list_indexed_sources(self) -> list[dict[str, str]]:
        return [
            {"source_path": path, "document_id": doc_id}
            for path, doc_id in sorted(self.manifest["sources"].items())
        ]

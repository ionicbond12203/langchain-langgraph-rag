"""Deterministic information-retrieval metrics (no similarity-score assumptions)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

from langchain_core.documents import Document


def document_key(document: Document, key: str = "chunk_id") -> str:
    if key == "source_filename":
        return str(document.metadata.get("source_filename", ""))
    return str(document.metadata.get(key, ""))


def recall_at_k(relevant: set[str], ranked: Sequence[str], k: int) -> float:
    if not relevant or k < 1:
        return 0.0
    return len(relevant.intersection(ranked[:k])) / len(relevant)


def precision_at_k(relevant: set[str], ranked: Sequence[str], k: int) -> float:
    if k < 1:
        return 0.0
    return sum(item in relevant for item in ranked[:k]) / k


def reciprocal_rank(relevant: set[str], ranked: Sequence[str], k: int | None = None) -> float:
    limit = len(ranked) if k is None else min(k, len(ranked))
    for index, item in enumerate(ranked[:limit], start=1):
        if item in relevant:
            return 1.0 / index
    return 0.0


def ndcg_at_k(relevant: set[str], ranked: Sequence[str], k: int) -> float:
    if not relevant or k < 1:
        return 0.0
    dcg = sum(
        (1.0 / math.log2(position + 1))
        for position, item in enumerate(ranked[:k], start=1)
        if item in relevant
    )
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(position + 1) for position in range(1, ideal_hits + 1))
    return dcg / idcg if idcg else 0.0


def evaluate_ranking(
    relevant: set[str],
    documents: Sequence[Document],
    *,
    k: int,
    key: str = "chunk_id",
) -> dict[str, float]:
    ranked = [document_key(document, key) for document in documents]
    if key == "source_filename":
        # At source-level evaluation, multiple chunks from one file count as one result.
        ranked = list(dict.fromkeys(ranked))
    return {
        f"recall@{k}": recall_at_k(relevant, ranked, k),
        f"precision@{k}": precision_at_k(relevant, ranked, k),
        "mrr": reciprocal_rank(relevant, ranked, k),
        f"ndcg@{k}": ndcg_at_k(relevant, ranked, k),
    }


def aggregate_metrics(
    rows: Sequence[dict[str, Any]], metric_names: Sequence[str]
) -> dict[str, float | None]:
    result: dict[str, float | None] = {}
    for name in metric_names:
        values = [float(row[name]) for row in rows if row.get(name) is not None]
        result[name] = sum(values) / len(values) if values else None
    return result

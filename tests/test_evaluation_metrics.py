from langchain_core.documents import Document

from rag_app.evaluation.metrics import evaluate_ranking, ndcg_at_k, reciprocal_rank


def test_retrieval_metrics_are_deterministic():
    docs = [
        Document(page_content="first", metadata={"chunk_id": "x"}),
        Document(page_content="second", metadata={"chunk_id": "r"}),
        Document(page_content="third", metadata={"chunk_id": "z"}),
    ]
    metrics = evaluate_ranking({"r", "z"}, docs, k=3)
    assert metrics["recall@3"] == 1.0
    assert metrics["precision@3"] == 2 / 3
    assert metrics["mrr"] == 0.5
    assert 0.0 < metrics["ndcg@3"] <= 1.0
    assert reciprocal_rank({"r"}, ["x", "r"], 2) == 0.5
    assert ndcg_at_k(set(), ["x"], 1) == 0.0


def test_source_level_metrics_count_each_source_only_once():
    docs = [
        Document(page_content="first chunk", metadata={"source_filename": "a.pdf"}),
        Document(page_content="second chunk", metadata={"source_filename": "a.pdf"}),
        Document(page_content="third chunk", metadata={"source_filename": "b.pdf"}),
    ]
    metrics = evaluate_ranking({"b.pdf"}, docs, k=2, key="source_filename")
    assert metrics["recall@2"] == 1.0
    assert metrics["precision@2"] == 0.5
    assert metrics["mrr"] == 0.5


def test_dataset_validation_rejects_string_relevance_labels(tmp_path):
    import json

    import pytest

    from rag_app.evaluation.runner import EvaluationRunner

    dataset = tmp_path / "bad.json"
    dataset.write_text(
        json.dumps({"examples": [{"question": "What?", "relevant_sources": "paper.pdf"}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="non-empty list"):
        EvaluationRunner.load_dataset(dataset)

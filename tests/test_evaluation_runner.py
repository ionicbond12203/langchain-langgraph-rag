from pathlib import Path

from langchain_core.documents import Document

from rag_app.evaluation.runner import EvaluationRunner


class FixedGraph:
    def invoke(self, _state):
        retrieved = [
            Document(
                page_content="wrong first",
                metadata={"chunk_id": "wrong", "source_filename": "noise.pdf", "page_number": 1},
            ),
            Document(
                page_content="relevant second",
                metadata={"chunk_id": "relevant", "source_filename": "paper.pdf", "page_number": 8},
            ),
        ]
        reranked = [retrieved[1], retrieved[0]]
        return {
            "final_status": "answered",
            "retrieved_docs": retrieved,
            "reranked_docs": reranked,
            "context_docs": [retrieved[1]],
            "context": "relevant context",
            "answer": "Evidence-based answer.",
        }


def test_evaluation_compares_before_and_after_reranking_and_writes_reports(tmp_path: Path):
    runner = EvaluationRunner(
        FixedGraph(),
        run_metadata={"embedding_model": "local-qwen3", "reranker_enabled": True},
    )
    report = runner.evaluate(
        [{"question": "What is in the paper?", "relevant_chunk_ids": ["relevant"]}],
        k=2,
    )

    assert report["retrieval_before_rerank"]["mrr"] == 0.5
    assert report["retrieval_after_rerank"]["mrr"] == 1.0
    assert report["rows"][0]["reranked_ranking"][0]["page_number"] == 8
    assert len(report["dataset_sha256"]) == 64
    assert report["run_metadata"]["embedding_model"] == "local-qwen3"

    json_path, csv_path, markdown_path = runner.write_report(report, tmp_path)
    assert json_path.exists()
    assert csv_path.exists()
    assert markdown_path.exists()
    assert "retrieval_before_rerank" in json_path.read_text(encoding="utf-8")
    assert "reranked_ranking" in csv_path.read_text(encoding="utf-8-sig")
    markdown = markdown_path.read_text(encoding="utf-8")
    assert "Retrieval metrics after reranking" in markdown
    assert "local-qwen3" in markdown
    assert "Dataset SHA-256" in markdown

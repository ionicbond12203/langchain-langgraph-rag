"""Repeatable evaluation runner with retrieval, reranking, context, and optional faithfulness."""

from __future__ import annotations

import csv
import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from rag_app.evaluation.metrics import aggregate_metrics, evaluate_ranking
from rag_app.prompts.rag_prompts import FAITHFULNESS_HUMAN, FAITHFULNESS_SYSTEM

logger = logging.getLogger(__name__)


class FaithfulnessResult(BaseModel):
    score: float = Field(ge=0.0, le=1.0)
    supported_claims: list[str] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    explanation: str = ""


class EvaluationRunner:
    """Run a labeled dataset through the actual graph and export reproducible reports."""

    def __init__(self, graph: Any, llm: Any | None = None) -> None:
        self.graph = graph
        self.llm = llm

    @staticmethod
    def load_dataset(path: Path) -> list[dict[str, Any]]:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data = data.get("examples", [])
        if not isinstance(data, list):
            raise ValueError("Evaluation dataset must be a JSON array or an object with 'examples'")
        for index, item in enumerate(data):
            if not isinstance(item, dict) or not str(item.get("question", "")).strip():
                raise ValueError(f"Evaluation item {index} must contain a non-empty question")
            if not (item.get("relevant_chunk_ids") or item.get("relevant_sources")):
                raise ValueError(
                    f"Evaluation item {index} needs relevant_chunk_ids or relevant_sources labels"
                )
        return data

    def _faithfulness(self, answer: str, context: str) -> dict[str, Any] | None:
        if not self.llm or not answer or not context:
            return None
        prompt = ChatPromptTemplate.from_messages(
            [("system", FAITHFULNESS_SYSTEM), ("human", FAITHFULNESS_HUMAN)]
        )
        try:
            judge = self.llm.with_structured_output(FaithfulnessResult)
            result = (prompt | judge).invoke({"answer": answer, "context": context})
            if not isinstance(result, FaithfulnessResult):
                result = FaithfulnessResult.model_validate(result)
            return result.model_dump()
        except Exception as exc:
            logger.warning("Faithfulness judge failed: %s", exc)
            return None

    def evaluate(self, dataset: list[dict[str, Any]], *, k: int = 5) -> dict[str, Any]:
        rows: list[dict[str, Any]] = []
        for item in dataset:
            result = self.graph.invoke({"query": item["question"]})
            if item.get("relevant_chunk_ids"):
                relevant = {str(value) for value in item["relevant_chunk_ids"]}
                metric_key = "chunk_id"
            else:
                relevant = {str(value) for value in item["relevant_sources"]}
                metric_key = "source_filename"

            before = evaluate_ranking(
                relevant, result.get("retrieved_docs", []), k=k, key=metric_key
            )
            after = evaluate_ranking(
                relevant, result.get("reranked_docs", []), k=k, key=metric_key
            )
            context_docs = result.get("context_docs", [])
            context_metrics = evaluate_ranking(relevant, context_docs, k=k, key=metric_key)
            faithfulness = self._faithfulness(result.get("answer", ""), result.get("context", ""))
            rows.append(
                {
                    "question": item["question"],
                    "status": result.get("final_status", "unknown"),
                    "retrieval_before_rerank": before,
                    "retrieval_after_rerank": after,
                    "context_relevance_precision": context_metrics.get(f"precision@{k}", 0.0),
                    "answer_faithfulness": faithfulness,
                    "retrieved_sources": [
                        doc.metadata.get("source_filename") for doc in result.get("retrieved_docs", [])
                    ],
                    "reranked_sources": [
                        doc.metadata.get("source_filename") for doc in result.get("reranked_docs", [])
                    ],
                    "answer": result.get("answer", ""),
                }
            )

        metric_names = [f"recall@{k}", f"precision@{k}", "mrr", f"ndcg@{k}"]
        before_rows = [row["retrieval_before_rerank"] for row in rows]
        after_rows = [row["retrieval_after_rerank"] for row in rows]
        faithfulness_values = [
            row["answer_faithfulness"]["score"]
            for row in rows
            if row["answer_faithfulness"] is not None
        ]
        return {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "query_count": len(rows),
            "k": k,
            "retrieval_before_rerank": aggregate_metrics(before_rows, metric_names),
            "retrieval_after_rerank": aggregate_metrics(after_rows, metric_names),
            "mean_context_relevance_precision": (
                sum(float(row["context_relevance_precision"]) for row in rows) / len(rows)
                if rows
                else None
            ),
            "mean_answer_faithfulness": (
                sum(float(value) for value in faithfulness_values) / len(faithfulness_values)
                if faithfulness_values
                else None
            ),
            "faithfulness_judged_query_count": len(faithfulness_values),
            "rows": rows,
        }

    @staticmethod
    def write_report(report: dict[str, Any], output_dir: Path, stem: str = "rag-evaluation") -> tuple[Path, Path, Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        json_path = output_dir / f"{stem}.json"
        csv_path = output_dir / f"{stem}.csv"
        markdown_path = output_dir / f"{stem}.md"
        json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

        with csv_path.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=[
                    "question",
                    "status",
                    "context_relevance_precision",
                    "faithfulness_score",
                    "retrieved_sources",
                    "reranked_sources",
                    "answer",
                ],
            )
            writer.writeheader()
            for row in report["rows"]:
                faithfulness = row.get("answer_faithfulness")
                writer.writerow(
                    {
                        "question": row["question"],
                        "status": row["status"],
                        "context_relevance_precision": row["context_relevance_precision"],
                        "faithfulness_score": faithfulness.get("score") if faithfulness else "",
                        "retrieved_sources": " | ".join(str(x) for x in row["retrieved_sources"]),
                        "reranked_sources": " | ".join(str(x) for x in row["reranked_sources"]),
                        "answer": row["answer"],
                    }
                )

        before = report["retrieval_before_rerank"]
        after = report["retrieval_after_rerank"]
        lines = [
            "# RAG Evaluation Report",
            "",
            f"- Created: {report['created_at']}",
            f"- Queries: {report['query_count']}",
            f"- K: {report['k']}",
            "",
            "## Retrieval metrics before reranking",
            "",
            "| Metric | Value |",
            "|---|---:|",
        ]
        lines.extend(f"| {name} | {value if value is not None else 'N/A'} |" for name, value in before.items())
        lines.extend(["", "## Retrieval metrics after reranking", "", "| Metric | Value |", "|---|---:|"])
        lines.extend(f"| {name} | {value if value is not None else 'N/A'} |" for name, value in after.items())
        lines.extend(
            [
                "",
                f"- Mean context relevance precision: {report['mean_context_relevance_precision']}",
                f"- Mean answer faithfulness: {report['mean_answer_faithfulness']}",
                f"- Faithfulness judged queries: {report['faithfulness_judged_query_count']}",
                "",
                "Faithfulness is an LLM-judge estimate, not a formal proof. It is N/A if no judge was run.",
            ]
        )
        markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return json_path, csv_path, markdown_path

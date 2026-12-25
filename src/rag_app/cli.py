"""Command-line entry points for system diagnosis, ingestion, querying, and evaluation."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

from rag_app import __version__
from rag_app.application import RAGApplication
from rag_app.config.settings import get_settings
from rag_app.embeddings.lm_studio import LMStudioQwen3Embeddings
from rag_app.evaluation.runner import EvaluationRunner
from rag_app.llm.openrouter import build_chat_model
from rag_app.retrieval.reranker import CrossEncoderRerankerService
from rag_app.utils.logging import configure_logging


def doctor_main() -> int:
    """Validate configuration and prepare local directories without model network calls."""
    settings = get_settings()
    configure_logging(settings.log_level)
    logger = logging.getLogger("rag_app.doctor")
    settings.documents_dir.mkdir(parents=True, exist_ok=True)
    settings.chroma_persist_directory.mkdir(parents=True, exist_ok=True)
    settings.index_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    settings.embedding_contract_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("RAG project version: %s", __version__)
    logger.info("Python version: %s", sys.version.split()[0])
    logger.info("Documents directory: %s", settings.documents_dir.resolve())
    logger.info("Chroma directory: %s", settings.chroma_persist_directory.resolve())
    logger.info("LM Studio endpoint: %s", settings.lm_studio_base_url)
    logger.info("Local embedding model: %s", settings.lm_studio_embedding_model)
    logger.info("OpenRouter model: %s", settings.openrouter_model)
    logger.info("OpenRouter API key configured: %s", settings.openrouter_api_key is not None)
    logger.info("Reranker enabled: %s (%s)", settings.reranker_enabled, settings.reranker_model)
    logger.info("Configuration check completed. No remote/local model calls were made.")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LangChain + LangGraph local-document RAG")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest = subparsers.add_parser("ingest", help="Index one file or a directory")
    ingest.add_argument("path", type=Path, help="Document file or directory")
    ingest.add_argument(
        "--no-recursive", action="store_true", help="Do not recurse into subdirectories"
    )
    ingest.add_argument(
        "--delete", action="store_true", help="Delete the given indexed source path"
    )

    query = subparsers.add_parser("query", help="Ask a question against indexed documents")
    query.add_argument("question", help="Question to ask")
    query.add_argument("--filter", dest="metadata_filter", help="Chroma metadata filter as JSON")
    query.add_argument(
        "--no-reranker", action="store_true", help="Disable optional Cross-Encoder reranking"
    )

    evaluate = subparsers.add_parser("evaluate", help="Run a labeled evaluation dataset")
    evaluate.add_argument("--dataset", type=Path, default=None)
    evaluate.add_argument("--k", type=int, default=5)
    evaluate.add_argument("--no-reranker", action="store_true")

    return parser


def _parse_metadata_filter(raw: str | None) -> dict[str, Any] | None:
    if not raw:
        return None
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("--filter must be a JSON object")
    return parsed


def ingest_main() -> int:
    settings = get_settings()
    configure_logging(settings.log_level)
    parser = argparse.ArgumentParser(description="Ingest documents into local Chroma")
    parser.add_argument("path", type=Path)
    parser.add_argument("--no-recursive", action="store_true")
    parser.add_argument("--delete", action="store_true")
    args = parser.parse_args()

    # No OpenRouter or Cross-Encoder is required for indexing.
    app = RAGApplication.create(settings, enable_llm=False, enable_reranker=False)
    if args.delete:
        deleted = app.delete_path(args.path)
        print("deleted" if deleted else "not_found")
        return 0
    results = app.ingest_path(args.path, recursive=not args.no_recursive)
    print(json.dumps([result.__dict__ for result in results], ensure_ascii=False, indent=2))
    return 0


def query_main() -> int:
    settings = get_settings()
    configure_logging(settings.log_level)
    parser = argparse.ArgumentParser(description="Query the local RAG index")
    parser.add_argument("question")
    parser.add_argument("--filter", dest="metadata_filter")
    parser.add_argument("--no-reranker", action="store_true")
    args = parser.parse_args()
    metadata_filter = _parse_metadata_filter(args.metadata_filter)
    app = RAGApplication.create(
        settings,
        metadata_filter=metadata_filter,
        enable_llm=True,
        enable_reranker=False if args.no_reranker else None,
    )
    result = app.query(args.question)
    print(result.get("answer", ""))
    if result.get("citations"):
        print("\nCitations:")
        for citation in result["citations"]:
            page = citation.get("page_number")
            suffix = f", page {page}" if page is not None else ""
            print(f"- {citation['source_filename']}{suffix} [{citation['chunk_id']}]")
    print(f"\nStatus: {result.get('final_status', 'unknown')}")
    return 0


def evaluate_main() -> int:
    settings = get_settings()
    configure_logging(settings.log_level)
    parser = argparse.ArgumentParser(description="Evaluate retrieval and answer quality")
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--no-reranker", action="store_true")
    args = parser.parse_args()
    dataset_path = args.dataset or settings.evaluation_dataset
    app = RAGApplication.create(settings, enable_reranker=False if args.no_reranker else None)
    dataset = EvaluationRunner.load_dataset(dataset_path)
    runner = EvaluationRunner(app.graph, app.llm, run_metadata=app.evaluation_metadata())
    report = runner.evaluate(dataset, k=args.k)
    paths = runner.write_report(report, settings.evaluation_output_dir)
    print("\n".join(str(path.resolve()) for path in paths))
    return 0


def smoke_main() -> int:
    """Ping LM Studio embeddings and optionally OpenRouter chat completion."""
    parser = argparse.ArgumentParser(description="Smoke-test model endpoints")
    parser.add_argument(
        "--llm", action="store_true", help="Also send a minimal request to OpenRouter"
    )
    parser.add_argument(
        "--reranker",
        action="store_true",
        help="Also load the local CPU Cross-Encoder and score a test pair",
    )
    args = parser.parse_args()
    settings = get_settings()
    configure_logging(settings.log_level)

    embeddings = LMStudioQwen3Embeddings(settings)
    query_vector = embeddings.embed_query("RAG endpoint health check")
    document_vectors = embeddings.embed_documents(["Local embedding endpoint health check."])
    if not document_vectors or len(query_vector) != len(document_vectors[0]):
        raise RuntimeError("LM Studio query/document embedding dimensions do not match")
    print(f"LM Studio OK: model={embeddings.model_name}, dimensions={len(query_vector)}")

    if args.reranker:
        reranker = CrossEncoderRerankerService(settings)
        score = reranker.model.score(
            [("RAG retrieval", "A retrieved passage about vector search.")]
        )[0]
        print(f"Cross-Encoder OK: model={settings.reranker_model}; device=cpu; score={score:.4f}")

    if args.llm:
        llm = build_chat_model(settings)
        response = llm.invoke("Reply with exactly: OK")
        print(f"OpenRouter OK: model={settings.openrouter_model}; response={response.content!s}")
    return 0


def main() -> int:
    """Generic multi-command runner, useful with `python -m rag_app.cli`."""
    configure_logging(get_settings().log_level)
    args = _build_parser().parse_args()
    if args.command == "ingest":
        app = RAGApplication.create(get_settings(), enable_llm=False, enable_reranker=False)
        if args.delete:
            print("deleted" if app.delete_path(args.path) else "not_found")
            return 0
        rows = app.ingest_path(args.path, recursive=not args.no_recursive)
        print(json.dumps([row.__dict__ for row in rows], ensure_ascii=False, indent=2))
        return 0
    if args.command == "query":
        app = RAGApplication.create(
            get_settings(),
            metadata_filter=_parse_metadata_filter(args.metadata_filter),
            enable_reranker=False if args.no_reranker else None,
        )
        result = app.query(args.question)
        print(result.get("answer", ""))
        print(f"\nStatus: {result.get('final_status', 'unknown')}")
        return 0
    if args.command == "evaluate":
        settings = get_settings()
        app = RAGApplication.create(
            settings, enable_reranker=False if args.no_reranker else None
        )
        dataset = EvaluationRunner.load_dataset(args.dataset or settings.evaluation_dataset)
        runner = EvaluationRunner(
            app.graph, app.llm, run_metadata=app.evaluation_metadata()
        )
        report = runner.evaluate(dataset, k=args.k)
        for path in runner.write_report(report, settings.evaluation_output_dir):
            print(path.resolve())
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

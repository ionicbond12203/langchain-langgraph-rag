"""Tests for validated application configuration."""

import pytest
from pydantic import ValidationError

from rag_app.config.settings import Settings


def test_defaults_target_local_lm_studio_and_openrouter() -> None:
    settings = Settings(_env_file=None)

    assert settings.lm_studio_base_url == "http://localhost:1234/v1"
    assert settings.lm_studio_embedding_model == "text-embedding-qwen3-embedding-8b"
    assert settings.openrouter_base_url == "https://openrouter.ai/api/v1"
    assert settings.openrouter_model == "qwen/qwen4-35b-a3b"
    assert settings.openrouter_api_key is None


def test_blank_openrouter_key_is_treated_as_unset() -> None:
    settings = Settings(_env_file=None, openrouter_api_key="   ")
    assert settings.openrouter_api_key is None


def test_environment_values_can_override_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_MODEL", "qwen/test-model")
    monkeypatch.setenv("EMBEDDING_BATCH_SIZE", "8")

    settings = Settings(_env_file=None)

    assert settings.openrouter_model == "qwen/test-model"
    assert settings.embedding_batch_size == 8


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("embedding_batch_size", 0),
        ("embedding_expected_dimension", 0),
        ("openrouter_timeout_seconds", 0),
        ("openrouter_max_retries", -1),
        ("chroma_collection_name", "   "),
        ("lm_studio_base_url", "ftp://localhost:1234/v1"),
        ("openrouter_base_url", "http://openrouter.ai/api/v1"),
    ],
)
def test_invalid_values_are_rejected(field: str, value: object) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **{field: value})


def test_env_example_template_loads_without_required_secrets() -> None:
    settings = Settings(_env_file=".env.example")

    assert settings.openrouter_api_key is None
    assert settings.embedding_expected_dimension is None
    assert settings.embedding_batch_size == 16


def test_chunking_and_candidate_configuration_is_validated() -> None:
    settings = Settings(
        _env_file=None, chunk_size=900, chunk_overlap=100, hybrid_candidate_k=15, final_top_k=5
    )
    assert settings.chunk_size == 900
    assert settings.hybrid_candidate_k == 15


def test_chunk_overlap_cannot_equal_chunk_size() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, chunk_size=100, chunk_overlap=100)


def test_hybrid_candidate_count_must_cover_final_top_k() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, hybrid_candidate_k=4, final_top_k=5)


def test_hybrid_retriever_weights_cannot_both_be_zero() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, dense_weight=0, bm25_weight=0)


def test_local_embedding_and_reranker_performance_settings_are_configurable():
    settings = Settings(
        _env_file=None,
        lm_studio_timeout_seconds=45,
        lm_studio_max_retries=4,
        reranker_batch_size=4,
        reranker_cache_dir="models/test-reranker-cache",
    )
    assert settings.lm_studio_timeout_seconds == 45
    assert settings.lm_studio_max_retries == 4
    assert settings.reranker_batch_size == 4
    assert settings.reranker_cache_dir.as_posix() == "models/test-reranker-cache"


@pytest.mark.parametrize("threshold", [-0.1, 1.1])
def test_similarity_threshold_must_be_between_zero_and_one(threshold: float):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, similarity_threshold=threshold)


@pytest.mark.parametrize("threshold", [-0.1, 1.1])
def test_reranker_min_score_must_be_between_zero_and_one(threshold: float):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, reranker_min_score=threshold)


def test_lm_studio_embedding_endpoint_must_be_local():
    with pytest.raises(ValidationError, match="loopback"):
        Settings(_env_file=None, lm_studio_base_url="https://api.example.com/v1")


def test_python_runtime_requirement_is_fixed_to_311():
    import tomllib
    from pathlib import Path

    project = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    assert project["project"]["requires-python"] == ">=3.11,<3.12"
    assert "torch>=2.5,<3.0" in project["project"]["optional-dependencies"]["rerank"]
    assert (
        "sentence-transformers>=6.3,<7.0" in project["project"]["optional-dependencies"]["rerank"]
    )
    assert project["tool"]["uv"]["sources"]["torch"]["index"] == "pytorch-cpu"


def test_minimum_evidence_documents_must_be_at_least_one():
    with pytest.raises(ValidationError, match="min_evidence_documents"):
        Settings(_env_file=None, min_evidence_documents=0)

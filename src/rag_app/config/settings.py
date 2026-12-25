"""Validated application settings loaded from environment variables and .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for local ingestion/retrieval and cloud answer generation."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        env_ignore_empty=True,
        extra="ignore",
        validate_default=True,
    )

    app_env: Literal["development", "testing", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    documents_dir: Path = Path("data/documents")
    chroma_persist_directory: Path = Path("storage/chroma")
    chroma_collection_name: str = "rag_documents"
    index_manifest_path: Path = Path("storage/ingestion_manifest.json")
    embedding_contract_path: Path = Path("storage/embedding_contract.json")

    # Local LM Studio embeddings. The API key is a non-secret placeholder for local OpenAI API compatibility.
    lm_studio_base_url: str = "http://localhost:1234/v1"
    lm_studio_api_key: SecretStr = SecretStr("lm-studio")
    lm_studio_embedding_model: str = "text-embedding-qwen3-embedding-8b"
    embedding_batch_size: int = 16
    lm_studio_timeout_seconds: float = 90.0
    lm_studio_max_retries: int = 2
    embedding_expected_dimension: int | None = None
    embedding_query_instruction: str = (
        "Given a user question, retrieve relevant passages from the indexed documents "
        "that help answer the question."
    )

    # OpenRouter chat model. This API key is required only when answering/evaluating with an LLM.
    openrouter_api_key: SecretStr | None = None
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    openrouter_model: str = "qwen/qwen4-35b-a3b"
    openrouter_timeout_seconds: float = 90.0
    openrouter_max_retries: int = 3
    openrouter_site_url: str | None = None
    openrouter_app_name: str = "LangChain LangGraph RAG"
    llm_temperature: float = 0.1

    # Ingestion/chunking. Size and overlap are measured in characters, not tokens.
    chunk_size: int = 1100
    chunk_overlap: int = 160
    academic_section_aware: bool = True

    # Retrieval and RRF.
    dense_top_k: int = 12
    bm25_top_k: int = 12
    hybrid_candidate_k: int = 20
    final_top_k: int = 5
    dense_weight: float = 0.5
    bm25_weight: float = 0.5
    rrf_constant: int = 60
    similarity_threshold: float | None = None
    min_evidence_documents: int = 1

    # Reranking. CPU is the supported baseline; no CUDA/Arc assumption is made.
    reranker_enabled: bool = True
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_device: Literal["cpu"] = "cpu"
    reranker_max_length: int = 512
    reranker_batch_size: int = 8
    reranker_cache_dir: Path = Path("models/cross_encoder")
    reranker_revision: str | None = None
    reranker_min_score: float | None = None

    # Graph and context assembly.
    max_query_rewrites: int = 1
    max_context_characters: int = 18_000

    # Evaluation.
    evaluation_dataset: Path = Path("data/evaluation/evaluation_dataset.json")
    evaluation_output_dir: Path = Path("reports/evaluation")

    @field_validator("lm_studio_base_url", "openrouter_base_url")
    @classmethod
    def validate_http_url(cls, value: str) -> str:
        parsed = urlsplit(value)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("must be an absolute http(s) URL")
        return value.rstrip("/")

    @field_validator("openrouter_base_url")
    @classmethod
    def validate_openrouter_tls(cls, value: str) -> str:
        if urlsplit(value).scheme != "https":
            raise ValueError("OpenRouter API must use HTTPS to protect the API key in transit")
        return value

    @field_validator("lm_studio_base_url")
    @classmethod
    def validate_local_embedding_host(cls, value: str) -> str:
        hostname = (urlsplit(value).hostname or "").strip("[]").lower()
        if hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError(
                "LM Studio embeddings must use a loopback URL; cloud embedding endpoints are not allowed"
            )
        return value

    @field_validator("openrouter_api_key", mode="before")
    @classmethod
    def blank_api_key_is_missing(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("lm_studio_embedding_model", "openrouter_model", "reranker_model")
    @classmethod
    def validate_model_names(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("model identifier cannot be blank")
        return value

    @field_validator("chroma_collection_name")
    @classmethod
    def validate_collection_name(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("chroma_collection_name cannot be blank")
        return value

    @field_validator(
        "embedding_batch_size",
        "chunk_size",
        "final_top_k",
        "dense_top_k",
        "bm25_top_k",
        "reranker_batch_size",
    )
    @classmethod
    def validate_positive_integer(cls, value: int) -> int:
        if value < 1:
            raise ValueError("value must be >= 1")
        return value

    @field_validator(
        "hybrid_candidate_k",
        "rrf_constant",
        "reranker_max_length",
        "max_context_characters",
    )
    @classmethod
    def validate_positive_integer_2(cls, value: int) -> int:
        if value < 1:
            raise ValueError("value must be >= 1")
        return value

    @field_validator("chunk_overlap")
    @classmethod
    def validate_overlap(cls, value: int) -> int:
        if value < 0:
            raise ValueError("chunk_overlap must be >= 0")
        return value

    @field_validator("embedding_expected_dimension")
    @classmethod
    def validate_embedding_dimension(cls, value: int | None) -> int | None:
        if value is not None and value < 1:
            raise ValueError("embedding_expected_dimension must be >= 1")
        return value

    @field_validator("openrouter_timeout_seconds", "lm_studio_timeout_seconds")
    @classmethod
    def validate_timeout(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("request timeout must be > 0")
        return value

    @field_validator("openrouter_max_retries", "lm_studio_max_retries", "max_query_rewrites")
    @classmethod
    def validate_non_negative_integer(cls, value: int) -> int:
        if value < 0:
            raise ValueError("value must be >= 0")
        return value

    @field_validator("min_evidence_documents")
    @classmethod
    def validate_minimum_evidence_documents(cls, value: int) -> int:
        if value < 1:
            raise ValueError(
                "min_evidence_documents must be >= 1 to prevent answer generation without evidence"
            )
        return value

    @field_validator("llm_temperature")
    @classmethod
    def validate_temperature(cls, value: float) -> float:
        if not 0.0 <= value <= 2.0:
            raise ValueError("llm_temperature must be between 0 and 2")
        return value

    @field_validator("similarity_threshold")
    @classmethod
    def validate_similarity_threshold(cls, value: float | None) -> float | None:
        if value is not None and not 0.0 <= value <= 1.0:
            raise ValueError("similarity_threshold must be between 0 and 1")
        return value

    @field_validator("reranker_min_score")
    @classmethod
    def validate_reranker_min_score(cls, value: float | None) -> float | None:
        if value is not None and not 0.0 <= value <= 1.0:
            raise ValueError(
                "reranker_min_score must be between 0 and 1 for the default sigmoid model"
            )
        return value

    @field_validator("dense_weight", "bm25_weight")
    @classmethod
    def validate_weight(cls, value: float) -> float:
        if value < 0:
            raise ValueError("retriever weights must be >= 0")
        return value

    @model_validator(mode="after")
    def validate_combined_settings(self) -> Settings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        if self.hybrid_candidate_k < self.final_top_k:
            raise ValueError("hybrid_candidate_k must be >= final_top_k")
        if self.min_evidence_documents > self.final_top_k:
            raise ValueError("min_evidence_documents cannot exceed final_top_k")
        if self.dense_weight + self.bm25_weight <= 0:
            raise ValueError("at least one hybrid retriever weight must be > 0")
        if not self.embedding_query_instruction.strip():
            raise ValueError("embedding_query_instruction cannot be blank")
        return self


def get_settings() -> Settings:
    """Return the cached process-wide settings instance."""
    return _get_settings()


@lru_cache(maxsize=1)
def _get_settings() -> Settings:
    return Settings()


def clear_settings_cache() -> None:
    """Clear cached settings; useful in tests and after controlled environment changes."""
    _get_settings.cache_clear()

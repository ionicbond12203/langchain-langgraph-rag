import pytest

from rag_app.config.settings import Settings
from rag_app.llm import openrouter as openrouter_module
from rag_app.llm.openrouter import build_chat_model


def test_openrouter_client_receives_secret_retry_timeout_and_attribution(monkeypatch):
    captured = {}

    class FakeChatOpenRouter:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(openrouter_module, "ChatOpenRouter", FakeChatOpenRouter)
    settings = Settings(
        _env_file=None,
        openrouter_api_key="test-secret-key",
        openrouter_site_url="https://example.com",
        openrouter_app_name="Test RAG",
        openrouter_timeout_seconds=23,
        openrouter_max_retries=4,
    )

    build_chat_model(settings)

    assert captured["model"] == "qwen/qwen4-35b-a3b"
    assert captured["base_url"] == "https://openrouter.ai/api/v1"
    assert captured["api_key"] == "test-secret-key"
    assert captured["timeout"] == 23000
    assert captured["max_retries"] == 4
    assert captured["app_title"] == "Test RAG"
    assert captured["app_url"] == "https://example.com"


def test_openrouter_client_requires_api_key():
    settings = Settings(_env_file=None)
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        build_chat_model(settings)

"""OpenRouter chat-model integration through LangChain ChatOpenAI."""

from __future__ import annotations

from langchain_openai import ChatOpenAI

from rag_app.config.settings import Settings


def build_chat_model(settings: Settings) -> ChatOpenAI:
    """Construct a retrying ChatOpenAI client pointed at OpenRouter's compatible endpoint."""
    if settings.openrouter_api_key is None:
        raise ValueError("OPENROUTER_API_KEY is required for answer generation; set it in .env")

    headers: dict[str, str] = {"X-Title": settings.openrouter_app_name}
    if settings.openrouter_site_url:
        headers["HTTP-Referer"] = settings.openrouter_site_url

    return ChatOpenAI(
        model=settings.openrouter_model,
        base_url=settings.openrouter_base_url,
        api_key=settings.openrouter_api_key.get_secret_value(),
        temperature=settings.llm_temperature,
        timeout=settings.openrouter_timeout_seconds,
        max_retries=settings.openrouter_max_retries,
        default_headers=headers,
    )

"""Official LangChain ChatOpenRouter integration for OpenRouter inference."""

from __future__ import annotations

from langchain_openrouter import ChatOpenRouter

from rag_app.config.settings import Settings


def build_chat_model(settings: Settings) -> ChatOpenRouter:
    """Construct a retrying LangChain OpenRouter client using environment-backed credentials.

    The settings expose timeout in seconds for consistency with the other HTTP clients;
    ChatOpenRouter's documented ``timeout`` constructor value is milliseconds.
    """
    if settings.openrouter_api_key is None:
        raise ValueError("OPENROUTER_API_KEY is required for answer generation; set it in .env")

    return ChatOpenRouter(
        model=settings.openrouter_model,
        base_url=settings.openrouter_base_url,
        api_key=settings.openrouter_api_key.get_secret_value(),
        temperature=settings.llm_temperature,
        timeout=round(settings.openrouter_timeout_seconds * 1000),
        max_retries=settings.openrouter_max_retries,
        app_url=settings.openrouter_site_url,
        app_title=settings.openrouter_app_name,
    )

"""Shared pytest configuration."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest


@pytest.fixture(autouse=True)
def clear_settings_cache():
    """Prevent cached settings from leaking between tests."""
    from rag_app.config.settings import _get_settings

    _get_settings.cache_clear()
    yield
    _get_settings.cache_clear()

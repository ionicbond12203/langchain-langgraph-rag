"""Tests for the repository language policy."""

from pathlib import Path
from runpy import run_path


def test_repository_text_files_do_not_contain_cjk_ideographs() -> None:
    repository_root = Path(__file__).resolve().parents[1]
    scanner = run_path(str(repository_root / "scripts" / "check_english_content.py"))
    assert scanner["scan_repository"](repository_root) == []

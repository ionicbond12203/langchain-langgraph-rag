from pathlib import Path

from scripts.check_english_content import scan_repository


def test_repository_text_files_do_not_contain_cjk_ideographs():
    repository_root = Path(__file__).resolve().parents[1]
    assert scan_repository(repository_root) == []

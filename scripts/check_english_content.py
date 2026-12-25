"""Reject CJK ideographs in repository text files."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

CJK_RANGES = (
    (0x3400, 0x4DBF),
    (0x4E00, 0x9FFF),
    (0xF900, 0xFAFF),
)
TEXT_SUFFIXES = {
    ".cfg",
    ".ini",
    ".json",
    ".lock",
    ".md",
    ".ps1",
    ".py",
    ".sh",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}
TEXT_FILENAMES = {".env.example", ".gitignore", ".python-version"}


def is_cjk_ideograph(character: str) -> bool:
    """Return whether a character belongs to a common CJK ideograph block."""
    codepoint = ord(character)
    return any(start <= codepoint <= end for start, end in CJK_RANGES)


def repository_text_files(root: Path) -> list[Path]:
    """Return tracked and non-ignored untracked text files in the Git worktree."""
    result = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=root,
        check=True,
        capture_output=True,
    )
    relative_paths = result.stdout.decode("utf-8").split("\0")
    files = []
    for relative_path in relative_paths:
        if not relative_path:
            continue
        path = root / relative_path
        if path.is_file() and (
            path.suffix.lower() in TEXT_SUFFIXES or path.name in TEXT_FILENAMES
        ):
            files.append(path)
    return sorted(files)


def scan_repository(root: Path) -> list[tuple[str, int, str]]:
    """Return (relative path, line number, offending characters) tuples."""
    findings: list[tuple[str, int, str]] = []
    for path in repository_text_files(root):
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for line_number, line in enumerate(content.splitlines(), start=1):
            offending = "".join(
                character for character in line if is_cjk_ideograph(character)
            )
            if offending:
                findings.append(
                    (path.relative_to(root).as_posix(), line_number, offending)
                )
    return findings


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    findings = scan_repository(root)
    if findings:
        for path, line_number, characters in findings:
            print(
                f"{path}:{line_number}: contains CJK ideographs: {characters!r}"
            )
        print(
            f"Found {len(findings)} line(s) containing CJK ideographs.",
            file=sys.stderr,
        )
        return 1
    print(
        "English-only repository check passed: no CJK ideographs found "
        "in project text files."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

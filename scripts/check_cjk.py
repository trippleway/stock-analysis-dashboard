# -*- coding: utf-8 -*-
"""Check that no file tracked by git contains CJK characters.

The repository is public and English-only. This script lists every file
from `git ls-files`, skips binary files (any file with a NUL byte in its
first 8 KB), and counts CJK characters and full-width punctuation in the
rest. It prints the count and path for each file that has any.

Run from anywhere inside the repository:
    python scripts/check_cjk.py

Exit code: 0 if no file has a hit, 1 otherwise.
"""

import re
import subprocess
import sys
from pathlib import Path

# CJK punctuation, kana, CJK ideographs (incl. extension A), Hangul,
# and full-width forms. Written as escapes so this file passes its own scan.
CJK_PATTERN = re.compile(
    "[\u3000-\u303f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff"
    "\uac00-\ud7af\uff00-\uffef]"
)

# Bytes to inspect when deciding whether a file is binary.
BINARY_SNIFF_BYTES = 8192


def repo_root() -> Path:
    """Return the root of the git repository that contains this script.

    Returns:
        Absolute path to the repository root.
    """
    out = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=Path(__file__).resolve().parent,
        capture_output=True,
        text=True,
        check=True,
    )
    return Path(out.stdout.strip())


def tracked_files(root: Path) -> list[Path]:
    """List the files git tracks in the repository.

    Parameters:
        root: Repository root.

    Returns:
        Absolute paths of tracked files that exist as regular files on disk.
        Symlinks are skipped so a linked file is not counted twice.
    """
    out = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=root,
        capture_output=True,
        check=True,
    )
    paths = [root / p for p in out.stdout.decode("utf-8").split("\0") if p]
    return [p for p in paths if p.is_file() and not p.is_symlink()]


def is_binary(path: Path) -> bool:
    """Decide whether a file is binary.

    Parameters:
        path: File to inspect.

    Returns:
        True if a NUL byte appears in the first BINARY_SNIFF_BYTES bytes.
    """
    with path.open("rb") as fh:
        return b"\0" in fh.read(BINARY_SNIFF_BYTES)


def count_cjk(path: Path) -> int:
    """Count CJK characters in a text file.

    Parameters:
        path: Text file to scan.

    Returns:
        Number of characters matching CJK_PATTERN.
    """
    text = path.read_text(encoding="utf-8", errors="ignore")
    return len(CJK_PATTERN.findall(text))


def main() -> int:
    """Scan all tracked text files and report CJK hits.

    Returns:
        0 if nothing was found, 1 if any file contains CJK characters.
    """
    root = repo_root()
    found = False
    for path in tracked_files(root):
        try:
            if is_binary(path):
                continue
            n = count_cjk(path)
        except OSError as exc:
            # An unreadable file should not hide hits in the others.
            print(f"warning: could not read {path}: {exc}", file=sys.stderr)
            continue
        if n:
            found = True
            print(f"{n:7d}  {path.relative_to(root)}")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())

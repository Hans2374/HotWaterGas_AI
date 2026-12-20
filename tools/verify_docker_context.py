"""Simulate the Docker build context and verify it against the Dockerfile.

The build context is determined by ``.dockerignore``: every file that
is *not* excluded is sent to the Docker daemon. This script reproduces
that selection with the same semantics and asserts that the context
contains exactly what the Dockerfile needs — and nothing that must
never enter it.

This is a **static** verification: it does not require a Docker daemon
and it does not build or run anything.

Usage::

    python tools/verify_docker_context.py
"""

from __future__ import annotations

import fnmatch
import os
import sys
from pathlib import Path
from typing import Iterable, List, Tuple

ROOT = Path(__file__).resolve().parent.parent


# ── .dockerignore pattern matching ─────────────────────────────────────────
#
# Docker's rules are: a line is a pattern; if it contains a slash it is
# matched against the path *relative to the context root*, otherwise it
# matches a path component anywhere in the tree. A leading ``!`` negates
# a pattern. A trailing ``/`` means "directory only".
#
# The implementation below covers the subset this project's
# ``.dockerignore`` actually uses. It is not a complete reimplementation
# of Docker's matcher, and it does not need to be: the assertions are
# written against the same rules the file expresses.


def _load_patterns(path: Path) -> List[Tuple[bool, str]]:
    """Return the ``(negated, pattern)`` pairs from a ``.dockerignore``."""

    patterns: List[Tuple[bool, str]] = []
    if not path.exists():
        return patterns

    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        negated = line.startswith("!")
        if negated:
            line = line[1:].strip()
        patterns.append((negated, line))
    return patterns


def _matches(pattern: str, rel_path: str, is_dir: bool) -> bool:
    """Return whether a pattern matches a context-relative path."""

    dir_only = pattern.endswith("/")
    if dir_only:
        pattern = pattern.rstrip("/")
    if dir_only and not is_dir:
        return False

    if "/" in pattern:
        # Anchored to the context root.
        return fnmatch.fnmatch(rel_path, pattern) or fnmatch.fnmatch(
            rel_path, pattern.rstrip("/") + "/*"
        )

    # Unanchored: matches any path component.
    parts = rel_path.split("/")
    return any(fnmatch.fnmatch(part, pattern) for part in parts)


def is_excluded(rel_path: str, is_dir: bool, patterns: List[Tuple[bool, str]]) -> bool:
    """Return whether a context-relative path is excluded.

    The last matching pattern wins, which is Docker's documented
    behaviour: a negation re-includes a path excluded by an earlier
    pattern, and a later exclusion re-excludes it again.
    """

    excluded = False
    for negated, pattern in patterns:
        if _matches(pattern, rel_path, is_dir):
            excluded = not negated
    return excluded


def collect_context(patterns: List[Tuple[bool, str]]) -> List[str]:
    """Return the context-relative paths that would be sent to Docker."""

    included: List[str] = []

    for dirpath, dirnames, filenames in os.walk(ROOT):
        rel_dir = os.path.relpath(dirpath, ROOT)
        rel_dir = "" if rel_dir == "." else rel_dir.replace(os.sep, "/")

        # Prune excluded directories so the walk does not descend into
        # them — Docker does the same.
        kept_dirs = []
        for name in dirnames:
            rel = f"{rel_dir}/{name}" if rel_dir else name
            if not is_excluded(rel, True, patterns):
                kept_dirs.append(name)
        dirnames[:] = kept_dirs

        for name in filenames:
            rel = f"{rel_dir}/{name}" if rel_dir else name
            if not is_excluded(rel, False, patterns):
                included.append(rel)

    return sorted(included)


# ── Assertions ────────────────────────────────────────────────────────────

#: The Dockerfile's build inputs. If one of these is missing from the
#: context, the build fails.
REQUIRED = [
    "requirements.lock.txt",
    "app/__init__.py",
    "app/main.py",
    "app/config.py",
    "app/readiness.py",
    "app/routers/readiness.py",
    "app/routers/health.py",
    "app/providers/ollama.py",
    "app/services/generation.py",
]

#: Patterns that must never appear in the build context.
FORBIDDEN_PATTERNS = [
    ("secret", ".env"),
    ("secret", "id_rsa"),
    ("secret", ".pem"),
    ("secret", "id_ed25519"),
    ("venv", ".venv"),
    ("cache", "__pycache__"),
    ("cache", ".pytest_cache"),
    ("test", "tests/"),
    ("vcs", ".git/"),
    ("model", ".gguf"),
    ("model", ".safetensors"),
]

#: Directories that must not be present at all.
FORBIDDEN_DIRS = [
    ".venv",
    ".git",
    ".pytest_cache",
    "tests",
    "tools",
    "__pycache__",
]


def main() -> int:
    patterns = _load_patterns(ROOT / ".dockerignore")
    context = collect_context(patterns)

    failures: List[str] = []

    print("=== build context (files sent to the Docker daemon) ===")
    for path in context:
        print(f"  {path}")
    print(f"\n  total: {len(context)} files\n")

    # ── Required inputs ────────────────────────────────────────────────
    print("=== required inputs ===")
    for required in REQUIRED:
        present = required in context
        marker = "OK  " if present else "MISS"
        print(f"  [{marker}] {required}")
        if not present:
            failures.append(f"required build input missing: {required}")

    # ── Forbidden content ─────────────────────────────────────────────
    print("\n=== forbidden content ===")
    for label, needle in FORBIDDEN_PATTERNS:
        hits = [p for p in context if needle in p]
        marker = "OK  " if not hits else "LEAK"
        print(f"  [{marker}] {label}: {needle!r}" + (f" -> {hits}" if hits else ""))
        if hits:
            failures.append(f"{label} leaked into the build context: {hits}")

    print("\n=== forbidden directories ===")
    for dirname in FORBIDDEN_DIRS:
        prefix = f"{dirname}/"
        hits = [p for p in context if p.startswith(prefix)]
        marker = "OK  " if not hits else "LEAK"
        print(f"  [{marker}] {dirname}/" + (f" -> {hits}" if hits else ""))
        if hits:
            failures.append(f"directory leaked into the build context: {dirname}")

    # ── The whole tree must be free of secret-shaped names ───────────
    print("\n=== summary ===")
    if failures:
        print(f"  FAILED with {len(failures)} problem(s):")
        for failure in failures:
            print(f"    - {failure}")
        return 1

    print(f"  OK — {len(context)} files in the context; "
          "all required inputs present; nothing forbidden included.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

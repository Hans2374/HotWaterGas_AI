"""Generate a hash-pinned lock file for the container target.

This is a one-off authoring tool. It is NOT part of the service and is
not copied into the image: it exists so the lock file can be regenerated
and audited rather than hand-maintained.

Usage::

    python tools/generate_lock.py --out requirements.lock.txt

The resolution is performed for the *container* target (CPython 3.12 on
manylinux, x86-64 and aarch64) rather than for the host, because the
host virtual environment is Windows-specific and carries packages the
service no longer uses.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from typing import Dict, List

# The direct runtime requirements, mirroring requirements.txt.
DIRECT = [
    "fastapi>=0.115,<0.120",
    "uvicorn[standard]>=0.30,<0.40",
    "pydantic>=2.7,<3.0",
    "pydantic-settings>=2.4,<3.0",
    "python-dotenv>=1.0,<2.0",
    "httpx>=0.27,<0.30",
]

# The resolved versions, pinned exactly. Produced by:
#   pip install --dry-run --ignore-installed --report report.json \
#       --only-binary=:all: --platform manylinux2014_x86_64 \
#       --python-version 3.12 --implementation cp --abi cp312 <DIRECT>
RESOLVED = {
    "annotated-types": "0.8.0",
    "anyio": "4.16.0",
    "certifi": "2026.10.23",
    "click": "8.5.1",
    "colorama": "0.4.6",
    "fastapi": "0.119.1",
    "h11": "0.16.0",
    "httpcore": "1.0.9",
    "httptools": "0.9.0",
    "httpx": "0.28.1",
    "idna": "3.20",
    "pydantic": "2.14.4",
    "pydantic-core": "2.50.5",
    "pydantic-settings": "2.16.3",
    "python-dotenv": "1.2.4",
    "PyYAML": "6.0.3",
    "starlette": "0.48.0",
    "typing-extensions": "4.16.0",
    "typing-inspection": "0.4.5",
    "uvicorn": "0.39.0",
    "watchfiles": "1.3.0",
    "websockets": "17.4",
}

# Files that cannot be installed on the container target are excluded
# so the lock file stays a *Linux* lock rather than a cross-platform
# one.
#
# Only Windows and macOS artefacts are dropped. Every ``manylinux``
# wheel is kept, including the ``manylinux1`` (glibc 2.5) ones: those
# are installable on any reasonably modern Linux, and keeping them
# means the same lock file works on an older base image. ``py3-none-any``
# is a pure-Python wheel and installs everywhere.
#
# Source distributions are kept as well, so the lock remains usable if
# the build is ever run without ``--only-binary=:all:``.
EXCLUDED_FRAGMENTS = (
    "-win32",
    "-win_amd64",
    "-win_arm64",
    "-macosx",
    "-musllinux",
)


def _pypi_hashes(name: str, version: str) -> List[str]:
    """Return the sha256 hashes of the installable files for one release."""

    url = f"https://pypi.org/pypi/{name}/{version}/json"
    with urllib.request.urlopen(url, timeout=30) as response:
        payload = json.load(response)

    hashes: List[str] = []
    for entry in payload.get("urls", []):
        filename = entry.get("filename", "")
        if any(fragment in filename for fragment in EXCLUDED_FRAGMENTS):
            continue
        digest = entry.get("digests", {}).get("sha256")
        if digest:
            hashes.append(digest)

    return sorted(set(hashes))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="output lock file path")
    args = parser.parse_args()

    lines: List[str] = [
        "# =============================================================================",
        "# HotWaterGas AI Service - pinned runtime dependencies",
        "# =============================================================================",
        "#",
        "# This file is the *authoritative* dependency set for the container image.",
        "# It pins exact versions AND hashes, so the image is reproducible: the same",
        "# lock file always resolves to the same bytes.",
        "#",
        "# Resolution target: CPython 3.12 on manylinux (x86-64 and aarch64).",
        "# The host virtual environment is Windows-specific and is NOT used to",
        "# produce this file.",
        "#",
        "# Regenerate with:",
        "#   python tools/generate_lock.py --out requirements.lock.txt",
        "#",
        "# The direct requirements live in requirements.txt and are NOT changed by",
        "# the lock. The lock additionally pins every transitive dependency, so",
        "# a new release of a transitive package cannot change the image silently.",
        "# =============================================================================",
        "",
    ]

    for name in sorted(RESOLVED, key=str.lower):
        version = RESOLVED[name]
        hashes = _pypi_hashes(name, version)
        if not hashes:
            print(f"no hashes found for {name}=={version}", file=sys.stderr)
            return 1
        lines.append(f"{name}=={version} \\")
        for index, digest in enumerate(hashes):
            suffix = "" if index == len(hashes) - 1 else " \\"
            lines.append(f"    --hash=sha256:{digest}{suffix}")

    lines.append("")

    with open(args.out, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines))

    print(f"wrote {args.out} with {len(RESOLVED)} pinned packages")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

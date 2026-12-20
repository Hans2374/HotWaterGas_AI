"""Statically validate the Dockerfile against the S0-2 requirements.

This performs **static** checks only: it parses the Dockerfile as text
and asserts the properties the S0-2 brief requires. It does not need a
Docker daemon and it does not build or run anything.

Usage::

    python tools/verify_dockerfile.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parent.parent
DOCKERFILE = ROOT / "Dockerfile"


def _strip_comments(text: str) -> str:
    """Return the Dockerfile with its comment lines removed.

    Docker treats a line whose first non-space character is ``#`` as a
    comment. The prose in this Dockerfile legitimately *mentions*
    ``INTERNAL_SERVICE_TOKEN``, ``ollama`` and ``cuda`` — in order to
    say that none of them is in the image — so a naive substring search
    over the raw file would report those mentions as leaks. The safety
    checks therefore run against the instructions alone.
    """

    return "\n".join(
        line for line in text.splitlines() if not line.strip().startswith("#")
    )


def _read() -> str:
    return DOCKERFILE.read_text(encoding="utf-8")


def _instructions(text: str) -> List[Tuple[str, str]]:
    """Return the ``(verb, argument)`` pairs of the Dockerfile's steps."""

    steps: List[Tuple[str, str]] = []
    continued = ""
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if continued:
            continued += " " + line
            if continued.endswith("\\"):
                continued = continued[:-1].strip()
                continue
            step = continued
            continued = ""
        elif line.endswith("\\"):
            continued = line[:-1].strip()
            continue
        else:
            step = line

        parts = step.split(None, 1)
        steps.append((parts[0].upper(), parts[1] if len(parts) > 1 else ""))

    return steps


def main() -> int:
    text = _read()
    steps = _instructions(text)
    verbs = [verb for verb, _ in steps]

    failures: List[str] = []

    def check(label: str, ok: bool, detail: str = "") -> None:
        print(f"  [{'OK  ' if ok else 'FAIL'}] {label}" + (f" — {detail}" if detail else ""))
        if not ok:
            failures.append(label)

    print("=== structure ===")
    check("at least two FROM instructions", verbs.count("FROM") >= 2, f"{verbs.count('FROM')} found")
    check("a dependency stage exists", "AS deps" in text)
    check("a runtime stage exists", "AS runtime" in text)

    print("\n=== base image ===")
    froms = [arg for verb, arg in steps if verb == "FROM"]
    check("every stage uses python:3.12-slim", all("python:3.12-slim" in f for f in froms))

    print("\n=== port and binding ===")
    check("EXPOSE 8000", re.search(r"^EXPOSE\s+8000\s*$", text, re.M) is not None)
    check("binds 0.0.0.0", "--host" in text and "0.0.0.0" in text)
    check("no other port is exposed", len(re.findall(r"^EXPOSE", text, re.M)) == 1)

    print("\n=== entrypoint ===")
    cmd = next((arg for verb, arg in steps if verb == "CMD"), "")
    # The exec form is a JSON array: ["uvicorn", "app.main:app", ...].
    # The first element is quoted, so strip the quote before comparing.
    first_token = cmd.lstrip("[").strip().lstrip('"')
    check(
        "CMD uses the existing uvicorn entrypoint",
        first_token.startswith("uvicorn"),
        first_token[:40],
    )
    check("CMD targets app.main:app", "app.main:app" in cmd)
    check("CMD is exec-form (no shell wrapper)", cmd.startswith("["))
    check("CMD binds port 8000", "--port" in cmd and "8000" in cmd)

    print("\n=== non-root ===")
    check("a USER instruction is present", "USER" in verbs)
    user = next((arg for verb, arg in steps if verb == "USER"), "")
    check("the runtime user is not root", user not in ("", "root", "0"), user)

    print("\n=== health check ===")
    health = next((arg for verb, arg in steps if verb == "HEALTHCHECK"), "")
    check("a HEALTHCHECK is present", bool(health))
    check("it targets /ready", "/ready" in health)
    check("it does not target /health", not re.search(r"/health\b", health))
    check("it targets localhost:8000", "localhost:8000" in health)
    check("it uses curl", "curl" in health)
    check("it fails on a non-2xx response", "--fail" in health)

    timeout = re.search(r"--timeout=(\d+)", health)
    interval = re.search(r"--interval=(\d+)", health)
    start = re.search(r"--start-period=(\d+)", health)
    retries = re.search(r"--retries=(\d+)", health)

    print("\n=== health-check timing ===")
    # The readiness probe's worst case is the provider's tags timeout
    # (10 s) plus the connect timeout (5 s).
    worst_case = 15
    check("a timeout is set", timeout is not None)
    if timeout:
        value = int(timeout.group(1))
        check(
            f"timeout ({value}s) exceeds the probe worst case ({worst_case}s)",
            value > worst_case,
            f"{value}s vs {worst_case}s",
        )
    check("an interval is set", interval is not None)
    if interval:
        value = int(interval.group(1))
        check("interval is at least 10s", value >= 10, f"{value}s")
    check("a start period is set", start is not None)
    if start:
        value = int(start.group(1))
        check("start period is at least 10s", value >= 10, f"{value}s")
    check("a retry count is set", retries is not None)
    if retries:
        value = int(retries.group(1))
        check("at least 3 retries", value >= 3, f"{value}")

    print("\n=== dependency installation ===")
    run_steps = [arg for verb, arg in steps if verb == "RUN" and "pip install" in arg]
    check("pip install is used", bool(run_steps))
    if run_steps:
        install = run_steps[0]
        check("hashes are required", "--require-hashes" in install)
        check("the lock file is used", "requirements.lock.txt" in install)
        check("only binary wheels are used", "--only-binary" in install)
        check("pip does not cache", "--no-cache-dir" in install)

    check("the lock file is copied into the deps stage",
          re.search(r"^COPY\s+requirements\.lock\.txt", text, re.M) is not None)
    check("the app source is copied", re.search(r"^COPY\s+app\s", text, re.M) is not None)

    # The CMD invokes the `uvicorn` console script. pip writes that
    # script into the interpreter's `bin` directory, which is a
    # *different* path from `site-packages`. Copying only
    # `site-packages` out of the deps stage would leave the entrypoint
    # executable missing and the container would fail to start.
    print("\n=== cross-stage copy completeness ===")
    site_packages_copied = "/usr/local/lib/python3.12/site-packages" in text
    check("site-packages is copied from the deps stage", site_packages_copied)
    check(
        "the bin directory (console scripts) is copied from the deps stage",
        re.search(r"^COPY\s+--from=deps\s+/usr/local/bin", text, re.M) is not None,
        "the `uvicorn` entrypoint lives here",
    )
    check(
        "the CMD executable is provided by the copied bin directory",
        site_packages_copied and "/usr/local/bin" in text,
    )

    print("\n=== layer ordering ===")
    copy_positions = [m.start() for m in re.finditer(r"^COPY ", text, re.M)]
    run_positions = [m.start() for m in re.finditer(r"^RUN ", text, re.M)]
    if len(copy_positions) >= 2 and run_positions:
        first_copy = copy_positions[0]
        first_run = run_positions[0]
        check(
            "the lock file is copied before the dependency install",
            first_copy < first_run,
        )
        check(
            "the app source is copied after the dependency install",
            copy_positions[-1] > first_run,
        )

    print("\n=== safety ===")
    # The safety checks run against the *instructions*, not the prose.
    # The Dockerfile's comments legitimately name Ollama, CUDA and the
    # internal token in order to state that none of them is in the image.
    instructions = _strip_comments(text)
    lowered = instructions.lower()

    for secret_marker in ("internal_service_token=", "--build-arg", "arg ", "env internal"):
        check(
            f"no {secret_marker!r} in the instructions",
            secret_marker not in lowered,
        )
    check("no Ollama installed in the image", "ollama" not in lowered)
    check("no model download in the image", "ollama pull" not in lowered)
    check("no GPU/CUDA runtime", "cuda" not in lowered and "nvidia" not in lowered)
    check(
        "no package manager installs a model server",
        not any(
            marker in lowered
            for marker in ("pip install ollama", "apt-get install ollama")
        ),
    )
    # The only apt package is curl, which the health check needs.
    apt_packages = re.findall(r"apt-get install[^\n]*", instructions)
    check(
        "the only apt package is curl",
        all(
            "curl" in line and "&&" not in line.split("apt-get install")[-1].split("-y")[-1]
            for line in apt_packages
        ),
        "; ".join(apt_packages)[:80],
    )

    print("\n=== summary ===")
    if failures:
        print(f"  FAILED with {len(failures)} problem(s):")
        for failure in failures:
            print(f"    - {failure}")
        return 1

    print("  OK — the Dockerfile satisfies every static requirement.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

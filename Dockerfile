# =============================================================================
# HotWaterGas AI Service - production container image
# =============================================================================
# This image contains the **application tier only**.
#
# It does NOT contain:
#   * the Ollama inference server,
#   * any model weights,
#   * any GPU runtime or CUDA libraries,
#   * any secret, token or credential.
#
# The inference provider is an **external** dependency. In production it is
# GroqCloud, reached over HTTPS through GROQ_BASE_URL with GROQ_API_KEY.
# For local development it may be an Ollama server reached through
# OLLAMA_BASE_URL, which must point at a loopback or private-network
# address. See the README's Docker section.
#
# Build (from the repository root):
#   docker build -t hotwatergas-ai:local HotWaterGas_AI
#
# Run:
#   docker run --rm -p 8000:8000 \
#     -e AI_GENERATION_ENABLED=false \
#     -e INTERNAL_SERVICE_TOKEN=<your-token> \
#     hotwatergas-ai:local
# =============================================================================

# ── Stage 1: dependency resolution ─────────────────────────────────────────
#
# Dependencies are installed in their own stage so the layer is cached
# independently of the application source. Editing a source file
# therefore does not re-download the dependency tree.
#
# The lock file pins exact versions AND sha256 hashes, so the image is
# reproducible: the same lock file always resolves to the same bytes.
FROM python:3.12-slim AS deps

# `--require-hashes` makes pip verify every downloaded artefact against
# the hashes in the lock file and refuse to install anything that does
# not match. `--no-compile` avoids writing .pyc files into the layer.
#
# `uvicorn[standard]` pulls in compiled wheels (httptools, uvloop,
# watchfiles, websockets); a manylinux wheel is selected automatically
# for this base image. `uvloop` is Linux-only, which is exactly the
# target platform here.
#
# The lock file is copied in on its own, before anything else, so that
# this layer is rebuilt only when the lock file itself changes.
COPY requirements.lock.txt ./requirements.lock.txt

RUN python -m pip install \
        --no-cache-dir \
        --disable-pip-version-check \
        --require-hashes \
        --only-binary=:all: \
        --no-compile \
        -r requirements.lock.txt


# ── Stage 2: runtime image ────────────────────────────────────────────────
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# curl is used by the HEALTHCHECK below. python:3.12-slim does not
# include it, and installing a full HTTP client just to run one
# health check would be unnecessary weight. curl is a single small
# binary with no transitive dependency tree.
RUN apt-get update \
    && apt-get install --no-install-recommends -y curl \
    && rm -rf /var/lib/apt/lists/*

# Copy the pre-built dependency tree from the previous stage.
#
# Two paths are copied, and both are needed:
#
#   * `site-packages` — the packages themselves. `pip` installs into
#     `/usr/local/lib/python3.12/site-packages` on this base image, and
#     both stages use the *same* base image, so the paths line up.
#   * `bin` — the console scripts that `pip` generates alongside the
#     packages. This is the `uvicorn` executable the CMD invokes. Copying
#     only `site-packages` would leave the entrypoint missing.
#
# Both stages use the same base image, so the copy is a straight
# overwrite of the interpreter's own package directory with the
# pinned set — the image ends up containing exactly the locked
# dependency set and nothing else.
COPY --from=deps /usr/local/lib/python3.12/site-packages \
     /usr/local/lib/python3.12/site-packages
COPY --from=deps /usr/local/bin \
     /usr/local/bin

# Copy the application source. Only the `app` package is copied:
# the tests, the tooling and the development files are excluded by
# .dockerignore and are not part of the runtime.
COPY app ./app

# ── Non-root execution ────────────────────────────────────────────────────
#
# The service binds an unprivileged port (8000) and needs no write
# access to the filesystem, so it runs as an unprivileged user. The
# UID is fixed rather than name-based so the ownership does not depend
# on the base image's /etc/passwd.
RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin appuser

# Hand ownership of the application directory to the unprivileged user.
# It is not written to at runtime, but a non-root user must at least be
# able to *read* it, and explicit ownership avoids depending on the
# default permissions of the copied files.
RUN chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

# ── Health check ──────────────────────────────────────────────────────────
#
# The check targets the **readiness** endpoint (`GET /ready`), not the
# liveness endpoint (`GET /health`).
#
# The timeout is 20 seconds because the readiness endpoint's worst case
# is bounded by the provider's availability probe. For a hosted provider
# (GroqCloud) that is a short HTTPS round-trip; for a local Ollama server
# it is:
#
#     OLLAMA_TAGS_TIMEOUT_SECONDS (default 10 s)
#   + OLLAMA_CONNECT_TIMEOUT_SECONDS (default 5 s)
#   = 15 s, plus the connection setup and the HTTP round-trip.
#
# A timeout shorter than that would let Docker kill a container that is
# merely waiting on a slow provider, which is the opposite of what a
# health check is for. 20 s leaves headroom without being unbounded.
#
# The interval and the retry count give a container roughly two minutes
# to recover from a transient provider outage before it is marked
# unhealthy, and the start period covers the time the provider may need
# to answer the first probe.
#
# Note: the readiness endpoint returns HTTP 200 when AI generation is
# **disabled** — that is a supported deployment state, not a fault — so
# an AI-disabled container stays healthy.
HEALTHCHECK --interval=30s --timeout=20s --start-period=30s --retries=3 \
    CMD curl --fail --silent --show-error http://localhost:8000/ready || exit 1

# Bind to 0.0.0.0 so the container is reachable through the published
# port. Binding to 127.0.0.1 inside a container would make the service
# unreachable from outside it.
#
# Runtime configuration is supplied entirely through environment
# variables. No configuration file and no secret is baked into the
# image: `INTERNAL_SERVICE_TOKEN` and every other setting must be
# provided at run time.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]

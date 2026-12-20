"""Readiness endpoint.

This router owns the ``GET /ready`` route: the *readiness* counterpart
to ``GET /health``.

The two endpoints answer different questions and must not be confused:

``GET /health`` (**liveness**)
    *"Is the process running?"* It never touches the network and never
    reads the configuration beyond the generation switch. It is
    deliberately cheap and always succeeds while the process is alive.

``GET /ready`` (**readiness**)
    *"Can this service serve an AI generation request right now?"* It
    evaluates the dependencies that a request genuinely needs, under
    the service's current configuration.

The readiness decision lives in :mod:`app.readiness`; this module is
only the HTTP adapter.

Authentication
--------------
The endpoint is **public**, exactly like ``/health``. Readiness is
polled by an orchestrator or a container health check, neither of which
can present the internal service token, and the response carries no
sensitive information. The internal routes remain the only
token-protected ones.

Status codes
------------
``200``
    The service is ready. This covers both "AI enabled and working" and
    "AI disabled intentionally" — the two states in which the service is
    correctly configured and can do its job.
``503``
    The service is not ready: AI is enabled but a required dependency
    is missing or unavailable.
"""

from __future__ import annotations

from fastapi import APIRouter, Request, Response, status
from pydantic import BaseModel

from app.readiness import ReadinessReport, evaluate_readiness


router = APIRouter(tags=["health"])


#: The path this router publishes.
READY_PATH = "/ready"


class ReadinessCheckResponse(BaseModel):
    """The outcome of one readiness check.

    The payload carries a stable check name and a stable outcome code.
    It never carries a configuration value: no base URL, no model id,
    no token, no exception message.
    """

    name: str
    status: str
    code: str


class ReadinessResponse(BaseModel):
    """Stable readiness payload.

    Fields are explicit and fixed so a container health check, a
    dashboard or an operator script can rely on them. Do not add fields
    that could leak configuration values.
    """

    status: str
    ready: bool
    ai_generation_enabled: bool
    checks: list[ReadinessCheckResponse]


def _to_response(report: ReadinessReport) -> ReadinessResponse:
    """Adapt a readiness report to its wire representation."""

    return ReadinessResponse(
        status="ready" if report.ready else "not_ready",
        ready=report.ready,
        ai_generation_enabled=report.ai_generation_enabled,
        checks=[
            ReadinessCheckResponse(
                name=check.name,
                status=check.status,
                code=check.code,
            )
            for check in report.checks
        ],
    )


@router.get(READY_PATH, response_model=ReadinessResponse)
def ready(request: Request, response: Response) -> ReadinessResponse:
    """Return the readiness of the AI generation path.

    The endpoint never triggers inference, never calls Steam, and never
    returns a configuration value. It reads the already-resolved
    ``Settings`` and the objects the lifespan attached to ``app.state``.

    A service with AI **disabled** is reported as ready: that is a
    supported deployment state, and the response says so explicitly
    rather than being silent about it.
    """

    settings = request.app.state.settings
    provider = getattr(request.app.state, "structured_provider", None)
    steam_retriever = getattr(request.app.state, "steam_retriever", None)

    report = evaluate_readiness(
        settings=settings,
        provider=provider,
        steam_retriever=steam_retriever,
    )

    if not report.ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return _to_response(report)


__all__ = [
    "router",
    "READY_PATH",
    "ReadinessCheckResponse",
    "ReadinessResponse",
]

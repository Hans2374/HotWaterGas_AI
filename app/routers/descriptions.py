"""English→Vietnamese description translation endpoint.

This router owns the ``POST /internal/descriptions/generate`` route:
same path, same request schema, same response schema, same status codes
as before.

The endpoint lives on its own path
(``POST /internal/descriptions/generate``) and returns the
translation contract:

* the payload is a *translation*, never a verified fact set,
* the translated description is **always** ``unverified`` - the service
  translates, it does not check,
* the release date, the platform availability and the **Windows-only**
  system requirements are deterministic, and they are reported
  separately from the prose,
* the ``warnings`` collection carries stable codes and severities, so a
  consumer can tell a truncated translation from a short one without
  parsing prose,
* the ``description_source`` block describes what was translated.

The route never logs request bodies, tokens, or generated content.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from typing import Any, Dict

from fastapi import APIRouter, Depends, HTTPException, Request, status

from app.dependencies.auth import require_internal_token
from app.errors import (
    GenerationCancelledError,
    GenerationDisabledError,
    MissingOllamaConfigError,
)
from app.errors_http import (
    _error_payload,
    _error_response,
    register_domain_error_handler,
    register_missing_ollama_handler,
)
from app.schemas.description_fields import ErrorResponse
from app.schemas.description import (
    GenerateDescriptionRequest,
    GenerateDescriptionResponse,
)
from app.services.generation import DescriptionTranslationService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/internal/descriptions", tags=["descriptions"])


#: How often the disconnect watcher checks whether the client is still
#: connected, in seconds.
#:
#: The watcher is the only way the service can learn that the caller
#: went away: the generation itself is a **blocking** call, so the
#: request handler is busy and cannot poll the connection itself.
#:
#: The interval is short enough that a cancellation is noticed while
#: the model is still working, and long enough that the watcher costs
#: almost nothing.
DISCONNECT_POLL_INTERVAL_SECONDS = 0.1


# ── Helpers ───────────────────────────────────────────────────────────────


def _service(request: Request) -> DescriptionTranslationService:
    """Return the application-scoped translation service.

    The lifespan handler attaches the service to ``app.state``. A
    missing service is a 500 so the misconfiguration is visible.
    """

    service = getattr(request.app.state, "translation_service", None)
    if service is None:  # pragma: no cover - defensive
        raise HTTPException(
            status_code=500,
            detail=_error_payload(
                "service_not_initialised",
                "service_not_initialised",
            ),
        )
    return service


# ── Exception handlers ────────────────────────────────────────────────────


def register_handlers_for_descriptions(app: Any) -> None:
    """Register the domain-exception handlers used by the route.

    The application-wide bundle already registers a handler for
    :class:`app.errors.HotWaterGasAIError`; FastAPI keeps the most
    recently registered handler for a given exception class, so
    registering it again here would be redundant. This function exists
    so the router can be mounted on a standalone app in tests
    without depending on the application factory's registration.
    """

    register_domain_error_handler(app)
    register_missing_ollama_handler(app)


# ── Routes ────────────────────────────────────────────────────────────────


#: The canonical path of the translation route.
#:
#: The route used to live under a version-suffixed path. The contract
#: itself was never versioned — the version travelled *inside* the
#: payload, in ``schema_version`` — so the path carried a version it
#: did not need.
CANONICAL_PATH = "/generate"

#: The path the route was published under before the rename.
#:
#: It is kept as a temporary alias so a deployment that has not yet
#: been updated keeps working. The alias is deliberately **excluded**
#: from the OpenAPI document: the published contract must show exactly
#: one route, or a consumer cannot tell which one is canonical.
LEGACY_PATH = "/generate-v3"


@router.post(
    CANONICAL_PATH,
    response_model=GenerateDescriptionResponse,
    status_code=status.HTTP_200_OK,
    responses={
        200: {
            "description": (
                "Translation generated successfully. The 'warnings' "
                "collection is always present and carries stable codes: "
                "'source_truncated' (the Steam description was longer than "
                "the source budget and only the beginning was translated), "
                "'source_block_dropped' (individual blocks did not fit), "
                "'source_insufficient' (the selected English source carried "
                "less material than the target range needs - a statement "
                "about the source, not about the translation), "
                "'translation_below_target' (the translated text is shorter "
                "than the soft target range - a statement about the "
                "translation, not about the source) and "
                "'description_over_ceiling' (the translation exceeded the "
                "hard ceiling and the call failed). The translated "
                "description is always 'unverified': the service "
                "translates, it does not check."
            )
        },
        401: {"model": ErrorResponse, "description": "Missing or invalid internal token."},
        404: {"model": ErrorResponse, "description": "The Steam App ID does not identify a retrievable app."},
        409: {"model": ErrorResponse, "description": "The Steam App ID identifies a different game than the supplied product name."},
        413: {"model": ErrorResponse, "description": "The request or the assembled provider input exceeds the configured size limit."},
        422: {"model": ErrorResponse, "description": "Request payload is invalid."},
        500: {"model": ErrorResponse, "description": "Server-side misconfiguration."},
        502: {"model": ErrorResponse, "description": (
            "Upstream provider is unavailable or rejected the request, or "
            "Steam published no description to translate (the "
            "'steam_no_description' code)."
        )},
        503: {"model": ErrorResponse, "description": "AI generation is disabled or not fully configured."},
        504: {"model": ErrorResponse, "description": "Upstream provider timed out."},
    },
    dependencies=[Depends(require_internal_token)],
)
async def generate_description(
    payload: GenerateDescriptionRequest,
    request: Request,
) -> GenerateDescriptionResponse:
    """Translate the English Steam description into Vietnamese.

    Authentication is performed by the ``require_internal_token``
    dependency declared on the route, so the handler may assume the
    request is authenticated.

    The Steam retrieval is **required** for this path: without an
    App ID there is no English source to translate. A Steam failure is
    reported as an HTTP error rather than as a translation of nothing.

    ── The cancellation ───────────────────────────────────────────────
    The route is **async**, and the generation runs in a worker thread.
    That is what makes a cancellation observable at all: the blocking
    generation would otherwise occupy the event loop, and nothing
    could watch the connection while the model worked.

    A watcher polls ``request.is_disconnected()``. When the caller
    goes away — the .NET client abandoned the request — the watcher
    sets the cancellation event, and the provider aborts the
    generation.

    The handler then raises
    :class:`app.errors.GenerationCancelledError`, which the error
    handler maps to HTTP 499. The response is never a success: a
    cancelled generation produced no description, and a 200 with an
    empty body would be indistinguishable from a real translation.
    """

    settings = getattr(request.app.state, "settings", None)
    if settings is None:  # pragma: no cover - defensive
        raise HTTPException(
            status_code=500,
            detail=_error_payload(
                "service_not_initialised",
                "service_not_initialised",
            ),
        )

    if not settings.ai_generation_enabled:
        raise GenerationDisabledError()
    if settings.llm_provider not in ("ollama", "groq"):
        # The contract currently has two implementations. The check is
        # explicit so the operator gets a controlled 503 instead of a
        # confusing schema error.
        raise MissingOllamaConfigError()

    service = _service(request)

    # The cancellation signal. A plain ``threading.Event`` is used
    # because the provider and the service are synchronous: the event
    # crosses the thread boundary without a loop-specific primitive.
    cancel_event = threading.Event()

    # The watcher is told to stop through a second event, so it never
    # has to be left running after the generation finished.
    stop_event = asyncio.Event()

    watcher = asyncio.create_task(
        _watch_for_disconnect(request, cancel_event, stop_event)
    )

    try:
        # The blocking generation runs in a worker thread, so the event
        # loop stays free to run the watcher.
        return await asyncio.to_thread(
            _call_service, service, payload, cancel_event
        )
    except GenerationCancelledError:
        raise
    finally:
        # The watcher is always stopped, on every path: a successful
        # generation must not leave a background task polling the
        # connection.
        stop_event.set()
        watcher.cancel()
        try:
            await watcher
        except asyncio.CancelledError:
            # The watcher was cancelled on purpose. The cancellation is
            # only swallowed when it belongs to the watcher itself: a
            # cancellation of *this* request must still propagate.
            current = asyncio.current_task()
            if current is not None and current.cancelling():
                raise
        except Exception:  # noqa: BLE001
            # The watcher failed on its own. Both cases are irrelevant
            # here: the generation's own outcome is the one that
            # matters, and it is reported by the return or by the
            # exception it raised.
            pass


def _call_service(
    service: DescriptionTranslationService,
    payload: GenerateDescriptionRequest,
    cancel_event: threading.Event,
) -> GenerateDescriptionResponse:
    """Run the generation, passing the cancellation signal if it accepts it.

    The ``cancel_event`` is an **optional** part of the service
    contract: it was widened, never narrowed, so a service that
    predates it — or a test double written against the older
    signature — is still a valid implementation.

    Such a service cannot abort the upstream generation, but it must
    not fail with a ``TypeError`` either. The event is therefore passed
    only when the callable actually accepts it.
    """

    import inspect

    kwargs: Dict[str, Any] = {}
    try:
        parameters = inspect.signature(service.generate).parameters
        accepts_event = "cancel_event" in parameters or any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        )
    except (TypeError, ValueError):  # pragma: no cover - defensive
        accepts_event = False

    if accepts_event:
        kwargs["cancel_event"] = cancel_event

    return service.generate(payload, **kwargs)


async def _watch_for_disconnect(
    request: Request,
    cancel_event: threading.Event,
    stop_event: asyncio.Event,
) -> None:
    """Set the cancellation event when the client disconnects.

    The watcher reads the ASGI receive channel directly.

    It deliberately does **not** use
    ``request.is_disconnected()``. That helper consumes the receive
    channel through a cancelled ``anyio`` scope, and the cancellation
    it installs is indistinguishable from a cancellation of the
    watcher itself: the watcher survives the cancellation and keeps
    polling, and the handler then waits for a watcher that never
    stops. Reading the channel directly keeps the two concerns apart —
    the watcher is the only reader, and cancelling it really cancels
    it.

    The watcher stops when the request finishes. It is cancelled by the
    handler once the generation completes, so it never outlives the
    request it watches.
    """

    while not stop_event.is_set():
        try:
            message = await request.receive()
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            # A watcher that cannot read the connection state must not
            # fail the request. It simply stops watching.
            return

        if not isinstance(message, dict):
            return

        if message.get("type") == "http.disconnect":
            logger.warning("client_disconnected generation_cancelled")
            cancel_event.set()
            return

        # Any other message (a body chunk, for instance) is not a
        # disconnect. The watcher yields briefly so it cannot spin on a
        # channel that keeps producing messages.
        await asyncio.sleep(DISCONNECT_POLL_INTERVAL_SECONDS)


@router.post(
    LEGACY_PATH,
    response_model=GenerateDescriptionResponse,
    status_code=status.HTTP_200_OK,
    include_in_schema=False,
    dependencies=[Depends(require_internal_token)],
)
async def generate_description_legacy(
    payload: GenerateDescriptionRequest,
    request: Request,
) -> GenerateDescriptionResponse:
    """Deprecated alias for :func:`generate_description`.

    The path is the one the route was published under before the
    rename. It is a thin delegation: the same handler serves both
    paths, so the request schema, the response schema and the status
    codes are identical.

    It is excluded from the OpenAPI document, so the published contract
    advertises only the canonical path.
    """

    return await generate_description(payload, request)


__all__ = [
    "router",
    "register_handlers_for_descriptions",
    "CANONICAL_PATH",
    "LEGACY_PATH",
    "GenerateDescriptionRequest",
    "GenerateDescriptionResponse",
]

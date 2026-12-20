"""Readiness evaluation for the HotWaterGas AI service.

This module owns the **decision** — is this service able to accept AI
generation requests right now? — and keeps the decision separate from
the HTTP surface. The router in :mod:`app.routers.readiness` is a thin
adapter over :func:`evaluate_readiness`.

Why a readiness endpoint at all
--------------------------------
``GET /health`` is a **liveness** check: it proves the process is
running. It says nothing about whether the service can actually do its
job. A container that starts with AI enabled but no provider, no model
and no internal token is *alive* and *useless*, and the platform health
check would happily report it as healthy.

The readiness endpoint closes that gap. It answers one question:
*"can this service serve a generation request at this moment?"*

The three states
---------------
The endpoint distinguishes three states, and the distinction is
deliberate:

1. **AI disabled intentionally** → **ready**. The service is healthy and
   is *correctly configured* to do nothing. This is a supported
   deployment state (a hosted deployment with the AI feature switched
   off), and reporting it as "not ready" would be wrong twice over: it
   would misdescribe a healthy service, and it would make an
   orchestrator treat a correctly-configured container as broken. The
   endpoint therefore returns HTTP 200 and says so explicitly.

2. **AI enabled, dependencies available** → **ready**.

3. **AI enabled, a required dependency is missing or unavailable**
   → **not ready**. The service would accept the request and then fail
   it, so it must not be advertised as ready.

What is checked
---------------
Only the dependencies that are genuinely required for the service to
accept requests **under its current configuration**:

* the internal service token — without it every ``/internal/*`` route
  fails closed, so no request can be served at all;
* the provider configuration — without it the generation route answers
  ``provider_not_configured``;
* the Steam retrieval configuration — the translation path has no
  English source without it, so generation cannot succeed;
* the provider's availability — the existing, cached ``/api/tags``
  preflight, which is the same mechanism the generation path itself
  uses to detect a missing model.

What is never checked
---------------------
* **No inference.** The check never calls the model.
* **No Steam call.** Steam's availability is a runtime concern of an
  individual request, not a startup condition, and probing it would
  mean an outbound call on every health check. Only its *configuration*
  is verified.
* **No secrets, no URLs, no configuration values.** The report carries
  stable codes and booleans only. The internal token, the provider
  base URL, the model id and every other configuration value stay out
  of the response.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, List, Optional

from app.config import Settings
from app.errors import (
    ProviderError,
    ProviderModelNotFoundError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)


logger = logging.getLogger(__name__)


# ── Check names ───────────────────────────────────────────────────────────
#
# Stable identifiers. A consumer branches on these, never on prose.

CHECK_AI_GENERATION = "ai_generation"
CHECK_INTERNAL_TOKEN = "internal_token"
CHECK_PROVIDER_CONFIGURATION = "provider_configuration"
CHECK_STEAM_CONFIGURATION = "steam_retrieval_configuration"
CHECK_PROVIDER_AVAILABILITY = "provider_availability"


# ── Check codes ───────────────────────────────────────────────────────────
#
# Stable outcome codes. Each one names a *state*, never a value.

CODE_OK = "ok"
CODE_AI_DISABLED = "ai_disabled"
CODE_INTERNAL_TOKEN_NOT_CONFIGURED = "internal_token_not_configured"
CODE_PROVIDER_NOT_CONFIGURED = "provider_not_configured"
CODE_STEAM_NOT_CONFIGURED = "steam_retrieval_not_configured"
CODE_PROVIDER_AVAILABLE = "provider_available"
CODE_PROVIDER_UNAVAILABLE = "provider_unavailable"
CODE_PROVIDER_MODEL_NOT_FOUND = "provider_model_not_found"
CODE_PROVIDER_TIMEOUT = "provider_timeout"
CODE_PROVIDER_PROBE_UNAVAILABLE = "provider_probe_unavailable"


# ── Statuses ──────────────────────────────────────────────────────────────

STATUS_OK = "ok"
STATUS_FAILED = "failed"
STATUS_DISABLED = "disabled"
STATUS_SKIPPED = "skipped"


@dataclass(frozen=True)
class ReadinessCheck:
    """One readiness check and its outcome."""

    name: str
    status: str
    code: str

    @property
    def failed(self) -> bool:
        """Whether this check counts against readiness."""
        return self.status == STATUS_FAILED


@dataclass(frozen=True)
class ReadinessReport:
    """The evaluated readiness of the service.

    ``ready`` is the single decision. ``checks`` explains it, in a form
    that carries no configuration values.
    """

    ready: bool
    ai_generation_enabled: bool
    checks: List[ReadinessCheck]


def evaluate_readiness(
    *,
    settings: Settings,
    provider: Optional[Any],
    steam_retriever: Optional[Any],
) -> ReadinessReport:
    """Evaluate whether the service can serve AI generation requests.

    ``provider`` and ``steam_retriever`` are the objects the lifespan
    attached to ``app.state``. Either may be ``None``: that is a
    legitimate state, and it is reported as a failed check rather than
    raising.
    """

    # ── State 1: AI disabled intentionally ───────────────────────────
    #
    # The service is healthy and is *correctly configured* to do
    # nothing. Nothing below this point is evaluated: the provider is
    # not contacted, not even to check that it exists.
    if not settings.ai_generation_enabled:
        logger.info("readiness ai_generation=disabled")
        return ReadinessReport(
            ready=True,
            ai_generation_enabled=False,
            checks=[
                ReadinessCheck(
                    name=CHECK_AI_GENERATION,
                    status=STATUS_DISABLED,
                    code=CODE_AI_DISABLED,
                )
            ],
        )

    checks: List[ReadinessCheck] = [
        ReadinessCheck(
            name=CHECK_AI_GENERATION,
            status=STATUS_OK,
            code=CODE_OK,
        )
    ]

    # ── The internal service token ───────────────────────────────────
    #
    # Every ``/internal/*`` route fails closed when the server-side token
    # is empty, so a missing token means the service cannot serve any
    # request at all. The token's *value* is never inspected beyond
    # "is it set".
    if settings.internal_service_token:
        checks.append(
            ReadinessCheck(
                name=CHECK_INTERNAL_TOKEN,
                status=STATUS_OK,
                code=CODE_OK,
            )
        )
    else:
        checks.append(
            ReadinessCheck(
                name=CHECK_INTERNAL_TOKEN,
                status=STATUS_FAILED,
                code=CODE_INTERNAL_TOKEN_NOT_CONFIGURED,
            )
        )

    # ── The provider configuration ───────────────────────────────────
    #
    # Two independent ways the provider can be unconfigured: the
    # selected provider has no implementation, or the provider factory
    # refused to build one because its credential, base URL or model id
    # is empty. Both produce the same public code on the generation
    # route.
    #
    # The check is provider-neutral: it asks whether a provider object was
    # built for the SELECTED backend, not whether that backend is Ollama.
    # Requiring Ollama here would report a correctly configured Groq
    # deployment as broken.
    provider_usable = settings.llm_provider in ("ollama", "groq") and provider is not None
    if provider_usable:
        checks.append(
            ReadinessCheck(
                name=CHECK_PROVIDER_CONFIGURATION,
                status=STATUS_OK,
                code=CODE_OK,
            )
        )
    else:
        checks.append(
            ReadinessCheck(
                name=CHECK_PROVIDER_CONFIGURATION,
                status=STATUS_FAILED,
                code=CODE_PROVIDER_NOT_CONFIGURED,
            )
        )

    # ── The Steam retrieval configuration ────────────────────────────
    #
    # The translation path has no English source without Steam, so a
    # service with AI enabled but Steam disabled can never complete a
    # generation. The *availability* of Steam is deliberately not
    # checked — that is a per-request concern, and probing it would
    # mean an outbound call on every health check.
    steam_usable = settings.steam_retrieval_enabled and steam_retriever is not None
    if steam_usable:
        checks.append(
            ReadinessCheck(
                name=CHECK_STEAM_CONFIGURATION,
                status=STATUS_OK,
                code=CODE_OK,
            )
        )
    else:
        checks.append(
            ReadinessCheck(
                name=CHECK_STEAM_CONFIGURATION,
                status=STATUS_FAILED,
                code=CODE_STEAM_NOT_CONFIGURED,
            )
        )

    # ── The provider's availability ──────────────────────────────────
    #
    # This reuses the provider's own cached ``/api/tags`` preflight —
    # the same mechanism the generation path uses to detect a missing
    # model. It performs no inference and calls nothing but the
    # provider.
    if provider_usable:
        availability = _check_provider_availability(provider)
        checks.append(availability)
    else:
        # The provider is already reported as unconfigured above; a
        # second failure for the same root cause adds noise, not
        # information.
        checks.append(
            ReadinessCheck(
                name=CHECK_PROVIDER_AVAILABILITY,
                status=STATUS_SKIPPED,
                code=CODE_PROVIDER_NOT_CONFIGURED,
            )
        )

    ready = not any(check.failed for check in checks)

    if not ready:
        # The codes are safe to log: they name states, never values.
        logger.warning(
            "readiness not_ready checks=%s",
            ",".join(
                f"{check.name}:{check.code}" for check in checks if check.failed
            ),
        )

    return ReadinessReport(
        ready=ready,
        ai_generation_enabled=True,
        checks=checks,
    )


def _check_provider_availability(provider: Any) -> ReadinessCheck:
    """Probe the provider's availability without generating anything.

    The probe is the provider's own preflight: it lists the models the
    provider reports and checks that the configured model is among
    them. The result is cached by the provider, so repeated readiness
    checks do not multiply the round-trips.

    The provider protocol does not require a preflight method, so the
    call is made defensively: a provider that does not expose one is
    reported as *skipped* rather than as a failure, because the
    provider itself is configured and built.
    """

    probe = getattr(provider, "ensure_model_available", None)
    if not callable(probe):
        return ReadinessCheck(
            name=CHECK_PROVIDER_AVAILABILITY,
            status=STATUS_SKIPPED,
            code=CODE_PROVIDER_PROBE_UNAVAILABLE,
        )

    try:
        probe()
    except ProviderModelNotFoundError:
        return ReadinessCheck(
            name=CHECK_PROVIDER_AVAILABILITY,
            status=STATUS_FAILED,
            code=CODE_PROVIDER_MODEL_NOT_FOUND,
        )
    except ProviderTimeoutError:
        return ReadinessCheck(
            name=CHECK_PROVIDER_AVAILABILITY,
            status=STATUS_FAILED,
            code=CODE_PROVIDER_TIMEOUT,
        )
    except ProviderUnavailableError:
        return ReadinessCheck(
            name=CHECK_PROVIDER_AVAILABILITY,
            status=STATUS_FAILED,
            code=CODE_PROVIDER_UNAVAILABLE,
        )
    except ProviderError:
        # Any other provider failure is an availability problem as far
        # as readiness is concerned.
        return ReadinessCheck(
            name=CHECK_PROVIDER_AVAILABILITY,
            status=STATUS_FAILED,
            code=CODE_PROVIDER_UNAVAILABLE,
        )
    except Exception:  # noqa: BLE001
        # A readiness check must never propagate an unexpected error
        # into the response: the caller would see a stack-trace-shaped
        # 500 instead of a readiness verdict. The provider's own error
        # has already been logged by the provider.
        return ReadinessCheck(
            name=CHECK_PROVIDER_AVAILABILITY,
            status=STATUS_FAILED,
            code=CODE_PROVIDER_UNAVAILABLE,
        )

    return ReadinessCheck(
        name=CHECK_PROVIDER_AVAILABILITY,
        status=STATUS_OK,
        code=CODE_PROVIDER_AVAILABLE,
    )


__all__ = [
    "CHECK_AI_GENERATION",
    "CHECK_INTERNAL_TOKEN",
    "CHECK_PROVIDER_AVAILABILITY",
    "CHECK_PROVIDER_CONFIGURATION",
    "CHECK_STEAM_CONFIGURATION",
    "CODE_AI_DISABLED",
    "CODE_INTERNAL_TOKEN_NOT_CONFIGURED",
    "CODE_OK",
    "CODE_PROVIDER_AVAILABLE",
    "CODE_PROVIDER_MODEL_NOT_FOUND",
    "CODE_PROVIDER_NOT_CONFIGURED",
    "CODE_PROVIDER_PROBE_UNAVAILABLE",
    "CODE_PROVIDER_TIMEOUT",
    "CODE_PROVIDER_UNAVAILABLE",
    "CODE_STEAM_NOT_CONFIGURED",
    "STATUS_DISABLED",
    "STATUS_FAILED",
    "STATUS_OK",
    "STATUS_SKIPPED",
    "ReadinessCheck",
    "ReadinessReport",
    "evaluate_readiness",
]

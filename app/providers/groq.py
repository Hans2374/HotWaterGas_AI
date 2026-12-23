"""GroqCloud provider for structured generation.

GroqCloud serves an OpenAI-compatible Chat Completions API, so this adapter
is a thin, deterministic HTTP wrapper over two endpoints:

* ``POST /chat/completions`` - the generation call.
* ``GET /models`` - the model-availability probe.

This module is the only place that knows the Groq HTTP API exists. The
service and route layers depend on the abstract
:class:`app.providers.base.StructuredProvider` contract instead, exactly as
they do for the Ollama adapter.

Design notes
------------
* **No paid fallback.** The provider never falls back to another backend.
  If Groq is unavailable the call fails with a controlled domain error. In
  particular it never constructs an Ollama provider.
* **Structured output.** The JSON Schema is enforced by the provider: the
  request uses Strict Structured Outputs (``response_format`` of type
  ``json_schema`` with ``strict: true``) over a schema converted to Groq's
  strict dialect. The application's Pydantic models remain the final gate,
  because a strict schema guarantees the shape of a document, never the
  truth of its contents.
* **Non-streaming.** The request is made with ``stream: false``. Strict
  structured outputs are what make the answer reliable, and a cancellation
  is still observed before the request and after the response - the abort
  granularity the transport allows. See :meth:`GroqProvider.generate_structured`.
* **Bounded concurrency.** A process-wide bounded semaphore caps the number
  of simultaneous upstream calls. It is a ``threading`` primitive because
  generation runs in a worker thread (``asyncio.to_thread``), not on the
  event loop.
* **No leakage.** The API key, the request body, the prompts, the generated
  description and the raw upstream error body are never logged or returned.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any, Dict, List, Optional

import httpx

from app.config import (
    DEFAULT_GROQ_MAX_TOKENS,
    DEFAULT_GROQ_MODELS_TIMEOUT_SECONDS,
    Settings,
)
from app.errors import (
    GenerationCancelledError,
    InvalidProviderOutputError,
    MissingGroqConfigError,
    ProviderAuthError,
    ProviderModelNotFoundError,
    ProviderRateLimitError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from app.providers.base import StructuredProvider
from app.providers.groq_schema import to_strict_json_schema

logger = logging.getLogger(__name__)


#: The Chat Completions endpoint, relative to the configured base URL.
CHAT_PATH = "/chat/completions"

#: The model-listing endpoint, relative to the configured base URL.
MODELS_PATH = "/models"

#: The default API root. Overridable through ``GROQ_BASE_URL`` so a test or a
#: proxy can redirect it; the value never carries a credential.
DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"

#: Finish reasons the provider can report for a completed call.
#:
#: ``stop`` is a natural finish and ``length`` means the generation budget
#: cut the answer short - the service rejects that one. Anything else is
#: logged, because an unrecognised reason is the only signal that the
#: provider changed its vocabulary.
_KNOWN_FINISH_REASONS = frozenset({"stop", "length", "content_filter", "tool_calls", "function_call"})

#: Total attempts for one generation request: the initial call plus at most
#: one retry. Deliberately not configurable - a retry storm is worse than a
#: failure, and the caller already sees a retryable HTTP status.
_MAX_ATTEMPTS = 2

#: Delay between attempts. Short and fixed: long enough to let a transient
#: blip clear, short enough that the caller's own timeout still dominates.
_RETRY_BACKOFF_SECONDS = 0.5

#: HTTP statuses that indicate a transient condition. 408 and 429 are the
#: client-visible "try again" answers, and every 5xx is the provider failing
#: to serve - the whole range, not a hand-picked subset, because the mapping
#: treats them all alike. Every other status is permanent for this request
#: (400 malformed, 401/403 credential, 404 model) and is never retried.
def _is_retryable_status(status_code: int) -> bool:
    """Whether a status is worth one more attempt."""

    return status_code in (408, 429) or 500 <= status_code <= 599

#: Longest provider-controlled string kept for a diagnostic. Error codes and
#: request ids are short; anything longer is a payload, not an identifier.
_DIAGNOSTIC_MAX_CHARS = 64

#: Stand-in for a diagnostic that was absent, empty, or entirely unsafe. It
#: is used for every such case so a missing value never renders as "None".
_DIAGNOSTIC_MISSING = "none"


def _diagnostic_value(value: Any) -> str:
    """Reduce a provider-controlled value to a short, log-safe token.

    Error metadata arrives from outside the process, so it is never
    interpolated verbatim: newlines could forge extra log records, and a
    long string could flood them. Control characters are replaced, the
    result is bounded, and anything that is not printable ASCII after that
    is dropped rather than escaped.
    """

    if value is None or isinstance(value, (dict, list, tuple, set)):
        return _DIAGNOSTIC_MISSING
    text = " ".join(str(value).split())
    text = "".join(ch if 32 <= ord(ch) < 127 else "_" for ch in text)
    text = text[:_DIAGNOSTIC_MAX_CHARS]
    return text or _DIAGNOSTIC_MISSING

#: The name Groq records for the strict schema. It is an identifier only.
RESPONSE_SCHEMA_NAME = "description_translation"


def build_response_format(json_schema: Dict[str, Any]) -> Dict[str, Any]:
    """Return the Strict Structured Outputs ``response_format`` object.

    The schema is converted to Groq's strict dialect first (see
    :mod:`app.providers.groq_schema`): the application's own schema is not
    valid there, and it is left untouched. ``strict`` is what makes the
    provider enforce the shape, so the returned document is a guarantee
    about structure - never about content.
    """

    return {
        "type": "json_schema",
        "json_schema": {
            "name": RESPONSE_SCHEMA_NAME,
            "strict": True,
            "schema": to_strict_json_schema(json_schema),
        },
    }


class ProviderRateLimitExceededByCapacity(ProviderRateLimitError):
    """The process-wide concurrency limit refused this request.

    It subclasses :class:`ProviderRateLimitError` on purpose: the public
    contract is unchanged (HTTP 429, ``rate_limited``), so the .NET client
    keeps treating it as a retryable rate limit without any change. The
    subclass exists only so the log can distinguish *our own* capacity
    limit from GroqCloud's throttling.
    """


class GroqProvider:
    """A thin, deterministic wrapper around the GroqCloud HTTP API."""

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_BASE_URL,
        api_key: str,
        model_id: str,
        request_timeout_seconds: int,
        connect_timeout_seconds: int = 5,
        models_timeout_seconds: int = DEFAULT_GROQ_MODELS_TIMEOUT_SECONDS,
        max_tokens: int = DEFAULT_GROQ_MAX_TOKENS,
        temperature: float = 0.2,
        max_concurrency: int = 2,
        client: Optional[httpx.Client] = None,
        semaphore: Optional[threading.BoundedSemaphore] = None,
    ) -> None:
        if not api_key:
            raise MissingGroqConfigError("Groq API key is not configured.")
        if not model_id:
            raise MissingGroqConfigError("Groq model id is not configured.")
        if request_timeout_seconds < 1:
            raise ValueError("request_timeout_seconds must be at least 1")
        if connect_timeout_seconds < 1:
            raise ValueError("connect_timeout_seconds must be at least 1")
        if models_timeout_seconds < 1:
            raise ValueError("models_timeout_seconds must be at least 1")
        if max_concurrency < 1:
            raise ValueError("max_concurrency must be at least 1")

        self._base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")
        self._api_key = api_key
        self._model_id = model_id
        self._request_timeout = httpx.Timeout(
            request_timeout_seconds,
            connect=connect_timeout_seconds,
        )
        # The readiness probe gets its own, much shorter budget: it lists
        # models rather than generating, and it must finish inside the
        # container healthcheck timeout. The generation timeout above is
        # untouched by it.
        self._models_timeout = httpx.Timeout(
            models_timeout_seconds,
            connect=min(connect_timeout_seconds, models_timeout_seconds),
        )
        self._max_tokens = max(1, int(max_tokens))
        self._temperature = float(temperature)

        # The concurrency permit. A bounded semaphore is used so an
        # accidental extra release is an error rather than a silent
        # widening of the limit. ``threading`` (not ``asyncio``) because
        # the call happens in a worker thread.
        self._semaphore = (
            semaphore
            if semaphore is not None
            else threading.BoundedSemaphore(max_concurrency)
        )

        self._client = client if client is not None else httpx.Client(
            timeout=self._request_timeout,
            follow_redirects=False,
        )
        self._owns_client = client is None

        # The model-availability probe is cached: listing models on every
        # request would double the round-trips for no benefit.
        self._known_models: Optional[set[str]] = None

        # The finish reason of the most recent call. Recorded on the
        # provider rather than returned so the ``StructuredProvider``
        # contract is unchanged.
        self._last_finish_reason: Optional[str] = None

    # ── Public API ─────────────────────────────────────────────────────

    @property
    def model_id(self) -> str:
        """The configured model id. Exposed for response metadata only."""
        return self._model_id

    @property
    def base_url(self) -> str:
        """The configured base URL. Never includes credentials."""
        return self._base_url

    @property
    def last_finish_reason(self) -> Optional[str]:
        """The finish reason reported by the most recent call.

        Groq reports ``"stop"`` for a natural finish and ``"length"`` when
        the generation budget cut the answer short. The value is copied
        verbatim and never invented: a response without the field yields
        ``None``.
        """
        return self._last_finish_reason

    @property
    def max_tokens(self) -> int:
        """The configured generation budget for a single call."""
        return self._max_tokens

    def _headers(self) -> Dict[str, str]:
        """The request headers.

        The bearer token is placed here and nowhere else. It is never
        logged, never stored on the client's base URL, and never included
        in an error message.
        """
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

    def available_models(self) -> List[str]:
        """Return the model ids the GroqCloud account can use.

        The result is cached after the first successful call. Raises a
        domain error when the service cannot be reached.
        """

        if self._known_models is not None:
            return sorted(self._known_models)

        try:
            response = self._client.get(
                f"{self._base_url}{MODELS_PATH}",
                headers=self._headers(),
                timeout=self._models_timeout,
            )
        except httpx.TimeoutException as exc:
            logger.warning("groq_models_timeout")
            raise ProviderTimeoutError(
                "The GroqCloud API did not respond in time."
            ) from exc
        except httpx.HTTPError as exc:
            logger.warning("groq_models_unavailable error_type=%s", type(exc).__name__)
            raise ProviderUnavailableError(
                "The GroqCloud API is currently unavailable."
            ) from exc

        if response.status_code in (401, 403):
            logger.warning("groq_models_unauthorized status=%s", response.status_code)
            raise ProviderAuthError(
                "The GroqCloud API rejected the configured credential."
            )

        if response.status_code != 200:
            # The body is deliberately not read: it can echo the key or the
            # request. Only the status is recorded.
            logger.warning("groq_models_http_error status=%s", response.status_code)
            raise ProviderUnavailableError(
                "The GroqCloud API is currently unavailable."
            )

        try:
            payload = response.json()
        except (ValueError, json.JSONDecodeError) as exc:
            logger.warning("groq_models_invalid_json")
            raise ProviderUnavailableError(
                "The GroqCloud API returned an unreadable response."
            ) from exc

        models = self._parse_models(payload)
        self._known_models = set(models)
        return sorted(self._known_models)

    def is_model_available(self) -> bool:
        """Return ``True`` when the configured model is offered."""
        return self._model_id in set(self.available_models())

    def ensure_model_available(self) -> None:
        """Raise when the configured model is not offered.

        Cheap, because :meth:`available_models` is cached. This is the
        probe the readiness endpoint calls.
        """

        if self.is_model_available():
            return
        logger.warning("groq_model_not_found model_id=%s", self._model_id)
        raise ProviderModelNotFoundError(
            "The configured model is not available on the GroqCloud account."
        )

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_schema: Dict[str, Any],
        cancel_event: Optional[threading.Event] = None,
    ) -> Dict[str, Any]:
        """Call GroqCloud and return the parsed structured payload.

        Raises an :class:`app.errors.ProviderError` subclass on failure.

        The request is **non-streaming** and the response format is a strict
        JSON Schema, so the provider enforces the shape of the answer. The
        trade-off is cancellation granularity: with no incremental events,
        the cancellation can only be observed before the request and after
        the response arrives, not while the model is generating. That is
        exactly what the ``StructuredProvider`` contract allows - a provider
        that cannot abort the upstream work is not wrong, it just cannot do
        more than the transport permits.
        """

        # A cancellation that arrived before the request must not start a
        # generation at all.
        self._raise_if_cancelled(cancel_event)

        # ── The concurrency permit ───────────────────────────────────
        # Acquired without blocking so the event loop and the calling
        # thread are never parked: an excess request is refused at once
        # with the existing rate-limit semantics rather than queued.
        if not self._semaphore.acquire(blocking=False):
            logger.warning("groq_concurrency_limit_reached")
            raise ProviderRateLimitExceededByCapacity()

        try:
            return self._generate_with_permit(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                json_schema=json_schema,
                cancel_event=cancel_event,
            )
        finally:
            # Always released, on success, failure and cancellation.
            self._semaphore.release()

    def _generate_with_permit(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_schema: Dict[str, Any],
        cancel_event: Optional[threading.Event],
    ) -> Dict[str, Any]:
        """Issue the request while holding the concurrency permit."""

        payload: Dict[str, Any] = {
            "model": self._model_id,
            "stream": False,
            "response_format": build_response_format(json_schema),
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
            "messages": [
                # The schema is enforced by ``response_format``, so it is
                # no longer restated in the prompt: one copy is the
                # authority, and a second could disagree with it.
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }

        try:
            response = self._post_with_retries(payload, cancel_event)
            envelope = self._read_envelope(response)

        except GenerationCancelledError:
            raise
        except ProviderRateLimitExceededByCapacity:
            raise
        except (
            ProviderAuthError,
            ProviderModelNotFoundError,
            ProviderRateLimitError,
            ProviderUnavailableError,
        ):
            raise
        except httpx.TimeoutException as exc:
            logger.warning("groq_request_timeout")
            raise ProviderTimeoutError(
                "The GroqCloud API did not respond in time."
            ) from exc
        except httpx.HTTPError as exc:
            logger.warning("groq_request_failed error_type=%s", type(exc).__name__)
            raise ProviderUnavailableError(
                "The GroqCloud API is currently unavailable."
            ) from exc

        # A cancellation that landed while the request was in flight is
        # still a cancellation: the result must not be handed back.
        self._raise_if_cancelled(cancel_event)

        finish_reason = envelope["finish_reason"]
        # Recorded before parsing, so it survives an unusable payload. That
        # is exactly the case it matters in: ``length`` distinguishes a
        # truncated answer from a malformed one.
        self._last_finish_reason = finish_reason

        if finish_reason is not None and finish_reason not in _KNOWN_FINISH_REASONS:
            logger.warning(
                "groq_unexpected_finish_reason finish_reason=%s",
                _diagnostic_value(finish_reason),
            )

        return self._extract_payload(envelope["content"])

    def _post_with_retries(
        self,
        payload: Dict[str, Any],
        cancel_event: Optional[threading.Event],
    ) -> httpx.Response:
        """POST the completion, retrying only genuinely transient failures.

        The policy is deliberately narrow and bounded: at most
        :data:`_MAX_ATTEMPTS` attempts, with a short fixed backoff between
        them. Retry eligibility is decided from the *underlying* cause - the
        status code or the transport exception - never from the domain
        exception that wraps it. ``ProviderUnavailableError`` in particular
        covers both a retryable 503 and a permanent 400, so retrying it
        indiscriminately would replay requests that can never succeed.

        Cancellation is checked before the first attempt and again before
        each retry: a cancelled generation must stop promptly rather than
        finish its retries first. The concurrency permit is *not* touched
        here - it is held for the whole call by the caller, so a retry never
        acquires a second one.
        """

        last_transport_error: Optional[BaseException] = None

        for attempt in range(1, _MAX_ATTEMPTS + 1):
            self._raise_if_cancelled(cancel_event)

            try:
                response = self._client.post(
                    f"{self._base_url}{CHAT_PATH}",
                    json=payload,
                    headers=self._headers(),
                    timeout=self._request_timeout,
                )
            except httpx.HTTPError as exc:
                # A transport failure is transient by nature: the request
                # may simply not have reached the provider.
                last_transport_error = exc
                if attempt < _MAX_ATTEMPTS:
                    logger.warning(
                        "groq_request_retry attempt=%s error_type=%s",
                        attempt,
                        type(exc).__name__,
                    )
                    self._backoff(cancel_event)
                    continue
                raise

            if _is_retryable_status(response.status_code) and attempt < _MAX_ATTEMPTS:
                logger.warning(
                    "groq_response_retry attempt=%s status=%s",
                    attempt,
                    response.status_code,
                )
                self._backoff(cancel_event)
                continue

            # Either a success, or a non-retryable status, or the last
            # attempt: the existing mapping decides what happens next.
            self._raise_for_status(response)
            return response

        # Unreachable in practice: the loop either returns or raises.
        raise ProviderUnavailableError(  # pragma: no cover - defensive
            "The GroqCloud API is currently unavailable."
        ) from last_transport_error

    @staticmethod
    def _backoff(cancel_event: Optional[threading.Event]) -> None:
        """Wait the fixed retry delay, unless a cancellation is pending.

        The wait is short and fixed so it is deterministic under test: the
        tests patch :func:`time.sleep` and assert on the calls rather than
        waiting in real time. Cancellation is re-checked by the caller at
        the top of the next attempt, so a signal that arrives during the
        wait still stops the retry.
        """

        if cancel_event is not None and cancel_event.is_set():
            return
        time.sleep(_RETRY_BACKOFF_SECONDS)

    def _raise_for_status(self, response: httpx.Response) -> None:
        """Map an error status onto the existing domain hierarchy."""

        if response.status_code in (401, 403):
            logger.warning("groq_unauthorized status=%s", response.status_code)
            raise ProviderAuthError(
                "The GroqCloud API rejected the configured credential."
            )

        if response.status_code == 404:
            # A missing model is reported as 404. The body echoes the
            # model id and is not propagated.
            logger.warning("groq_model_not_found model_id=%s", self._model_id)
            self._known_models = None
            raise ProviderModelNotFoundError(
                "The configured model is not available on the GroqCloud account."
            )

        if response.status_code == 429:
            logger.warning("groq_rate_limited status=429")
            raise ProviderRateLimitError(
                "The GroqCloud API is rate-limiting requests."
            )

        if response.status_code >= 400:
            logger.warning("groq_http_error status=%s", response.status_code)
            raise ProviderUnavailableError("The GroqCloud API returned an error.")

    def _read_envelope(self, response: httpx.Response) -> Dict[str, Any]:
        """Return ``{"content", "finish_reason"}`` from a Chat Completion.

        Every shape Groq can answer with is handled explicitly. A refusal,
        a missing message and an empty content are all *failures*, never an
        empty success: the caller cannot tell them apart from a good answer
        otherwise.

        Nothing from the body is logged - only which check failed and the
        bounded, non-content fields that identify the cause.
        """

        request_id = _diagnostic_value(response.headers.get("x-request-id"))

        try:
            document = response.json()
        except (ValueError, json.JSONDecodeError) as exc:
            logger.warning(
                "groq_response_invalid_json provider_request_id=%s", request_id
            )
            raise InvalidProviderOutputError(
                "The GroqCloud API returned an unreadable response."
            ) from exc

        if not isinstance(document, dict):
            logger.warning(
                "groq_response_not_object provider_request_id=%s", request_id
            )
            raise InvalidProviderOutputError(
                "The GroqCloud API returned an unreadable response."
            )

        # A provider-side error can arrive with HTTP 200. Its code and type
        # are safe to record; its message and body are not.
        upstream_error = document.get("error")
        if isinstance(upstream_error, dict):
            code = upstream_error.get("code")
            kind = upstream_error.get("type")
            logger.warning(
                "groq_response_error provider_request_id=%s stream_error_code=%s "
                "stream_error_type=%s stream_error_param=%s "
                "stream_error_message_present=%s",
                request_id,
                _diagnostic_value(code if code is not None else (kind or "unknown")),
                _diagnostic_value(kind),
                _diagnostic_value(upstream_error.get("param")),
                bool(upstream_error.get("message")),
            )
            raise InvalidProviderOutputError(
                "The GroqCloud API returned an unreadable response."
            )

        choices = document.get("choices")
        if not isinstance(choices, list) or not choices:
            logger.warning(
                "groq_response_no_choices provider_request_id=%s", request_id
            )
            raise InvalidProviderOutputError(
                "The GroqCloud API returned no choices."
            )

        choice = choices[0]
        if not isinstance(choice, dict):
            logger.warning(
                "groq_response_invalid_choice provider_request_id=%s", request_id
            )
            raise InvalidProviderOutputError(
                "The GroqCloud API returned an unreadable response."
            )

        reason = choice.get("finish_reason")
        finish_reason = reason if isinstance(reason, str) and reason else None

        message = choice.get("message")
        if not isinstance(message, dict):
            logger.warning(
                "groq_response_missing_message provider_request_id=%s "
                "finish_reason=%s",
                request_id,
                finish_reason or "unknown",
            )
            raise InvalidProviderOutputError(
                "The GroqCloud API returned no message."
            )

        # A refusal is an explicit refusal to answer, not an empty answer.
        refusal = message.get("refusal")
        if isinstance(refusal, str) and refusal:
            logger.warning(
                "groq_response_refused provider_request_id=%s finish_reason=%s",
                request_id,
                finish_reason or "unknown",
            )
            raise InvalidProviderOutputError(
                "The GroqCloud API refused to produce a response."
            )

        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            logger.warning(
                "groq_response_empty_content provider_request_id=%s "
                "finish_reason=%s",
                request_id,
                finish_reason or "unknown",
            )
            raise InvalidProviderOutputError(
                "The GroqCloud API returned no content."
            )

        return {"content": content, "finish_reason": finish_reason}

    @staticmethod
    def _raise_if_cancelled(cancel_event: Optional[threading.Event]) -> None:
        """Abort with a cancellation error when the event is set."""

        if cancel_event is not None and cancel_event.is_set():
            logger.warning("groq_generation_cancelled")
            raise GenerationCancelledError(
                "The generation was cancelled before it completed."
            )

    @staticmethod
    def _parse_models(payload: Any) -> List[str]:
        """Extract the model ids from a ``/models`` response."""

        if not isinstance(payload, dict):
            return []
        entries = payload.get("data")
        if not isinstance(entries, list):
            return []
        names: List[str] = []
        for entry in entries:
            if isinstance(entry, dict):
                identifier = entry.get("id")
                if isinstance(identifier, str) and identifier:
                    names.append(identifier)
            elif isinstance(entry, str) and entry:
                names.append(entry)
        return names

    def _extract_payload(self, content: str) -> Dict[str, Any]:
        """Parse the assistant content into a mapping.

        A missing, empty, fenced or non-JSON content raises
        :class:`InvalidProviderOutputError`. The rejected text is never
        logged - only its length.
        """

        text = (content or "").strip()
        if not text:
            logger.warning("groq_content_empty")
            raise InvalidProviderOutputError("The GroqCloud API returned no content.")

        # Some models wrap the JSON in a markdown fence even when a
        # response format is supplied. Strip it before parsing.
        if text.startswith("```"):
            newline = text.find("\n")
            if newline != -1:
                text = text[newline + 1 :]
            if text.rstrip().endswith("```"):
                text = text.rstrip()[:-3]
            text = text.strip()

        try:
            parsed = json.loads(text)
        except (ValueError, json.JSONDecodeError) as exc:
            logger.warning(
                "groq_content_invalid_json content_chars=%s finish_reason=%s",
                len(text),
                self._last_finish_reason or "unknown",
            )
            raise InvalidProviderOutputError(
                "The GroqCloud API returned malformed JSON."
            ) from exc

        if not isinstance(parsed, dict):
            logger.warning(
                "groq_content_not_object content_chars=%s", len(text)
            )
            raise InvalidProviderOutputError(
                "The GroqCloud API returned a malformed payload."
            )

        return parsed

    def close(self) -> None:
        """Close the underlying HTTP client if this provider owns it."""
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> "GroqProvider":
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.close()


# ── Factory ───────────────────────────────────────────────────────────────


def build_groq_provider(settings: Settings) -> GroqProvider:
    """Construct a :class:`GroqProvider` from resolved settings."""

    return GroqProvider(
        base_url=settings.groq_base_url,
        api_key=settings.groq_api_key,
        model_id=settings.groq_model_id,
        request_timeout_seconds=settings.groq_request_timeout_seconds,
        connect_timeout_seconds=settings.groq_connect_timeout_seconds,
        models_timeout_seconds=settings.groq_models_timeout_seconds,
        max_tokens=settings.groq_max_tokens,
        temperature=settings.groq_temperature,
        max_concurrency=settings.groq_max_concurrency,
    )


__all__ = [
    "CHAT_PATH",
    "MODELS_PATH",
    "DEFAULT_BASE_URL",
    "RESPONSE_SCHEMA_NAME",
    "build_response_format",
    "StructuredProvider",
    "GroqProvider",
    "ProviderRateLimitExceededByCapacity",
    "build_groq_provider",
]

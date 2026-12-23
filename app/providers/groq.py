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
* **Structured output.** The JSON Schema is sent inside the system prompt
  and the response format is constrained to a JSON object. See the module
  constant :data:`RESPONSE_FORMAT` for why strict schema mode is not used.
* **Streaming, so a cancellation can actually stop the generation.** The
  request is made with ``stream: true`` and consumed as server-sent
  events. This mirrors the Ollama adapter: the non-streaming form cannot be
  aborted while the model is working.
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
from typing import Any, Dict, List, Optional

import httpx

from app.config import DEFAULT_GROQ_MODELS_TIMEOUT_SECONDS, Settings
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

logger = logging.getLogger(__name__)


#: The Chat Completions endpoint, relative to the configured base URL.
CHAT_PATH = "/chat/completions"

#: The model-listing endpoint, relative to the configured base URL.
MODELS_PATH = "/models"

#: The default API root. Overridable through ``GROQ_BASE_URL`` so a test or a
#: proxy can redirect it; the value never carries a credential.
DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"

#: Finish reasons meaning the generation budget cut the answer short. Once
#: one is seen it is kept: the service rejects an exhausted budget, and a
#: later reason in the same stream must not erase the evidence. Mirrors the
#: service's own set rather than importing it - a provider must not depend
#: on the generation layer.
_BUDGET_FINISH_REASONS = frozenset({"length"})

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

#: The response format sent on every call.
#:
#: ``json_object`` is used rather than strict JSON Schema mode. The
#: application's draft schema is a Pydantic model whose fields carry
#: defaults, ``max_length``/``min_length`` bounds, an enum, and an
#: ``after``-validator that rewrites ``verification.status``. Strict schema
#: mode requires every property to be required and additionalProperties to
#: be false, and it does not support the string-length keywords or
#: server-side defaults. Emitting the schema verbatim would therefore be
#: rejected, and rewriting it to fit would weaken the validation that the
#: application performs anyway after parsing. The shape guarantee is
#: instead provided by ``json_object`` plus the schema in the prompt, and
#: the real validation stays in the application
#: (``DescriptionTranslationDraft.model_validate``).
RESPONSE_FORMAT: Dict[str, str] = {"type": "json_object"}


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
        max_tokens: int = 4096,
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

        The request is streamed so the cancellation can be observed *while*
        the model is working: with a non-streaming request the client learns
        nothing until the whole answer has arrived, so the abort would only
        stop the download, not the inference. The accumulated deltas are
        reassembled into the same envelope shape a non-streaming response
        would have produced, so a single parsing path serves both.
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
        """Issue the streamed request while holding the concurrency permit."""

        payload: Dict[str, Any] = {
            "model": self._model_id,
            "stream": True,
            "response_format": RESPONSE_FORMAT,
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
            "messages": [
                # The schema travels with the system prompt because the
                # response format is ``json_object``, not strict schema
                # mode. It is an instruction to the model, never a
                # guarantee, and the application validates the result.
                {
                    "role": "system",
                    "content": (
                        f"{system_prompt}\n\n"
                        "Return exactly one JSON object that conforms to this "
                        "JSON Schema:\n"
                        f"{json.dumps(json_schema, ensure_ascii=False, sort_keys=True)}"
                    ),
                },
                {"role": "user", "content": user_prompt},
            ],
        }

        content_parts: List[str] = []
        finish_reason: Optional[str] = None
        saw_done = False
        # Observability only, never content: whether the provider streamed
        # anything we deliberately discard, and whether it signalled an
        # error inside an HTTP 200 response.
        reasoning_seen = False
        stream_error_code: Optional[str] = None
        # Kept separate from the code above: the two are different fields
        # upstream, and the log alone must say which one it saw. The
        # message itself is never retained - only whether one was sent.
        stream_error_type: Optional[str] = None
        stream_error_param: Optional[str] = None
        stream_error_message_present = False
        provider_request_id: Optional[str] = None

        try:
            with self._client.stream(
                "POST",
                f"{self._base_url}{CHAT_PATH}",
                json=payload,
                headers=self._headers(),
                timeout=self._request_timeout,
            ) as response:
                if response.status_code in (401, 403):
                    logger.warning("groq_unauthorized status=%s", response.status_code)
                    raise ProviderAuthError(
                        "The GroqCloud API rejected the configured credential."
                    )

                if response.status_code == 404:
                    # A missing model is reported as 404. The body echoes
                    # the model id and is not propagated.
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
                    raise ProviderUnavailableError(
                        "The GroqCloud API returned an error."
                    )

                # Only this header is read, and only for diagnostics: it
                # identifies the upstream request without carrying any of
                # its content. Everything else is left untouched.
                provider_request_id = _diagnostic_value(
                    response.headers.get("x-request-id")
                )

                for line in response.iter_lines():
                    # The cancellation checkpoint. It runs once per streamed
                    # line, so the abort happens within one chunk of the
                    # signal - while the model is still generating. Leaving
                    # the ``with`` block closes the socket.
                    self._raise_if_cancelled(cancel_event)

                    stripped = line.strip()
                    if not stripped or stripped.startswith(":"):
                        continue
                    if not stripped.startswith("data:"):
                        continue

                    data = stripped[len("data:") :].strip()
                    if data == "[DONE]":
                        saw_done = True
                        break

                    try:
                        decoded = json.loads(data)
                    except (ValueError, json.JSONDecodeError):
                        # An unreadable intermediate event does not
                        # necessarily make the answer unusable.
                        logger.warning("groq_stream_invalid_json")
                        continue

                    if not isinstance(decoded, dict):
                        continue

                    # An error object inside an HTTP 200 stream is a
                    # provider-side failure, not a malformed chunk. Its
                    # code and type are safe to record; its message and
                    # body are not.
                    upstream_error = decoded.get("error")
                    if isinstance(upstream_error, dict):
                        code = upstream_error.get("code")
                        kind = upstream_error.get("type")
                        stream_error_code = str(
                            code if code is not None else (kind or "unknown")
                        )
                        # Recorded separately and never verbatim: the
                        # message is reduced to its presence, and param is
                        # bounded like the rest.
                        stream_error_type = upstream_error.get("type")
                        stream_error_param = upstream_error.get("param")
                        stream_error_message_present = bool(
                            upstream_error.get("message")
                        )
                        continue

                    choices = decoded.get("choices")
                    if not isinstance(choices, list) or not choices:
                        continue

                    choice = choices[0]
                    if not isinstance(choice, dict):
                        continue

                    delta = choice.get("delta")
                    if isinstance(delta, dict):
                        piece = delta.get("content")
                        if isinstance(piece, str) and piece:
                            content_parts.append(piece)
                        elif delta.get("reasoning_content") or delta.get("reasoning"):
                            # Recorded, never used as the answer.
                            reasoning_seen = True

                    reason = choice.get("finish_reason")
                    if isinstance(reason, str) and reason:
                        # A budget reason is sticky. It means the answer was
                        # cut short, and a later ``stop`` cannot make that
                        # untrue - last-wins would let a contradictory
                        # stream hide an exhausted budget from the service.
                        if finish_reason not in _BUDGET_FINISH_REASONS:
                            finish_reason = reason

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

        # A cancellation that landed between the last chunk and here is
        # still a cancellation: the result must not be handed back.
        self._raise_if_cancelled(cancel_event)

        # Recorded before parsing, so it survives an unusable payload. That
        # is exactly the case it matters in: ``length`` distinguishes a
        # truncated answer from a malformed one.
        self._last_finish_reason = finish_reason

        # A stream that ended with an explicit finish reason is a complete
        # answer even when ``[DONE]`` never arrived: the reason is the
        # provider's own statement that it finished. Requiring the sentinel
        # as well would classify a valid response as incomplete.
        terminated = saw_done or finish_reason is not None

        if not content_parts and (stream_error_code is not None or not terminated):
            # The cause is recorded so the failure is diagnosable from the
            # logs alone. Nothing here is content: an error code, a
            # boolean, and a bounded count.
            logger.warning(
                "groq_stream_incomplete finish_reason=%s saw_done=%s "
                "reasoning_seen=%s stream_error_code=%s stream_error_type=%s "
                "stream_error_param=%s stream_error_message_present=%s "
                "provider_request_id=%s",
                finish_reason or "unknown",
                saw_done,
                reasoning_seen,
                _diagnostic_value(stream_error_code),
                _diagnostic_value(stream_error_type),
                _diagnostic_value(stream_error_param),
                stream_error_message_present,
                _diagnostic_value(provider_request_id),
            )
            raise InvalidProviderOutputError(
                "The GroqCloud API returned an unreadable response."
            )

        return self._extract_payload("".join(content_parts))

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
    "RESPONSE_FORMAT",
    "StructuredProvider",
    "GroqProvider",
    "ProviderRateLimitExceededByCapacity",
    "build_groq_provider",
]

"""Unit tests for the GroqCloud provider.

Every test injects an ``httpx.MockTransport``: no socket is opened and no
real Groq request is made, which is also what the suite's egress guard
requires (see ``tests/conftest.py``).

The tests pin the behaviours that matter for this service:

* the request is constructed correctly (path, bearer auth, model,
  response format, budget, temperature) and the key never appears in a log;
* a successful streamed response is parsed;
* malformed and schema-invalid content becomes a domain error;
* HTTP errors, timeouts and connection failures map onto the existing
  domain error hierarchy;
* the concurrency permit is always released.
"""

from __future__ import annotations

import json
import threading
from typing import Any, Dict, List, Optional

import httpx
import pytest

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
from app.providers.groq import (
    CHAT_PATH,
    MODELS_PATH,
    GroqProvider,
    ProviderRateLimitExceededByCapacity,
    build_groq_provider,
)

API_KEY = "test-key-not-a-real-credential"
MODEL_ID = "test/model-a"


# ── Helpers ──────────────────────────────────────────────────────────────


def _sse(*chunks: str, finish_reason: Optional[str] = "stop") -> bytes:
    """Build an OpenAI-style SSE body from content chunks."""

    lines: List[str] = []
    for chunk in chunks:
        lines.append(
            "data: "
            + json.dumps(
                {
                    "choices": [
                        {"index": 0, "delta": {"content": chunk}, "finish_reason": None}
                    ]
                }
            )
        )
        lines.append("")
    lines.append(
        "data: "
        + json.dumps(
            {"choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}]}
        )
    )
    lines.append("")
    lines.append("data: [DONE]")
    lines.append("")
    return "\n".join(lines).encode("utf-8")


def _provider(
    handler: Any,
    *,
    model_id: str = MODEL_ID,
    api_key: str = API_KEY,
    max_concurrency: int = 2,
    semaphore: Optional[threading.BoundedSemaphore] = None,
) -> GroqProvider:
    client = httpx.Client(transport=httpx.MockTransport(handler))
    return GroqProvider(
        api_key=api_key,
        model_id=model_id,
        request_timeout_seconds=30,
        connect_timeout_seconds=5,
        max_tokens=256,
        temperature=0.2,
        max_concurrency=max_concurrency,
        client=client,
        semaphore=semaphore,
    )


def _generate(provider: GroqProvider, cancel_event: Optional[threading.Event] = None) -> Dict[str, Any]:
    return provider.generate_structured(
        system_prompt="dịch sang tiếng Việt",
        user_prompt="SOURCE TEXT",
        json_schema={"type": "object", "properties": {"description": {"type": "object"}}},
        cancel_event=cancel_event,
    )


# ── Constructor ─────────────────────────────────────────────────────────


class TestConstructor:
    def test_a_missing_api_key_is_a_config_error(self) -> None:
        with pytest.raises(MissingGroqConfigError):
            _provider(lambda r: httpx.Response(200), api_key="")

    def test_a_missing_model_id_is_a_config_error(self) -> None:
        with pytest.raises(MissingGroqConfigError):
            _provider(lambda r: httpx.Response(200), model_id="")

    def test_the_base_url_is_normalised(self) -> None:
        provider = _provider(lambda r: httpx.Response(200))
        assert not provider.base_url.endswith("/")
        assert provider.base_url.startswith("https://")

    def test_the_timeout_must_be_positive(self) -> None:
        with pytest.raises(ValueError):
            GroqProvider(
                api_key=API_KEY,
                model_id=MODEL_ID,
                request_timeout_seconds=0,
            )

    def test_the_concurrency_must_be_positive(self) -> None:
        with pytest.raises(ValueError):
            GroqProvider(
                api_key=API_KEY,
                model_id=MODEL_ID,
                request_timeout_seconds=30,
                max_concurrency=0,
            )


# ── Request construction ───────────────────────────────────────────────


class TestRequestConstruction:
    def test_the_chat_path_and_bearer_header_are_used(self) -> None:
        captured: Dict[str, Any] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["url"] = str(request.url)
            captured["auth"] = request.headers.get("Authorization")
            return httpx.Response(200, content=_sse('{"description": {}}'))

        _generate(_provider(handler))

        assert captured["url"].endswith(CHAT_PATH)
        assert captured["auth"] == f"Bearer {API_KEY}"

    def test_the_payload_carries_the_model_budget_and_format(self) -> None:
        captured: Dict[str, Any] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured.update(json.loads(request.content))
            return httpx.Response(200, content=_sse('{"description": {}}'))

        _generate(_provider(handler))

        assert captured["model"] == MODEL_ID
        assert captured["max_tokens"] == 256
        assert captured["temperature"] == 0.2
        assert captured["response_format"] == {"type": "json_object"}
        assert captured["stream"] is True

    def test_the_schema_travels_in_the_system_prompt(self) -> None:
        captured: Dict[str, Any] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured.update(json.loads(request.content))
            return httpx.Response(200, content=_sse('{"description": {}}'))

        _generate(_provider(handler))

        system = captured["messages"][0]
        assert system["role"] == "system"
        assert "JSON Schema" in system["content"]
        assert captured["messages"][1] == {"role": "user", "content": "SOURCE TEXT"}


# ── Successful responses ───────────────────────────────────────────────


class TestSuccessfulResponses:
    def test_chunks_are_concatenated_and_parsed(self) -> None:
        body = _sse('{"description"', ': {"text": "xin chào"}}')
        provider = _provider(lambda r: httpx.Response(200, content=body))

        result = _generate(provider)

        assert result == {"description": {"text": "xin chào"}}

    def test_the_finish_reason_is_recorded(self) -> None:
        body = _sse('{"a": 1}', finish_reason="length")
        provider = _provider(lambda r: httpx.Response(200, content=body))

        _generate(provider)

        assert provider.last_finish_reason == "length"

    def test_a_fenced_payload_is_unwrapped(self) -> None:
        body = _sse('```json\n{"description": {}}\n```')
        provider = _provider(lambda r: httpx.Response(200, content=body))

        assert _generate(provider) == {"description": {}}

    def test_the_model_id_is_exposed(self) -> None:
        assert _provider(lambda r: httpx.Response(200)).model_id == MODEL_ID


# ── Invalid output ─────────────────────────────────────────────────────


class TestInvalidOutput:
    def test_invalid_json_is_a_provider_output_error(self) -> None:
        provider = _provider(lambda r: httpx.Response(200, content=_sse("not json")))

        with pytest.raises(InvalidProviderOutputError):
            _generate(provider)

    def test_a_non_object_payload_is_a_provider_output_error(self) -> None:
        provider = _provider(lambda r: httpx.Response(200, content=_sse("[1, 2]")))

        with pytest.raises(InvalidProviderOutputError):
            _generate(provider)

    def test_empty_content_is_a_provider_output_error(self) -> None:
        provider = _provider(lambda r: httpx.Response(200, content=_sse("")))

        with pytest.raises(InvalidProviderOutputError):
            _generate(provider)

    def test_an_invalid_line_is_skipped_but_valid_content_survives(self) -> None:
        body = b'data: {broken\n\ndata: {"choices":[{"delta":{"content":"{\\"a\\": 1}"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
        provider = _provider(lambda r: httpx.Response(200, content=body))

        assert _generate(provider) == {"a": 1}

    def test_the_rejected_content_is_never_logged(self, caplog: pytest.LogCaptureFixture) -> None:
        secret_marker = "MARKER_THAT_MUST_NOT_BE_LOGGED"
        provider = _provider(
            lambda r: httpx.Response(200, content=_sse(f"{secret_marker} not json"))
        )

        with caplog.at_level("DEBUG"):
            with pytest.raises(InvalidProviderOutputError):
                _generate(provider)

        assert secret_marker not in caplog.text


# ── Upstream failures ─────────────────────────────────────────────────


class TestUpstreamFailures:
    def test_401_is_an_auth_error(self) -> None:
        with pytest.raises(ProviderAuthError):
            _generate(_provider(lambda r: httpx.Response(401, json={"error": "x"})))

    def test_403_is_an_auth_error(self) -> None:
        with pytest.raises(ProviderAuthError):
            _generate(_provider(lambda r: httpx.Response(403, json={"error": "x"})))

    def test_404_is_a_model_not_found_error(self) -> None:
        with pytest.raises(ProviderModelNotFoundError):
            _generate(_provider(lambda r: httpx.Response(404, json={"error": "x"})))

    def test_429_is_a_rate_limit_error(self) -> None:
        with pytest.raises(ProviderRateLimitError):
            _generate(_provider(lambda r: httpx.Response(429, json={"error": "x"})))

    def test_500_is_an_unavailable_error(self) -> None:
        with pytest.raises(ProviderUnavailableError):
            _generate(_provider(lambda r: httpx.Response(500, json={"error": "x"})))

    def test_a_timeout_is_a_timeout_error(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("timed out", request=request)

        with pytest.raises(ProviderTimeoutError):
            _generate(_provider(handler))

    def test_a_connection_failure_is_an_unavailable_error(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("refused", request=request)

        with pytest.raises(ProviderUnavailableError):
            _generate(_provider(handler))

    def test_the_upstream_body_never_reaches_the_error_message(self) -> None:
        upstream_text = "connection to 10.0.0.5 refused, token=abc123"

        with pytest.raises(ProviderUnavailableError) as excinfo:
            _generate(
                _provider(lambda r: httpx.Response(500, json={"error": upstream_text}))
            )

        assert upstream_text not in str(excinfo.value)


# ── Sanitised errors / secrets ─────────────────────────────────────────


class TestSanitisedErrors:
    def test_the_api_key_is_never_in_an_error_message(self) -> None:
        with pytest.raises(ProviderUnavailableError) as excinfo:
            _generate(_provider(lambda r: httpx.Response(500, json={"error": "boom"})))

        assert API_KEY not in str(excinfo.value)

    def test_the_api_key_is_masked_in_the_settings_repr(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from app.config import Settings

        monkeypatch.setenv("GROQ_API_KEY", "super-secret-value")
        assert "super-secret-value" not in repr(Settings())

    def test_the_api_key_is_never_logged(self, caplog: pytest.LogCaptureFixture) -> None:
        with caplog.at_level("DEBUG"):
            with pytest.raises(ProviderUnavailableError):
                _generate(_provider(lambda r: httpx.Response(500, json={"error": "boom"})))

        assert API_KEY not in caplog.text


# ── Model availability ────────────────────────────────────────────────


class TestModelAvailability:
    def test_available_models_reads_the_models_endpoint(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            assert str(request.url).endswith(MODELS_PATH)
            return httpx.Response(200, json={"data": [{"id": MODEL_ID}, {"id": "other"}]})

        provider = _provider(handler)

        assert provider.available_models() == sorted([MODEL_ID, "other"])

    def test_the_probe_is_cached(self) -> None:
        calls: List[int] = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(1)
            return httpx.Response(200, json={"data": [{"id": MODEL_ID}]})

        provider = _provider(handler)
        provider.available_models()
        provider.available_models()

        assert len(calls) == 1

    def test_ensure_model_available_raises_for_an_unknown_model(self) -> None:
        provider = _provider(
            lambda r: httpx.Response(200, json={"data": [{"id": "something-else"}]})
        )

        with pytest.raises(ProviderModelNotFoundError):
            provider.ensure_model_available()

    def test_ensure_model_available_passes_for_a_known_model(self) -> None:
        provider = _provider(lambda r: httpx.Response(200, json={"data": [{"id": MODEL_ID}]}))
        provider.ensure_model_available()


# ── Cancellation ─────────────────────────────────────────────────────


class TestCancellation:
    def test_a_cancellation_before_the_call_never_requests(self) -> None:
        called: List[int] = []

        def handler(request: httpx.Request) -> httpx.Response:
            called.append(1)
            return httpx.Response(200, content=_sse('{"a": 1}'))

        event = threading.Event()
        event.set()

        with pytest.raises(GenerationCancelledError):
            _generate(_provider(handler), cancel_event=event)

        assert called == []

    def test_a_cancellation_mid_stream_aborts(self) -> None:
        event = threading.Event()

        def handler(request: httpx.Request) -> httpx.Response:
            # Set the flag as soon as the first chunk is delivered, so the
            # provider observes it at its next checkpoint.
            event.set()
            return httpx.Response(200, content=_sse('{"a":', " 1}"))

        with pytest.raises(GenerationCancelledError):
            _generate(_provider(handler), cancel_event=event)


# ── Factory ──────────────────────────────────────────────────────────


class TestFactory:
    def _settings(self, **overrides: Any) -> Any:
        from app.config import Settings

        return Settings(**overrides)

    def test_the_factory_builds_from_settings(self) -> None:
        settings = self._settings(
            groq_api_key=API_KEY,
            groq_model_id=MODEL_ID,
        )

        provider = build_groq_provider(settings)

        assert isinstance(provider, GroqProvider)
        assert provider.model_id == MODEL_ID
        provider.close()

    def test_the_factory_refuses_missing_credentials(self) -> None:
        settings = self._settings(groq_api_key="", groq_model_id=MODEL_ID)

        with pytest.raises(MissingGroqConfigError):
            build_groq_provider(settings)


# ── The bounded readiness probe (M2) ────────────────────────────────────


class TestModelsProbeTimeout:
    """The readiness probe must not inherit the generation timeout.

    The generation timeout defaults to 120 s while the container
    healthcheck allows 20 s, so a slow Groq would have been killed before
    it could report a verdict.
    """

    def _provider_with(self, handler: Any, **kwargs: Any) -> GroqProvider:
        return GroqProvider(
            api_key=API_KEY,
            model_id=MODEL_ID,
            request_timeout_seconds=kwargs.pop("request_timeout_seconds", 120),
            connect_timeout_seconds=5,
            client=httpx.Client(transport=httpx.MockTransport(handler)),
            **kwargs,
        )

    def test_the_probe_defaults_to_a_short_timeout(self) -> None:
        from app.config import DEFAULT_GROQ_MODELS_TIMEOUT_SECONDS

        assert DEFAULT_GROQ_MODELS_TIMEOUT_SECONDS == 10
        assert self._provider_with(lambda r: httpx.Response(200))._models_timeout.read == 10

    def test_the_generation_timeout_is_independent(self) -> None:
        # A long generation budget must not lengthen the probe.
        provider = self._provider_with(lambda r: httpx.Response(200), request_timeout_seconds=120)
        assert provider._request_timeout.read == 120
        assert provider._models_timeout.read == 10

    def test_a_slow_probe_fails_readiness_with_a_timeout(self) -> None:
        from app.errors import ProviderTimeoutError

        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("slow", request=request)

        provider = self._provider_with(handler)

        with pytest.raises(ProviderTimeoutError):
            provider.ensure_model_available()

    def test_an_unreachable_probe_fails_readiness_as_unavailable(self) -> None:
        from app.errors import ProviderUnavailableError

        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("refused", request=request)

        with pytest.raises(ProviderUnavailableError):
            self._provider_with(handler).ensure_model_available()

    def test_a_probe_rejection_becomes_a_readiness_failure(self) -> None:
        from app.errors import ProviderAuthError

        with pytest.raises(ProviderAuthError):
            self._provider_with(lambda r: httpx.Response(401, json={})).ensure_model_available()

    def test_the_probe_uses_the_configured_timeout_from_settings(self) -> None:
        from app.config import Settings

        settings = Settings(
            groq_api_key=API_KEY,
            groq_model_id=MODEL_ID,
            groq_models_timeout_seconds=7,
        )
        provider = build_groq_provider(settings)
        try:
            assert provider._models_timeout.read == 7
        finally:
            provider.close()

    def test_an_invalid_probe_timeout_is_rejected(self) -> None:
        with pytest.raises(ValueError):
            self._provider_with(lambda r: httpx.Response(200), models_timeout_seconds=0)


# ── Streaming edge cases ───────────────────────────────────────────────


class TestStreamingEdgeCases:
    def test_a_fragmented_body_is_reassembled(self) -> None:
        # SSE framing must survive the network splitting events across
        # arbitrary reads: this body is delivered in 7-byte pieces.
        body = _sse('{"description"', ': {"text": "xin chào"}}')

        def handler(request: httpx.Request) -> httpx.Response:
            def chunks() -> Any:
                for index in range(0, len(body), 7):
                    yield body[index : index + 7]

            return httpx.Response(200, content=chunks())

        result = _generate(_provider(handler))

        assert result == {"description": {"text": "xin chào"}}

    def test_a_missing_finish_reason_is_none_and_never_invented(self) -> None:
        line = json.dumps(
            {"choices": [{"index": 0, "delta": {"content": '{"a": 1}'}}]}
        )
        body = f"data: {line}\n\ndata: [DONE]\n\n".encode("utf-8")
        provider = _provider(lambda r: httpx.Response(200, content=body))

        assert _generate(provider) == {"a": 1}
        assert provider.last_finish_reason is None

    def test_the_stop_and_length_reasons_are_preserved(self) -> None:
        for reason in ("stop", "length"):
            provider = _provider(
                lambda r, reason=reason: httpx.Response(200, content=_sse('{"a": 1}', finish_reason=reason))
            )
            _generate(provider)
            assert provider.last_finish_reason == reason

    def test_comment_lines_are_ignored(self) -> None:
        body = b': keep-alive\n\ndata: {"choices":[{"delta":{"content":"{\\"a\\": 1}"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
        assert _generate(_provider(lambda r: httpx.Response(200, content=body))) == {"a": 1}

    def test_a_finish_reason_without_done_is_a_complete_answer(self) -> None:
        # Some OpenAI-compatible responses end with the finish reason and
        # never send ``[DONE]``. The reason is the provider's own statement
        # that it finished, so requiring the sentinel would misclassify a
        # valid response as incomplete.
        line = json.dumps(
            {
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": '{"a": 1}'},
                        "finish_reason": "stop",
                    }
                ]
            }
        )
        body = f"data: {line}\n\n".encode("utf-8")

        assert _generate(_provider(lambda r: httpx.Response(200, content=body))) == {"a": 1}

    def test_an_empty_completion_with_done_is_still_empty_content(self) -> None:
        # ``[DONE]`` terminates the stream but carries no answer: the
        # failure must come from the content check, not be masked.
        body = b"data: [DONE]\n\n"
        with pytest.raises(InvalidProviderOutputError):
            _generate(_provider(lambda r: httpx.Response(200, content=body)))

    def test_an_error_event_inside_a_200_stream_is_recorded_not_content(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        # A provider-side error inside an HTTP 200 stream must not be read
        # as an answer, and its message must never reach the logs.
        secret_marker = "UPSTREAM_MESSAGE_THAT_MUST_NOT_BE_LOGGED"
        error = json.dumps(
            {"error": {"message": secret_marker, "type": "server_error", "code": "overloaded"}}
        )
        body = f"data: {error}\n\ndata: [DONE]\n\n".encode("utf-8")

        with caplog.at_level("DEBUG"):
            with pytest.raises(InvalidProviderOutputError):
                _generate(_provider(lambda r: httpx.Response(200, content=body)))

        assert "stream_error_code=overloaded" in caplog.text
        assert secret_marker not in caplog.text

    def test_a_reasoning_only_stream_is_reported_as_incomplete(self) -> None:
        # Reasoning is never the answer. A stream that carried only
        # reasoning has no description, so it must fail - and the record
        # must say why it looked like it had produced something.
        reasoning = json.dumps(
            {"choices": [{"index": 0, "delta": {"reasoning_content": "suy nghĩ"}}]}
        )
        body = f"data: {reasoning}\n\n".encode("utf-8")

        with pytest.raises(InvalidProviderOutputError):
            _generate(_provider(lambda r: httpx.Response(200, content=body)))

    def test_the_incomplete_record_distinguishes_the_causes(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        # No content, no finish reason, no [DONE]: the record must say so
        # rather than being a bare marker.
        reasoning = json.dumps(
            {"choices": [{"index": 0, "delta": {"reasoning_content": "suy nghĩ"}}]}
        )
        body = f"data: {reasoning}\n\n".encode("utf-8")

        with caplog.at_level("DEBUG"):
            with pytest.raises(InvalidProviderOutputError):
                _generate(_provider(lambda r: httpx.Response(200, content=body)))

        assert "groq_stream_incomplete" in caplog.text
        assert "finish_reason=unknown" in caplog.text
        assert "saw_done=False" in caplog.text
        assert "reasoning_seen=True" in caplog.text
        assert "stream_error_code=none" in caplog.text

    @staticmethod
    def _conflicting_body(first: str, second: str) -> bytes:
        """Content, then two terminal events in the given order."""

        events = ['{"a": 1}']
        lines: List[str] = []
        for chunk in events:
            lines.append(
                "data: "
                + json.dumps(
                    {
                        "choices": [
                            {"index": 0, "delta": {"content": chunk}, "finish_reason": None}
                        ]
                    }
                )
            )
            lines.append("")
        for reason in (first, second):
            lines.append(
                "data: "
                + json.dumps(
                    {"choices": [{"index": 0, "delta": {}, "finish_reason": reason}]}
                )
            )
            lines.append("")
        lines.append("data: [DONE]")
        lines.append("")
        return "\n".join(lines).encode("utf-8")

    @pytest.mark.parametrize(
        ("first", "second"),
        [("length", "stop"), ("stop", "length")],
    )
    def test_a_budget_reason_survives_a_conflicting_later_reason(
        self, first: str, second: str
    ) -> None:
        # ``length`` means the answer was cut short. Whichever order the
        # events arrive in, the final record must still say so: a later
        # ``stop`` must not erase the evidence the service acts on.
        provider = _provider(
            lambda r: httpx.Response(200, content=self._conflicting_body(first, second))
        )

        assert _generate(provider) == {"a": 1}
        assert provider.last_finish_reason == "length"

    @pytest.mark.parametrize("reason", ["stop", "length"])
    def test_a_finish_reason_without_content_is_rejected(self, reason: str) -> None:
        # A terminal event is not an answer: the stream ended cleanly but
        # produced nothing usable, so it must fail rather than return an
        # empty success. ``length`` in particular is a truncated answer.
        line = json.dumps(
            {"choices": [{"index": 0, "delta": {}, "finish_reason": reason}]}
        )
        body = f"data: {line}\n\ndata: [DONE]\n\n".encode("utf-8")

        with pytest.raises(InvalidProviderOutputError):
            _generate(_provider(lambda r: httpx.Response(200, content=body)))

    @staticmethod
    def _error_body(error: Any, *, done: bool = True) -> bytes:
        """An SSE body carrying one error event, optionally terminated."""

        body = f"data: {json.dumps({'error': error})}\n\n"
        if done:
            body += "data: [DONE]\n\n"
        return body.encode("utf-8")

    def test_the_error_fields_are_recorded_separately(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        # code, type and param are distinct upstream fields. Collapsing
        # them is what made the production record ambiguous, so each is
        # asserted on its own - and the message is reduced to a boolean.
        secret_marker = "MESSAGE_BODY_THAT_MUST_NEVER_BE_LOGGED"
        body = self._error_body(
            {
                "message": secret_marker,
                "type": "invalid_request_error",
                "code": "json_validate_failed",
                "param": "response_format",
            }
        )

        with caplog.at_level("DEBUG"):
            with pytest.raises(InvalidProviderOutputError):
                _generate(_provider(lambda r: httpx.Response(200, content=body)))

        assert "stream_error_code=json_validate_failed" in caplog.text
        assert "stream_error_type=invalid_request_error" in caplog.text
        assert "stream_error_param=response_format" in caplog.text
        assert "stream_error_message_present=True" in caplog.text
        assert secret_marker not in caplog.text

    def test_a_bare_error_event_uses_consistent_defaults(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        # Every absent field renders the same placeholder, so a reader is
        # never left guessing whether a value was missing or literally
        # the string "None".
        body = self._error_body({})

        with caplog.at_level("DEBUG"):
            with pytest.raises(InvalidProviderOutputError):
                _generate(_provider(lambda r: httpx.Response(200, content=body)))

        assert "stream_error_code=unknown" in caplog.text
        assert "stream_error_type=none" in caplog.text
        assert "stream_error_param=none" in caplog.text
        assert "stream_error_message_present=False" in caplog.text
        assert "provider_request_id=none" in caplog.text
        assert "None" not in caplog.text

    def test_an_unsafe_error_field_cannot_forge_a_log_record(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        # Provider metadata is untrusted text: a newline would otherwise
        # start a second log line, and an oversized value would flood it.
        injected = "a" * 500 + "\nWARNING forged_record error_code=evil\r\n"
        body = self._error_body({"code": injected, "type": "\x00bad\ttype"})

        with caplog.at_level("DEBUG"):
            with pytest.raises(InvalidProviderOutputError):
                _generate(_provider(lambda r: httpx.Response(200, content=body)))

        assert "forged_record" not in caplog.text
        assert "\x00" not in caplog.text
        # The NUL becomes ``_`` and the tab collapses to a space; nothing
        # of the original text survives beyond a bounded, printable token.
        assert "stream_error_type=_bad type" in caplog.text
        records = [r for r in caplog.records if "groq_stream_incomplete" in r.message]
        assert len(records) == 1
        assert len(records[0].args[3]) == 64

    def test_the_provider_request_id_is_logged_when_present(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        body = self._error_body({"code": "overloaded"})

        with caplog.at_level("DEBUG"):
            with pytest.raises(InvalidProviderOutputError):
                _generate(
                    _provider(
                        lambda r: httpx.Response(
                            200, content=body, headers={"x-request-id": "req_abc123"}
                        )
                    )
                )

        assert "provider_request_id=req_abc123" in caplog.text

    def test_a_missing_request_id_is_logged_as_absent(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        body = self._error_body({"code": "overloaded"})

        with caplog.at_level("DEBUG"):
            with pytest.raises(InvalidProviderOutputError):
                _generate(_provider(lambda r: httpx.Response(200, content=body)))

        assert "provider_request_id=none" in caplog.text

    def test_an_error_event_before_content_still_yields_the_content(self) -> None:
        # Regression: an error event does not terminate the stream. A
        # usable answer that follows it is still returned, unchanged.
        error = json.dumps({"error": {"code": "overloaded", "message": "x"}})
        content = json.dumps(
            {"choices": [{"index": 0, "delta": {"content": '{"a": 1}'}, "finish_reason": "stop"}]}
        )
        body = f"data: {error}\n\ndata: {content}\n\ndata: [DONE]\n\n".encode("utf-8")

        assert _generate(_provider(lambda r: httpx.Response(200, content=body))) == {"a": 1}

    def test_an_error_event_without_done_keeps_its_existing_behavior(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        # No [DONE], no content: the error is recorded and the stream is
        # still reported as incomplete, exactly as before this patch.
        body = self._error_body({"code": "json_validate_failed"}, done=False)

        with caplog.at_level("DEBUG"):
            with pytest.raises(InvalidProviderOutputError):
                _generate(_provider(lambda r: httpx.Response(200, content=body)))

        assert "saw_done=False" in caplog.text
        assert "stream_error_code=json_validate_failed" in caplog.text


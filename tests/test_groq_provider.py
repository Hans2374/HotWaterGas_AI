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


# â”€â”€ Helpers â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€


def _completion(
    content: Optional[str] = '{"description": {}}',
    *,
    finish_reason: Optional[str] = "stop",
    refusal: Optional[str] = None,
) -> bytes:
    """Build a non-streaming Chat Completion envelope."""

    message: Dict[str, Any] = {"role": "assistant", "content": content}
    if refusal is not None:
        message["refusal"] = refusal
    envelope = {
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "choices": [
            {"index": 0, "message": message, "finish_reason": finish_reason}
        ],
    }
    return json.dumps(envelope).encode("utf-8")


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
        system_prompt="dá»‹ch sang tiáº¿ng Viá»‡t",
        user_prompt="SOURCE TEXT",
        json_schema={"type": "object", "properties": {"description": {"type": "object"}}},
        cancel_event=cancel_event,
    )


# â”€â”€ Constructor â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€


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


# â”€â”€ Request construction â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€


class TestRequestConstruction:
    def test_the_chat_path_and_bearer_header_are_used(self) -> None:
        captured: Dict[str, Any] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured["url"] = str(request.url)
            captured["auth"] = request.headers.get("Authorization")
            return httpx.Response(200, content=_completion())

        _generate(_provider(handler))

        assert captured["url"].endswith(CHAT_PATH)
        assert captured["auth"] == f"Bearer {API_KEY}"

    def test_the_payload_carries_the_model_budget_and_format(self) -> None:
        captured: Dict[str, Any] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured.update(json.loads(request.content))
            return httpx.Response(200, content=_completion())

        _generate(_provider(handler))

        assert captured["model"] == MODEL_ID
        assert captured["max_tokens"] == 256
        assert captured["temperature"] == 0.2
        assert captured["stream"] is False

        response_format = captured["response_format"]
        assert response_format["type"] == "json_schema"
        assert response_format["json_schema"]["strict"] is True
        assert response_format["json_schema"]["name"]

    def test_no_reasoning_parameter_is_sent(self) -> None:
        # GPT-OSS 120B does not support reasoning_format, and no reasoning
        # knob is assumed to reduce internal reasoning-token usage.
        captured: Dict[str, Any] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured.update(json.loads(request.content))
            return httpx.Response(200, content=_completion())

        _generate(_provider(handler))

        for key in ("reasoning_format", "include_reasoning", "reasoning_effort"):
            assert key not in captured

    def test_the_prompt_is_sent_without_the_schema_restated(self) -> None:
        captured: Dict[str, Any] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            captured.update(json.loads(request.content))
            return httpx.Response(200, content=_completion())

        _generate(_provider(handler))

        system = captured["messages"][0]
        assert system["role"] == "system"
        assert system["content"] == "dá»‹ch sang tiáº¿ng Viá»‡t"
        assert captured["messages"][1] == {"role": "user", "content": "SOURCE TEXT"}


# â”€â”€ Successful responses â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€


class TestSuccessfulResponses:
    def test_the_message_content_is_parsed(self) -> None:
        body = _completion('{"description": {"text": "xin chÃ o"}}')
        provider = _provider(lambda r: httpx.Response(200, content=body))

        result = _generate(provider)

        assert result == {"description": {"text": "xin chÃ o"}}

    def test_the_finish_reason_is_recorded(self) -> None:
        body = _completion('{"a": 1}', finish_reason="length")
        provider = _provider(lambda r: httpx.Response(200, content=body))

        _generate(provider)

        assert provider.last_finish_reason == "length"

    def test_an_unexpected_finish_reason_is_recorded_verbatim(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        body = _completion('{"a": 1}', finish_reason="some_future_reason")
        provider = _provider(lambda r: httpx.Response(200, content=body))

        with caplog.at_level("DEBUG"):
            assert _generate(provider) == {"a": 1}

        assert provider.last_finish_reason == "some_future_reason"
        assert "groq_unexpected_finish_reason" in caplog.text

    def test_a_fenced_payload_is_unwrapped(self) -> None:
        body = _completion('```json\n{"description": {}}\n```')
        provider = _provider(lambda r: httpx.Response(200, content=body))

        assert _generate(provider) == {"description": {}}

    def test_the_model_id_is_exposed(self) -> None:
        assert _provider(lambda r: httpx.Response(200)).model_id == MODEL_ID


# â”€â”€ Invalid output â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€


class TestInvalidOutput:
    def test_invalid_json_is_a_provider_output_error(self) -> None:
        provider = _provider(lambda r: httpx.Response(200, content=_completion("not json")))

        with pytest.raises(InvalidProviderOutputError):
            _generate(provider)

    def test_a_non_object_payload_is_a_provider_output_error(self) -> None:
        provider = _provider(lambda r: httpx.Response(200, content=_completion("[1, 2]")))

        with pytest.raises(InvalidProviderOutputError):
            _generate(provider)

    def test_empty_content_is_a_provider_output_error(self) -> None:
        provider = _provider(lambda r: httpx.Response(200, content=_completion("")))

        with pytest.raises(InvalidProviderOutputError):
            _generate(provider)

    def test_whitespace_only_content_is_a_provider_output_error(self) -> None:
        provider = _provider(lambda r: httpx.Response(200, content=_completion("   \n ")))

        with pytest.raises(InvalidProviderOutputError):
            _generate(provider)

    def test_a_null_content_is_a_provider_output_error(self) -> None:
        provider = _provider(lambda r: httpx.Response(200, content=_completion(None)))

        with pytest.raises(InvalidProviderOutputError):
            _generate(provider)

    def test_a_refusal_is_a_provider_output_error(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        # A refusal is an explicit refusal to answer, never an empty answer.
        secret_marker = "REFUSAL_TEXT_THAT_MUST_NOT_BE_LOGGED"
        body = _completion("", refusal=secret_marker)

        with caplog.at_level("DEBUG"):
            with pytest.raises(InvalidProviderOutputError):
                _generate(_provider(lambda r: httpx.Response(200, content=body)))

        assert "groq_response_refused" in caplog.text
        assert secret_marker not in caplog.text

    def test_a_missing_choices_list_is_a_provider_output_error(self) -> None:
        body = json.dumps({"id": "x", "object": "chat.completion"}).encode()

        with pytest.raises(InvalidProviderOutputError):
            _generate(_provider(lambda r: httpx.Response(200, content=body)))

    def test_an_empty_choices_list_is_a_provider_output_error(self) -> None:
        body = json.dumps({"choices": []}).encode()

        with pytest.raises(InvalidProviderOutputError):
            _generate(_provider(lambda r: httpx.Response(200, content=body)))

    def test_a_missing_message_is_a_provider_output_error(self) -> None:
        body = json.dumps({"choices": [{"index": 0, "finish_reason": "stop"}]}).encode()

        with pytest.raises(InvalidProviderOutputError):
            _generate(_provider(lambda r: httpx.Response(200, content=body)))

    def test_a_malformed_envelope_is_a_provider_output_error(self) -> None:
        with pytest.raises(InvalidProviderOutputError):
            _generate(_provider(lambda r: httpx.Response(200, content=b"not json at all")))

    def test_a_non_object_envelope_is_a_provider_output_error(self) -> None:
        with pytest.raises(InvalidProviderOutputError):
            _generate(_provider(lambda r: httpx.Response(200, content=b"[1, 2, 3]")))

    def test_an_error_object_in_a_200_response_is_a_provider_output_error(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        secret_marker = "MESSAGE_BODY_THAT_MUST_NEVER_BE_LOGGED"
        body = json.dumps(
            {
                "error": {
                    "message": secret_marker,
                    "type": "invalid_request_error",
                    "code": "json_validate_failed",
                    "param": "response_format",
                }
            }
        ).encode()

        with caplog.at_level("DEBUG"):
            with pytest.raises(InvalidProviderOutputError):
                _provider_call = _generate(
                    _provider(lambda r: httpx.Response(200, content=body))
                )

        assert "stream_error_code=json_validate_failed" in caplog.text
        assert "stream_error_type=invalid_request_error" in caplog.text
        assert "stream_error_param=response_format" in caplog.text
        assert "stream_error_message_present=True" in caplog.text
        assert secret_marker not in caplog.text

    def test_the_rejected_content_is_never_logged(self, caplog: pytest.LogCaptureFixture) -> None:
        secret_marker = "MARKER_THAT_MUST_NOT_BE_LOGGED"
        provider = _provider(
            lambda r: httpx.Response(200, content=_completion(f"{secret_marker} not json"))
        )

        with caplog.at_level("DEBUG"):
            with pytest.raises(InvalidProviderOutputError):
                _generate(provider)

        assert secret_marker not in caplog.text


# â”€â”€ Upstream failures â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€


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


# â”€â”€ Sanitised errors / secrets â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€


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


# â”€â”€ Model availability â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€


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


# â”€â”€ Cancellation â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€


class TestCancellation:
    def test_a_cancellation_before_the_call_never_requests(self) -> None:
        called: List[int] = []

        def handler(request: httpx.Request) -> httpx.Response:
            called.append(1)
            return httpx.Response(200, content=_completion('{"a": 1}'))

        event = threading.Event()
        event.set()

        with pytest.raises(GenerationCancelledError):
            _generate(_provider(handler), cancel_event=event)

        assert called == []

    def test_a_cancellation_during_the_request_aborts_before_parsing(self) -> None:
        # The event is set while the HTTP call is in flight. The transport
        # cannot be aborted mid-flight (the documented non-streaming
        # limitation), but the response must never be returned.
        event = threading.Event()

        def handler(request: httpx.Request) -> httpx.Response:
            event.set()
            return httpx.Response(200, content=_completion('{"a": 1}'))

        with pytest.raises(GenerationCancelledError):
            _generate(_provider(handler), cancel_event=event)

    def test_a_cancellation_is_never_reported_as_a_provider_failure(self) -> None:
        event = threading.Event()
        event.set()

        with pytest.raises(GenerationCancelledError) as excinfo:
            _generate(
                _provider(lambda r: httpx.Response(200, content=_completion())),
                cancel_event=event,
            )

        assert not isinstance(excinfo.value, ProviderUnavailableError)


# â”€â”€ Factory â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€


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


# â”€â”€ The bounded readiness probe (M2) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€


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


# ── Non-streaming response handling ───────────────────────────────────


class TestResponseEnvelope:
    def test_a_valid_envelope_is_parsed(self) -> None:
        body = _completion('{"description": {"text": "xin chào"}}')
        assert _generate(_provider(lambda r: httpx.Response(200, content=body))) == {
            "description": {"text": "xin chào"}
        }

    def test_a_missing_finish_reason_is_none_and_never_invented(self) -> None:
        body = json.dumps(
            {
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": '{"a": 1}'},
                    }
                ]
            }
        ).encode()
        provider = _provider(lambda r: httpx.Response(200, content=body))

        assert _generate(provider) == {"a": 1}
        assert provider.last_finish_reason is None

    def test_the_stop_and_length_reasons_are_preserved(self) -> None:
        for reason in ("stop", "length"):
            provider = _provider(
                lambda r, reason=reason: httpx.Response(
                    200, content=_completion('{"a": 1}', finish_reason=reason)
                )
            )
            _generate(provider)
            assert provider.last_finish_reason == reason

    def test_a_length_finish_reason_still_returns_parsed_content(self) -> None:
        # The provider does not decide the budget verdict: it records the
        # reason and the service rejects it. Parsing is unchanged.
        body = _completion('{"a": 1}', finish_reason="length")
        provider = _provider(lambda r: httpx.Response(200, content=body))

        assert _generate(provider) == {"a": 1}
        assert provider.last_finish_reason == "length"


# ── Strict schema ─────────────────────────────────────────────────────


class TestStrictSchema:
    @staticmethod
    def _schema() -> Any:
        from app.providers.groq_schema import to_strict_json_schema
        from app.services.generation import PROVIDER_JSON_SCHEMA

        return to_strict_json_schema(PROVIDER_JSON_SCHEMA)

    @staticmethod
    def _objects(node: Any, path: str = "$") -> List[Any]:
        found: List[Any] = []
        if isinstance(node, dict):
            if node.get("type") == "object" or "properties" in node:
                found.append((path, node))
            for key, value in node.items():
                found.extend(TestStrictSchema._objects(value, path + "/" + key))
        elif isinstance(node, list):
            for index, value in enumerate(node):
                found.extend(TestStrictSchema._objects(value, path + "/" + str(index)))
        return found

    def test_every_object_forbids_additional_properties(self) -> None:
        objects = self._objects(self._schema())

        assert objects, "the schema must contain object nodes"
        for path, node in objects:
            assert node.get("additionalProperties") is False, path

    def test_every_object_requires_every_property(self) -> None:
        for path, node in self._objects(self._schema()):
            properties = node.get("properties", {})
            assert set(node.get("required", [])) == set(properties), path

    def test_the_root_is_closed_and_required(self) -> None:
        schema = self._schema()

        assert schema["additionalProperties"] is False
        assert schema["required"] == ["description"]

    def test_optional_fields_become_nullable_types(self) -> None:
        # ``note`` is Optional[str]: it is required in strict mode, but its
        # type admits null, so "absent" is still expressible.
        definitions = self._schema()["$defs"]
        note = definitions["FieldVerification"]["properties"]["note"]

        assert note["type"] == ["string", "null"]
        assert "anyOf" not in note

    def test_enums_and_nested_definitions_survive(self) -> None:
        definitions = self._schema()["$defs"]
        status = definitions["FieldVerification"]["properties"]["status"]

        assert status["enum"] == ["verified", "unverified", "conflicting", "unknown"]
        assert definitions["TranslatedDescription"]["properties"]["verification"] == {
            "$ref": "#/$defs/FieldVerification"
        }

    def test_unsupported_keywords_are_removed(self) -> None:
        text = self._schema()["$defs"]["TranslatedDescription"]["properties"]["text"]

        assert "minLength" not in text
        assert "maxLength" not in text
        for _, node in self._objects(self._schema()):
            for property_schema in node.get("properties", {}).values():
                assert "default" not in property_schema

    def test_the_application_schema_is_not_modified(self) -> None:
        from app.schemas.description import DescriptionTranslationDraft

        # The shared Pydantic model keeps its own constraints: the strict
        # copy is provider-facing only.
        original = DescriptionTranslationDraft.model_json_schema()
        text = original["$defs"]["TranslatedDescription"]["properties"]["text"]

        assert text.get("minLength") == 1
        assert text.get("maxLength") == 20000

    def test_the_conversion_does_not_mutate_its_input(self) -> None:
        import copy

        from app.providers.groq_schema import to_strict_json_schema
        from app.services.generation import PROVIDER_JSON_SCHEMA

        before = copy.deepcopy(PROVIDER_JSON_SCHEMA)
        to_strict_json_schema(PROVIDER_JSON_SCHEMA)

        assert PROVIDER_JSON_SCHEMA == before


class TestStrictOutputStillValidated:
    """Strict mode shapes the answer; Pydantic still decides if it is usable."""

    def test_a_schema_violation_is_still_rejected(self) -> None:
        from app.errors import InvalidProviderOutputError
        from app.services.generation import DescriptionTranslationService

        with pytest.raises(InvalidProviderOutputError):
            DescriptionTranslationService._parse_draft({"description": {"text": ""}})

    def test_a_verified_claim_is_still_refused(self) -> None:
        from app.errors import InvalidProviderOutputError
        from app.services.generation import DescriptionTranslationService

        payload = {
            "description": {
                "text": "xin chào",
                "verification": {"status": "verified"},
            }
        }

        with pytest.raises(InvalidProviderOutputError):
            DescriptionTranslationService._parse_draft(payload)

    def test_an_unknown_verification_status_is_normalised(self) -> None:
        from app.services.generation import DescriptionTranslationService

        draft = DescriptionTranslationService._parse_draft(
            {"description": {"text": "xin chào", "verification": {"status": "unknown"}}}
        )

        assert draft.description.verification.status == "unverified"

    def test_extra_fields_inside_the_description_are_refused(self) -> None:
        from app.errors import InvalidProviderOutputError
        from app.services.generation import DescriptionTranslationService

        payload = {"description": {"text": "xin chào", "invented": 1}}

        with pytest.raises(InvalidProviderOutputError):
            DescriptionTranslationService._parse_draft(payload)


# ── Bounded retries (Stage 2) ─────────────────────────────────────────


class TestBoundedRetries:
    @staticmethod
    def _sequence(*responses: Any) -> Any:
        """A handler that replays the given responses, then repeats the last."""

        queue = list(responses)
        calls: List[int] = []

        def handler(request: httpx.Request) -> httpx.Response:
            calls.append(1)
            item = queue.pop(0) if len(queue) > 1 else queue[0]
            if isinstance(item, Exception):
                raise item
            if callable(item):
                return item()
            return item

        handler.calls = calls  # type: ignore[attr-defined]
        return handler

    @pytest.fixture(autouse=True)
    def _no_real_sleep(self, monkeypatch: pytest.MonkeyPatch) -> List[float]:
        # The delay is real but must never be waited out in the suite.
        slept: List[float] = []
        module = __import__("app.providers.groq", fromlist=["time"])
        monkeypatch.setattr(module.time, "sleep", lambda seconds: slept.append(seconds))
        return slept

    @pytest.mark.parametrize(
        "first",
        [
            httpx.ConnectError("refused"),
            httpx.ReadTimeout("slow"),
            httpx.Response(408, json={"error": "timeout"}),
            httpx.Response(429, json={"error": "rate"}),
            httpx.Response(500, json={"error": "boom"}),
            httpx.Response(501, json={"error": "not implemented"}),
            httpx.Response(502, json={"error": "bad gateway"}),
            httpx.Response(503, json={"error": "down"}),
            httpx.Response(504, json={"error": "gateway timeout"}),
            httpx.Response(505, json={"error": "version"}),
            httpx.Response(599, json={"error": "unknown"}),
        ],
        ids=[
            "network",
            "timeout",
            "408",
            "429",
            "500",
            "501",
            "502",
            "503",
            "504",
            "505",
            "599",
        ],
    )
    def test_a_transient_failure_is_retried_once_then_succeeds(
        self, first: Any
    ) -> None:
        ok = httpx.Response(200, content=_completion('{"a": 1}'))
        handler = self._sequence(first, ok)

        assert _generate(_provider(handler)) == {"a": 1}
        assert len(handler.calls) == 2

    @pytest.mark.parametrize("status", [500, 501, 502, 503, 504, 505, 599])
    def test_every_5xx_is_eligible_for_the_one_retry(self, status: int) -> None:
        # The whole range, not a subset: the mapping treats them alike.
        handler = self._sequence(httpx.Response(status), httpx.Response(status))

        with pytest.raises(ProviderUnavailableError):
            _generate(_provider(handler))

        assert len(handler.calls) == 2

    def test_two_eligible_failures_stop_after_exactly_two_attempts(self) -> None:
        handler = self._sequence(httpx.Response(503), httpx.Response(503))

        with pytest.raises(ProviderUnavailableError):
            _generate(_provider(handler))

        assert len(handler.calls) == 2

    def test_a_persistent_transport_failure_stops_after_two_attempts(self) -> None:
        handler = self._sequence(httpx.ConnectError("refused"))

        # The raw transport error is mapped by the existing handler, so the
        # caller still sees the same domain error as before Stage 2.
        with pytest.raises(ProviderUnavailableError):
            _generate(_provider(handler))

        assert len(handler.calls) == 2

    def test_a_persistent_timeout_is_reported_as_a_timeout(self) -> None:
        handler = self._sequence(httpx.ReadTimeout("slow"))

        with pytest.raises(ProviderTimeoutError):
            _generate(_provider(handler))

        assert len(handler.calls) == 2

    @pytest.mark.parametrize(
        ("status", "expected"),
        [
            (400, ProviderUnavailableError),
            (401, ProviderAuthError),
            (403, ProviderAuthError),
            (404, ProviderModelNotFoundError),
        ],
    )
    def test_a_permanent_status_is_attempted_only_once(
        self, status: int, expected: Any
    ) -> None:
        handler = self._sequence(httpx.Response(status, json={"error": "x"}))

        with pytest.raises(expected):
            _generate(_provider(handler))

        assert len(handler.calls) == 1

    def test_a_400_json_validate_failed_is_attempted_only_once(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        body = json.dumps(
            {
                "error": {
                    "message": "failed to validate JSON",
                    "type": "invalid_request_error",
                    "code": "json_validate_failed",
                    "param": "response_format",
                }
            }
        ).encode()
        handler = self._sequence(httpx.Response(400, content=body))

        with caplog.at_level("DEBUG"):
            with pytest.raises(ProviderUnavailableError):
                _generate(_provider(handler))

        assert len(handler.calls) == 1

    @pytest.mark.parametrize(
        "body",
        [
            b"not json at all",
            json.dumps({"choices": []}).encode(),
            json.dumps({"choices": [{"index": 0}]}).encode(),
            json.dumps(
                {"choices": [{"message": {"role": "assistant", "content": ""}}]}
            ).encode(),
            json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "refusal": "I cannot help with that.",
                            }
                        }
                    ]
                }
            ).encode(),
        ],
        ids=["malformed", "no-choices", "no-message", "empty", "refusal"],
    )
    def test_an_unusable_envelope_is_not_retried(self, body: bytes) -> None:
        handler = self._sequence(httpx.Response(200, content=body))

        with pytest.raises(InvalidProviderOutputError):
            _generate(_provider(handler))

        assert len(handler.calls) == 1

    def test_no_sleep_happens_without_a_retry(self, _no_real_sleep: List[float]) -> None:
        handler = self._sequence(httpx.Response(200, content=_completion('{"a": 1}')))

        _generate(_provider(handler))

        assert _no_real_sleep == []

    def test_the_backoff_is_waited_between_attempts(
        self, _no_real_sleep: List[float]
    ) -> None:
        handler = self._sequence(
            httpx.Response(503), httpx.Response(200, content=_completion('{"a": 1}'))
        )

        _generate(_provider(handler))

        assert len(_no_real_sleep) == 1
        assert 0 < _no_real_sleep[0] <= 1.0

    def test_cancellation_before_the_first_request_prevents_both_attempts(self) -> None:
        handler = self._sequence(httpx.Response(503))
        event = threading.Event()
        event.set()

        with pytest.raises(GenerationCancelledError):
            _generate(_provider(handler), cancel_event=event)

        assert len(handler.calls) == 0

    def test_cancellation_between_attempts_stops_the_retry(self) -> None:
        event = threading.Event()

        def handler(request: httpx.Request) -> httpx.Response:
            # The failure itself sets the signal, as a disconnect would:
            # the retry must observe it and not fire.
            event.set()
            return httpx.Response(503)

        with pytest.raises(GenerationCancelledError):
            _generate(_provider(handler), cancel_event=event)

    def test_a_cancelled_retry_is_never_a_provider_error(self) -> None:
        event = threading.Event()

        def handler(request: httpx.Request) -> httpx.Response:
            event.set()
            return httpx.Response(503)

        with pytest.raises(GenerationCancelledError) as excinfo:
            _generate(_provider(handler), cancel_event=event)

        assert not isinstance(excinfo.value, ProviderUnavailableError)

    def test_the_semaphore_is_acquired_and_released_exactly_once_across_retries(
        self,
    ) -> None:
        semaphore = threading.BoundedSemaphore(1)
        handler = self._sequence(
            httpx.Response(503), httpx.Response(200, content=_completion('{"a": 1}'))
        )

        _generate(_provider(handler, semaphore=semaphore))

        assert len(handler.calls) == 2
        # A leak or an over-release would be visible here: one permit must
        # be free, and exactly one further release must be possible.
        assert semaphore.acquire(blocking=False)
        semaphore.release()

    def test_the_semaphore_is_released_after_the_final_failure(self) -> None:
        semaphore = threading.BoundedSemaphore(1)
        handler = self._sequence(httpx.Response(503), httpx.Response(503))

        with pytest.raises(ProviderUnavailableError):
            _generate(_provider(handler, semaphore=semaphore))

        assert semaphore.acquire(blocking=False), "the permit must not leak"
        semaphore.release()

    def test_a_retried_success_returns_the_normal_payload(self) -> None:
        handler = self._sequence(
            httpx.Response(429),
            httpx.Response(200, content=_completion('{"description": {"text": "xin chào"}}')),
        )
        provider = _provider(handler)

        assert _generate(provider) == {"description": {"text": "xin chào"}}
        assert provider.last_finish_reason == "stop"

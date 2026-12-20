"""Readiness-endpoint tests.

These cover the documented readiness contract:

* ``GET /ready`` returns HTTP 200 when the AI feature is **disabled
  intentionally** — the service is healthy and correctly configured to
  do nothing, and the endpoint says so explicitly.
* ``GET /ready`` returns HTTP 200 when AI is enabled and every required
  dependency is available.
* ``GET /ready`` returns HTTP 503 when AI is enabled but a required
  dependency is missing or unavailable.
* The endpoint never triggers inference and never calls Steam.
* The response carries no secret, no internal URL and no configuration
  value.
* ``GET /health`` is unaffected — it remains a liveness check.

Every provider call is mocked with ``httpx.MockTransport``: no socket is
ever opened, no model is ever loaded and no external API is ever
called. The session-wide egress guard in ``conftest.py`` would fail the
test loudly if a real request were attempted.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Dict, List

import httpx
import pytest
from fastapi.testclient import TestClient

from app.providers.ollama import TAGS_PATH, OllamaProvider
from app.readiness import (
    CHECK_AI_GENERATION,
    CHECK_INTERNAL_TOKEN,
    CHECK_PROVIDER_AVAILABILITY,
    CHECK_PROVIDER_CONFIGURATION,
    CHECK_STEAM_CONFIGURATION,
    CODE_AI_DISABLED,
    CODE_INTERNAL_TOKEN_NOT_CONFIGURED,
    CODE_OK,
    CODE_PROVIDER_AVAILABLE,
    CODE_PROVIDER_MODEL_NOT_FOUND,
    CODE_PROVIDER_NOT_CONFIGURED,
    CODE_PROVIDER_UNAVAILABLE,
    CODE_STEAM_NOT_CONFIGURED,
    STATUS_DISABLED,
    STATUS_FAILED,
    STATUS_OK,
)


# ── Helpers ───────────────────────────────────────────────────────────────


class _Recorder:
    """Records every request the mock transport receives."""

    def __init__(self) -> None:
        self.requests: List[httpx.Request] = []

    @property
    def paths(self) -> List[str]:
        return [request.url.path for request in self.requests]


def _tags_responder(recorder: _Recorder) -> Any:
    """A handler that answers ``/api/tags`` with the configured model."""

    def handler(request: httpx.Request) -> httpx.Response:
        recorder.requests.append(request)
        return httpx.Response(200, json={"models": [{"name": "qwen3:8b"}]})

    return handler


def _provider(handler: Any) -> OllamaProvider:
    """Build a provider wired to a mock transport."""

    transport = httpx.MockTransport(handler)
    client = httpx.Client(transport=transport)
    return OllamaProvider(
        client=client,
        base_url="http://127.0.0.1:11434",
        model_id="qwen3:8b",
        request_timeout_seconds=30,
        connect_timeout_seconds=5,
        tags_timeout_seconds=10,
    )


def _check(body: Dict[str, Any], name: str) -> Dict[str, Any]:
    """Return the check with the given name from a readiness payload."""

    matches = [c for c in body["checks"] if c["name"] == name]
    assert matches, f"check {name!r} missing from {body['checks']!r}"
    return matches[0]


@contextmanager
def _build_client(**env: str) -> Any:
    """Build a client against a freshly-built app with the given env.

    The app's lifespan is entered, so ``app.state`` is populated exactly
    as it is in production.
    """

    from app.main import create_app

    with TestClient(create_app()) as test_client:
        yield test_client


@contextmanager
def _client_with_mock_provider(
    *,
    handler: Any = None,
) -> Any:
    """Build a client whose provider answers the availability probe.

    Injecting a mock provider isolates the condition under test: without
    it, the provider probe would attempt a real connection and be
    stopped by the session-wide egress guard, which would mask the
    condition the test is actually about.

    The mock provider is installed **after** the lifespan has run, so
    the lifespan's own provider — which is wired to a real HTTP client —
    is replaced rather than restored.
    """

    from app.main import create_app

    if handler is None:
        handler = _tags_responder(_Recorder())

    with TestClient(create_app()) as test_client:
        test_client.app.state.structured_provider = _provider(handler)
        yield test_client


# ── State 1: AI disabled intentionally ────────────────────────────────────


class TestAiDisabled:
    """AI disabled intentionally -> ready, and explicitly so."""

    def test_returns_200(self, client: TestClient) -> None:
        response = client.get("/ready")
        assert response.status_code == 200

    def test_reports_ready(self, client: TestClient) -> None:
        body = client.get("/ready").json()
        assert body["ready"] is True
        assert body["status"] == "ready"

    def test_reports_ai_generation_disabled_explicitly(
        self, client: TestClient
    ) -> None:
        body = client.get("/ready").json()
        assert body["ai_generation_enabled"] is False

        check = _check(body, CHECK_AI_GENERATION)
        assert check["status"] == STATUS_DISABLED
        assert check["code"] == CODE_AI_DISABLED

    def test_does_not_contact_the_provider(self, client: TestClient) -> None:
        # The provider is never initialised when AI is disabled, so the
        # readiness endpoint must not have caused it to be created or
        # contacted. The egress guard would fail the test if a real
        # request had been attempted.
        response = client.get("/ready")
        assert response.status_code == 200

    def test_does_not_report_a_failed_check(self, client: TestClient) -> None:
        # A disabled service is healthy. It must not carry a "failed"
        # check, because an orchestrator would read that as a fault.
        body = client.get("/ready").json()
        for check in body["checks"]:
            assert check["status"] != STATUS_FAILED

    def test_reports_only_the_ai_generation_check(self, client: TestClient) -> None:
        # The provider and Steam are not evaluated at all when AI is
        # off, so their checks are not reported.
        body = client.get("/ready").json()
        names = {c["name"] for c in body["checks"]}
        assert names == {CHECK_AI_GENERATION}

    def test_is_ready_without_a_token_or_a_provider(
        self, client: TestClient
    ) -> None:
        # The default fixture clears every settings env var, so the
        # token is empty and no provider exists. Readiness must still be
        # 200: the service is correctly configured to do nothing.
        body = client.get("/ready").json()
        assert body["ready"] is True


# ── State 2: AI enabled and ready ────────────────────────────────────────


class TestAiEnabledAndReady:
    """AI enabled with every dependency available -> ready."""

    @pytest.fixture
    def ready_client(self, set_env: Any) -> Any:
        """A client whose provider answers the availability probe."""

        set_env(
            AI_GENERATION_ENABLED="true",
            INTERNAL_SERVICE_TOKEN="server-side-secret-12345",
            STEAM_RETRIEVAL_ENABLED="true",
        )
        recorder = _Recorder()

        with _client_with_mock_provider(
            handler=_tags_responder(recorder)
        ) as test_client:
            yield test_client, recorder

    def test_returns_200(self, ready_client: Any) -> None:
        test_client, _ = ready_client
        assert test_client.get("/ready").status_code == 200

    def test_reports_ready(self, ready_client: Any) -> None:
        test_client, _ = ready_client
        body = test_client.get("/ready").json()
        assert body["ready"] is True
        assert body["status"] == "ready"
        assert body["ai_generation_enabled"] is True

    def test_reports_every_check_as_ok(self, ready_client: Any) -> None:
        test_client, _ = ready_client
        body = test_client.get("/ready").json()

        for name in (
            CHECK_AI_GENERATION,
            CHECK_INTERNAL_TOKEN,
            CHECK_PROVIDER_CONFIGURATION,
            CHECK_STEAM_CONFIGURATION,
        ):
            check = _check(body, name)
            assert check["status"] == STATUS_OK, name
            assert check["code"] == CODE_OK, name

        # The provider's availability check carries its own success code.
        availability = _check(body, CHECK_PROVIDER_AVAILABILITY)
        assert availability["status"] == STATUS_OK
        assert availability["code"] == CODE_PROVIDER_AVAILABLE

    def test_probes_the_provider_availability(
        self, ready_client: Any
    ) -> None:
        test_client, recorder = ready_client
        test_client.get("/ready")

        # Only the availability probe is called. The chat endpoint would
        # mean an inference, which readiness must never trigger.
        assert recorder.paths == [TAGS_PATH]

    def test_does_not_call_steam(self, ready_client: Any) -> None:
        test_client, recorder = ready_client
        test_client.get("/ready")

        # The Steam retriever is configured, but readiness never probes
        # it: only the provider's own preflight is called.
        assert all("steampowered" not in str(r.url) for r in recorder.requests)

    def test_repeated_calls_do_not_multiply_the_probe(
        self, ready_client: Any
    ) -> None:
        test_client, recorder = ready_client
        test_client.get("/ready")
        test_client.get("/ready")
        test_client.get("/ready")

        # The provider caches its availability probe, so repeated
        # readiness checks do not multiply the round-trips.
        assert len(recorder.requests) == 1


# ── State 3: AI enabled but not ready ────────────────────────────────────


class TestAiEnabledButNotReady:
    """AI enabled with a broken dependency -> not ready."""

    def test_missing_internal_token_is_not_ready(
        self, set_env: Any
    ) -> None:
        set_env(
            AI_GENERATION_ENABLED="true",
            STEAM_RETRIEVAL_ENABLED="true",
        )
        with _client_with_mock_provider() as test_client:
            response = test_client.get("/ready")

        assert response.status_code == 503
        body = response.json()
        assert body["ready"] is False
        assert body["status"] == "not_ready"

        check = _check(body, CHECK_INTERNAL_TOKEN)
        assert check["status"] == STATUS_FAILED
        assert check["code"] == CODE_INTERNAL_TOKEN_NOT_CONFIGURED

    def test_disabled_steam_retrieval_is_not_ready(
        self, set_env: Any
    ) -> None:
        # AI is enabled but Steam is not, so the translation path has no
        # English source and can never complete a generation.
        set_env(
            AI_GENERATION_ENABLED="true",
            INTERNAL_SERVICE_TOKEN="server-side-secret-12345",
            STEAM_RETRIEVAL_ENABLED="false",
        )
        with _client_with_mock_provider() as test_client:
            response = test_client.get("/ready")

        assert response.status_code == 503
        body = response.json()
        assert body["ready"] is False

        check = _check(body, CHECK_STEAM_CONFIGURATION)
        assert check["status"] == STATUS_FAILED
        assert check["code"] == CODE_STEAM_NOT_CONFIGURED

    def test_unavailable_provider_is_not_ready(self, set_env: Any) -> None:
        set_env(
            AI_GENERATION_ENABLED="true",
            INTERNAL_SERVICE_TOKEN="server-side-secret-12345",
            STEAM_RETRIEVAL_ENABLED="true",
        )

        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("connection refused")

        with _client_with_mock_provider(handler=handler) as test_client:
            response = test_client.get("/ready")

        assert response.status_code == 503
        body = response.json()
        assert body["ready"] is False

        check = _check(body, CHECK_PROVIDER_AVAILABILITY)
        assert check["status"] == STATUS_FAILED
        assert check["code"] == CODE_PROVIDER_UNAVAILABLE

    def test_missing_model_is_not_ready(self, set_env: Any) -> None:
        set_env(
            AI_GENERATION_ENABLED="true",
            INTERNAL_SERVICE_TOKEN="server-side-secret-12345",
            STEAM_RETRIEVAL_ENABLED="true",
        )

        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"models": [{"name": "llama3:8b"}]})

        with _client_with_mock_provider(handler=handler) as test_client:
            response = test_client.get("/ready")

        assert response.status_code == 503
        body = response.json()
        assert body["ready"] is False

        check = _check(body, CHECK_PROVIDER_AVAILABILITY)
        assert check["status"] == STATUS_FAILED
        assert check["code"] == CODE_PROVIDER_MODEL_NOT_FOUND

    def test_provider_timeout_is_not_ready(self, set_env: Any) -> None:
        set_env(
            AI_GENERATION_ENABLED="true",
            INTERNAL_SERVICE_TOKEN="server-side-secret-12345",
            STEAM_RETRIEVAL_ENABLED="true",
        )

        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("too slow")

        with _client_with_mock_provider(handler=handler) as test_client:
            response = test_client.get("/ready")

        assert response.status_code == 503
        body = response.json()
        assert body["ready"] is False

        check = _check(body, CHECK_PROVIDER_AVAILABILITY)
        assert check["status"] == STATUS_FAILED

    def test_unsupported_provider_is_not_ready(self, set_env: Any) -> None:
        # ``gemini`` is still a parseable setting, but the backend no
        # longer exists, so it fails closed.
        set_env(
            AI_GENERATION_ENABLED="true",
            INTERNAL_SERVICE_TOKEN="server-side-secret-12345",
            STEAM_RETRIEVAL_ENABLED="true",
            LLM_PROVIDER="gemini",
        )
        with _client_with_mock_provider() as test_client:
            response = test_client.get("/ready")

        assert response.status_code == 503
        body = response.json()
        assert body["ready"] is False

        check = _check(body, CHECK_PROVIDER_CONFIGURATION)
        assert check["status"] == STATUS_FAILED
        assert check["code"] == CODE_PROVIDER_NOT_CONFIGURED


# ── Safety of the response ───────────────────────────────────────────────


class TestResponseSafety:
    """The response never carries a secret or a configuration value."""

    def test_does_not_leak_the_internal_token(self, set_env: Any) -> None:
        token = "super-secret-internal-token-value"
        set_env(
            AI_GENERATION_ENABLED="true",
            INTERNAL_SERVICE_TOKEN=token,
            STEAM_RETRIEVAL_ENABLED="true",
        )
        with _client_with_mock_provider() as test_client:
            body = test_client.get("/ready").text

        assert token not in body

    def test_does_not_leak_the_provider_base_url(self, set_env: Any) -> None:
        set_env(
            AI_GENERATION_ENABLED="true",
            INTERNAL_SERVICE_TOKEN="server-side-secret-12345",
            STEAM_RETRIEVAL_ENABLED="true",
            OLLAMA_BASE_URL="http://192.168.1.50:11434",
        )
        with _client_with_mock_provider() as test_client:
            body = test_client.get("/ready").text

        assert "192.168.1.50" not in body
        assert "11434" not in body

    def test_does_not_leak_the_model_id(self, set_env: Any) -> None:
        set_env(
            AI_GENERATION_ENABLED="true",
            INTERNAL_SERVICE_TOKEN="server-side-secret-12345",
            STEAM_RETRIEVAL_ENABLED="true",
            OLLAMA_MODEL_ID="a-very-secret-model-name",
        )
        with _client_with_mock_provider() as test_client:
            body = test_client.get("/ready").text

        assert "a-very-secret-model-name" not in body

    def test_carries_no_configuration_keys(self, client: TestClient) -> None:
        body = client.get("/ready").json()

        # The payload is a fixed shape: a status, two booleans and the
        # check list. No configuration field is present.
        assert set(body.keys()) == {
            "status",
            "ready",
            "ai_generation_enabled",
            "checks",
        }

        for check in body["checks"]:
            assert set(check.keys()) == {"name", "status", "code"}

    def test_does_not_leak_exception_details(self, set_env: Any) -> None:
        # A provider failure carries a message. The readiness payload
        # must carry only the stable code, never the message.
        set_env(
            AI_GENERATION_ENABLED="true",
            INTERNAL_SERVICE_TOKEN="server-side-secret-12345",
            STEAM_RETRIEVAL_ENABLED="true",
        )

        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError(
                "connection refused to http://secret-host.internal:11434"
            )

        with _client_with_mock_provider(handler=handler) as test_client:
            body = test_client.get("/ready").text

        assert "secret-host.internal" not in body
        assert "connection refused" not in body

    def test_does_not_leak_secrets_when_disabled(self, client: TestClient) -> None:
        body = client.get("/ready").json()
        for forbidden in ("token", "secret", "key", "model", "url"):
            assert forbidden not in body


# ── No inference, no external calls ──────────────────────────────────────


class TestNoSideEffects:
    """Readiness never generates anything."""

    def test_never_calls_the_chat_endpoint(self, set_env: Any) -> None:
        set_env(
            AI_GENERATION_ENABLED="true",
            INTERNAL_SERVICE_TOKEN="server-side-secret-12345",
            STEAM_RETRIEVAL_ENABLED="true",
        )
        recorder = _Recorder()

        with _client_with_mock_provider(
            handler=_tags_responder(recorder)
        ) as test_client:
            test_client.get("/ready")

        # Only the tags probe. The chat endpoint would be an inference.
        assert "/api/chat" not in recorder.paths
        assert recorder.paths == [TAGS_PATH]

    def test_does_not_change_the_feature_disabled_behaviour_of_other_routes(
        self, set_env: Any
    ) -> None:
        # The generation route's behaviour must be unchanged by the
        # readiness endpoint's existence.
        set_env(
            AI_GENERATION_ENABLED="false",
            INTERNAL_SERVICE_TOKEN="server-side-secret-12345",
        )
        with _build_client() as test_client:
            response = test_client.post(
                "/internal/descriptions/generate",
                json={"product_name": "Echoes of the Tundra"},
                headers={"X-Internal-Token": "server-side-secret-12345"},
            )

        assert response.status_code == 503
        assert response.json()["code"] == "generation_disabled"

    def test_health_endpoint_is_unaffected(self, client: TestClient) -> None:
        # The liveness endpoint keeps its own contract.
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"

    def test_readiness_does_not_require_a_token(self, client: TestClient) -> None:
        # Readiness is polled by an orchestrator, which cannot present
        # the internal token. The endpoint must be public.
        response = client.get("/ready")
        assert response.status_code == 200

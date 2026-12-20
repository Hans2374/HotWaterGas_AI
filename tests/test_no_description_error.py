"""Tests: the missing-description error classification (P2-3).

The condition under test is narrow and specific: **the Steam app
resolves, its identity matches, and it publishes no description to
translate.** That is a permanent condition — retrying cannot change it,
because the description is either published by Steam or it is not.

These tests assert both halves of the requirement:

* the condition produces its own dedicated public code, and
* it does **not** disturb any of the other Steam failure conditions,
  which must keep their existing codes and classifications.

Everything here is offline and deterministic: no Steam request is made
and no model is invoked.
"""

from __future__ import annotations

import json
from typing import Any, Dict
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.config import Settings
from app.errors import (
    SteamIdentityMismatchError,
    SteamNoDescriptionError,
    SteamNotFoundError,
    SteamRetrievalError,
)
from app.errors_http import _GENERIC_MESSAGES, register_handlers
from app.schemas.description import GenerateDescriptionRequest
from app.services.generation import DescriptionTranslationService

# ── Fixtures ──────────────────────────────────────────────────────────────

PORTAL_2_APP_ID = 620

#: A payload for an app that resolves but publishes no description at all.
NO_DESCRIPTION_PAYLOAD: Dict[str, Any] = {
    "620": {
        "success": True,
        "data": {
            "type": "game",
            "name": "Portal 2",
            "detailed_description": "",
            "about_the_game": "",
            "short_description": "",
        },
    }
}

#: A payload for an app that resolves and publishes a description.
DESCRIPTION_PAYLOAD: Dict[str, Any] = {
    "620": {
        "success": True,
        "data": {
            "type": "game",
            "name": "Portal 2",
            "detailed_description": "<p>Portal 2 is a puzzle game.</p>",
            "about_the_game": "",
            "short_description": "A puzzle game.",
        },
    }
}


class FakeProvider:
    """A structured provider that returns a canned translation."""

    def __init__(self, text: str = "Một bản dịch tiếng Việt đủ dài để qua bộ lọc.") -> None:
        self._text = text

    @property
    def model_id(self) -> str:
        return "fake-model"

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_schema: Dict[str, Any],
    ) -> Dict[str, Any]:
        return {"description": {"text": self._text}}


class FakeSteamRetriever:
    """A Steam retriever that serves a fixed payload."""

    def __init__(self, payload: Dict[str, Any]) -> None:
        self._payload = payload

    def fetch_payload(self, app_id: Any) -> Any:
        return self._payload

    def fetch(self, app_id: Any, *, product_name: str, retrieved_at: str) -> Any:
        raise AssertionError("the service must use the single-payload path")


def _settings() -> Settings:
    return Settings(
        ai_generation_enabled=True,
        llm_provider="ollama",
        internal_service_token="test-token",
        steam_retrieval_enabled=True,
    )


def _service(payload: Dict[str, Any]) -> DescriptionTranslationService:
    return DescriptionTranslationService(
        settings=_settings(),
        provider=FakeProvider(),
        steam_retriever=FakeSteamRetriever(payload),
    )


def _request() -> GenerateDescriptionRequest:
    return GenerateDescriptionRequest(
        product_name="Portal 2",
        steam_app_id=PORTAL_2_APP_ID,
    )


class _RaisingTranslationService:
    """A translation service stand-in that raises a given domain error."""

    def __init__(self, error: Exception) -> None:
        self._error = error

    def generate(self, request: GenerateDescriptionRequest):
        raise self._error


# ── The dedicated code ────────────────────────────────────────────────────


class TestTheDedicatedCode:
    """The missing-description condition produces its own public code."""

    def test_the_no_description_outcome_raises_the_dedicated_error(self) -> None:
        with pytest.raises(SteamNoDescriptionError):
            _service(NO_DESCRIPTION_PAYLOAD).generate(_request())

    def test_the_dedicated_error_carries_the_dedicated_public_code(self) -> None:
        assert SteamNoDescriptionError.public_code == "steam_no_description"

    def test_the_dedicated_error_keeps_the_502_status(self) -> None:
        # The HTTP status convention is preserved: "the upstream could not
        # give us what we needed" is a 502, exactly as before.
        assert SteamNoDescriptionError.http_status == 502

    def test_the_dedicated_error_is_a_distinct_type(self) -> None:
        # It must not be the transient Steam retrieval error, or the two
        # conditions would be indistinguishable again.
        assert SteamNoDescriptionError is not SteamRetrievalError
        assert not issubclass(SteamNoDescriptionError, SteamRetrievalError)

    def test_the_dedicated_error_records_the_outcome_for_the_logs(self) -> None:
        error = SteamNoDescriptionError()
        assert error.outcome == "no_description"

    def test_the_error_is_not_the_transient_steam_retrieval_error(self) -> None:
        # The transient Steam failure keeps its own class and code.
        assert SteamRetrievalError.public_code == "steam_unavailable"
        assert SteamRetrievalError.http_status == 502


# ── The other Steam conditions are untouched ──────────────────────────────


class TestOtherSteamConditionsAreUnchanged:
    """No other Steam condition may move as a side effect of this change."""

    def test_the_transient_steam_failure_keeps_its_code(self) -> None:
        error = SteamRetrievalError("Steam is down.", outcome="http_error")
        assert error.public_code == "steam_unavailable"
        assert error.http_status == 502

    def test_the_not_found_condition_keeps_its_code(self) -> None:
        error = SteamNotFoundError()
        assert error.public_code == "steam_not_found"
        assert error.http_status == 404

    def test_the_identity_mismatch_condition_keeps_its_code(self) -> None:
        error = SteamIdentityMismatchError()
        assert error.public_code == "steam_identity_mismatch"
        assert error.http_status == 409

    def test_an_identity_mismatch_still_raises_its_own_error(self) -> None:
        payload = {
            "620": {
                "success": True,
                "data": {"name": "A Completely Different Game"},
            }
        }
        with pytest.raises(SteamIdentityMismatchError):
            _service(payload).generate(
                GenerateDescriptionRequest(
                    product_name="Portal 2", steam_app_id=PORTAL_2_APP_ID
                )
            )

    def test_a_successful_retrieval_is_unchanged(self) -> None:
        # The ordinary path still produces a complete response.
        response = _service(DESCRIPTION_PAYLOAD).generate(_request())
        assert response.description.text
        assert response.description.word_count > 0

    def test_the_no_description_code_is_not_used_by_any_other_condition(self) -> None:
        for error in (
            SteamRetrievalError(),
            SteamNotFoundError(),
            SteamIdentityMismatchError(),
        ):
            assert error.public_code != "steam_no_description"


# ── The HTTP envelope ─────────────────────────────────────────────────────


def _app() -> FastAPI:
    app = FastAPI()
    register_handlers(app)

    @app.get("/no-description")
    def _no_description() -> None:
        raise SteamNoDescriptionError(
            "The Steam app did not publish a translatable description. "
            "Internal detail: 10.0.0.5:11434 token=abc123"
        )

    @app.get("/steam-down")
    def _steam_down() -> None:
        raise SteamRetrievalError("connection refused, secret detail")

    return app


class TestTheHttpEnvelope:
    """The public response carries the code and a safe message."""

    @pytest.fixture
    def client(self) -> TestClient:
        return TestClient(_app(), raise_server_exceptions=False)

    def test_the_status_is_preserved(self, client: TestClient) -> None:
        response = client.get("/no-description")
        assert response.status_code == 502

    def test_the_body_carries_the_dedicated_code(self, client: TestClient) -> None:
        response = client.get("/no-description")
        assert response.json()["code"] == "steam_no_description"

    def test_the_body_has_the_canonical_envelope(self, client: TestClient) -> None:
        response = client.get("/no-description")
        body = response.json()
        assert set(body) == {"code", "message"}
        assert body["message"] == _GENERIC_MESSAGES["steam_no_description"]

    def test_the_response_does_not_expose_the_internal_detail(
        self, client: TestClient
    ) -> None:
        response = client.get("/no-description")
        assert "10.0.0.5" not in response.text
        assert "11434" not in response.text
        assert "abc123" not in response.text
        assert "Internal detail" not in response.text

    def test_the_message_names_the_condition(self, client: TestClient) -> None:
        # The message must tell the admin what actually happened, so they
        # can act on it rather than retrying blindly.
        message = client.get("/no-description").json()["message"]
        assert "description" in message.lower()
        assert "translat" in message.lower()

    def test_the_transient_steam_failure_keeps_its_own_code(
        self, client: TestClient
    ) -> None:
        response = client.get("/steam-down")
        assert response.status_code == 502
        assert response.json()["code"] == "steam_unavailable"

    def test_the_two_conditions_have_different_messages(self, client: TestClient) -> None:
        no_description = client.get("/no-description").json()["message"]
        steam_down = client.get("/steam-down").json()["message"]
        assert no_description != steam_down

    def test_the_canned_message_exists(self) -> None:
        assert "steam_no_description" in _GENERIC_MESSAGES

    def test_the_route_returns_the_dedicated_code(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The full HTTP path: the route raises the dedicated error and
        # the handler turns it into the dedicated envelope.
        from fastapi.testclient import TestClient

        monkeypatch.setenv("INTERNAL_SERVICE_TOKEN", "test-internal-token-12345")
        monkeypatch.setenv("AI_GENERATION_ENABLED", "true")

        with patch("app.main.build_structured_provider") as build_mock:
            build_mock.return_value = object()
            from app.main import create_app

            app = create_app()

            with TestClient(app, raise_server_exceptions=False) as client:
                # The assignment happens INSIDE the context: the lifespan
                # attaches the real service on startup, so it would
                # otherwise overwrite the stand-in.
                app.state.translation_service = _RaisingTranslationService(
                    SteamNoDescriptionError("internal detail that must not leak")
                )

                response = client.post(
                    "/internal/descriptions/generate",
                    json={"product_name": "Portal 2", "steam_app_id": 620},
                    headers={"X-Internal-Token": "test-internal-token-12345"},
                )

        assert response.status_code == 502
        assert response.json()["code"] == "steam_no_description"
        assert "internal detail" not in response.text

    def test_the_legacy_alias_route_returns_the_same_code(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The deprecated alias serves the same handler, so it must serve
        # the same code.
        from fastapi.testclient import TestClient

        monkeypatch.setenv("INTERNAL_SERVICE_TOKEN", "test-internal-token-12345")
        monkeypatch.setenv("AI_GENERATION_ENABLED", "true")

        with patch("app.main.build_structured_provider") as build_mock:
            build_mock.return_value = object()
            from app.main import create_app

            app = create_app()

            with TestClient(app, raise_server_exceptions=False) as client:
                app.state.translation_service = _RaisingTranslationService(
                    SteamNoDescriptionError("internal detail")
                )

                response = client.post(
                    "/internal/descriptions/generate-v3",
                    json={"product_name": "Portal 2", "steam_app_id": 620},
                    headers={"X-Internal-Token": "test-internal-token-12345"},
                )

        assert response.status_code == 502
        assert response.json()["code"] == "steam_no_description"

    def test_the_error_class_carries_the_code_through_the_handler(self) -> None:
        # The handler reads the code from the exception class alone, so
        # the two can never drift apart.
        assert SteamNoDescriptionError.public_code == "steam_no_description"


# ── The description path is unaffected ────────────────────────────────────


class TestTheDescriptionPathIsUnaffected:
    """P2-1 and P2-2 must remain intact alongside this change."""

    def test_a_successful_generation_still_works(self) -> None:
        response = _service(DESCRIPTION_PAYLOAD).generate(_request())
        assert response.description.text

    def test_the_advisory_warnings_still_fire(self) -> None:
        # An English output still carries the P2-2 language warning.
        # The text must be long enough for the language heuristic to
        # pronounce a verdict at all.
        english = (
            "Portal 2 draws from the award-winning formula of innovative "
            "gameplay, story and music that earned the original Portal over "
            "70 industry accolades. The single-player portion introduces a "
            "cast of dynamic new characters and a host of fresh puzzle "
            "elements and a much larger set of devious test chambers."
        )
        service = DescriptionTranslationService(
            settings=_settings(),
            provider=FakeProvider(english),
            steam_retriever=FakeSteamRetriever(DESCRIPTION_PAYLOAD),
        )
        response = service.generate(_request())
        codes = [warning.code for warning in response.warnings]
        assert "output_language_unverified" in codes

    def test_the_prompt_still_carries_no_product_name(self) -> None:
        # P2-1: the product name never reaches the model as a structured
        # field. The name may legitimately appear inside the *description
        # body* — that is the source text, which is exactly what must be
        # translated — so the boundary is the structured field, not a
        # substring of the source.
        recorded: Dict[str, Any] = {}

        class RecordingProvider(FakeProvider):
            def generate_structured(
                self,
                *,
                system_prompt: str,
                user_prompt: str,
                json_schema: Dict[str, Any],
            ) -> Dict[str, Any]:
                recorded["user_prompt"] = user_prompt
                recorded["system_prompt"] = system_prompt
                return {"description": {"text": "Một bản dịch."}}

        service = DescriptionTranslationService(
            settings=_settings(),
            provider=RecordingProvider(),
            steam_retriever=FakeSteamRetriever(DESCRIPTION_PAYLOAD),
        )
        service.generate(_request())

        user_prompt = recorded["user_prompt"]

        # The structured product-name field is gone.
        assert "Tên sản phẩm" not in user_prompt
        assert "- Tên sản phẩm:" not in user_prompt

        # No other structured metadata slipped in either.
        assert "steam_app_id" not in user_prompt
        assert "App ID" not in user_prompt
        assert "release_date" not in user_prompt
        assert "system_requirements" not in user_prompt


# ── The error taxonomy stays closed ──────────────────────────────────────


class TestTheErrorTaxonomy:
    """Every public code still has exactly one canned message."""

    def test_every_steam_code_has_a_canned_message(self) -> None:
        for code in (
            "steam_unavailable",
            "steam_no_description",
            "steam_not_found",
            "steam_identity_mismatch",
        ):
            assert code in _GENERIC_MESSAGES, code

    def test_the_canned_messages_are_distinct(self) -> None:
        codes = (
            "steam_unavailable",
            "steam_no_description",
            "steam_not_found",
            "steam_identity_mismatch",
        )
        messages = [_GENERIC_MESSAGES[code] for code in codes]
        assert len(set(messages)) == len(messages)

    def test_the_envelope_is_valid_json(self) -> None:
        # The envelope is the canonical {"code", "message"} shape.
        body = json.dumps(
            {"code": "steam_no_description", "message": "safe."}
        )
        assert json.loads(body)["code"] == "steam_no_description"

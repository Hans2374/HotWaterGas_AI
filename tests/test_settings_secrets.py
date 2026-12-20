"""Regression tests for secret handling in the settings model.

The independent review found that ``Settings.__repr__`` masked the secrets
but ``model_dump()`` and ``model_dump_json()`` did not, so a structured log
or an error report that dumped the settings would have leaked
``GROQ_API_KEY`` and ``INTERNAL_SERVICE_TOKEN``.

Sentinel values are used throughout - never a real credential - and each
test asserts both halves of the contract: the secret is absent from every
representation, and it is still readable through the attribute the
application actually uses.
"""

from __future__ import annotations

import pytest

from app.config import Settings

KEY_SENTINEL = "SENTINEL-groq-key-not-a-real-credential"
TOKEN_SENTINEL = "SENTINEL-internal-token-not-a-real-credential"


@pytest.fixture
def secret_settings() -> Settings:
    return Settings(
        groq_api_key=KEY_SENTINEL,
        internal_service_token=TOKEN_SENTINEL,
    )


def _sentinel(field: str) -> str:
    return KEY_SENTINEL if field == "groq_api_key" else TOKEN_SENTINEL


class TestSecretsAreNeverSerialized:
    @pytest.mark.parametrize("field", ["groq_api_key", "internal_service_token"])
    def test_repr_is_masked(self, secret_settings: Settings, field: str) -> None:
        assert _sentinel(field) not in repr(secret_settings)

    @pytest.mark.parametrize("field", ["groq_api_key", "internal_service_token"])
    def test_model_dump_is_masked(self, secret_settings: Settings, field: str) -> None:
        dumped = secret_settings.model_dump()
        assert _sentinel(field) not in str(dumped)
        assert dumped[field] in ("", "***")

    @pytest.mark.parametrize("field", ["groq_api_key", "internal_service_token"])
    def test_model_dump_json_is_masked(self, secret_settings: Settings, field: str) -> None:
        dumped = secret_settings.model_dump_json()
        sentinel = _sentinel(field)
        assert sentinel not in dumped
        assert f'"{field}":"{sentinel}"' not in dumped

    def test_a_full_dump_has_no_sentinel(self, secret_settings: Settings) -> None:
        blob = " ".join(
            [
                repr(secret_settings),
                str(secret_settings.model_dump()),
                secret_settings.model_dump_json(),
                str(secret_settings.model_dump(mode="json")),
            ]
        )
        assert KEY_SENTINEL not in blob
        assert TOKEN_SENTINEL not in blob


class TestSecretsRemainUsable:
    def test_the_attribute_returns_the_real_value(self, secret_settings: Settings) -> None:
        # This is what builds the Authorization header and what the auth
        # dependency compares against.
        assert secret_settings.groq_api_key == KEY_SENTINEL
        assert secret_settings.internal_service_token == TOKEN_SENTINEL

    def test_the_value_is_still_a_plain_string(self, secret_settings: Settings) -> None:
        # The auth dependency calls .encode() and hmac.compare_digest on it.
        token = secret_settings.internal_service_token
        assert isinstance(token, str)
        assert token.encode("utf-8") == TOKEN_SENTINEL.encode("utf-8")

    def test_an_unset_secret_stays_empty(self) -> None:
        settings = Settings(groq_api_key="", internal_service_token="")
        assert settings.groq_api_key == ""
        assert settings.internal_service_token == ""
        assert settings.model_dump()["groq_api_key"] == ""
        assert settings.model_dump()["internal_service_token"] == ""

    def test_environment_loading_still_works(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("GROQ_API_KEY", KEY_SENTINEL)
        monkeypatch.setenv("INTERNAL_SERVICE_TOKEN", TOKEN_SENTINEL)
        settings = Settings()
        assert settings.groq_api_key == KEY_SENTINEL
        assert settings.internal_service_token == TOKEN_SENTINEL
        assert KEY_SENTINEL not in settings.model_dump_json()


class TestTheAuthPathStillWorks:
    def test_a_valid_internal_token_is_accepted(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # End-to-end proof that the masking did not break authentication.
        from fastapi.testclient import TestClient

        from app.main import create_app

        monkeypatch.setenv("INTERNAL_SERVICE_TOKEN", TOKEN_SENTINEL)
        with TestClient(create_app()) as client:
            response = client.post(
                "/internal/descriptions/generate",
                json={"product_name": "Portal 2", "steam_app_id": 620},
                headers={"X-Internal-Token": TOKEN_SENTINEL},
            )
        # Accepted, so no longer 401. Generation is disabled by default,
        # so the expected outcome is the 503 for that.
        assert response.status_code != 401

    def test_a_wrong_internal_token_is_still_rejected(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from fastapi.testclient import TestClient

        from app.main import create_app

        monkeypatch.setenv("INTERNAL_SERVICE_TOKEN", TOKEN_SENTINEL)
        with TestClient(create_app()) as client:
            response = client.post(
                "/internal/descriptions/generate",
                json={"product_name": "Portal 2", "steam_app_id": 620},
                headers={"X-Internal-Token": "wrong"},
            )
        assert response.status_code == 401

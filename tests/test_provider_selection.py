"""Provider-selection and Groq readiness tests.

Pins the selection contract: exactly one provider is built for the selected
backend, an unsupported value fails closed, and there is **no** automatic
fallback to Ollama. It also pins the readiness verdict when Groq is
selected, including the missing-credential case, which must be a readiness
failure rather than a startup crash.

No real request is made anywhere in this module.
"""

from __future__ import annotations

import pytest

from app.config import Settings
from app.errors import MissingOllamaConfigError
from app.providers import build_structured_provider
from app.providers.groq import GroqProvider
from app.providers.ollama import OllamaProvider
from app.readiness import (
    CHECK_PROVIDER_CONFIGURATION,
    CODE_PROVIDER_NOT_CONFIGURED,
    STATUS_FAILED,
    STATUS_OK,
    evaluate_readiness,
)

API_KEY = "test-key-not-a-real-credential"
MODEL_ID = "test/model-a"


def _settings(**overrides: object) -> Settings:
    return Settings(**overrides)  # type: ignore[arg-type]


class TestProviderSelection:
    def test_groq_selects_the_groq_provider(self) -> None:
        provider = build_structured_provider(
            _settings(llm_provider="groq", groq_api_key=API_KEY, groq_model_id=MODEL_ID)
        )
        assert isinstance(provider, GroqProvider)

    def test_ollama_selects_the_ollama_provider(self) -> None:
        provider = build_structured_provider(_settings(llm_provider="ollama"))
        assert isinstance(provider, OllamaProvider)

    def test_an_unsupported_provider_fails_closed(self) -> None:
        with pytest.raises(MissingOllamaConfigError):
            build_structured_provider(_settings(llm_provider="gemini"))

    def test_groq_never_falls_back_to_ollama(self) -> None:
        # A Groq selection with no credential must raise, NOT quietly
        # build an Ollama provider. A fallback would hide a misconfigured
        # deployment behind a working local server.
        with pytest.raises(Exception) as excinfo:
            build_structured_provider(
                _settings(llm_provider="groq", groq_api_key="", groq_model_id=MODEL_ID)
            )
        assert not isinstance(excinfo.value, AssertionError)
        # And specifically: it is not an OllamaProvider.
        assert not isinstance(getattr(excinfo, "value", None), OllamaProvider)

    def test_groq_is_an_accepted_provider_value(self) -> None:
        assert _settings(llm_provider="groq").llm_provider == "groq"

    def test_an_unknown_provider_value_is_rejected_by_validation(self) -> None:
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            _settings(llm_provider="not-a-provider")


class TestGroqReadiness:
    def test_groq_with_a_provider_is_configured(self) -> None:
        settings = _settings(
            llm_provider="groq",
            groq_api_key=API_KEY,
            groq_model_id=MODEL_ID,
            ai_generation_enabled=True,
            steam_retrieval_enabled=True,
        )
        provider = build_structured_provider(settings)

        report = evaluate_readiness(settings=settings, provider=provider, steam_retriever=object())

        check = next(c for c in report.checks if c.name == CHECK_PROVIDER_CONFIGURATION)
        assert check.status == STATUS_OK
        provider.close()

    def test_groq_without_a_provider_is_not_configured(self) -> None:
        settings = _settings(
            llm_provider="groq",
            groq_api_key="",
            groq_model_id="",
            ai_generation_enabled=True,
            steam_retrieval_enabled=True,
        )

        report = evaluate_readiness(settings=settings, provider=None, steam_retriever=object())

        check = next(c for c in report.checks if c.name == CHECK_PROVIDER_CONFIGURATION)
        assert check.status == STATUS_FAILED
        assert check.code == CODE_PROVIDER_NOT_CONFIGURED
        assert report.ready is False

    def test_groq_readiness_does_not_require_ollama(self) -> None:
        # The regression this guards: a readiness rule written as
        # `llm_provider == "ollama"` would mark a healthy Groq deployment
        # as broken.
        settings = _settings(
            llm_provider="groq",
            groq_api_key=API_KEY,
            groq_model_id=MODEL_ID,
            ai_generation_enabled=True,
            steam_retrieval_enabled=True,
        )
        provider = build_structured_provider(settings)

        report = evaluate_readiness(settings=settings, provider=provider, steam_retriever=object())

        check = next(c for c in report.checks if c.name == CHECK_PROVIDER_CONFIGURATION)
        assert check.status == STATUS_OK
        provider.close()

    def test_missing_groq_configuration_does_not_crash_startup(self) -> None:
        # Building the app with Groq selected but no credential must not
        # raise: the lifespan catches the config error and readiness
        # reports it. This is the approved decision that a missing
        # credential is a readiness failure, not a startup failure.
        from fastapi.testclient import TestClient

        from app.main import create_app

        import os

        os.environ["LLM_PROVIDER"] = "groq"
        os.environ["GROQ_API_KEY"] = ""
        os.environ["GROQ_MODEL_ID"] = ""
        try:
            with TestClient(create_app()) as client:
                assert client.get("/health").status_code == 200
                assert client.get("/ready").status_code == 200  # AI disabled by default
        finally:
            os.environ.pop("LLM_PROVIDER", None)
            os.environ.pop("GROQ_API_KEY", None)
            os.environ.pop("GROQ_MODEL_ID", None)

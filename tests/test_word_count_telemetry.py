"""Word-count telemetry.

The 1200-word hard ceiling is kept deliberately during the Groq migration.
It was raised from 800 while the local qwen3:8b model was the only
provider, and it will be reassessed once Groq's real output distribution is
known. These records are what that reassessment will read, so they must:

* carry only measurements - a count, the bounds and the provider - never
  the generated text;
* distinguish within-target from below-target and above-target;
* name the selected provider rather than assuming Ollama.

The ceiling policy itself is pinned by the existing tests in
``test_description_pipeline.py`` and is not changed here.
"""

from __future__ import annotations

import json
import json
import logging
from pathlib import Path
from typing import Any, Dict

import pytest

from app.config import (
    DEFAULT_MAX_DESCRIPTION_WORDS,
    DEFAULT_MAX_TARGET_WORDS,
    DEFAULT_MIN_TARGET_WORDS,
    Settings,
)
from app.errors import InvalidProviderOutputError
from app.schemas.description import GenerateDescriptionRequest
from app.services.generation import DescriptionTranslationService

PORTAL_2_APP_ID = 620

FIXTURE_PATH = (
    Path(__file__).resolve().parent / "fixtures" / "steam" / "appdetails_portal_2_english.json"
)


@pytest.fixture
def portal_2_payload() -> Dict[str, Any]:
    """The sanitized English Portal 2 App Details payload."""

    with FIXTURE_PATH.open(encoding="utf-8") as handle:
        return json.load(handle)


@pytest.fixture
def settings() -> Settings:
    """Settings that enable generation and Steam retrieval."""

    return Settings(
        ai_generation_enabled=True,
        llm_provider="ollama",
        internal_service_token="test-token",
        steam_retrieval_enabled=True,
    )


class TestWordCountTelemetry:
    def _request(self) -> GenerateDescriptionRequest:
        return GenerateDescriptionRequest(
            product_name="Portal 2", steam_app_id=PORTAL_2_APP_ID
        )

    def _service(
        self, settings: Settings, payload: Dict[str, Any], portal_2_payload: Dict[str, Any]
    ) -> DescriptionTranslationService:
        from tests.test_description_pipeline import FakeProvider, FakeSteamRetriever

        return DescriptionTranslationService(
            settings=settings,
            provider=FakeProvider(payload),
            steam_retriever=FakeSteamRetriever(portal_2_payload),
        )

    @pytest.mark.parametrize("count", [500, 550, 600])
    def test_within_target_is_recorded(
        self, count: int, settings: Settings, portal_2_payload: Dict[str, Any],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        service = self._service(
            settings, {"description": {"text": " ".join(["từ"] * count)}}, portal_2_payload
        )

        with caplog.at_level(logging.INFO):
            service.generate(self._request())

        assert f"word_count={count}" in caplog.text
        assert "status=within_target" in caplog.text

    def test_below_target_is_recorded(
        self, settings: Settings, portal_2_payload: Dict[str, Any],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        service = self._service(
            settings, {"description": {"text": " ".join(["từ"] * 300)}}, portal_2_payload
        )

        with caplog.at_level(logging.INFO):
            service.generate(self._request())

        assert "word_count=300" in caplog.text
        assert "status=below_target" in caplog.text

    def test_above_target_but_under_the_ceiling_is_recorded(
        self, settings: Settings, portal_2_payload: Dict[str, Any],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        # The band a reduction to 800 would reject: the most important one
        # to count before making that decision.
        service = self._service(
            settings, {"description": {"text": " ".join(["từ"] * 950)}}, portal_2_payload
        )

        with caplog.at_level(logging.INFO):
            response = service.generate(self._request())

        assert "word_count=950" in caplog.text
        assert "status=above_target" in caplog.text
        assert "max_description_words=1200" in caplog.text
        # Accepted, not rejected: the ceiling is unchanged.
        assert response.description.word_count == 950

    def test_the_over_ceiling_record_names_the_selected_provider(
        self, portal_2_payload: Dict[str, Any], caplog: pytest.LogCaptureFixture
    ) -> None:
        # Regression: the record used to hardcode "provider=ollama", which
        # would misattribute every Groq rejection.
        groq_settings = Settings(
            ai_generation_enabled=True,
            llm_provider="groq",
            groq_api_key="test-key-not-a-real-credential",
            groq_model_id="test/model-a",
            internal_service_token="test-token",
            steam_retrieval_enabled=True,
        )
        service = self._service(
            groq_settings, {"description": {"text": " ".join(["từ"] * 1300)}}, portal_2_payload
        )

        with caplog.at_level(logging.INFO):
            with pytest.raises(InvalidProviderOutputError):
                service.generate(self._request())

        assert "provider=groq" in caplog.text
        assert "provider=ollama" not in caplog.text

    def test_the_1200_word_ceiling_is_unchanged(self) -> None:
        # Pinned here as well as in the pipeline tests: this migration must
        # not move the ceiling or the 500-600 target.
        assert DEFAULT_MAX_DESCRIPTION_WORDS == 1200
        assert DEFAULT_MIN_TARGET_WORDS == 500
        assert DEFAULT_MAX_TARGET_WORDS == 600

    def test_the_1200_ceiling_still_accepts_and_rejects(
        self, settings: Settings, portal_2_payload: Dict[str, Any]
    ) -> None:
        # 1200 is accepted, 1201 is not: the boundary is unchanged.
        from tests.test_description_pipeline import FakeProvider, FakeSteamRetriever

        request = self._request()

        service = DescriptionTranslationService(
            settings=settings,
            provider=FakeProvider({"description": {"text": " ".join(["từ"] * 1200)}}),
            steam_retriever=FakeSteamRetriever(portal_2_payload),
        )
        assert service.generate(request).description.word_count == 1200

        service = DescriptionTranslationService(
            settings=settings,
            provider=FakeProvider({"description": {"text": " ".join(["từ"] * 1201)}}),
            steam_retriever=FakeSteamRetriever(portal_2_payload),
        )
        with pytest.raises(InvalidProviderOutputError):
            service.generate(request)

    def test_the_generated_text_is_never_recorded(
        self, settings: Settings, portal_2_payload: Dict[str, Any],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        marker = "MARKER_WORD_THAT_MUST_NOT_BE_LOGGED"
        text = marker + " " + " ".join(["từ"] * 600)
        service = self._service(settings, {"description": {"text": text}}, portal_2_payload)

        with caplog.at_level(logging.DEBUG):
            service.generate(self._request())

        assert marker not in caplog.text

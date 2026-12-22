"""Neutral output-length telemetry.

There is no word-count target and no word-count ceiling any more: the
length of a Vietnamese description follows its English source. These
records are what an operator reads to understand the distribution, so
they must:

* carry only measurements - a count and the provider - never the
  generated text;
* report every length the same way, with no band and no status;
* name the selected provider rather than assuming Ollama.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict

import pytest

from app.config import Settings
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

    @pytest.mark.parametrize("count", [120, 500, 600, 950, 1200, 2038, 5000])
    def test_every_length_is_recorded_the_same_way(
        self, count: int, settings: Settings, portal_2_payload: Dict[str, Any],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        # No band, no status: the record is identical in shape at every
        # length, and nothing is rejected.
        service = self._service(
            settings, {"description": {"text": " ".join(["từ"] * count)}}, portal_2_payload
        )

        with caplog.at_level(logging.INFO):
            response = service.generate(self._request())

        assert f"word_count={count}" in caplog.text
        assert "status=" not in caplog.text
        assert "max_description_words" not in caplog.text
        assert response.description.word_count == count

    def test_the_record_names_the_selected_provider(
        self, portal_2_payload: Dict[str, Any], caplog: pytest.LogCaptureFixture
    ) -> None:
        # Regression: the record used to hardcode "provider=ollama", which
        # would misattribute every Groq measurement.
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
            service.generate(self._request())

        assert "provider=groq" in caplog.text
        assert "provider=ollama" not in caplog.text

    def test_the_source_length_is_recorded_with_the_output_length(
        self, settings: Settings, portal_2_payload: Dict[str, Any],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        # The pair is what makes a length distribution interpretable.
        service = self._service(
            settings, {"description": {"text": " ".join(["từ"] * 700)}}, portal_2_payload
        )

        with caplog.at_level(logging.INFO):
            service.generate(self._request())

        assert "word_count=700" in caplog.text
        assert "source_token_count=" in caplog.text

    def test_a_2038_word_output_is_accepted_and_recorded(
        self, settings: Settings, portal_2_payload: Dict[str, Any]
    ) -> None:
        # The production regression, at the telemetry level.
        service = self._service(
            settings, {"description": {"text": " ".join(["từ"] * 2038)}}, portal_2_payload
        )

        assert service.generate(self._request()).description.word_count == 2038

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

"""Tests: the advisory output-quality gates in the translation pipeline.

The suite is entirely **offline**. Every provider interaction is served
by a hand-written fake. Nothing here reaches Ollama, Steam or a
database.

These tests assert the property that matters most for this stage:
the two quality gates are **advisory**. A description that trips a
gate is still delivered, still complete, and still ends with a
successful response — the only thing that changes is that a warning
travels alongside it.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from unittest.mock import patch

from app.config import Settings
from app.schemas.description import (
    WARNING_CODES,
    GenerateDescriptionRequest,
    GenerateDescriptionResponse,
)
from app.services.generation import DescriptionTranslationService

# ── Fixtures ──────────────────────────────────────────────────────────────

VIETNAMESE_PROSE = (
    "Portal 2 kế nối người chơi với công trình kiến trúc vô định của Phòng thí "
    "nghiệm Khẩu quang học, nơi mọi phòng thí nghiệm đều là một câu đối riêng. "
    "Người chơi sẽ bước vào những khu vực chưa từng được khám phá, gặp lại "
    "GLaDOS và giải quyết những cơ đấu đầy thử thách. Trò chơi còn có chế độ hợp "
    "tác hai người với cốt truyện riêng biệt, những nhân vật mới và các phòng thí "
    "nghiệm mới. Người chơi buộc phải suy nghĩ khác đi về mọi thứ từng cho là hiển "
    "nhiên về cổng thời gian. Âm thanh và bản nhạc gốc được sáng tác đặc biệt nhằm "
    "tạo nên trải nghiệm khó quên. Bạn có thể chơi đơn hoặc cùng bạn bè trong chế "
    "độ hợp tác, nơi sự phối hợp chính là chìa khóa để vượt qua mọi thử thách."
)

ENGLISH_PROSE = (
    "Portal 2 draws from the award-winning formula of innovative gameplay, story "
    "and music that earned the original Portal over 70 industry accolades. The "
    "single-player portion introduces a cast of dynamic new characters and a "
    "host of fresh puzzle elements and a much larger set of devious test "
    "chambers. Players explore never-before-seen areas of the Aperture Science "
    "Labs and are reunited with GLaDOS, the occasionally murderous computer "
    "companion. The two-player cooperative mode features its own entirely "
    "separate campaign with a unique story and two new player characters."
)

FILLER_SENTENCE = (
    "Trò chơi mang đến cho người chơi một trải nghiệm đỉnh cao và khó quên."
)

VIETNAMESE_PADDED = (
    "Portal 2 kế nối người chơi với công trình kiến trúc vô định của Phòng thí "
    "nghiệm Khẩu quang học. Người chơi sẽ bước vào những khu vực chưa từng được "
    "khám phá, gặp lại GLaDOS và giải quyết những cơ đấu đầy thử thách. "
    + " ".join([FILLER_SENTENCE] * 10)
)


class FakeProvider:
    """A structured provider that returns a canned translation."""

    def __init__(self, text: str) -> None:
        self._text = text
        self.calls: List[Dict[str, Any]] = []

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
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
                "json_schema": json_schema,
            }
        )
        return {"description": {"text": self._text}}


class FakeSteamRetriever:
    """A Steam retriever that serves a fixed English description."""

    def __init__(self, description: str) -> None:
        self._description = description

    def fetch_payload(self, app_id: Any) -> Any:
        return {
            str(app_id): {
                "success": True,
                "data": {
                    "type": "game",
                    "name": "Portal 2",
                    "detailed_description": self._description,
                    "short_description": self._description,
                    "about_the_game": "",
                    "release_date": {"date": "Apr 18, 2011"},
                    "platforms": {"windows": True, "mac": False, "linux": True},
                    "pc_requirements": {
                        "minimum": "OS: Windows 7",
                        "recommended": "OS: Windows 7",
                    },
                },
            }
        }

    def fetch(self, app_id: Any, *, product_name: str, retrieved_at: str) -> Any:
        raise AssertionError("the service must use the single-payload path")


def _settings() -> Settings:
    return Settings(
        ai_generation_enabled=True,
        llm_provider="ollama",
        internal_service_token="test-token",
        steam_retrieval_enabled=True,
    )


def _service(text: str, source: Optional[str] = None) -> DescriptionTranslationService:
    return DescriptionTranslationService(
        settings=_settings(),
        provider=FakeProvider(text),
        steam_retriever=FakeSteamRetriever(source or ENGLISH_PROSE),
    )


def _generate(text: str, source: Optional[str] = None) -> GenerateDescriptionResponse:
    request = GenerateDescriptionRequest(
        steam_app_id=620,
        product_name="Portal 2",
    )
    return _service(text, source).generate(request)


def _codes(response: GenerateDescriptionResponse) -> List[str]:
    return [warning.code for warning in response.warnings]


# ── The advisory invariant ────────────────────────────────────────────────


class TestAdvisoryInvariant:
    """A quality warning never changes the job's outcome."""

    def test_a_clean_description_produces_no_quality_warning(self) -> None:
        response = _generate(VIETNAMESE_PROSE)
        assert "output_language_unverified" not in _codes(response)
        assert "output_repetition_detected" not in _codes(response)

    def test_an_english_output_still_succeeds(self) -> None:
        response = _generate(ENGLISH_PROSE)
        assert "output_language_unverified" in _codes(response)
        # The description is delivered in full, unchanged.
        assert response.description.text == ENGLISH_PROSE
        assert response.description.text.strip() == response.description.text

    def test_a_padded_output_still_succeeds(self) -> None:
        response = _generate(VIETNAMESE_PADDED)
        assert "output_repetition_detected" in _codes(response)
        # The description is delivered in full, unchanged.
        assert response.description.text == VIETNAMESE_PADDED

    def test_the_warning_never_shortens_the_text(self) -> None:
        padded = _generate(VIETNAMESE_PADDED)
        assert len(padded.description.text) == len(VIETNAMESE_PADDED)

    def test_the_warning_never_modifies_the_text(self) -> None:
        english = _generate(ENGLISH_PROSE)
        assert english.description.text == ENGLISH_PROSE

    def test_a_quality_warning_does_not_make_the_response_fail_validation(
        self,
    ) -> None:
        # The response model validates the warning codes against the
        # closed allowlist; the P2-2 codes must be inside it.
        response = _generate(ENGLISH_PROSE)
        for warning in response.warnings:
            assert warning.code in WARNING_CODES


# ── The language gate ─────────────────────────────────────────────────────


class TestLanguageGate:
    """The language gate fires only when the output is insufficiently Vietnamese."""

    def test_the_warning_is_emitted_for_an_untranslated_output(self) -> None:
        response = _generate(ENGLISH_PROSE)
        warning = next(
            w for w in response.warnings if w.code == "output_language_unverified"
        )
        assert warning.severity == "warning"
        assert warning.field_path == "description"
        assert warning.message

    def test_the_warning_is_not_emitted_for_vietnamese_output(self) -> None:
        response = _generate(VIETNAMESE_PROSE)
        assert "output_language_unverified" not in _codes(response)

    def test_the_warning_is_not_emitted_for_a_short_output(self) -> None:
        # Too little text to judge: the gate stays silent rather than
        # guessing.
        response = _generate("Một bản dịch tiếng Việt.")
        assert "output_language_unverified" not in _codes(response)

    def test_the_warning_is_not_emitted_for_empty_like_output(self) -> None:
        response = _generate("123 456 !!!")
        assert "output_language_unverified" not in _codes(response)


# ── The repetition gate ───────────────────────────────────────────────────


class TestRepetitionGate:
    """The repetition gate fires only on substantial mechanical repetition."""

    def test_the_warning_is_emitted_for_a_padded_output(self) -> None:
        response = _generate(VIETNAMESE_PADDED)
        warning = next(
            w for w in response.warnings if w.code == "output_repetition_detected"
        )
        assert warning.severity == "warning"
        assert warning.field_path == "description"
        assert warning.message

    def test_the_warning_is_not_emitted_for_varied_prose(self) -> None:
        response = _generate(VIETNAMESE_PROSE)
        assert "output_repetition_detected" not in _codes(response)

    def test_a_short_output_stays_silent(self) -> None:
        response = _generate("Một bản dịch tiếng Việt.")
        assert "output_repetition_detected" not in _codes(response)

    def test_the_gate_does_not_reject_the_job(self) -> None:
        # A repetition warning is not an error: the call returns a
        # complete response object.
        response = _generate(VIETNAMESE_PADDED)
        assert isinstance(response, GenerateDescriptionResponse)
        assert response.description.text


# ── Error shielding ───────────────────────────────────────────────────────


class TestErrorShielding:
    """A detector failure must not cost the caller an otherwise valid draft."""

    def test_a_language_detector_failure_is_contained(self) -> None:
        with patch(
            "app.services.generation.assess_language",
            side_effect=RuntimeError("detector exploded"),
        ):
            response = _generate(VIETNAMESE_PROSE)

        # The description is still delivered, and the failing check
        # simply stays silent.
        assert response.description.text == VIETNAMESE_PROSE
        assert "output_language_unverified" not in _codes(response)

    def test_a_repetition_detector_failure_is_contained(self) -> None:
        with patch(
            "app.services.generation.assess_repetition",
            side_effect=RuntimeError("detector exploded"),
        ):
            response = _generate(VIETNAMESE_PADDED)

        assert response.description.text == VIETNAMESE_PADDED
        assert "output_repetition_detected" not in _codes(response)

    def test_both_detectors_failing_still_delivers_the_description(self) -> None:
        with patch(
            "app.services.generation.assess_language",
            side_effect=RuntimeError("boom"),
        ), patch(
            "app.services.generation.assess_repetition",
            side_effect=RuntimeError("boom"),
        ):
            response = _generate(ENGLISH_PROSE)

        assert response.description.text == ENGLISH_PROSE

    def test_a_detector_failure_does_not_change_the_word_count(self) -> None:
        with patch(
            "app.services.generation.assess_language",
            side_effect=RuntimeError("boom"),
        ):
            response = _generate(VIETNAMESE_PROSE)

        assert response.description.word_count == len(VIETNAMESE_PROSE.split())


# ── The warning contract ──────────────────────────────────────────────────


class TestWarningContract:
    """The two new codes are part of the closed contract."""

    def test_the_language_code_is_in_the_allowlist(self) -> None:
        assert "output_language_unverified" in WARNING_CODES

    def test_the_repetition_code_is_in_the_allowlist(self) -> None:
        assert "output_repetition_detected" in WARNING_CODES

    def test_the_allowlist_has_no_duplicates(self) -> None:
        assert len(WARNING_CODES) == len(set(WARNING_CODES))

    def test_the_codes_are_stable_and_self_describing(self) -> None:
        assert "output_language_unverified".startswith("output_")
        assert "output_repetition_detected".startswith("output_")

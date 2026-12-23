"""Configuration tests.

These tests pin the safety guarantees of the configuration:

* ``ai_generation_enabled`` defaults to ``False`` when the env var is absent.
* The service starts without any provider credentials.
* Booleans accept a few common spellings.
* The ``Settings.__repr__`` never includes secret values.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.config import DEFAULT_GROQ_MAX_TOKENS, Settings


class TestDefaults:
    """Defaults that keep the service safe in a fresh environment."""

    def test_generation_disabled_by_default(self, clean_env: None) -> None:
        settings = Settings()
        assert settings.ai_generation_enabled is False

    def test_app_env_defaults_to_development(self, clean_env: None) -> None:
        settings = Settings()
        assert settings.app_env == "development"

    def test_internal_token_defaults_to_empty_string(self, clean_env: None) -> None:
        settings = Settings()
        assert settings.internal_service_token == ""

    def test_the_removed_gemini_settings_are_gone(self, clean_env: None) -> None:
        # The Gemini-backed pipeline has been removed, so the service
        # must not expose its settings any more: an operator must not be
        # able to configure a provider that no longer exists.
        settings = Settings()
        assert not hasattr(settings, "gemini_api_key")
        assert not hasattr(settings, "gemini_model_id")
        assert not hasattr(settings, "gemini_request_timeout_seconds")


class TestBooleanCoercion:
    """Accept common boolean spellings from environment variables."""

    @pytest.mark.parametrize(
        "raw, expected",
        [
            ("true", True),
            ("TRUE", True),
            ("True", True),
            ("1", True),
            ("yes", True),
            ("on", True),
            ("false", False),
            ("FALSE", False),
            ("0", False),
            ("no", False),
            ("off", False),
            ("", False),
        ],
    )
    def test_coerces_common_spellings(
        self,
        clean_env: None,
        monkeypatch: pytest.MonkeyPatch,
        raw: str,
        expected: bool,
    ) -> None:
        monkeypatch.setenv("AI_GENERATION_ENABLED", raw)
        assert Settings().ai_generation_enabled is expected

    def test_invalid_boolean_raises(self, clean_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("AI_GENERATION_ENABLED", "maybe")
        with pytest.raises(ValidationError):
            Settings()


class TestStartupSafety:
    """The service can build ``Settings`` without any credentials."""

    def test_no_env_vars_means_safe_defaults(self, clean_env: None) -> None:
        settings = Settings()
        assert settings.ai_generation_enabled is False
        assert settings.ollama_model_id == "qwen3:8b"
        assert settings.internal_service_token == ""


class TestReprSafety:
    """``__repr__`` must never echo secret material."""

    def test_repr_masks_the_internal_token(self, clean_env: None, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("INTERNAL_SERVICE_TOKEN", "another-secret-67890")
        settings = Settings()
        text = repr(settings)
        assert "another-secret-67890" not in text
        assert "***" in text


class TestRemovedStructuredDraftSettings:
    """The settings of the removed structured-draft pipeline are gone."""

    def test_the_removed_accessors_are_gone(self, clean_env: None) -> None:
        # The structured-draft path has been removed, so an operator
        # must not be able to configure bounds that no longer govern
        # anything.
        settings = Settings()
        for name in (
            "v2_min_target_words",
            "v2_max_target_words",
            "v2_max_description_words",
            "v2_max_product_name_length",
            "v2_max_short_field_length",
            "v2_max_facts_length",
            "v2_max_requirement_value_length",
            "v2_max_list_item_length",
            "v2_max_list_items",
            "v2_max_provider_input_bytes",
            "v2_max_request_bytes",
        ):
            assert not hasattr(settings, name), name

    def test_the_historical_gemini_accessors_are_gone(self, clean_env: None) -> None:
        # The ``gemini_``-prefixed accessors existed only for the
        # structured-draft path. With both the provider and the path
        # gone, they are gone too.
        settings = Settings()
        assert not hasattr(settings, "gemini_max_description_words")
        assert not hasattr(settings, "gemini_min_target_words")
        assert not hasattr(settings, "gemini_max_target_words")

    def test_the_source_bounds_are_still_available(self, clean_env: None) -> None:
        # The source-side bounds are retained: they are not output
        # restrictions.
        settings = Settings()
        assert settings.max_source_bytes == 10 * 1024
        assert settings.max_provider_input_bytes == 32768
        assert settings.max_request_bytes == 8192
        assert settings.min_source_tokens == 350

    def test_the_output_word_bounds_are_gone(self, clean_env: None) -> None:
        # Length follows the source, so there is nothing to configure.
        settings = Settings()
        for name in (
            "min_target_words",
            "max_target_words",
            "max_description_words",
        ):
            assert not hasattr(settings, name), name


# ── The legacy environment-variable spellings ─────────────────────────────


class TestLegacyEnvAliases:
    """The old ``V3_*`` spellings still work, and the new ones win.

    The translation bounds were originally spelled with a ``V3_``
    prefix. The names are now neutral, but a deployment that still
    exports the old spelling must keep working: silently falling back
    to the default would quietly change the operator's configured
    limits.
    """

    LEGACY_CASES = {
        "V3_MAX_SOURCE_BYTES": ("max_source_bytes", 4444),
        "V3_MAX_PROVIDER_INPUT_BYTES": ("max_provider_input_bytes", 55555),
        "V3_MIN_SOURCE_TOKENS": ("min_source_tokens", 66),
    }

    @pytest.mark.parametrize("legacy,case", list(LEGACY_CASES.items()))
    def test_the_legacy_spelling_is_honoured(
        self, legacy: str, case: tuple[str, int], clean_env: None, monkeypatch
    ) -> None:
        field, value = case
        monkeypatch.setenv(legacy, str(value))
        settings = Settings()
        assert getattr(settings, field) == value

    @pytest.mark.parametrize("legacy,case", list(LEGACY_CASES.items()))
    def test_the_neutral_spelling_is_honoured(
        self, legacy: str, case: tuple[str, int], clean_env: None, monkeypatch
    ) -> None:
        field, value = case
        neutral = field.upper()
        monkeypatch.setenv(neutral, str(value))
        settings = Settings()
        assert getattr(settings, field) == value

    @pytest.mark.parametrize("legacy,case", list(LEGACY_CASES.items()))
    def test_the_neutral_spelling_wins_when_both_are_present(
        self, legacy: str, case: tuple[str, int], clean_env: None, monkeypatch
    ) -> None:
        # The neutral name is the one the operator has been told to use,
        # so it takes precedence. The legacy value is ignored.
        field, value = case
        monkeypatch.setenv(legacy, "999")
        monkeypatch.setenv(field.upper(), str(value))
        settings = Settings()
        assert getattr(settings, field) == value

    def test_the_alias_table_covers_every_configurable_bound(self) -> None:
        # A new bound must not be added without deciding whether it
        # needs a legacy spelling.
        from app.config import LEGACY_ENV_ALIASES

        assert set(LEGACY_ENV_ALIASES.values()) == {
            "MAX_SOURCE_BYTES",
            "MAX_PROVIDER_INPUT_BYTES",
            "MIN_SOURCE_TOKENS",
        }


# ── The provider generation budget ────────────────────────────────────────


class TestGenerationBudgetSettings:
    """The provider token budget is a resource limit, not a word limit.

    It is untouched by the removal of the word-count bounds: it is what
    stops a runaway generation at the provider.
    """

    def test_the_generation_budget_default_is_4096(
        self, clean_env: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("OLLAMA_NUM_PREDICT", raising=False)
        settings = Settings()
        assert settings.ollama_num_predict == 4096

    def test_the_generation_budget_is_honoured_from_the_environment(
        self, clean_env: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OLLAMA_NUM_PREDICT", "4096")
        assert Settings().ollama_num_predict == 4096

    def test_an_operator_may_still_lower_the_generation_budget(
        self, clean_env: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("OLLAMA_NUM_PREDICT", "1024")
        assert Settings().ollama_num_predict == 1024


class TestGroqGenerationBudget:
    """The Groq output budget matches the validated production setting.

    The budget is a resource limit, not a length target: a translation
    follows its source. It is sized so the longest accepted source can
    finish rather than being cut off, and ``8192`` is the value a full
    production generation succeeded with.
    """

    def test_the_groq_budget_default_is_8192(
        self, clean_env: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("GROQ_MAX_TOKENS", raising=False)
        assert Settings().groq_max_tokens == 8192

    def test_the_groq_budget_default_constant_is_8192(self) -> None:
        assert DEFAULT_GROQ_MAX_TOKENS == 8192

    def test_the_groq_provider_defaults_to_the_canonical_budget(self) -> None:
        # The provider must not carry a second, divergent copy of the
        # number: its constructor default is the configuration constant.
        import inspect

        from app.providers.groq import GroqProvider

        default = inspect.signature(GroqProvider).parameters["max_tokens"].default
        assert default == DEFAULT_GROQ_MAX_TOKENS

    def test_the_groq_budget_is_honoured_from_the_environment(
        self, clean_env: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("GROQ_MAX_TOKENS", "2048")
        assert Settings().groq_max_tokens == 2048

    def test_an_operator_may_raise_the_groq_budget(
        self, clean_env: None, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("GROQ_MAX_TOKENS", "16384")
        assert Settings().groq_max_tokens == 16384


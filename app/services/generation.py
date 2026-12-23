"""English→Vietnamese description translation seam.

This module owns the translation pipeline end to end: it retrieves
the English Steam description, selects and parses the source, builds a
translation-only prompt, calls the provider once and folds the
deterministic Steam facts into the response.

What this module does
---------------------
* Retrieves the **English** Steam description for the asserted App ID,
  through the same guarded retriever infrastructure the service uses
  (allow-listed host, bounded response size, timeouts, content-type
  check, no retries). The payload is fetched **once** and both the
  description source and the deterministic facts are read from it.
* Selects and parses the description source: headings, paragraphs and
  lists are preserved, repeated blocks are removed conservatively, and
  the source is cut at whole-block boundaries when it exceeds the
  source budget.
* Builds a **translation-only** prompt. The model's only job is to
  translate.
* Calls the provider exactly once and parses the structured payload.
* Folds the **deterministic** Steam facts into the response: the
  release date, the platform availability and the **Windows/PC**
  system requirements. macOS and Linux requirements are never included.
* Emits **warnings** for the conditions an admin needs to know about:
  a truncated source, an insufficient source, a translation that came
  out below the target range, a translation that does not look
  sufficiently Vietnamese, and a translation that shows mechanical
  repetition. Every warning is a statement about a well-defined thing:
  the truncation warnings describe the **input**,
  ``source_insufficient`` describes the **source**, and
  ``output_language_unverified`` and ``output_repetition_detected``
  describe the **output**. Length is measured and recorded, but it is
  never a warning and never a rejection.
* Measures the translated text on the server. The model's own word
  count is discarded.

The two output-quality checks are **advisory**. They measure a
mechanical signal — the share of Vietnamese diacritics, and the share of
near-duplicate or copied content — and they report it. They never
reject, rewrite, truncate or discard the generated text, and they never
claim that the translation is factually accurate.

What this module deliberately does NOT do
----------------------------------------
* It does not mark the translation ``verified``. A translation that
  completed is not a fact that was checked, and the contract refuses a
  payload that claims otherwise.
* It does not invent text to reach the length target. When the source is
  too short, the service returns a shorter faithful translation **and**
  an admin-facing warning.
* It does not confuse a short translation with a short source. The
  source-sufficiency warning is derived from the source blocks alone;
  the output-length warning is derived from the translation alone.
* It does not silently truncate. A source that exceeds the budget is
  cut at whole-block boundaries and reported; a translation that
  exceeds the hard ceiling fails the call rather than being shortened.
* It does not merge macOS or Linux system requirements into the PC
  tiers.
"""

from __future__ import annotations

import json as _json
import logging
import threading
import time
from typing import Any, Dict, List, Optional, Protocol, runtime_checkable

from pydantic import ValidationError

from app.config import Settings
from app.errors import (
    GenerationCancelledError,
    GenerationDisabledError,
    InvalidProviderOutputError,
    MissingOllamaConfigError,
    ProviderError,
    RequestTooLargeError,
    SteamIdentityMismatchError,
    SteamNoDescriptionError,
    SteamNotFoundError,
    SteamRetrievalError,
)
from app.providers.base import StructuredProvider
from app.retrieval.description_source import (
    DescriptionSelection,
    SourceSufficiency,
    assess_source_sufficiency,
    select_description_source_from_payload,
)
from app.retrieval.steam_mapper import (
    STEAM_LOCALE_ENGLISH,
    map_appdetails,
    titles_match,
)
from app.schemas.description_fields import (
    EvidenceReference,
    FieldVerification,
    Platforms,
    ReleaseDate,
    RequirementField,
    RequirementTier,
    SystemRequirements,
)
from app.schemas.description import (
    SCHEMA_VERSION,
    DescriptionSourceBlock,
    DescriptionTranslationDraft,
    GenerateDescriptionRequest,
    GenerateDescriptionResponse,
    ModelMetadata,
    TranslatedDescription,
    DescriptionWarning,
)
from app.services.prompts import build_prompts
from app.validators.output import (
    LANGUAGE_DIACRITIC_THRESHOLD,
    assess_language,
    assess_repetition,
    count_words,
)


logger = logging.getLogger(__name__)


#: Version of the prompt template. Bump it whenever the prompt text
#: changes so a stored translation can be traced back to the prompt that
#: produced it.
#:
#: ``v3.2`` — the product name was removed from the user prompt, so the
#: model receives the selected description text and the task
#: instructions only. The product title identity check is unchanged.
#:
#: ``v3.3`` — the fixed word-count target and the 1,200-word ceiling were
#: removed from the prompt. Length now follows the source.
#:
#: ``v3.4`` — the prompt rules were consolidated. The separate length rule
#: and the anti-padding rule became one rule covering source-appropriate
#: length and no artificial padding or repetition, and the remaining rules
#: were renumbered to match. The duplicate natural-language JSON-format
#: instruction was also removed from the system prompt: the provider
#: enforces the output shape with a strict JSON Schema, and the single
#: instruction now lives in the closing section of the user prompt.
PROMPT_VERSION = "v3.4"

#: The finish reasons that mean "the provider stopped because it ran out
#: of output budget", not because it had finished.
#:
#: Groq reports ``length`` and Ollama reports ``length`` as its
#: ``done_reason`` for the same condition, so the two share one set. Any
#: other value - ``stop``, ``end_turn``, an unknown string or ``None`` -
#: is *not* treated as a budget stop: an unrecognised reason must never
#: be turned into a failure, because the provider contract does not
#: require any particular vocabulary.
_OUTPUT_BUDGET_FINISH_REASONS = frozenset({"length"})

#: The JSON Schema sent to the provider. The provider receives exactly
#: this document, so it doubles as the contract the model is held to.
PROVIDER_JSON_SCHEMA: Dict[str, Any] = DescriptionTranslationDraft.model_json_schema()

#: The requirement fields the response populates from the PC tier.
#: The ``notes`` field is excluded: Steam never publishes one.
_REQUIREMENT_FIELDS = ("os", "processor", "memory", "graphics", "storage")


@runtime_checkable
class SteamPayloadRetrieverLike(Protocol):
    """The narrow contract the service needs from a retriever.

    The service depends on this protocol rather than on the concrete
    :class:`~app.retrieval.steam.SteamAppIdRetriever`, so the retrieval
    can be replaced or faked in tests without a network.
    """

    def fetch_payload(self, app_id: Any) -> Any:
        """Retrieve and return the raw ``appdetails`` payload."""
        ...


class DescriptionTranslationService:
    """Orchestrates a single English→Vietnamese translation.

    The service is short-lived: it reads its configuration and provider
    at construction time. The lifespan handler builds one instance per
    app and stores it on ``app.state``.
    """

    def __init__(
        self,
        *,
        settings: Settings,
        provider: StructuredProvider,
        steam_retriever: Optional["SteamPayloadRetrieverLike"] = None,
    ) -> None:
        self._settings = settings
        self._provider = provider
        self._steam_retriever = steam_retriever

    # ── Public API ─────────────────────────────────────────────────────

    @property
    def model_id(self) -> str:
        """The model id the underlying provider will use."""
        return self._provider.model_id

    def _finish_reason(self) -> Optional[str]:
        """The finish reason the provider reported, when it exposes one.

        The provider contract does not require a finish reason, so this
        is read **defensively**: a provider that does not expose the
        attribute yields ``None``, and a provider that exposes it but
        reports nothing yields ``None`` as well. A finish reason is
        never invented.

        Reading it defensively is what keeps the contract unchanged: a
        new provider is not required to implement anything new.
        """

        reader = getattr(self._provider, "last_finish_reason", None)
        if reader is None:
            return None
        try:
            value = reader() if callable(reader) else reader
        except Exception:  # noqa: BLE001 - a diagnostic must never fail
            return None
        if not isinstance(value, str) or not value.strip():
            return None
        return value.strip()

    def _num_predict(self) -> Optional[int]:
        """The configured generation budget, when the provider exposes one.

        Read defensively, for the same reason the finish reason is: the
        provider contract does not require it, so its absence is normal
        and must never fail a generation.
        """

        reader = getattr(self._provider, "num_predict", None)
        if reader is None:
            return None
        try:
            value = reader() if callable(reader) else reader
        except Exception:  # noqa: BLE001 - a diagnostic must never fail
            return None
        if isinstance(value, bool) or not isinstance(value, int):
            return None
        return value

    def attach_steam_retriever(
        self, retriever: Optional["SteamPayloadRetrieverLike"]
    ) -> None:
        """Attach (or detach) the optional Steam retriever.

        The retriever is attached after construction so the service can
        be built without any Steam configuration at all, and so a test
        can inject a fake without a network.
        """

        self._steam_retriever = retriever

    def generate(
        self,
        request: GenerateDescriptionRequest,
        cancel_event: Optional[threading.Event] = None,
    ) -> GenerateDescriptionResponse:
        """Produce a translated description for the given request.

        Raises a domain exception on failure. A failure is **never**
        returned as a partial response: the two are kept strictly apart.

        ── The cancellation seam ─────────────────────────────────────────
        The ``cancel_event`` is an **optional** cancellation signal. It
        is checked at every boundary the service controls:

        * before the Steam retrieval, so a cancelled request never
          starts a network call;
        * before the provider call, so a cancelled request never starts
          a generation;
        * and it is handed to the provider itself, so the generation can
          be aborted **while the model is working** rather than only
          after it has finished.

        A cancellation raises
        :class:`app.errors.GenerationCancelledError`. It is never
        converted into an ordinary provider failure, and it is never
        returned as a partial response: a cancelled generation produced
        no description, and saying otherwise would be a lie the caller
        would act on.
        """

        if not self._settings.ai_generation_enabled:
            raise GenerationDisabledError(
                "AI generation is currently disabled on this server."
            )

        if not self._settings.ollama_model_id or not self._settings.ollama_base_url:
            raise MissingOllamaConfigError(
                "The Ollama provider is not fully configured on this server."
            )

        self._raise_if_cancelled(cancel_event)

        warnings: List[DescriptionWarning] = []
        retrieved_at = _utc_now_iso()

        # ── Retrieval ─────────────────────────────────────────────────
        # The payload is fetched **once**. Both the description source
        # and the deterministic facts are read from the same payload, so
        # the service never issues a second request for the same app.
        payload: Any = None
        if request.steam_app_id is not None:
            if self._steam_retriever is None:
                raise SteamRetrievalError(
                    "Steam retrieval is not available on this server.",
                    outcome="disabled",
                )
            try:
                payload = self._steam_retriever.fetch_payload(request.steam_app_id)
            except SteamIdentityMismatchError:
                raise
            except SteamNotFoundError:
                logger.warning("steam_not_found app_id=%s", request.steam_app_id)
                raise
            except SteamRetrievalError:
                logger.warning(
                    "steam_retrieval_failed app_id=%s", request.steam_app_id
                )
                raise

        self._raise_if_cancelled(cancel_event)

        # ── Deterministic facts ───────────────────────────────────────
        # The deterministic fact mapping, applied to the same payload.
        # It is locale-independent, and it maps the **PC** tier only:
        # Steam's macOS and Linux requirements are never read.
        facts = None
        evidence: List[EvidenceReference] = []
        evidence_by_field: Dict[str, str] = {}

        if payload is not None:
            facts, evidence, evidence_by_field = map_appdetails(
                request.steam_app_id or 0,
                payload,
                retrieved_at=retrieved_at,
                locale=STEAM_LOCALE_ENGLISH,
                extra_requirement_labels=True,
            )
            matched, reason = titles_match(request.product_name, facts.name)
            if not matched:
                logger.warning(
                    "steam_identity_mismatch app_id=%s reason=%s",
                    request.steam_app_id,
                    reason,
                )
                raise SteamIdentityMismatchError(
                    "The Steam App ID identifies a different game than the "
                    "supplied product name."
                )

        # ── Source selection ──────────────────────────────────────────
        selection = select_description_source_from_payload(
            payload,
            request.steam_app_id,
            max_source_bytes=self._settings.max_source_bytes,
        )

        if not selection.has_source:
            # There is nothing to translate. The call fails: producing an
            # empty description would be worse than saying so. This is a
            # controlled HTTP error, not a warning-bearing success, so
            # no warning code describes it.
            #
            # The condition is **permanent**: Steam answered, the App ID
            # resolved and the identity check passed, but the app
            # publishes no description to translate. Retrying cannot
            # change that, so it carries its own public code
            # (``steam_no_description``) rather than sharing the
            # transient ``steam_unavailable`` code.
            raise SteamNoDescriptionError(
                "The Steam app did not publish a translatable description.",
            )

        # The sufficiency assessment is made on the **source**, before
        # the model is called and without ever looking at its output.
        sufficiency = assess_source_sufficiency(
            selection,
            min_source_tokens=self._settings.min_source_tokens,
        )
        warnings.extend(_source_warnings(selection, sufficiency))

        # ── Prompt ────────────────────────────────────────────────────
        #
        # The prompt receives the selected description text and the task
        # instructions, and nothing else. The product name is
        # deliberately NOT passed: it was used above for the Steam
        # title-identity check, which happens outside the model, and
        # handing it to the prompt builder as well would give the model
        # a structured product field that the translation does not need.
        # The same holds for the App ID, the release date, the platform
        # list and the system requirements: they are deterministic facts
        # carried on the response, never model input.
        system_prompt, user_prompt = build_prompts(
            selection=selection,
        )

        _enforce_provider_input_size(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            json_schema=PROVIDER_JSON_SCHEMA,
            limit=self._settings.max_provider_input_bytes,
        )

        # ── Provider ──────────────────────────────────────────────────
        self._raise_if_cancelled(cancel_event)

        started = time.monotonic()
        try:
            raw_payload = self._call_provider(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                cancel_event=cancel_event,
            )
        except GenerationCancelledError:
            # A cancellation is not a provider failure. It is re-raised
            # unchanged so the route layer can report it as a
            # cancellation — HTTP 499 — rather than as an outage.
            raise
        except ProviderError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "provider_contract_violation error_type=%s", type(exc).__name__
            )
            raise InvalidProviderOutputError(
                "The provider returned an unusable structured payload."
            ) from exc
        duration_ms = int((time.monotonic() - started) * 1000)

        # A cancellation that landed while the provider was working must
        # not produce a result.
        self._raise_if_cancelled(cancel_event)

        # ── Output-budget termination ────────────────────────────────
        #
        # A response that stopped because the provider ran out of output
        # budget is *incomplete*, even when its JSON happens to be
        # syntactically valid and parses cleanly. Accepting it would ship
        # a description that silently ends mid-thought.
        #
        # Only an explicitly recognised budget reason fails here. An
        # unknown or missing reason is not evidence of truncation, so it
        # is left to the structural checks below.
        finish_reason = self._finish_reason()
        if finish_reason is not None and finish_reason in _OUTPUT_BUDGET_FINISH_REASONS:
            logger.warning(
                "provider_output_incomplete finish_reason=%s provider=%s "
                "model_id=%s num_predict=%s",
                finish_reason,
                self._settings.llm_provider,
                self._provider.model_id,
                self._num_predict() if self._num_predict() is not None else "unknown",
            )
            raise InvalidProviderOutputError(
                "The provider stopped at its output token limit, so the "
                "response is incomplete."
            )

        draft = self._parse_draft(raw_payload)

        # ── Deterministic measurement ─────────────────────────────────
        #
        # The word count is measured and recorded, never enforced. There
        # is no maximum: the length of the description is a consequence
        # of the source, and the model decides it. The count stays a
        # measurement so an operator can still see the distribution.
        text = draft.description.text
        word_count = count_words(text)

        # ── Output-length telemetry ───────────────────────────────────
        #
        # Neutral: every length is reported the same way. There is no
        # band, no status and no "target" to be inside or outside of,
        # because there is no target any more.
        #
        # Only measurements are recorded - the count, the source-side
        # count and the provider. Never the text, a prompt, or a source
        # description.
        logger.info(
            "description_word_count word_count=%s source_token_count=%s "
            "provider=%s model_id=%s finish_reason=%s",
            word_count,
            sufficiency.source_tokens,
            self._settings.llm_provider,
            self._provider.model_id,
            self._finish_reason() or "unknown",
        )

        description = TranslatedDescription(
            text=text,
            language="vi",
            word_count=word_count,
            verification=draft.description.verification,
            evidence_ids=[],
        )

        # ── Deterministic output-quality assessment ──────────────────
        #
        # Two advisory checks on the **text the model returned**:
        # whether it looks Vietnamese, and whether it is mechanically
        # padded. Both are statements about the output, and they are
        # kept apart from the source-sufficiency warnings above.
        #
        # They are **advisory only**. The text is never modified,
        # shortened or rejected on their account: the description is
        # delivered exactly as the model returned it, and the warning
        # is the only thing that changes. A detector failure must not
        # cost the caller an otherwise valid draft, so the whole block
        # is shielded.
        warnings.extend(_output_quality_warnings(text, selection.source_text))

        # ── Deterministic Steam facts ─────────────────────────────────
        release_date = ReleaseDate()
        platforms = Platforms()
        requirements = SystemRequirements()

        if facts is not None:
            release_date = ReleaseDate(
                value=facts.release_date,
                verification=_extracted_status(facts.release_date is not None),
                evidence_ids=_ids_for(evidence_by_field, "release_date"),
            )
            platforms = Platforms(
                values=list(facts.platforms),
                verification=_extracted_status(bool(facts.platforms)),
                evidence_ids=_ids_for(evidence_by_field, "platforms"),
            )

            minimum = RequirementTier()
            recommended = RequirementTier()
            for tier_name, tier in (
                ("minimum", facts.minimum),
                ("recommended", facts.recommended),
            ):
                target = minimum if tier_name == "minimum" else recommended
                for field_name in _REQUIREMENT_FIELDS:
                    value = getattr(tier, field_name, None)
                    if value is None:
                        continue
                    path = f"system_requirements.{tier_name}.{field_name}"
                    setattr(
                        target,
                        field_name,
                        RequirementField(
                            value=value,
                            verification=FieldVerification(status="unverified"),
                            evidence_ids=_ids_for(evidence_by_field, path),
                        ),
                    )
            requirements = SystemRequirements(
                minimum=minimum, recommended=recommended
            )

        # ── Response ──────────────────────────────────────────────────
        source_block = DescriptionSourceBlock(
            primary_field=selection.primary_field,
            supplementary_fields=list(selection.supplementary_fields),
            skipped_fields=list(selection.skipped_fields),
            block_count=len(selection.blocks),
            source_bytes=selection.used_bytes,
            total_source_bytes=selection.total_bytes,
            truncated=selection.truncated,
            dropped_blocks=selection.dropped_blocks,
            source_token_count=sufficiency.source_tokens,
            source_sufficient=sufficiency.sufficient,
            min_source_tokens=sufficiency.min_source_tokens,
        )

        return GenerateDescriptionResponse(
            schema_version=SCHEMA_VERSION,
            description=description,
            release_date=release_date,
            platforms=platforms,
            system_requirements=requirements,
            description_source=source_block,
            warnings=warnings,
            evidence=evidence,
            model=ModelMetadata(
                provider="ollama",
                model_id=self._provider.model_id,
                prompt_version=PROMPT_VERSION,
                duration_ms=duration_ms,
                finish_reason=self._finish_reason(),
                generated_at=_utc_now_iso(),
            ),
            retrieved_at=retrieved_at,
        )

    # ── Provider invocation ──────────────────────────────────────────

    def _call_provider(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        cancel_event: Optional[threading.Event],
    ) -> Dict[str, Any]:
        """Call the provider, passing the cancellation signal if it can.

        The ``cancel_event`` is an **optional** part of the provider
        contract: the contract was widened, never narrowed, so a
        provider that predates it — or a test double that was written
        against the older signature — is still a valid implementation.

        Such a provider cannot abort the upstream generation, but it
        must not fail with a ``TypeError`` either. The event is
        therefore passed only when the callable actually accepts it,
        and the cancellation still takes effect at every boundary the
        service controls: before the retrieval, before the call and
        after the call.

        The inspection is defensive on purpose. A provider whose
        signature cannot be read is called **without** the event: a
        broken ``__signature__`` must never cost the caller a
        translation.
        """

        kwargs: Dict[str, Any] = {
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "json_schema": PROVIDER_JSON_SCHEMA,
        }

        if cancel_event is not None and self._provider_accepts_cancel_event():
            kwargs["cancel_event"] = cancel_event

        return self._provider.generate_structured(**kwargs)

    def _provider_accepts_cancel_event(self) -> bool:
        """Report whether the provider accepts a ``cancel_event``.

        The check is made against the callable's signature. When the
        signature cannot be inspected the answer is ``False``: the
        event is then simply not passed, and the generation is
        cancelled at the service's own boundaries instead.
        """

        import inspect

        try:
            parameters = inspect.signature(
                self._provider.generate_structured
            ).parameters
        except (TypeError, ValueError):  # pragma: no cover - defensive
            return False

        for name, parameter in parameters.items():
            if name == "cancel_event":
                return True
            if parameter.kind is inspect.Parameter.VAR_KEYWORD:
                # ``**kwargs`` accepts the event as well.
                return True

        return False

    # ── Parsing ───────────────────────────────────────────────────────

    @staticmethod
    def _raise_if_cancelled(cancel_event: Optional[threading.Event]) -> None:
        """Abort the generation when the cancellation event is set.

        The event is optional. When it is absent the generation runs to
        its conclusion exactly as it did before.

        The raised error is
        :class:`app.errors.GenerationCancelledError`, never an ordinary
        provider failure: the upstream was not unhealthy, and a caller
        that treated a cancellation as an outage would retry a
        generation nobody asked for.
        """

        if cancel_event is not None and cancel_event.is_set():
            logger.warning("generation_cancelled")
            raise GenerationCancelledError(
                "The generation was cancelled before it completed."
            )

    @staticmethod
    def _parse_draft(raw_payload: Dict[str, Any]) -> DescriptionTranslationDraft:
        """Validate the raw provider payload against the contract."""

        try:
            return DescriptionTranslationDraft.model_validate(raw_payload)
        except ValidationError as exc:
            logger.warning("schema_violation error_count=%s", exc.error_count())
            raise InvalidProviderOutputError(
                "The provider returned a payload that violates the schema."
            ) from exc


# ── Helpers ───────────────────────────────────────────────────────────────


def _source_warnings(
    selection: DescriptionSelection,
    sufficiency: SourceSufficiency,
) -> List[DescriptionWarning]:
    """Return the warnings the description source produced.

    Every warning here is a statement about the **input**, and none of
    them depends on what the model returned. The output-length
    observation lives in its own warning, emitted by the service after
    the translation has been measured.
    """

    warnings: List[DescriptionWarning] = []
    if selection.truncated:
        warnings.append(
            DescriptionWarning(
                code="source_truncated",
                severity="warning",
                message=(
                    f"The Steam description was longer than the source "
                    f"budget: {selection.dropped_blocks} block(s) were not "
                    "translated. The translation covers only the beginning "
                    "of the Steam description."
                ),
                field_path="description_source",
            )
        )
        if selection.dropped_blocks:
            warnings.append(
                DescriptionWarning(
                    code="source_block_dropped",
                    severity="warning",
                    message=(
                        f"{selection.dropped_blocks} source block(s) did not "
                        "fit inside the source budget and were dropped whole."
                    ),
                    field_path="description_source",
                )
            )

    if not sufficiency.sufficient:
        # The source, not the output, is what is being reported here.
        # The measurement is deterministic and is made on the selected
        # source blocks, before the model was called.
        warnings.append(
            DescriptionWarning(
                code="source_insufficient",
                severity="info",
                message=(
                    f"The English source carries {sufficiency.source_tokens} "
                    f"whitespace-separated tokens, below the "
                    f"{sufficiency.min_source_tokens} tokens the target range "
                    f"needs, and {sufficiency.reason}. The translation is "
                    "faithful to the material that was available; it was "
                    "not padded."
                ),
                field_path="description_source",
            )
        )
    return warnings


def _output_quality_warnings(
    text: str,
    source_text: str,
) -> List[DescriptionWarning]:
    """Return the advisory warnings the translated text produced.

    Both checks are **advisory**. They never reject, modify, truncate or
    discard the generated text: the description is delivered exactly as
    the model returned it, and these warnings are the only thing that
    changes.

    Neither check says anything about factual accuracy. A description can
    pass both and still be a poor translation; a description can fail one
    and still be perfectly good. They are mechanical signals for an
    administrator, not a verdict.

    The whole block is shielded. A detector that raises on an unexpected
    input must not cost the caller an otherwise valid draft, so a
    failure is logged and the checks simply stay silent.
    """

    warnings: List[DescriptionWarning] = []

    try:
        language = assess_language(text)
    except Exception as exc:  # noqa: BLE001
        # A detector failure is never the caller's problem: the
        # description is still valid and is still delivered.
        logger.warning(
            "output_language_assessment_failed error_type=%s",
            type(exc).__name__,
        )
        language = None

    if language is not None and language.sufficient and not language.is_vietnamese:
        warnings.append(
            DescriptionWarning(
                code="output_language_unverified",
                severity="warning",
                message=(
                    f"Only {language.diacritic_ratio:.0%} of the "
                    f"{language.token_count} words in the translation carry a "
                    "Vietnamese diacritic, below the "
                    f"{LANGUAGE_DIACRITIC_THRESHOLD:.0%} threshold this "
                    "heuristic expects from Vietnamese prose. The text may "
                    "be untranslated or only partly translated. It was "
                    "delivered unchanged and was not rejected; a "
                    "deterministic check of diacritics cannot confirm "
                    "anything about the translation's accuracy."
                ),
                field_path="description",
            )
        )

    try:
        repetition = assess_repetition(text, source_text)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            "output_repetition_assessment_failed error_type=%s",
            type(exc).__name__,
        )
        repetition = None

    if repetition is not None and repetition.is_repetitive:
        warnings.append(
            DescriptionWarning(
                code="output_repetition_detected",
                severity="warning",
                message=(
                    f"The translation shows mechanical repetition "
                    f"({repetition.reason}): "
                    f"{repetition.near_duplicate_mass:.0%} of its tokens sit "
                    "in near-duplicate sentences, "
                    f"{repetition.repeated_ngram_ratio:.0%} of its 4-grams are "
                    f"repeated, and {repetition.copied_mass:.0%} of its tokens "
                    "are copied from the English source. The text was "
                    "delivered unchanged and was not rejected; please "
                    "review it before publishing."
                ),
                field_path="description",
            )
        )

    return warnings


def _extracted_status(known: bool) -> FieldVerification:
    """Return the verification status for a deterministically extracted fact.

    The service does **not** run a deterministic verification pass
    over the model output: that pass was bound to the removed structured
    -draft model, and re-implementing it here would duplicate the rule in
    two places. The deterministic
    Steam facts are therefore reported as ``unverified`` - they were
    *extracted*, not checked against a second source.

    The one thing that is never allowed is a value with no status: a
    value that is present always carries ``unverified``, and a value
    that is absent carries ``unknown``.
    """

    if known:
        return FieldVerification(status="unverified")
    return FieldVerification(status="unknown")


def _ids_for(evidence_by_field: Dict[str, str], field_path: str) -> List[str]:
    """Return the evidence ids backing one field, if any."""

    evidence_id = evidence_by_field.get(field_path)
    return [evidence_id] if evidence_id else []


def _enforce_provider_input_size(
    *,
    system_prompt: str,
    user_prompt: str,
    json_schema: Dict[str, Any],
    limit: int,
) -> None:
    """Refuse to send an over-sized prompt to the model.

    The check runs **before** the provider is called, so an over-sized
    prompt never reaches a model, and the prompt is never trimmed.
    """

    schema_text = _json.dumps(
        json_schema, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    size = (
        len(system_prompt.encode("utf-8"))
        + len(user_prompt.encode("utf-8"))
        + len(schema_text.encode("utf-8"))
    )
    if size > limit:
        raise RequestTooLargeError(
            "The provider input exceeds the configured size limit."
        )


def _utc_now_iso() -> str:
    """Return the current UTC time as an ISO-8601 string."""

    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()


__all__ = [
    "PROMPT_VERSION",
    "PROVIDER_JSON_SCHEMA",
    "DescriptionTranslationService",
    "SteamPayloadRetrieverLike",
]

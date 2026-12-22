"""Deterministic validation of a generated description.

These functions operate on the **text** returned by the provider, never on
raw SDK objects. They:

* strip surrounding whitespace,
* reject empty / whitespace-only / obviously unusable output,
* enforce a hard maximum output length (so we never silently truncate),
* report whether the output sits inside the soft target range,
* assess whether the output looks like Vietnamese
  (:func:`assess_language`),
* assess whether the output is mechanically padded
  (:func:`assess_repetition`).

There is no automatic regeneration here — when validation fails, the
orchestrator surfaces a controlled error to the client. The service
explicitly forbids automatic regeneration loops.

**The two quality assessments are advisory.** They measure a mechanical
signal and they report it; they never reject, rewrite, truncate or
discard the generated text, and they never make a claim about factual
accuracy.

The module is **shared**. :func:`count_words` is the word-counting rule
the translation pipeline uses; :func:`validate_generated_text` is the
full validation entry point. The legacy Gemini-backed pipeline that
first introduced them has been removed, but the helpers themselves
are version-neutral and are retained.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import List, Optional, Sequence


@dataclass(frozen=True)
class ValidatedOutput:
    """The result of validating a provider response.

    Attributes
    ----------
    text:
        The cleaned description text. Always a non-empty string.
    word_count:
        Number of whitespace-separated words in the cleaned text.
    within_target_range:
        ``True`` if the word count is inside the soft target range. This
        is purely informational — the validator does not reject output
        that falls outside the range.
    """

    text: str
    word_count: int
    within_target_range: bool


# Whitespace normalisation. Newlines are collapsed to single spaces, then
# leading and trailing whitespace is stripped. We intentionally do **not**
# remove internal newlines paragraph-by-paragraph because the model is
# supposed to write a small block of text and the consumer (the future
# admin UI) is expected to preserve line breaks if any are present.
_MULTI_WS = re.compile(r"[ \t\f\v]+")


def count_words(text: str) -> int:
    """Count whitespace-separated words.

    Uses ``str.split()`` so the result is deterministic and matches the
    intuitive notion of "word count" for plain text. The empty string
    returns 0.
    """

    return len([w for w in text.split() if w])


def normalize_output(text: str) -> str:
    """Strip and collapse internal whitespace runs.

    Empty input is returned as ``""`` so the caller can decide what to do
    with it.
    """

    if not text:
        return ""
    # Normalise line endings first, then collapse runs of horizontal
    # whitespace while keeping newlines.
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _MULTI_WS.sub(" ", cleaned)
    # Trim each line individually so trailing spaces on a line do not
    # accumulate; then strip the whole result.
    lines = [line.strip() for line in cleaned.split("\n")]
    return "\n".join(lines).strip()


def validate_generated_text(
    raw_text: Optional[str],
    *,
    max_words: Optional[int] = None,
    min_target_range: Optional[int] = None,
    max_target_range: Optional[int] = None,
) -> ValidatedOutput:
    """Validate the text returned by the provider.

    The length rules are **optional** and off by default. The production
    pipeline no longer applies any word-count limit, so it calls this
    with none of them: the length of a description follows its source.

    A keyword-only argument is kept for callers that still want a bound
    of their own, but passing one is a choice made by that caller, not a
    rule of the pipeline.
    max_words:
        Optional hard upper bound. When ``None`` (the default) no maximum
        is applied. Exceeding a supplied bound raises
        :class:`InvalidProviderOutputError` so the output is **never**
        silently truncated.
    min_target_range, max_target_range:
        Optional bounds used only to fill ``within_target_range``. They
        never reject anything.
    """

    # Lazy import to avoid a circular dependency with ``app.errors`` at
    # import time (errors.py does not depend on validators, but the
    # import order in some test environments loads validators first).
    from app.errors import InvalidProviderOutputError

    if raw_text is None:
        raise InvalidProviderOutputError("provider returned no text")
    if not isinstance(raw_text, str):
        # Defensive: an upstream that returns, say, a list of segments
        # should not propagate as-is.
        raise InvalidProviderOutputError("provider returned non-text content")

    cleaned = normalize_output(raw_text)
    if not cleaned:
        raise InvalidProviderOutputError("provider returned empty text")

    word_count = count_words(cleaned)
    if word_count == 0:
        raise InvalidProviderOutputError("provider returned whitespace-only text")

    if max_words is not None and word_count > max_words:
        # Never silently truncate: a caller that asked for a bound gets
        # a rejection, not a shortened text.
        raise InvalidProviderOutputError(
            f"provider output exceeds the {max_words}-word maximum"
        )

    within_range = (
        min_target_range is not None
        and max_target_range is not None
        and min_target_range <= word_count <= max_target_range
    )

    return ValidatedOutput(
        text=cleaned,
        word_count=word_count,
        within_target_range=within_range,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Deterministic output-quality assessment (advisory only)
# ─────────────────────────────────────────────────────────────────────────────
#
# The two checks below answer two narrow, mechanical questions about the
# *text the model returned*:
#
# 1. **Is it plausibly Vietnamese?** A cheap diacritic-ratio heuristic.
# 2. **Is it mechanically padded?** Near-duplicate sentences, repeated
#    n-grams, or copy-paste from the English source.
#
# Both are **advisory**. Neither rejects, rewrites, truncates or
# discards anything: they only decide which warning the response
# carries. The generated text itself is never touched.
#
# Neither check says anything about *factual accuracy*. A description can
# pass both checks and still be a bad translation; a description can fail
# one and still be perfectly good. They are quality *signals* for an
# administrator, not a verdict.

#: The Vietnamese combining marks: the six tone marks (grave, acute,
#: hook above, tilde, circumflex, breve) plus the horn (ơ, ư) and the
#: dot below (ạ, ậ, ệ, ị, ọ, ụ).
#:
#: These are the marks that appear in Vietnamese. They are combined with
#: NFD decomposition, so a precomposed character (e.g. ``ạ``) and its
#: decomposed equivalent (e.g. ``a`` + U+0323) are treated identically.
VN_DIACRITIC_MARKS = frozenset(
    "̀"  # combining grave accent
    "́"  # combining acute accent
    "̂"  # combining circumflex accent
    "̃"  # combining tilde accent
    "̆"  # combining breve accent
    "̉"  # combining hook above
    "̛"  # combining horn
    "̣"  # combining dot below
)

#: The base letters a Vietnamese mark can attach to. Restricting the
#: match to these keeps a stray mark on an unrelated letter (a
#: transliteration, a name) from counting as Vietnamese evidence.
VN_BASE_LETTERS = frozenset("aeiouy")

#: The Vietnamese letters that carry no separate combining mark of their
#: own: ``đ``/``Đ`` and the horned ``ơ``/``Ơ``/``ư``/``Ư``.
VN_SPECIFIC_LETTERS = frozenset("đĐơƠưƯ")

#: Minimum number of word tokens before the language heuristic may
#: pronounce a verdict.
#:
#: Below this there is not enough text to judge, and a short description
#: is *not* evidence of a bad translation. The check therefore stays
#: silent rather than guessing.
LANGUAGE_MIN_TOKENS = 20

#: The diacritic ratio below which the output is reported as
#: insufficiently Vietnamese.
#:
#: The ratio is the share of word tokens that carry a Vietnamese
#: diacritic. The threshold was chosen from measured fixtures:
#:
#: ==========================  ========  ========
#: Fixture                     Ratio    Verdict
#: ==========================  ========  ========
#: Natural Vietnamese prose       0.896  quiet
#: Acronym/technical heavy        0.713  quiet
#: List-style prose               0.925  quiet
#: Product names / proper nouns   0.865  quiet
#: Numbers and punctuation        0.796  quiet
#: 50/50 English/Vietnamese      0.505  warns
#: English (untranslated)         0.000  warns
#: ==========================  ========  ========
#:
#: The threshold sits in the empty band between the heaviest legitimate
#: Vietnamese fixture (0.713) and a half-translated passage (0.505).
#: A genuine Vietnamese description — even one saturated with English
#: acronyms, product names and hardware numbers — stays comfortably
#: above it, because Vietnamese is written with diacritics on the large
#: majority of its syllables. The rule is deliberately **not** "every
#: word must carry a diacritic": a description full of proper nouns and
#: technical terms still passes.
#:
#: This is a **heuristic**, not a language detector. It measures one
#: signal — the presence of Vietnamese diacritics — and it is silent on
#: text too short to judge.
LANGUAGE_DIACRITIC_THRESHOLD = 0.60

#: Minimum number of normalised tokens a sentence must have before it is
#: considered for near-duplicate detection.
#:
#: Vietnamese writes roughly 1.4 tokens per English word, so eight tokens
#: is a short but complete clause. Shorter sentences are excluded
#: entirely: a repeated two-word phrase ("Đây là trò chơi.") is normal
#: prose, not mechanical padding, and must not dominate the result.
REPETITION_MIN_SENTENCE_TOKENS = 8

#: Minimum number of eligible sentences before the repetition check may
#: pronounce a verdict. Below this there is nothing to compare.
REPETITION_MIN_SENTENCES = 3

#: The token-sequence similarity at or above which two sentences are
#: treated as near-duplicates.
#:
#: Measured on legitimate Vietnamese prose the highest pairwise
#: similarity was 0.552 (a description saturated with repeated technical
#: terms), and 0.467 for a list-style description whose sentences share
#: a common frame. A real near-duplicate pair scores 0.896. The floor of
#: 0.80 therefore sits in the empty band between "legitimately similar"
#: and "actually the same sentence".
NEAR_DUPLICATE_SIMILARITY = 0.80

#: The share of the description's tokens that must sit in near-duplicate
#: sentences before the repetition is reported.
#:
#: Measured: legitimate prose 0.000, a description padded with ten
#: identical filler sentences 0.211. The threshold of 0.20 is above the
#: padded case and far above the legitimate one. A *single* duplicated
#: sentence in an otherwise varied description scores about 0.14 and is
#: deliberately **not** reported: one repetition is not "substantial
#: mechanical repetition".
NEAR_DUPLICATE_MASS_THRESHOLD = 0.20

#: The size of the n-gram window used by the repeated-phrase check.
REPETITION_NGRAM_SIZE = 4

#: The share of repeated 4-grams at which the description is reported.
#:
#: Measured: legitimate prose 0.023, a heavily acronym-laden description
#: 0.064, a list-style description 0.039, a padded description 0.225.
#: The threshold of 0.25 sits above every legitimate fixture.
REPETITION_NGRAM_THRESHOLD = 0.25

#: The number of consecutive **unaccented** tokens that must appear
#: verbatim in the English source before the copy-paste check counts
#: them.
#:
#: The source is English and the output is Vietnamese, so a shared
#: single word ("Steam", "Workshop", "Portal") is evidence of nothing.
#: A *run* of eight consecutive unaccented tokens is a pasted passage,
#: not a shared term.
COPY_PASTE_MIN_RUN_TOKENS = 8

#: The share of the description's tokens that must be a pasted English
#: passage before the copy-paste is reported.
#:
#: Measured: a description with one pasted English passage scored 0.251;
#: every legitimate description scored 0.000. The threshold of 0.08 is
#: comfortably above the legitimate band and below the pasted case.
COPY_PASTE_MASS_THRESHOLD = 0.08

#: Sentence boundaries: a terminator followed by whitespace, or a line
#: break.
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?…])\s+|\n+")


def _is_word_character(ch: str) -> bool:
    """Whether the character belongs inside a word token.

    Letters count. Combining marks count too: a decomposed syllable such
    as ``a`` + U+0301 must stay a single token, not split into two.
    Digits and punctuation do not: they are separators, and they are
    not language evidence.
    """

    return ch.isalpha() or unicodedata.category(ch) == "Mn"


def tokenize_words(text: str) -> List[str]:
    """Split the text into word tokens.

    Only alphabetic characters (and the combining marks attached to
    them) form tokens. Numbers, punctuation and whitespace act as
    separators, so a description full of ``4K``, ``60 FPS`` and
    ``16:9`` contributes far fewer tokens than it has whitespace
    separated words.

    The text is normalised to NFC first, so the precomposed and the
    decomposed spelling of a syllable yield the same tokens.
    """

    tokens: List[str] = []
    current: List[str] = []
    for ch in unicodedata.normalize("NFC", text or ""):
        if _is_word_character(ch):
            current.append(ch)
        elif current:
            tokens.append("".join(current))
            current = []
    if current:
        tokens.append("".join(current))
    return tokens


def has_vietnamese_diacritic(word: str) -> bool:
    """Whether the token carries a Vietnamese diacritic.

    The word is decomposed with NFD, so a precomposed character (``ạ``)
    and its decomposed form (``a`` + U+0323) are recognised identically.
    The mark must sit on a Vietnamese vowel or on ``y``; a mark on any
    other letter is a transliteration artefact, not Vietnamese evidence.

    The letters that need no separate mark — ``đ``, ``ơ``, ``ư`` — are
    recognised directly.
    """

    if any(ch in VN_SPECIFIC_LETTERS for ch in word):
        return True

    previous = ""
    for ch in unicodedata.normalize("NFD", word):
        if unicodedata.category(ch) == "Mn":
            if ch in VN_DIACRITIC_MARKS and previous.lower() in VN_BASE_LETTERS:
                return True
        else:
            previous = ch
    return False


def vietnamese_diacritic_ratio(text: str) -> float:
    """The share of word tokens that carry a Vietnamese diacritic.

    Returns ``0.0`` for text with no word tokens at all.
    """

    tokens = tokenize_words(text)
    if not tokens:
        return 0.0
    marked = sum(1 for token in tokens if has_vietnamese_diacritic(token))
    return marked / len(tokens)


@dataclass(frozen=True)
class LanguageAssessment:
    """The outcome of the Vietnamese-language heuristic.

    Attributes
    ----------
    token_count:
        The number of word tokens the assessment looked at.
    diacritic_ratio:
        The share of those tokens carrying a Vietnamese diacritic.
    sufficient:
        Whether there was enough text to judge at all. Below
        :data:`LANGUAGE_MIN_TOKENS` the assessment stays silent.
    is_vietnamese:
        Whether the text looks sufficiently Vietnamese. It is ``False``
        both when the text is clearly not Vietnamese **and** when there
        was not enough text to judge — the two cases are distinguished
        by :attr:`sufficient`.
    """

    token_count: int
    diacritic_ratio: float
    sufficient: bool
    is_vietnamese: bool


def assess_language(text: str) -> LanguageAssessment:
    """Assess whether the output looks like Vietnamese.

    The heuristic measures one signal: the share of word tokens that
    carry a Vietnamese diacritic. It is deliberately conservative and
    deliberately **not** a language detector — it cannot tell Vietnamese
    from a closely related language, it cannot judge text it has too
    little of, and a good Vietnamese description can still fail it.

    It never rejects anything. The caller turns the result into an
    advisory warning.
    """

    tokens = tokenize_words(text)
    ratio = vietnamese_diacritic_ratio(text)
    sufficient = len(tokens) >= LANGUAGE_MIN_TOKENS
    return LanguageAssessment(
        token_count=len(tokens),
        diacritic_ratio=ratio,
        sufficient=sufficient,
        is_vietnamese=(not sufficient) or ratio >= LANGUAGE_DIACRITIC_THRESHOLD,
    )


def split_sentences(text: str) -> List[str]:
    """Split the text into sentences.

    A sentence ends at ``.``, ``!``, ``?`` or ``…`` followed by
    whitespace, or at a line break. Empty fragments are dropped.
    """

    parts = [part.strip() for part in _SENTENCE_SPLIT.split(
        unicodedata.normalize("NFC", text or "")
    )]
    return [part for part in parts if part]


def normalize_tokens(text: str) -> List[str]:
    """Normalise the text into comparable tokens.

    The text is normalised to NFC, case-folded, and reduced to
    alphabetic characters and their combining marks. Punctuation and
    digits are dropped, so two sentences that differ only in their
    punctuation compare equal.
    """

    normalized = unicodedata.normalize("NFC", text or "").casefold()
    cleaned = "".join(
        ch
        if (ch.isalpha() or unicodedata.category(ch) == "Mn")
        else " "
        for ch in normalized
    )
    return cleaned.split()


def token_similarity(left: Sequence[str], right: Sequence[str]) -> float:
    """The similarity of two token sequences, between ``0.0`` and ``1.0``.

    The comparison is over the **token sequences**, not over the raw
    characters. A character-level comparison inflates the score of two
    sentences that merely share a long prefix and differ in their tail;
    a token-level comparison does not.
    """

    if not left or not right:
        return 0.0
    return SequenceMatcher(None, left, right, autojunk=False).ratio()


@dataclass(frozen=True)
class RepetitionAssessment:
    """The outcome of the repetition and padding detector.

    Attributes
    ----------
    sentence_count:
        The number of sentences long enough to be compared.
    token_count:
        The number of normalised tokens those sentences carry.
    near_duplicate_mass:
        The share of those tokens that sit in a near-duplicate sentence.
    repeated_ngram_ratio:
        The share of repeated 4-grams.
    copied_mass:
        The share of those tokens that are a pasted passage from the
        English source.
    copied_tokens:
        The number of those tokens that are a pasted passage from the
        English source.
    max_similarity:
        The highest similarity found between two eligible sentences.
    is_repetitive:
        Whether the evidence indicates substantial mechanical
        repetition.
    reason:
        Which signal triggered the verdict, or ``"not enough material"``
        when the check stayed silent.
    """

    sentence_count: int
    token_count: int
    near_duplicate_mass: float
    repeated_ngram_ratio: float
    copied_mass: float
    copied_tokens: int
    max_similarity: float
    is_repetitive: bool
    reason: str


def _contains_sequence(haystack: Sequence[str], needle: Sequence[str]) -> bool:
    """Whether ``needle`` appears as a contiguous run inside ``haystack``."""

    length = len(needle)
    if length == 0 or length > len(haystack):
        return False
    for index in range(len(haystack) - length + 1):
        if haystack[index:index + length] == needle:
            return True
    return False


def assess_repetition(text: str, source_text: Optional[str] = None) -> RepetitionAssessment:
    """Assess whether the output is mechanically padded.

    Three independent signals are measured:

    * **Near-duplicate mass** — the share of tokens sitting in a
      sentence that repeats one already seen.
    * **Repeated n-grams** — the share of repeated 4-grams.
    * **Copy-paste** — the share of tokens forming a run of consecutive
      *unaccented* tokens that appears verbatim in the English source.
      The source is English and the output is Vietnamese, so a shared
      product name or technical term is never evidence; only a pasted
      passage is.

    The detector is advisory. It never rewrites the text and it never
    decides the text is worthless — it only reports that the output
    *looks* padded.
    """

    sentences = split_sentences(text)
    eligible: List[str] = []
    for sentence in sentences:
        tokens = normalize_tokens(sentence)
        if len(tokens) >= REPETITION_MIN_SENTENCE_TOKENS:
            eligible.append(sentence)

    all_tokens: List[str] = []
    for sentence in eligible:
        all_tokens.extend(normalize_tokens(sentence))
    token_count = len(all_tokens)

    if len(eligible) < REPETITION_MIN_SENTENCES or token_count == 0:
        return RepetitionAssessment(
            sentence_count=len(eligible),
            token_count=token_count,
            near_duplicate_mass=0.0,
            repeated_ngram_ratio=0.0,
            copied_mass=0.0,
            copied_tokens=0,
            max_similarity=0.0,
            is_repetitive=False,
            reason="not enough material",
        )

    # Near-duplicate detection. Each sentence is compared against the
    # sentences already *retained*; a sentence judged a duplicate is
    # not retained, so one padded sentence cannot drag its own copies
    # into the result a second time.
    retained: List[List[str]] = []
    near_duplicate_tokens = 0
    max_similarity = 0.0
    for sentence in eligible:
        tokens = normalize_tokens(sentence)
        best = 0.0
        for candidate in retained:
            score = token_similarity(tokens, candidate)
            if score > best:
                best = score
        if best > max_similarity:
            max_similarity = best
        if best >= NEAR_DUPLICATE_SIMILARITY:
            near_duplicate_tokens += len(tokens)
        else:
            retained.append(tokens)

    near_duplicate_mass = near_duplicate_tokens / token_count

    # Repeated 4-grams.
    repeated_ngram_ratio = 0.0
    if token_count >= REPETITION_NGRAM_SIZE:
        size = REPETITION_NGRAM_SIZE
        grams = [
            tuple(all_tokens[index:index + size])
            for index in range(token_count - size + 1)
        ]
        repeated_ngram_ratio = (len(grams) - len(set(grams))) / len(grams)

    # Copy-paste from the English source.
    copied_tokens = 0
    if source_text:
        source_tokens = normalize_tokens(source_text)
        output_tokens = tokenize_words(text)
        index = 0
        while index < len(output_tokens):
            if has_vietnamese_diacritic(output_tokens[index]):
                index += 1
                continue
            end = index
            while end < len(output_tokens) and not has_vietnamese_diacritic(
                output_tokens[end]
            ):
                end += 1
            if end - index >= COPY_PASTE_MIN_RUN_TOKENS:
                run = normalize_tokens(" ".join(output_tokens[index:end]))
                if run and _contains_sequence(source_tokens, run):
                    copied_tokens += end - index
            index = end
    copied_mass = copied_tokens / token_count

    if near_duplicate_mass >= NEAR_DUPLICATE_MASS_THRESHOLD:
        is_repetitive = True
        reason = "near-duplicate sentences"
    elif repeated_ngram_ratio >= REPETITION_NGRAM_THRESHOLD:
        is_repetitive = True
        reason = "repeated phrase patterns"
    elif copied_mass >= COPY_PASTE_MASS_THRESHOLD:
        is_repetitive = True
        reason = "text copied from the source"
    else:
        is_repetitive = False
        reason = ""

    return RepetitionAssessment(
        sentence_count=len(eligible),
        token_count=token_count,
        near_duplicate_mass=near_duplicate_mass,
        repeated_ngram_ratio=repeated_ngram_ratio,
        copied_mass=copied_mass,
        copied_tokens=copied_tokens,
        max_similarity=max_similarity,
        is_repetitive=is_repetitive,
        reason=reason,
    )

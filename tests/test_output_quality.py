"""Tests for the deterministic output-quality checks.

The two checks are **advisory**. These tests therefore assert two things
at once: that the checks *fire* on the conditions they are meant to
catch, and that they stay *silent* on the legitimate material they must
not disturb.

Every fixture is deterministic and hand-written. Nothing here calls a
model, a network service or a database.
"""

from __future__ import annotations

import unicodedata

import pytest

from app.validators.output import (
    COPY_PASTE_MASS_THRESHOLD,
    COPY_PASTE_MIN_RUN_TOKENS,
    LANGUAGE_DIACRITIC_THRESHOLD,
    LANGUAGE_MIN_TOKENS,
    NEAR_DUPLICATE_MASS_THRESHOLD,
    NEAR_DUPLICATE_SIMILARITY,
    REPETITION_MIN_SENTENCES,
    REPETITION_MIN_SENTENCE_TOKENS,
    REPETITION_NGRAM_THRESHOLD,
    LanguageAssessment,
    RepetitionAssessment,
    assess_language,
    assess_repetition,
    has_vietnamese_diacritic,
    normalize_tokens,
    split_sentences,
    tokenize_words,
    vietnamese_diacritic_ratio,
)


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

MIXED_HALF = (
    "Portal 2 draws from the award-winning formula of innovative gameplay. Trò "
    "chơi sử dụng công nghệ tiên tiến để tạo ra những câu đối đầy thử thách. The "
    "player explores never-before-seen areas of the Aperture Science Labs và được "
    "gặp lại GLaDOS trong một cuộc phiêu lưu hấp dẫn. Cooperative mode forces "
    "players to reconsider everything they thought they knew about portals, và đòi "
    "hỏi sự phối hợp hoàn hảo của người chơi. The single-player portion introduces "
    "a cast of dynamic new characters và một câu chuyện riêng biệt hoàn toàn mới."
)

VIETNAMESE_TECHNICAL = (
    "Trò chơi hỗ trợ chế độ PvP, chế độ CO-OP và chế độ FPS với máy chủ riêng. "
    "Người chơi có thể dùng tính năng PvP để đấu với người chơi khác trên máy chủ "
    "PvP. Chế độ CO-OP cho phép hai người chơi cùng tham gia một chiến dịch CO-OP "
    "dài hơn. Chế độ FPS yêu cầu phần cứng cao hơn một chút so với chế độ CO-OP "
    "thường gặp. Steam Workshop cho phép chia sẻ bản đồ PvP cùng cấu hình CO-OP "
    "tùy chỉnh. Người chơi theo dõi FPS trong chế độ PvP để điều chỉnh thiết lập "
    "đồ họa. Bản cập nhật hỗ trợ thêm nhiều bản đồ CO-OP cho chế độ PvP mới."
)

VIETNAMESE_NUMERIC = (
    "Trò chơi hỗ trợ 4K, 60 FPS, HDR và thiết bị chơi tay. Người chơi có thể "
    "điều chỉnh 3 mức đồ họa, chọn 5 chế độ khó và theo dõi 2 chỉ số hiệu năng. "
    "Bản cập nhật 1.2 bổ sung 10 màn chơi mới cho cả chế độ đơn và hợp tác. Yêu "
    "cầu phần cứng tối thiểu: CPU 3.0 GHz, RAM 2 GB và GPU 128 MB là đủ. Trò chơi "
    "chạy trên Windows 7, macOS và Linux một cách ổn định."
)

VIETNAMESE_PROPER_NOUNS = (
    "Trò chơi này có tên là Portal 2 và thuộc thể loại phiêu lưu giải đấu. "
    "Người chơi sẽ được khám phá nhiều khu vực bí ẩn và giải quyết những câu đối "
    "đầy thử thách trong không gian vô định của Phòng thí nghiệm Khẩu quang học. "
    "Công nghệ cổng thời gian kết nối hai điểm bất kỳ trong không gian vật lý một "
    "cách chính xác tuyệt đối. Chế độ hợp tác hai người cho phép người chơi trải "
    "nghiệm cùng nhau một câu chuyện riêng biệt với những nhân vật hoàn toàn mới "
    "xuất hiện trong trò chơi. GLaDOS vẫn luôn là người bạn đồng hành đầy tính cách."
)

#: A description whose sentences share a common frame but carry different
#: content. This is the realistic false-positive risk: it *looks* padded
#: to a naive detector, but it is ordinary prose.
VIETNAMESE_LIST_STYLE = (
    "Người chơi sẽ được khám phá vùng đất băng giá phía bắc của quần đảo. "
    "Người chơi sẽ tìm thấy những tàn tích cổ xưa bị chôn vùi dưới lớp tuyết. "
    "Người chơi sẽ phải đối mặt với những cơn bão tuyết dữ dội vào mùa đông. "
    "Người chơi sẽ gặp gỡ những người định cư sống sót trong điều kiện khắc nghiệt. "
    "Người chơi sẽ tìm ra manh mối về cách tốt chức biệt đã mất tích trong khu rừng. "
    "Người chơi sẽ được trang bị những dụng cụ sinh tồn do các nhà thám hiểm chế tạo."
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

VIETNAMESE_IDENTICAL_SENTENCES = (
    "Portal 2 kế nối người chơi với công trình kiến trúc vô định của Phòng thí "
    "nghiệm Khẩu quang học. "
    "Portal 2 kế nối người chơi với công trình kiến trúc vô định của Phòng thí "
    "nghiệm Khẩu quang học. "
    "Portal 2 kế nối người chơi với công trình kiến trúc vô định của Phòng thí "
    "nghiệm Khẩu quang học. "
    "Portal 2 kế nối người chơi với công trình kiến trúc vô định của Phòng thí "
    "nghiệm Khẩu quang học."
)

VIETNAMESE_NEAR_DUPLICATES = (
    "Người chơi sẽ bước vào những khu vực chưa từng được khám phá, gặp lại GLaDOS "
    "và giải quyết những cơ đấu đầy thử thách trong Phòng thí nghiệm Khẩu quang "
    "học. Người chơi sẽ bước vào những khu vực chưa từng được khám phá, gặp lại "
    "GLaDOS và giải quyết những cơ đấu đầy thử thách trong một thế giới vô định. "
    "Âm thanh và bản nhạc gốc được sáng tác đặc biệt nhằm tạo nên trải nghiệm khó "
    "quên cho người chơi. Chế độ hợp tác hai người cho phép người chơi trải nghiệm "
    "cùng nhau một câu chuyện riêng biệt với những nhân vật hoàn toàn mới xuất hiện "
    "trong trò chơi."
)

VIETNAMESE_SHORT_PHRASE_REPEATED = (
    "Portal 2 kế nối người chơi với công trình kiến trúc vô định của Phòng thí "
    "nghiệm Khẩu quang học. Đây là trò chơi. Người chơi sẽ bước vào những khu vực "
    "chưa từng được khám phá, gặp lại GLaDOS và giải quyết những cơ đấu đầy thử "
    "thách. Đây là trò chơi. Âm thanh và bản nhạc gốc được sáng tác đặc biệt nhằm "
    "tạo nên trải nghiệm khó quên cho người chơi. Đây là trò chơi. Bản cập nhật mới "
    "bổ sung nhiều tính năng hấp dẫn giúp người chơi trải nghiệm tốt hơn. Đây là trò "
    "chơi. Hệ thống Steam Workshop cho phép tạo và chia sẻ các màn chơi tùy chỉnh "
    "với cộng đồng người chơi. Đây là trò chơi."
)

ENGLISH_SOURCE = (
    "Portal 2 draws from the award-winning formula of innovative gameplay, story "
    "and music that earned the original Portal over 70 industry accolades. "
    "Players explore never-before-seen areas of the Aperture Science Labs and are "
    "reunited with GLaDOS, the occasionally murderous computer companion."
)

VIETNAMESE_WITH_PASTED_ENGLISH = (
    "Portal 2 kế nối người chơi với công trình kiến trúc vô định của Phòng thí "
    "nghiệm Khẩu quang học. Người chơi sẽ bước vào những khu vực chưa từng được "
    "khám phá, gặp lại GLaDOS và giải quyết những cơ đấu đầy thử thách. "
    "Portal 2 draws from the award-winning formula of innovative gameplay, story "
    "and music that earned the original Portal over 70 industry accolades. "
    "Players explore never-before-seen areas of the Aperture Science Labs and are "
    "reunited with GLaDOS, the occasionally murderous computer companion. "
    "Chế độ hợp tác hai người cho phép người chơi trải nghiệm cùng nhau một câu "
    "chuyện riêng biệt với những nhân vật hoàn toàn mới xuất hiện trong trò chơi."
)


# ── Vietnamese-language verification ──────────────────────────────────────


class TestTokenizer:
    """The tokenizer is Unicode-aware and ignores non-letters."""

    def test_punctuation_and_numbers_are_separators(self) -> None:
        assert tokenize_words("4K, 60 FPS; 16:9") == ["K", "FPS"]

    def test_acronyms_survive_as_words(self) -> None:
        assert tokenize_words("PvP và CO-OP") == ["PvP", "và", "CO", "OP"]

    def test_a_decomposed_syllable_stays_one_token(self) -> None:
        # "a" + combining acute must not split into two tokens.
        decomposed = "á"
        assert tokenize_words(decomposed) == ["á"]

    def test_empty_text_yields_no_tokens(self) -> None:
        assert tokenize_words("") == []
        assert tokenize_words("   \n\t  ") == []


class TestDiacriticDetection:
    """The diacritic rule covers the full Vietnamese mark set."""

    @pytest.mark.parametrize(
        "word",
        [
            "á", "à", "ả", "ã", "ạ",  # a
            "ấ", "ầ", "ẩ", "ẫ", "ậ",  # a circumflex
            "ắ", "ằ", "ẳ", "ẵ", "ặ",  # a breve
            "é", "è", "ẻ", "ẽ", "ẹ",  # e
            "ê", "ế", "ề", "ể", "ễ", "ệ",  # e circumflex
            "í", "ì", "ỉ", "ĩ", "ị",  # i
            "ó", "ò", "ỏ", "õ", "ọ",  # o
            "ô", "ố", "ồ", "ổ", "ỗ", "ộ",  # o circumflex
            "ơ", "ớ", "ờ", "ở", "ỡ", "ợ",  # o horn
            "ú", "ù", "ủ", "ũ", "ụ",  # u
            "ư", "ứ", "ừ", "ử", "ữ", "ự",  # u horn
            "ý", "ỳ", "ỷ", "ỹ", "ỵ",  # y
            "đ",  # d with stroke
        ],
    )
    def test_every_vietnamese_vowel_form_is_recognised(self, word: str) -> None:
        assert has_vietnamese_diacritic(word) is True

    @pytest.mark.parametrize("word", ["gameplay", "Portal", "Steam", "FPS", "Workshop"])
    def test_plain_english_words_carry_no_vietnamese_diacritic(self, word: str) -> None:
        assert has_vietnamese_diacritic(word) is False

    def test_the_precomposed_and_the_decomposed_spelling_agree(self) -> None:
        precomposed = "ạ"
        decomposed = unicodedata.normalize("NFD", precomposed)
        assert precomposed != decomposed  # the fixture is genuinely decomposed
        assert has_vietnamese_diacritic(precomposed) is True
        assert has_vietnamese_diacritic(decomposed) is True


class TestLanguageAssessment:
    """The language heuristic fires only on the conditions it should."""

    def test_natural_vietnamese_is_accepted(self) -> None:
        result = assess_language(VIETNAMESE_PROSE)
        assert isinstance(result, LanguageAssessment)
        assert result.sufficient is True
        assert result.is_vietnamese is True
        assert result.diacritic_ratio >= LANGUAGE_DIACRITIC_THRESHOLD

    def test_untranslated_english_is_rejected(self) -> None:
        result = assess_language(ENGLISH_PROSE)
        assert result.sufficient is True
        assert result.is_vietnamese is False
        assert result.diacritic_ratio == 0.0

    def test_a_half_translated_passage_is_rejected(self) -> None:
        # The mixed fixture sits below the documented threshold, so the
        # warning fires: the text is only partly Vietnamese.
        result = assess_language(MIXED_HALF)
        assert result.sufficient is True
        assert result.is_vietnamese is False

    def test_acronyms_and_technical_terms_do_not_produce_an_unreasonable_result(
        self,
    ) -> None:
        result = assess_language(VIETNAMESE_TECHNICAL)
        assert result.sufficient is True
        assert result.is_vietnamese is True

    def test_numbers_and_punctuation_are_not_language_evidence(self) -> None:
        result = assess_language(VIETNAMESE_NUMERIC)
        assert result.sufficient is True
        assert result.is_vietnamese is True

    def test_proper_nouns_do_not_produce_an_unreasonable_result(self) -> None:
        result = assess_language(VIETNAMESE_PROPER_NOUNS)
        assert result.sufficient is True
        assert result.is_vietnamese is True

    def test_empty_input_is_handled_safely(self) -> None:
        result = assess_language("")
        assert result.token_count == 0
        assert result.sufficient is False
        assert result.diacritic_ratio == 0.0
        # Not enough material to judge: the check stays silent.
        assert result.is_vietnamese is True

    def test_a_very_short_input_is_handled_safely(self) -> None:
        result = assess_language("Xin chào")
        assert result.token_count < LANGUAGE_MIN_TOKENS
        assert result.sufficient is False
        # The check does not pronounce a verdict on text it cannot judge.
        assert result.is_vietnamese is True

    def test_a_short_english_input_is_not_judged_either(self) -> None:
        result = assess_language("This is a description.")
        assert result.sufficient is False
        assert result.is_vietnamese is True

    def test_the_result_is_stable_across_unicode_normalisations(self) -> None:
        baseline = assess_language(VIETNAMESE_PROSE)
        for form in ("NFC", "NFD", "NFKC", "NFKD"):
            other = assess_language(unicodedata.normalize(form, VIETNAMESE_PROSE))
            assert other.diacritic_ratio == pytest.approx(baseline.diacritic_ratio), form
            assert other.token_count == baseline.token_count, form
            assert other.is_vietnamese == baseline.is_vietnamese, form

    def test_the_ratio_of_text_with_no_words_is_zero(self) -> None:
        assert vietnamese_diacritic_ratio("12345 !!! ???") == 0.0


# ── Repetition and padding detection ──────────────────────────────────────


class TestRepetitionDetector:
    """The repetition detector fires only on genuine mechanical padding."""

    def test_varied_vietnamese_prose_is_accepted(self) -> None:
        result = assess_repetition(VIETNAMESE_PROSE)
        assert isinstance(result, RepetitionAssessment)
        assert result.is_repetitive is False
        assert result.reason == ""

    def test_identical_repeated_sentences_are_detected(self) -> None:
        result = assess_repetition(VIETNAMESE_IDENTICAL_SENTENCES)
        assert result.is_repetitive is True
        assert result.near_duplicate_mass >= NEAR_DUPLICATE_MASS_THRESHOLD

    def test_near_duplicate_sentences_are_detected(self) -> None:
        result = assess_repetition(VIETNAMESE_NEAR_DUPLICATES)
        assert result.is_repetitive is True

    def test_padding_is_detected(self) -> None:
        result = assess_repetition(VIETNAMESE_PADDED)
        assert result.is_repetitive is True
        assert result.reason

    def test_a_repeated_short_phrase_does_not_trigger_the_warning(self) -> None:
        # "Đây là trò chơi." is four tokens: below the sentence floor, so
        # it is excluded from the comparison entirely.
        result = assess_repetition(VIETNAMESE_SHORT_PHRASE_REPEATED)
        assert result.is_repetitive is False

    def test_repeated_technical_terms_do_not_cause_a_false_positive(self) -> None:
        result = assess_repetition(VIETNAMESE_TECHNICAL)
        assert result.is_repetitive is False

    def test_repeated_proper_nouns_do_not_cause_a_false_positive(self) -> None:
        result = assess_repetition(VIETNAMESE_PROPER_NOUNS)
        assert result.is_repetitive is False

    def test_list_style_prose_with_a_shared_frame_is_accepted(self) -> None:
        # Every sentence starts the same way but carries different
        # content. This is ordinary prose, not padding.
        result = assess_repetition(VIETNAMESE_LIST_STYLE)
        assert result.is_repetitive is False

    def test_english_prose_is_accepted(self) -> None:
        result = assess_repetition(ENGLISH_PROSE)
        assert result.is_repetitive is False

    def test_a_pasted_english_passage_is_detected(self) -> None:
        result = assess_repetition(VIETNAMESE_WITH_PASTED_ENGLISH, ENGLISH_SOURCE)
        assert result.is_repetitive is True
        assert result.copied_mass >= COPY_PASTE_MASS_THRESHOLD
        assert result.copied_tokens > 0

    def test_a_shared_product_name_alone_is_not_copy_paste(self) -> None:
        # The source is English and the output is Vietnamese. A shared
        # product name is not evidence of padding.
        result = assess_repetition(VIETNAMESE_PROPER_NOUNS, ENGLISH_SOURCE)
        assert result.copied_mass == 0.0
        assert result.is_repetitive is False

    def test_text_too_short_to_compare_stays_silent(self) -> None:
        result = assess_repetition("Một câu ngắn. Hai câu ngắn.")
        assert result.is_repetitive is False
        assert result.reason == "not enough material"
        assert result.sentence_count < REPETITION_MIN_SENTENCES

    def test_empty_input_is_handled_safely(self) -> None:
        result = assess_repetition("")
        assert result.is_repetitive is False
        assert result.token_count == 0
        assert result.reason == "not enough material"

    def test_punctuation_and_order_do_not_change_the_verdict(self) -> None:
        # The same sentences with a different order and different
        # trailing punctuation must reach the same conclusion.
        first = assess_repetition(VIETNAMESE_PADDED)
        sentences = list(reversed(split_sentences(VIETNAMESE_PADDED)))
        second = assess_repetition(" ; ".join(sentences))
        assert first.is_repetitive is True
        assert second.is_repetitive is True

    def test_the_detector_does_not_modify_the_text(self) -> None:
        original = VIETNAMESE_PADDED
        copy = str(original)
        assess_repetition(original)
        assert original == copy

    def test_the_source_is_only_used_when_it_is_supplied(self) -> None:
        with_source = assess_repetition(VIETNAMESE_WITH_PASTED_ENGLISH, ENGLISH_SOURCE)
        without_source = assess_repetition(VIETNAMESE_WITH_PASTED_ENGLISH)
        assert with_source.copied_mass > 0.0
        assert without_source.copied_mass == 0.0

    def test_the_thresholds_are_the_documented_ones(self) -> None:
        assert NEAR_DUPLICATE_SIMILARITY == 0.80
        assert NEAR_DUPLICATE_MASS_THRESHOLD == 0.20
        assert REPETITION_NGRAM_THRESHOLD == 0.25
        assert COPY_PASTE_MIN_RUN_TOKENS == 8
        assert COPY_PASTE_MASS_THRESHOLD == 0.08
        assert REPETITION_MIN_SENTENCE_TOKENS == 8
        assert REPETITION_MIN_SENTENCES == 3


class TestNormalization:
    """The comparison normalisation is consistent and text-preserving."""

    def test_punctuation_is_dropped(self) -> None:
        assert normalize_tokens("Xin chào, bạn!") == ["xin", "chào", "bạn"]

    def test_case_is_folded(self) -> None:
        assert normalize_tokens("PORTAL two") == ["portal", "two"]

    def test_normalisation_does_not_change_the_source_text(self) -> None:
        text = "Bản dịch tiếng Việt."
        copy = str(text)
        normalize_tokens(text)
        assert text == copy

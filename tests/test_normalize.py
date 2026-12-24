from copy import deepcopy

import pytest

from nano_hafez.data.normalize import normalize_text, normalize_verses


def test_unicode_normalization_composes_decomposed_letters(normalization_config):
    # Alef (U+0627) followed by madda (U+0653) becomes Alef with madda (U+0622) in NFC.
    result = normalize_text("ا\u0653", normalization_config)
    assert result == "آ"


def test_unicode_form_is_configurable(normalization_config):
    config = deepcopy(normalization_config)
    config["unicode_form"] = "NFD"
    config["remove_categories"] = []

    result = normalize_text("آ", config)

    assert result == "ا\u0653"


def test_character_mapping_rewrites_arabic_variants(normalization_config):
    text = "علي كتاب أحمد إبراهيم ٱ موسى"

    result = normalize_text(text, normalization_config)

    assert result == "علی کتاب احمد ابراهیم ا موسی"


def test_configured_characters_are_removed(normalization_config):
    text = "س\u0640\u0640\u0640لام \u200eدنیا\u200f"

    result = normalize_text(text, normalization_config)

    assert result == "سلام دنیا"


def test_combining_marks_are_removed_by_category(normalization_config):
    text = "مُحَمَّد"

    result = normalize_text(text, normalization_config)

    assert result == "محمد"


@pytest.mark.parametrize(
    ("action", "expected"),
    [
        ("replace_with_space", "سلام دنیا"),
        ("remove", "سلامدنیا"),
        ("preserve", "سلام،دنیا!"),
    ],
)
def test_punctuation_actions(normalization_config, action, expected):
    config = deepcopy(normalization_config)
    config["punctuation"] = action

    result = normalize_text("سلام،دنیا!", config)

    assert result == expected


def test_unknown_punctuation_action_is_rejected(normalization_config):
    config = deepcopy(normalization_config)
    config["punctuation"] = "unknown"

    with pytest.raises(ValueError):
        normalize_text("سلام!", config)


@pytest.mark.parametrize(
    ("action", "expected"),
    [
        ("replace_with_space", "a b c d"),
        ("remove", "abcd"),
        ("preserve", "a\r\nb\rc\nd"),
    ],
)
def test_line_break_actions(normalization_config, action, expected):
    config = deepcopy(normalization_config)
    config["line_breaks"] = action

    result = normalize_text("a\r\nb\rc\nd", config)

    assert result == expected


def test_unknown_line_break_action_is_rejected(normalization_config):
    config = deepcopy(normalization_config)
    config["line_breaks"] = "unknown"

    with pytest.raises(ValueError):
        normalize_text("a\nb", config)


@pytest.mark.parametrize(
    ("action", "expected"),
    [
        ("replace_with_space", "a b"),
        ("remove", "ab"),
        ("preserve", "a\u00a0b"),
    ],
)
def test_nobreak_space_actions(normalization_config, action, expected):
    config = deepcopy(normalization_config)
    config["nobreak_space"] = action

    result = normalize_text("a\u00a0b", config)

    assert result == expected


def test_unknown_nobreak_space_action_is_rejected(normalization_config):
    config = deepcopy(normalization_config)
    config["nobreak_space"] = "unknown"

    with pytest.raises(ValueError):
        normalize_text("a\u00a0b", config)


@pytest.mark.parametrize(
    ("action", "expected"),
    [
        ("replace_with_space", "می خواهم"),
        ("remove", "میخواهم"),
        ("preserve", "می\u200cخواهم"),
    ],
)
def test_zero_width_nonjoiner_actions(normalization_config, action, expected):
    config = deepcopy(normalization_config)
    config["zero_width_nonjoiner"] = action

    result = normalize_text("می\u200cخواهم", config)

    assert result == expected


def test_unknown_zero_width_nonjoiner_action_is_rejected(normalization_config):
    config = deepcopy(normalization_config)
    config["zero_width_nonjoiner"] = "unknown"

    with pytest.raises(ValueError):
        normalize_text("می\u200cخواهم", config)


@pytest.mark.parametrize(
    ("collapse", "strip", "expected"),
    [
        (True, True, "سلام دنیا"),
        (True, False, " سلام دنیا "),
        (False, True, "سلام \t دنیا"),
        (False, False, "  سلام \t دنیا  "),
    ],
)
def test_whitespace_collapsing_and_stripping(
    normalization_config, collapse, strip, expected
):
    config = deepcopy(normalization_config)
    config["whitespace"]["collapse_consecutive"] = collapse
    config["whitespace"]["strip"] = strip

    result = normalize_text("  سلام \t دنیا  ", config)

    assert result == expected


def test_normalize_verses_preserves_verse_boundaries(normalization_config):
    verses = [
        {"Text": "سلام\nدنیا"},
        {"Text": " خداحافظ، دوست "},
    ]

    result = normalize_verses(verses, normalization_config)

    assert result == "سلام دنیا\nخداحافظ دوست"


def test_normalize_verses_preserves_line_breaks_when_configured(normalization_config):
    config = deepcopy(normalization_config)
    config["line_breaks"] = "preserve"

    verses = [{"Text": "بیت اول\nبیت دوم"}, {"Text": "بیت سوم"}]

    result = normalize_verses(verses, config)

    assert result == "بیت اول\nبیت دوم\nبیت سوم"


def test_normalize_verses_on_empty_input_returns_empty_string(normalization_config):
    assert normalize_verses([], normalization_config) == ""

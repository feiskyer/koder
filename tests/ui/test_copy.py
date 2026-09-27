"""User-visible copy helpers (§11.3 / §11.5)."""

from __future__ import annotations

import pytest

from koder_agent.ui import copy


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, False),
        ("", False),
        ("0", False),
        ("false", False),
        ("no", False),
        ("1", True),
        ("true", True),
        ("TRUE", True),
        ("yes", True),
        ("on", True),
    ],
)
def test_ui_debug_enabled(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("KODER_UI_DEBUG", raising=False)
    else:
        monkeypatch.setenv("KODER_UI_DEBUG", value)
    assert copy.ui_debug_enabled() is expected


def test_ui_debug_disabled_by_default_in_tests():
    assert copy.ui_debug_enabled() is False


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (0, ""),
        (0.4, ""),
        (0.99, ""),
        (-3, ""),
        (float("nan"), ""),
        (float("inf"), ""),
        (1, "1.0s"),
        (1.24, "1.2s"),
        (12.0, "12.0s"),
        (59.94, "59.9s"),
        (59.96, "1m 00s"),
        (60, "1m 00s"),
        (65, "1m 05s"),
        (65.9, "1m 05s"),
        (125, "2m 05s"),
        (3599, "59m 59s"),
        (3600, "1h 00m"),
        (3720, "1h 02m"),
        (3779, "1h 02m"),
        (90061, "25h 01m"),
    ],
)
def test_format_duration(seconds, expected):
    assert copy.format_duration(seconds) == expected


@pytest.mark.parametrize(
    ("n", "word", "expected"),
    [
        (0, "line", "0 lines"),
        (1, "line", "1 line"),
        (12, "line", "12 lines"),
        (1, "match", "1 match"),
        (3, "match", "3 matches"),
        (2, "file", "2 files"),
        (-1, "line", "-1 lines"),
    ],
)
def test_plural(n, word, expected):
    assert copy.plural(n, word) == expected


def test_plural_explicit_form():
    assert copy.plural(2, "entry", "entries") == "2 entries"
    assert copy.plural(1, "entry", "entries") == "1 entry"


@pytest.mark.parametrize(
    ("n", "expected"),
    [
        (0, "0"),
        (7, "7"),
        (999, "999"),
        (1000, "1k"),
        (1200, "1.2k"),
        (1249, "1.2k"),
        (7800, "7.8k"),
        (55_100, "55.1k"),
        (999_949, "999.9k"),
        (999_999, "1M"),
        (1_000_000, "1M"),
        (1_250_000, "1.2M"),
        (12_345_678, "12.3M"),
        (-5, "0"),
    ],
)
def test_format_tokens(n, expected):
    assert copy.format_tokens(n) == expected


def test_more_lines_hint():
    assert copy.more_lines(1) == "… +1 line (ctrl+o)"
    assert copy.more_lines(12) == "… +12 lines (ctrl+o)"


def test_constants_follow_copy_rules():
    for text in (copy.PRESS_CTRL_C_AGAIN, copy.INTERRUPTED):
        lowered = text.lower()
        assert not any(term in lowered for term in copy.DEBUG_ONLY_TERMS)
        assert "—" not in text

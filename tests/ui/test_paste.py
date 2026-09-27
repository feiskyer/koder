"""Large-paste folding for the next composer (§11.1 composer row, P2-16)."""

from __future__ import annotations

import pytest

from koder_agent.ui.paste import (
    PASTE_FOLD_CHARS,
    PASTE_FOLD_LINES,
    PasteStore,
    normalize_paste,
    should_fold,
)


def test_thresholds_match_the_spec():
    assert PASTE_FOLD_CHARS == 800
    assert PASTE_FOLD_LINES == 10


@pytest.mark.parametrize(
    ("text", "folded"),
    [
        ("short", False),
        ("x" * 800, False),
        ("x" * 801, True),
        ("\n".join(["l"] * 10), False),
        ("\n".join(["l"] * 11), True),
    ],
)
def test_should_fold_only_above_char_or_line_threshold(text, folded):
    assert should_fold(text) is folded


def test_normalize_paste_converts_carriage_returns_like_prompt_toolkit():
    assert normalize_paste("a\r\nb\rc\n") == "a\nb\nc\n"


def test_fold_numbers_tokens_and_counts_lines_with_plurals():
    store = PasteStore()
    first = store.fold("\n".join(f"line {i}" for i in range(60)))
    second = store.fold("y" * 900)
    assert first == "[Pasted text #1 +60 lines]"
    assert second == "[Pasted text #2 +1 line]"


def test_expand_restores_exact_source_and_never_truncates():
    store = PasteStore()
    body = "\n".join(f"paste-{i}: 中文 é 👩‍💻 " + "body" * 16 for i in range(120))
    token = store.fold(body)
    draft = f"please review {token} thanks"
    assert store.expand(draft) == f"please review {body} thanks"
    assert len(store.expand(token)) == len(body)


def test_expand_leaves_unregistered_lookalikes_untouched():
    store = PasteStore()
    store.fold("z" * 900)
    typed = "[Pasted text #9 +3 lines] is literal"
    assert store.expand(typed) == typed


def test_expand_handles_the_same_token_twice_and_multiple_tokens():
    store = PasteStore()
    a = store.fold("a" * 801)
    b = store.fold("b\n" * 11)
    a_body, b_body = "a" * 801, "b\n" * 11
    assert store.expand(f"{a}|{b}|{a}") == f"{a_body}|{b_body}|{a_body}"


def test_has_tokens():
    store = PasteStore()
    assert not store.has_tokens("plain")
    token = store.fold("q" * 1000)
    assert store.has_tokens(f"x {token}")


def test_token_before_and_after_cursor_are_atomic_spans():
    store = PasteStore()
    token = store.fold("w" * 1000)
    text = f"ab {token} cd"
    start = text.index(token)
    end = start + len(token)
    assert store.token_ending_at(text, end) == (start, end)
    assert store.token_ending_at(text, end - 1) == (start, end)  # cursor inside
    assert store.token_ending_at(text, start) is None
    assert store.token_starting_at(text, start) == (start, end)
    assert store.token_starting_at(text, start + 3) == (start, end)  # inside
    assert store.token_starting_at(text, end) is None
    assert store.token_ending_at("no tokens", 3) is None

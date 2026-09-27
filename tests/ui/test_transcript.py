"""Details pager (§11.3 WP8): position, fixed chrome, search, prompt jumps, cache."""

import pytest

from koder_agent.ui.segments import fragments_text
from koder_agent.ui.transcript import (
    FOOTER_KEYS,
    TranscriptBlock,
    TranscriptPager,
)


def block(block_id, text, *, revision=0, prompt=False, calls=None):
    def render(width):
        if calls is not None:
            calls.append(block_id)
        return [("", text)]

    return TranscriptBlock(block_id, revision, render, prompt=prompt)


def conversation(turns=4, rows_per_answer=20):
    blocks = []
    for turn in range(turns):
        blocks.append(block(f"u{turn}", f"› question {turn}", prompt=True))
        body = "\n".join(f"answer {turn} row {row:02}" for row in range(rows_per_answer))
        blocks.append(block(f"a{turn}", body))
    return blocks


def frame_lines(pager):
    return fragments_text(pager.frame()).split("\n")


def body_lines(pager):
    return frame_lines(pager)[1:-1]


def opened(blocks, *, rows=12, width=80, anchor=None):
    pager = TranscriptPager()
    pager.open(anchor)
    pager.update(blocks, width=width, rows=rows)
    return pager


def test_frame_has_fixed_title_and_footer_at_any_scroll_position():
    pager = opened(conversation())
    for action in (pager.home, lambda: pager.scroll(7), pager.end, lambda: pager.page(-1)):
        action()
        lines = frame_lines(pager)
        assert len(lines) == 12
        assert lines[0].startswith("Transcript · ") and lines[0].endswith("%")
        assert lines[-1] == FOOTER_KEYS
    assert FOOTER_KEYS == "↑↓ scroll · g/G top/bottom · / search · {/} prev/next prompt · q close"


def test_opens_at_newest_block_by_default():
    pager = opened(conversation())
    # The newest block is long enough to fill the view: it starts at the top.
    assert body_lines(pager)[0] == "answer 3 row 00"
    assert frame_lines(pager)[0] == f"Transcript · {100 * (pager.top + 10) // pager.total}%"


def test_opens_at_the_triggering_block():
    pager = opened(conversation(), anchor="a1")
    assert body_lines(pager)[0] == "answer 1 row 00"


def test_short_newest_block_clamps_to_the_bottom():
    blocks = [*conversation(2), block("n", "short notice")]
    pager = opened(blocks)
    assert body_lines(pager)[-1] == "short notice"
    assert frame_lines(pager)[0] == "Transcript · 100%"


def test_home_end_and_percentage():
    pager = opened(conversation())
    pager.home()
    assert pager.top == 0
    assert body_lines(pager)[0] == "› question 0"
    assert frame_lines(pager)[0] == f"Transcript · {10 * 100 // pager.total}%"
    pager.end()
    assert pager.top == pager.total - 10
    assert frame_lines(pager)[0] == "Transcript · 100%"
    pager.scroll(10_000)
    assert pager.top == pager.total - 10
    pager.scroll(-10_000)
    assert pager.top == 0


def test_blocks_are_separated_by_one_blank_line():
    pager = opened([block("a", "first\n\n"), block("b", "\nsecond")], rows=10)
    assert pager.document_text() == "first\n\nsecond"


def test_prompt_jumps_move_between_user_messages():
    pager = opened(conversation())
    pager.home()
    pager.jump_prompt(1)
    assert body_lines(pager)[0] == "› question 1"
    pager.jump_prompt(1)
    assert body_lines(pager)[0] == "› question 2"
    pager.jump_prompt(-1)
    assert body_lines(pager)[0] == "› question 1"
    pager.jump_prompt(-1)
    pager.jump_prompt(-1)
    assert pager.top == 0
    pager.end()
    pager.jump_prompt(-1)
    assert body_lines(pager)[0] == "› question 3"


def test_search_highlights_matches_counts_and_cycles():
    pager = opened(conversation())
    pager.home()
    pager.search_begin()
    assert pager.typing
    for char in "row 05":
        pager.search_type(char)
    footer = frame_lines(pager)[-1]
    assert footer.startswith("/row 05")
    assert "1/4" in footer
    pager.search_accept()
    assert not pager.typing
    footer = frame_lines(pager)[-1]
    assert "/row 05" in footer and "1/4" in footer and "n/N" in footer
    assert any("answer 0 row 05" == line for line in body_lines(pager))
    highlighted = [
        (style, text) for style, text in pager.frame() if "reverse" in style and text == "row 05"
    ]
    assert highlighted
    pager.search_next(1)
    assert "2/4" in frame_lines(pager)[-1]
    assert "answer 1 row 05" in body_lines(pager)
    pager.search_next(-1)
    pager.search_next(-1)
    assert "4/4" in frame_lines(pager)[-1]
    assert "answer 3 row 05" in body_lines(pager)


def test_search_is_case_insensitive_unless_query_has_capitals():
    pager = opened([block("a", "Alpha alpha ALPHA")], rows=6)
    pager.search_begin()
    for char in "alpha":
        pager.search_type(char)
    assert "1/3" in frame_lines(pager)[-1]
    pager.search_escape()
    pager.search_begin()
    for char in "Alpha":
        pager.search_type(char)
    assert "1/1" in frame_lines(pager)[-1]


def test_search_without_matches_and_escape_layers():
    pager = opened(conversation())
    pager.home()
    pager.scroll(3)
    pager.search_begin()
    for char in "zzz":
        pager.search_type(char)
    assert "no matches" in frame_lines(pager)[-1]
    # Esc while typing abandons the search and restores the position.
    assert pager.escape()
    assert not pager.typing and pager.query == ""
    assert pager.top == 3
    assert frame_lines(pager)[-1] == FOOTER_KEYS
    pager.search_begin()
    pager.search_type("q")
    pager.search_accept()
    # Esc first clears an accepted search, then reports nothing left to close.
    assert pager.escape()
    assert pager.query == ""
    assert not pager.escape()


def test_backspace_on_empty_query_leaves_search_input():
    pager = opened(conversation())
    pager.search_begin()
    pager.search_type("a")
    pager.search_backspace()
    assert pager.typing and pager.query == ""
    pager.search_backspace()
    assert not pager.typing


def test_block_render_cache_reuses_unchanged_blocks():
    calls = []
    blocks = [block(f"b{i}", f"block {i}", calls=calls) for i in range(5)]
    pager = opened(blocks, rows=8)
    assert sorted(calls) == [f"b{i}" for i in range(5)]
    calls.clear()
    for _ in range(3):
        pager.update(blocks, width=80, rows=8)
        pager.frame()
    assert calls == []
    first = pager.frame()
    assert pager.frame() is first
    changed = [*blocks[:4], block("b4", "block 4 v2", revision=1, calls=calls)]
    pager.update(changed, width=80, rows=8)
    assert calls == ["b4"]
    calls.clear()
    pager.update(changed, width=40, rows=8)
    assert sorted(calls) == [f"b{i}" for i in range(5)]


def test_new_content_keeps_position_unless_at_bottom():
    blocks = conversation()
    pager = opened(blocks)
    pager.home()
    pager.update([*blocks, block("x", "late 1\nlate 2")], width=80, rows=12)
    assert pager.top == 0
    pager.end()
    grown = [*blocks, block("x", "late 1\nlate 2"), block("y", "late 3")]
    pager.update(grown, width=80, rows=12)
    assert body_lines(pager)[-1] == "late 3"


def test_position_follows_its_block_when_older_blocks_are_pruned():
    blocks = conversation()
    pager = opened(blocks, anchor="a2")
    assert body_lines(pager)[0] == "answer 2 row 00"
    pager.update(blocks[2:], width=80, rows=12)
    assert body_lines(pager)[0] == "answer 2 row 00"


def test_empty_transcript_still_shows_chrome():
    pager = opened([], rows=10)
    lines = frame_lines(pager)
    assert lines[0] == "Transcript · 100%"
    assert lines[1] == "Nothing to show yet"
    assert lines[-1] == FOOTER_KEYS


@pytest.mark.parametrize("width", [8, 20])
def test_chrome_is_clipped_to_width(width):
    pager = opened(conversation(), width=width)
    lines = frame_lines(pager)
    # Body rows arrive pre-wrapped by the host; the pager clips its chrome.
    assert len(lines[0]) <= width
    assert len(lines[-1]) == width and lines[-1].endswith("…")


def test_frame_height_never_exceeds_available_rows():
    pager = opened([block("a", "one\ntwo")], rows=20)
    assert len(frame_lines(pager)) == 4
    pager.update([block("a", "one\ntwo")], width=80, rows=2)
    assert len(frame_lines(pager)) == 3

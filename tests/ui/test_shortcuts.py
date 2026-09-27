"""``?`` shortcut overlay for the next composer (§11.4)."""

from __future__ import annotations

import pytest
from prompt_toolkit.utils import get_cwidth

from koder_agent.harness.commands import next_view
from koder_agent.ui import shortcuts
from koder_agent.ui.shortcuts import SHORTCUT_GROUPS, overlay_fragments, overlay_text


def test_overlay_shares_the_help_source():
    # One source of truth for `/help` and the `?` overlay.
    assert SHORTCUT_GROUPS is next_view.SHORTCUT_GROUPS
    assert [group for group, _rows in SHORTCUT_GROUPS] == ["Compose", "Session", "Details"]


@pytest.mark.parametrize("width", [80, 100, 120, 200])
def test_wide_overlay_lays_out_three_columns_with_every_binding(width):
    text = overlay_text(width)
    lines = text.splitlines()
    header = lines[0]
    assert header.index("Compose") < header.index("Session") < header.index("Details")
    words = text.split()
    for _group, rows in SHORTCUT_GROUPS:
        for keys, action in rows:
            assert keys in text
            # Long actions wrap under themselves; no word is dropped or cut.
            assert all(word in words for word in action.split())
    assert all(get_cwidth(line) <= width for line in lines)
    assert all(line == line.rstrip() for line in lines)


def test_overlay_is_short_enough_for_the_live_area():
    assert len(overlay_text(100).splitlines()) <= 12


def test_narrow_overlay_stacks_groups_without_overflowing():
    text = overlay_text(40)
    lines = text.splitlines()
    titles = [line for line in lines if line.strip() in {"Compose", "Session", "Details"}]
    assert [t.strip() for t in titles] == ["Compose", "Session", "Details"]
    assert all(get_cwidth(line) <= 40 for line in lines)
    words = text.split()
    for _group, rows in SHORTCUT_GROUPS:
        for keys, action in rows:
            assert keys in text
            assert all(word in words for word in action.split())


def test_fragments_use_theme_tokens_for_keys_and_titles(monkeypatch):
    seen = []
    original = shortcuts.ptk_style

    def spy(name, theme=None):
        seen.append(name)
        return original(name, theme)

    monkeypatch.setattr(shortcuts, "ptk_style", spy)
    fragments = overlay_fragments(120)
    assert "".join(text for _style, text in fragments) == overlay_text(120)
    assert {"accent", "muted"} <= set(seen)


@pytest.mark.parametrize(("width", "rows"), [(60, 11), (70, 11), (50, 11), (60, 21), (79, 10)])
def test_short_terminal_keeps_every_group_and_binding_visible(width, rows):
    text = overlay_text(width, rows)
    lines = text.splitlines()
    assert len(lines) <= rows
    assert all(get_cwidth(line) <= width for line in lines)
    for group, bindings in SHORTCUT_GROUPS:
        assert group in text
        for keys, _action in bindings:
            assert keys in text


def test_too_short_for_any_layout_cuts_the_list_with_a_hint():
    lines = overlay_text(40, 5).splitlines()
    assert len(lines) == 5
    assert lines[-1].startswith("…")


def test_row_budget_keeps_the_roomy_layout_when_it_fits():
    assert overlay_text(120, 40) == overlay_text(120)

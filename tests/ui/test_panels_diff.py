"""Reusable diff component (§11.3): summary, gutter, backgrounds, hunks, bounds."""

from __future__ import annotations

import builtins
import io
import socket
import subprocess
from pathlib import Path

import pytest
from rich.cells import cell_len
from rich.console import Console
from rich.text import Text

from koder_agent.ui import theme
from koder_agent.ui.panels.diff import (
    DIFF_PREVIEW_LINES,
    diff_from_texts,
    diff_rows,
    diff_stats,
    parse_unified_diff,
    render_diff,
)

EDIT = (
    "--- a/sample.txt\n"
    "+++ b/sample.txt\n"
    "@@ -1,5 +1,6 @@\n"
    " line 1\n"
    " line 2\n"
    "-line 3\n"
    "+line THREE (edited)\n"
    " line 4\n"
    "+line 4.5 inserted\n"
    " line 5\n"
)


def _plain(view: Text, width: int) -> str:
    stream = io.StringIO()
    Console(file=stream, width=width, color_system=None, force_terminal=False).print(view)
    return stream.getvalue()


def test_parse_counts_and_line_numbers():
    files, clipped = parse_unified_diff(EDIT)
    assert not clipped
    assert len(files) == 1
    diff = files[0]
    assert diff.path == "sample.txt"
    assert (diff.added, diff.removed) == (2, 1)
    lines = diff.hunks[0].lines
    removed = next(line for line in lines if line.kind == "del")
    added = [line for line in lines if line.kind == "add"]
    assert removed.old_no == 3 and removed.new_no is None
    assert [line.new_no for line in added] == [3, 5]
    assert diff_stats(files) == (2, 1)


def test_new_file_and_multi_file_parse():
    text = (
        "--- /dev/null\n+++ b/new.py\n@@ -0,0 +1,2 @@\n+a = 1\n+b = 2\n"
        "--- a/old.py\n+++ b/old.py\n@@ -3 +3 @@\n-x\n+y\n"
    )
    files, _ = parse_unified_diff(text)
    assert [f.path for f in files] == ["new.py", "old.py"]
    assert files[0].created and not files[1].created
    assert diff_stats(files) == (3, 1)


def test_rows_have_right_aligned_gutter_and_signs():
    files, _ = parse_unified_diff(EDIT)
    rows, omitted = diff_rows(files, width=80)
    assert omitted == 0
    plain = [row.plain for row in rows]
    assert "    3 - line 3" in plain
    assert any(line.startswith("    3 + line THREE (edited)") for line in plain)
    assert any(line.startswith("    1   line 1") for line in plain)
    # Right-aligned line numbers use one column width for the whole block.
    wide, _ = parse_unified_diff("--- a/a\n+++ b/a\n@@ -9,2 +9,2 @@\n x\n-y\n+z\n")
    wide_plain = [row.plain for row in diff_rows(wide, width=80)[0]]
    assert wide_plain[0].startswith("     9   x")
    assert wide_plain[1].startswith("    10 - y")
    assert all(cell_len(line) <= 80 for line in plain)


def test_hunks_are_separated_by_vertical_ellipsis():
    text = "--- a/a\n+++ b/a\n@@ -1 +1 @@\n-a\n+b\n@@ -40 +40 @@\n-c\n+d\n"
    files, _ = parse_unified_diff(text)
    rows, _ = diff_rows(files, width=60)
    assert sum(row.plain.strip() == "⋮" for row in rows) == 1


@pytest.mark.parametrize("name", ["dark", "light", "ansi"])
def test_add_and_delete_rows_use_background_tokens(monkeypatch, name, color_terminal):
    monkeypatch.setenv("KODER_UI_THEME", name)
    theme.reset_theme()
    palette = theme.THEMES[name]
    files, _ = parse_unified_diff(EDIT)
    rows, _ = diff_rows(files, width=60)
    add_bg = theme.rich_style("diff_add_bg").bgcolor
    del_bg = theme.rich_style("diff_del_bg").bgcolor
    assert add_bg is not None and del_bg is not None, palette
    added = next(row for row in rows if " + " in row.plain)
    removed = next(row for row in rows if " - " in row.plain)
    # The whole line (including padding to the width) carries the background.
    assert cell_len(added.plain) == 60
    assert added.get_style_at_offset(Console(width=60), 58).bgcolor == add_bg
    assert removed.get_style_at_offset(Console(width=60), 58).bgcolor == del_bg


def test_unknown_background_paints_no_block(monkeypatch):
    # Detection failure: dark colors without backgrounds, no padding.
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.delenv("COLORTERM", raising=False)
    theme.reset_theme()
    assert not theme.current_theme().has_background
    files, _ = parse_unified_diff(EDIT)
    rows, _ = diff_rows(files, width=60)
    console = Console(width=60)
    for row in rows:
        for offset in range(len(row.plain)):
            assert row.get_style_at_offset(console, offset).bgcolor is None
    assert all(not row.plain.endswith(" ") for row in rows)


def test_syntax_highlight_is_kept_without_theme_background(monkeypatch, color_terminal):
    monkeypatch.setenv("KODER_UI_THEME", "dark")
    theme.reset_theme()
    files, _ = parse_unified_diff("--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-def f():\n+def g():\n")
    rows, _ = diff_rows(files, width=60)
    added = next(row for row in rows if " + " in row.plain)
    keyword = added.plain.index("def")
    style = added.get_style_at_offset(Console(width=60), keyword)
    assert style.color is not None  # highlighted keyword
    assert style.bgcolor == theme.rich_style("diff_add_bg").bgcolor  # not monokai's


def test_preview_caps_at_forty_lines_with_fold_hint():
    body = "".join(f"+line {index}\n" for index in range(100))
    text = f"--- /dev/null\n+++ b/big.txt\n@@ -0,0 +1,100 @@\n{body}"
    files, _ = parse_unified_diff(text)
    rows, omitted = diff_rows(files, width=80)
    assert len(rows) == DIFF_PREVIEW_LINES == 40
    assert omitted == 60
    rendered = _plain(render_diff(text, width=80), 80)
    assert "… +60 lines (ctrl+o)" in rendered
    assert len(rendered.splitlines()) == 41


def test_multi_file_rows_have_per_file_sub_headers():
    text = "--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-a\n+b\n--- a/b.py\n+++ b/b.py\n@@ -1 +1,2 @@\n x\n+y\n"
    rendered = _plain(render_diff(text, width=80), 80)
    assert "└ a.py (+1 -1)" in rendered
    assert "b.py (+1 -0)" in rendered


def test_long_lines_and_hostile_text_stay_inside_width_and_inert():
    hostile = "x" * 500 + "\x1b[2J\x1b]8;;evil\x07"
    text = f"--- a/a\n+++ b/a\n@@ -1 +1 @@\n-{hostile}\n+[red]ok[/red]\t‮\n"
    for width in (1, 5, 20, 60):
        view = render_diff(text, width=width)
        rendered = _plain(view, width)
        assert all(cell_len(line) <= width for line in rendered.splitlines())
        assert "\x1b" not in rendered and "‮" not in rendered
    rendered = _plain(render_diff(text, width=80), 80)
    assert "[red]ok[/red]" in rendered
    segments = list(Console(file=io.StringIO(), width=80).render(render_diff(text, width=80)))
    assert not any(segment.control for segment in segments)


def test_diff_from_texts_builds_a_numbered_preview_for_approvals():
    files = diff_from_texts("line 1\nline 2\nline 3\n", "line 1\nline TWO\nline 3\n", "s.txt")
    assert diff_stats(files) == (1, 1)
    rendered = _plain(render_diff(files, width=60), 60)
    assert "2 - line 2" in rendered and "2 + line TWO" in rendered


def test_garbage_is_not_a_diff():
    assert parse_unified_diff("hello\nworld")[0] == ()
    assert render_diff("hello", width=40).plain == ""


def test_render_has_no_file_socket_or_console_side_effects(monkeypatch):
    render_diff(EDIT, width=60)  # warm lexer lookups (imports) before fencing

    def forbidden(*args, **kwargs):
        raise AssertionError("diff rendering must not perform I/O")

    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(Path, "open", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(Console, "__init__", forbidden)
    assert isinstance(render_diff(EDIT, width=60), Text)

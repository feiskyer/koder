"""P6 WP1: Markdown fidelity for the next renderer (§11.1 assistant/table rows, §11.2)."""

from __future__ import annotations

import pytest
from prompt_toolkit.styles import Style as PTKStyle
from rich.cells import cell_len

from koder_agent.ui import theme as ui_theme
from koder_agent.ui.markdown import MarkdownStream, render_markdown
from koder_agent.ui.segments import fragments_text, render_to_fragments

_DARK = ui_theme.THEMES["dark"]
_LIGHT = ui_theme.THEMES["light"]
_PTK = PTKStyle.from_dict({})


def _fragments(source, width=60, palette=_DARK, color=True):
    return render_to_fragments(render_markdown(source, theme=palette), width=width, color=color)


def _lines(source, width=60, palette=_DARK):
    return fragments_text(_fragments(source, width, palette)).split("\n")


def _attrs(fragments, needle):
    return _PTK.get_attrs_for_style_str(next(style for style, text in fragments if needle in text))


def _as_written(source, *, chunk=None, palette=_DARK, width=60):
    """Commit blocks as the host does: skip whitespace-only output, ensure a final LF."""
    stream = MarkdownStream()
    blocks = []
    if chunk:
        for offset in range(chunk, len(source), chunk):
            blocks.extend(stream.update(source[:offset]).committed)
    blocks.extend(stream.update(source, final=True).committed)
    written = ""
    for block in blocks:
        text = fragments_text(_fragments(block.source, width, palette))
        if text.strip():
            written += text if text.endswith("\n") else text + "\n"
    return written


# --- D4: soft breaks and paragraph spacing ---------------------------------


def test_soft_breaks_render_as_line_breaks():
    source = "第 01 行：慢速输出。\n第 02 行：慢速输出。\nthird line"
    assert _lines(source)[:3] == ["第 01 行：慢速输出。", "第 02 行：慢速输出。", "third line"]


def test_hard_breaks_and_wrapping_still_work():
    lines = _lines("one  \ntwo " + "word " * 20, width=30)
    assert lines[0] == "one"
    assert lines[1].startswith("two")
    assert all(cell_len(line) <= 30 for line in lines)


@pytest.mark.parametrize("chunk", [None, 1, 5, 17])
def test_blank_lines_between_blocks_are_preserved_exactly_once(chunk):
    source = (
        "# Title\n\nFirst paragraph.\n\nSecond\nstill second.\n\n"
        "```text\ncode\n```\n\nAfter code.\n\n---\n\nAfter rule.\n\n"
        "- item one\n- item two\n\nLast."
    )
    assert _as_written(source, chunk=chunk) == (
        "Title\n\nFirst paragraph.\n\nSecond\nstill second.\n\n"
        "code\n\nAfter code.\n\n" + "─" * 60 + "\n\nAfter rule.\n\n"
        " • item one\n • item two\n\nLast.\n"
    )


@pytest.mark.parametrize("chunk", [None, 3])
def test_lists_and_tables_keep_the_blank_line_before_the_next_paragraph(chunk):
    source = (
        "| A | B |\n| --- | --- |\n| 1 | 2 |\n\n"
        "- [x] done\n- [ ] todo\n\nAfter tasks.\n\n1. one\n2. two\n\nEnd."
    )
    written = _as_written(source, chunk=chunk)
    assert "2\n\n ☑ done\n ☐ todo\n\nAfter tasks.\n\n 1. one\n 2. two\n\nEnd.\n" in written


def test_blocks_without_source_blank_lines_are_not_padded():
    assert _as_written("Intro\n# Heading\nBody\n```text\ncode\n```\nTail") == (
        "Intro\nHeading\nBody\ncode\nTail\n"
    )


def test_repeated_blank_lines_collapse_to_one():
    assert _as_written("one\n\n\n\ntwo\n\n\n# H\n\n\n\nthree") == "one\n\ntwo\n\nH\n\nthree\n"


def test_leading_blank_lines_of_a_message_are_not_rendered():
    assert _as_written("\n\nHello\n\nWorld") == "Hello\n\nWorld\n"


def test_blank_line_after_heading_or_fence_leads_the_next_block():
    update = MarkdownStream().update("# H\n\nBody\n\n```text\nx\n```\n\nAfter", final=True)
    assert [block.source for block in update.committed] == [
        "# H\n",
        "\nBody\n\n",
        "```text\nx\n```\n",
        "\nAfter",
    ]


def test_live_tail_after_a_heading_keeps_its_leading_blank():
    stream = MarkdownStream()
    stream.update("# H\n")
    update = stream.update("# H\n\nstreaming")
    assert update.committed == ()
    assert update.tail.source == "\nstreaming"
    assert fragments_text(_fragments(update.tail.source)) == "\nstreaming\n"


@pytest.mark.parametrize(
    "source",
    [
        "- a\n- b\n",
        "1. a\n2. b\n",
        "| A | B |\n| --- | --- |\n| 1 | 2 |\n",
        "> quoted\n",
        "---\n",
    ],
)
def test_rendered_blocks_have_no_rich_leading_or_trailing_blank_lines(source):
    text = fragments_text(_fragments(source))
    assert not text.startswith("\n")
    assert not text.endswith("\n\n")


# --- P2-14 / P2-13 / P2-27: headings, inline code, colors ------------------


def test_headings_are_left_aligned_bold_accent_without_underline():
    accent = ui_theme.rich_style("accent", _DARK).color.get_truecolor().hex[1:]
    for level in range(1, 7):
        fragments = _fragments("#" * level + " Title", width=60)
        assert fragments_text(fragments).split("\n")[0] == "Title"
        attrs = _attrs(fragments, "Title")
        assert attrs.bold is True
        assert attrs.underline is not True
        assert attrs.color == accent


@pytest.mark.parametrize("palette", ["dark", "light", "ansi"])
def test_inline_code_uses_accent_foreground_without_background(palette):
    selected = ui_theme.THEMES[palette]
    fragments = _fragments("see `session_flow.py` here", palette=selected)
    assert "session_flow.py" in fragments_text(fragments)
    attrs = _attrs(fragments, "session_flow.py")
    expected = _PTK.get_attrs_for_style_str(ui_theme.ptk_style("accent", selected))
    assert attrs.color == expected.color
    assert all("bg:" not in style for style, _ in fragments)


@pytest.mark.parametrize("palette", ["dark", "light", "ansi", "none"])
def test_code_blocks_never_paint_a_background(palette):
    source = "```python\nasync def run(x):\n    return {'a': 1}  # note\n```\n"
    fragments = _fragments(source, palette=ui_theme.THEMES[palette])
    assert "async def run(x):" in fragments_text(fragments)
    assert all("bg:" not in style for style, _ in fragments)


def test_code_blocks_follow_the_theme_code_style():
    source = "```python\ndef f():\n    return 1\n```\n"
    dark = _fragments(source, palette=_DARK)
    light = _fragments(source, palette=_LIGHT)
    assert fragments_text(dark) == fragments_text(light)
    assert [style for style, _ in dark] != [style for style, _ in light]


def test_prose_uses_terminal_default_foreground():
    fragments = _fragments("plain prose words")
    assert _attrs(fragments, "plain prose").color in ("", "default")


def test_markdown_styles_come_from_theme_tokens():
    fragments = _fragments(
        "# H\n\n`code` [link](https://example.invalid)\n\n> q\n\n```python\nx = 1\n```\n",
        palette=ui_theme.THEMES["none"],
    )
    for style, _ in fragments:
        assert "#" not in style
        assert "bg:" not in style


def test_default_theme_is_the_current_theme(monkeypatch, color_terminal):
    monkeypatch.setenv("KODER_UI_THEME", "light")
    ui_theme.reset_theme()
    source = "# T\n\n```python\ndef f():\n    return 1\n```\n"
    assert render_to_fragments(render_markdown(source), width=40) == _fragments(
        source, width=40, palette=_LIGHT
    )


# --- trailing padding --------------------------------------------------------


@pytest.mark.parametrize(
    "source",
    [
        "# Heading",
        "short paragraph",
        "- item\n- item two",
        "| A | Bee |\n| --- | --- |\n| 1 | 2 |",
        "```python\nx = 1\n```",
        "> quote",
    ],
)
def test_no_trailing_padding_is_written(source):
    for line in _lines(source, width=70):
        assert line == line.rstrip(" "), repr(line)


# --- lists ---------------------------------------------------------------------


def test_task_lists_render_ballot_boxes():
    lines = _lines("- [x] 阅读代码\n- [ ] 补充测试\n- [X] done\n- plain item")
    assert lines[:4] == [" ☑ 阅读代码", " ☐ 补充测试", " ☑ done", " • plain item"]


def test_task_marker_needs_following_space_and_list_context():
    assert _lines("[x] not a list item")[0] == "[x] not a list item"
    assert _lines("- [x]not a task")[0] == " • [x]not a task"


def test_ordered_list_numbers_are_followed_by_a_period():
    lines = _lines("1. first\n2. second")
    assert lines[:2] == [" 1. first", " 2. second"]


# --- tables --------------------------------------------------------------------

_WIDE_TABLE = (
    "| 模块 | 行数 | 测试覆盖 | 风险说明 |\n"
    "|------|-----:|:--------:|------|\n"
    "| session_flow.py | 1840 | 62% | 高：入口函数过长需要拆分 |\n"
    "| approval_hooks.py | 410 | 90% | 低 |\n"
)


@pytest.mark.parametrize("width", [24, 32, 40])
def test_tables_wrap_inside_cells_at_narrow_widths(width):
    lines = _lines(_WIDE_TABLE, width=width)
    assert all(cell_len(line) <= width for line in lines)
    joined = "".join("".join(lines).split())
    for cell in ("1840", "62%", "410", "90%"):
        assert cell in joined
    for word in ("session_flow.py", "approval_hooks.py", "入口函数过长需要拆分"):
        assert all(char in joined for char in word)
    assert "…" not in "\n".join(lines)
    assert any(line.strip() and set(line.strip()) == {"─"} for line in lines)


def test_tables_render_header_rule_and_rows_at_normal_width():
    lines = [line for line in _lines(_WIDE_TABLE, width=80) if line]
    assert lines[0].split() == ["模块", "行数", "测试覆盖", "风险说明"]
    assert set(lines[1].strip()) == {"─"}
    assert lines[2].split()[:3] == ["session_flow.py", "1840", "62%"]


def test_streaming_table_stays_in_the_mutable_tail_until_closed():
    stream = MarkdownStream()
    prefix = "Intro\n\n"
    stream.update(prefix)
    for offset in range(1, len(_WIDE_TABLE) + 1):
        update = stream.update(prefix + _WIDE_TABLE[:offset])
        assert update.committed == ()
        assert update.tail is not None and update.tail.source == _WIDE_TABLE[:offset]
    closed = stream.update(prefix + _WIDE_TABLE + "\n")
    assert [block.source for block in closed.committed] == [_WIDE_TABLE + "\n"]

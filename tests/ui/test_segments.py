"""Pure Rich-to-prompt_toolkit conversion and terminal-injection regressions."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from prompt_toolkit.output.vt100 import BG_ANSI_COLORS, FG_ANSI_COLORS
from prompt_toolkit.styles import Style as PTKStyle
from rich.cells import cell_len
from rich.color import Color, ColorType
from rich.console import Console, Group
from rich.control import Control
from rich.markdown import Markdown
from rich.segment import ControlType, Segment, Segments
from rich.style import Style
from rich.syntax import Syntax
from rich.text import Text

from koder_agent.ui import segments
from koder_agent.ui.segments import fragments_text, render_to_fragments, sanitize_text


def test_lone_surrogates_cannot_reach_the_utf8_terminal_writer():
    value = fragments_text(render_to_fragments(Text("before\ud800after"), width=80))
    assert "before�after" in value
    value.encode("utf-8")


_PTK_STYLE = PTKStyle.from_dict({})
# Uncolored text explicitly resets to the terminal's default foreground.
_DEFAULT_FG = "fg:default"
_ANSI_COLORS = (
    "ansiblack",
    "ansired",
    "ansigreen",
    "ansiyellow",
    "ansiblue",
    "ansimagenta",
    "ansicyan",
    "ansigray",
    "ansibrightblack",
    "ansibrightred",
    "ansibrightgreen",
    "ansibrightyellow",
    "ansibrightblue",
    "ansibrightmagenta",
    "ansibrightcyan",
    "ansiwhite",
)


def _attrs(fragments, text):
    return _PTK_STYLE.get_attrs_for_style_str(
        next(style for style, value in fragments if text in value)
    )


def _assert_safe(fragments, width):
    assert isinstance(fragments, list)
    for fragment in fragments:
        assert isinstance(fragment, tuple) and len(fragment) == 2
        style, text = fragment
        assert isinstance(style, str) and isinstance(text, str)
        assert "[ZeroWidthEscape]" not in style
        _PTK_STYLE.get_attrs_for_style_str(style)
        assert all(ord(char) >= 32 and not 127 <= ord(char) <= 159 for char in style)
        assert all(
            char == "\n" or (ord(char) >= 32 and not 127 <= ord(char) <= 159) for char in text
        )
    assert all(cell_len(line) <= width for line in fragments_text(fragments).split("\n"))


def test_import_uses_this_worktree():
    expected = Path(__file__).resolve().parents[2] / "koder_agent/ui/segments.py"
    assert Path(segments.__file__).resolve() == expected


def test_text_styles_and_explicit_resets_are_preserved():
    text = Text("strong normal", style="bold red on blue", end="")
    text.stylize("not bold italic bright_green on default", 7, 13)

    fragments = render_to_fragments(text, width=40)

    assert fragments_text(fragments) == "strong normal"
    strong = _attrs(fragments, "strong")
    assert (strong.color, strong.bgcolor, strong.bold) == ("ansired", "ansiblue", True)
    normal = _attrs(fragments, "normal")
    assert (normal.color, normal.bgcolor, normal.bold, normal.italic) == (
        "ansibrightgreen",
        "default",
        False,
        True,
    )
    _assert_safe(fragments, 40)


@pytest.mark.parametrize("index,expected", list(enumerate(_ANSI_COLORS)))
def test_ansi_palette_slots_remain_symbolic(index, expected):
    style = Style(color=Color.from_ansi(index), bgcolor=Color.from_ansi(index))
    fragments = render_to_fragments(Text("x", style=style, end=""), width=4)
    attrs = _attrs(fragments, "x")
    assert attrs.color == attrs.bgcolor == expected
    assert FG_ANSI_COLORS[attrs.color] == (30 + index if index < 8 else 90 + index - 8)
    assert BG_ANSI_COLORS[attrs.bgcolor] == (40 + index if index < 8 else 100 + index - 8)


@pytest.mark.parametrize("color_type", [ColorType.EIGHT_BIT, ColorType.WINDOWS])
def test_legacy_and_indexed_basic_palette_slots_remain_symbolic(color_type):
    color = Color("custom name", color_type, number=12)
    fragments = render_to_fragments(Text("x", style=Style(color=color), end=""), width=4)
    assert _attrs(fragments, "x").color == "ansibrightblue"


@pytest.mark.parametrize(
    "style,foreground,background",
    [
        ("#123456 on #abcdef", "123456", "abcdef"),
        ("color(196) on color(244)", "ff0000", "808080"),
        ("default on default", "default", "default"),
    ],
)
def test_rgb_indexed_and_default_colors(style, foreground, background):
    fragments = render_to_fragments(Text("x", style=style, end=""), width=4)
    attrs = _attrs(fragments, "x")
    assert (attrs.color, attrs.bgcolor) == (foreground, background)
    if style == "default on default":
        assert fragments[0][0] == "fg:default bg:default"


@pytest.mark.parametrize("enabled", [True, False])
def test_all_supported_attributes_and_explicit_resets(enabled):
    style = Style(
        bold=enabled,
        dim=enabled,
        italic=enabled,
        underline=enabled,
        blink=enabled,
        reverse=enabled,
        conceal=enabled,
        strike=enabled,
    )
    fragments = render_to_fragments(Text("x", style=style, end=""), width=4)
    attrs = _attrs(fragments, "x")
    for name in ("bold", "dim", "italic", "underline", "blink", "reverse", "hidden", "strike"):
        assert getattr(attrs, name) is enabled
        assert (name if enabled else f"no{name}") in fragments[0][0].split()


def test_double_attributes_degrade_and_unsupported_decorations_are_ignored():
    style = Style(underline2=True, blink2=True, frame=True, encircle=True, overline=True)
    fragments = render_to_fragments(Text("x", style=style, end=""), width=4)
    assert set(fragments[0][0].split()) == {"fg:default", "underline", "blink"}
    _assert_safe(fragments, 4)


def test_color_false_keeps_attributes_without_changing_text_or_layout():
    text = Text("hello 世界", style="bold italic red on #123456", end="")
    colored = render_to_fragments(text, width=7)
    plain = render_to_fragments(text, width=7, color=False)
    assert fragments_text(plain) == fragments_text(colored)
    attrs = _attrs(plain, "hello")
    assert attrs.bold and attrs.italic
    assert attrs.color == attrs.bgcolor == ""
    assert all("fg:" not in style and "bg:" not in style for style, _ in plain)
    _assert_safe(plain, 7)


@pytest.mark.parametrize(
    "text",
    [
        "[bold red]literal[/bold red]",
        "[broken markup",
        ":smile: [link=https://invalid.example]label[/link]",
        "[ZeroWidthEscape]",
        "日本語 café e\u0301 👩\u200d💻",
        "",
        "first\nsecond\n\n",
    ],
)
def test_strings_are_literal_without_an_implicit_newline(text):
    fragments = render_to_fragments(text, width=100)
    assert fragments_text(fragments) == text
    assert all(style == _DEFAULT_FG for style, _ in fragments)
    _assert_safe(fragments, 100)


def test_nested_strings_are_literal_and_keep_rich_line_endings():
    fragments = render_to_fragments(Group("[bold]a[/bold]", ":smile:"), width=30)
    assert fragments_text(fragments) == "[bold]a[/bold]\n:smile:\n"
    assert all(style == _DEFAULT_FG for style, _ in fragments)


def test_rich_text_line_endings_and_intentional_spaces_are_preserved():
    text = Text("a  \n\nb ", end="\n\n")
    assert fragments_text(render_to_fragments(text, width=10)) == "a  \n\nb \n\n"


@pytest.mark.parametrize("width", [1, 2, 3, 4, 7])
def test_wrapping_uses_cell_width_and_keeps_ascii_style(width):
    fragments = render_to_fragments(Text("abcdefghijk", style="cyan", end=""), width=width)
    assert fragments_text(fragments).replace("\n", "") == "abcdefghijk"
    assert all(
        _PTK_STYLE.get_attrs_for_style_str(style).color == "ansicyan"
        for style, text in fragments
        if text != "\n"
    )
    _assert_safe(fragments, width)


@pytest.mark.parametrize("width", [2, 3, 4, 5, 8])
def test_cjk_is_preserved_and_wrapped_by_cells(width):
    text = "你好世界中文"
    fragments = render_to_fragments(Text(text, style="bold", end=""), width=width)
    assert fragments_text(fragments).replace("\n", "").replace(" ", "") == text
    _assert_safe(fragments, width)


def test_cjk_in_one_cell_follows_rich_safe_crop():
    fragments = render_to_fragments("你a好b", width=1)
    _assert_safe(fragments, 1)
    assert "a" in fragments_text(fragments) and "b" in fragments_text(fragments)


@pytest.mark.parametrize("width", [1, 7, 32])
def test_syntax_is_styled_safe_and_width_bounded(width):
    syntax = Syntax('answer = "你好"\nprint(answer)\n', "python", word_wrap=True)
    fragments = render_to_fragments(syntax, width=width)
    assert fragments and any(style for style, _ in fragments)
    _assert_safe(fragments, width)
    if width == 32:
        text = fragments_text(fragments)
        assert 'answer = "你好"' in text
        assert "print(answer)" in text


@pytest.mark.parametrize("width", [1, 8, 40])
def test_markdown_is_styled_safe_and_width_bounded(width):
    markdown = Markdown("**bold** and *italic* 中文\n\n- item\n\n`code`")
    fragments = render_to_fragments(markdown, width=width)
    _assert_safe(fragments, width)
    if width == 40:
        text = fragments_text(fragments)
        assert "**" not in text and "`" not in text
        assert "bold" in text and "中文" in text and "item" in text and "code" in text
        assert _attrs(fragments, "bold").bold
        assert _attrs(fragments, "italic").italic


def test_sanitize_text_has_an_explicit_idempotent_control_policy():
    controls = "".join(chr(code) for code in (*range(32), *range(127, 160)))
    expected = "".join(char if char in "\n\t" else "\ufffd" for char in controls)
    assert sanitize_text(controls) == expected
    assert sanitize_text(expected) == expected
    assert sanitize_text("中文 e\u0301 👩\u200d💻") == "中文 e\u0301 👩\u200d💻"
    assert sanitize_text("a\r\nb\rc") == "a\ufffd\nb\ufffdc"


@pytest.mark.parametrize(
    "payload",
    [
        "\x1b[31mRED\x1b[0m",
        "\x1b[2J\x1b[Hclear",
        "\x1b]8;;https://invalid.example\x1b\\label\x1b]8;;\x1b\\",
        "\x1b]52;c;c2VjcmV0\x07",
        "\x9d52;c;c2VjcmV0\x9c",
        "\x90payload\x9c\x9b2J",
        "\x1b]52;unterminated",
        "\x00\x07\x08\x0b\x0c\r\x7f\x85\x9f",
    ],
)
def test_malicious_input_is_visible_inert_text_not_ansi(payload):
    fragments = render_to_fragments(payload, width=200)
    assert fragments_text(fragments) == sanitize_text(payload)
    assert all(style == _DEFAULT_FG for style, _ in fragments)
    _assert_safe(fragments, 200)


def test_text_is_sanitized_before_wrap_without_mutating_span_offsets():
    text = Text("a\x1bb界c", style="red", end="")
    text.stylize("bold blue", 2, 4)
    before = (text.plain, list(text.spans), text.end)
    fragments = render_to_fragments(text, width=3)
    assert fragments_text(fragments).replace("\n", "") == "a\ufffdb界c"
    assert _attrs(fragments, "b").bold
    assert _attrs(fragments, "界").color == "ansiblue"
    assert (text.plain, text.spans, text.end) == before
    _assert_safe(fragments, 3)


def test_rich_cast_text_and_untrusted_end_are_sanitized():
    text = Text("a\x1bb", end="\x1b]52;x\x07")

    class RichText:
        def __rich__(self):
            return text

    fragments = render_to_fragments(RichText(), width=80)
    assert fragments_text(fragments) == sanitize_text(text.plain + text.end)
    assert text.end == "\x1b]52;x\x07"
    _assert_safe(fragments, 80)


def test_control_segments_including_empty_control_metadata_are_discarded():
    renderable = Segments(
        [
            Segment("a", Style(color="red")),
            Segment("\x1b[2Jhidden\n", control=[(ControlType.CLEAR,)]),
            Segment("also hidden", control=[]),
            Segment("b", Style(color="blue")),
        ]
    )
    fragments = render_to_fragments(renderable, width=20)
    assert fragments_text(fragments) == "ab"
    assert _attrs(fragments, "a").color == "ansired"
    assert _attrs(fragments, "b").color == "ansiblue"
    assert render_to_fragments(Control.clear(), width=20) == []
    _assert_safe(fragments, 20)


def test_split_escape_sequences_in_raw_segments_cannot_become_commands():
    parts = ["\x1b", "]52;c;", "c2VjcmV0", "\x07", "\x9b", "2J"]
    fragments = render_to_fragments(
        Segments(Segment(part, Style(bold=bool(index % 2))) for index, part in enumerate(parts)),
        width=80,
    )
    assert fragments_text(fragments) == sanitize_text("".join(parts))
    _assert_safe(fragments, 80)


def test_link_and_metadata_cannot_inject_prompt_toolkit_style_commands():
    style = Style(
        color="red",
        link="https://invalid.example/\x1b]52;c;payload\x07",
        meta={"style": "[ZeroWidthEscape]", "class": "malicious", "onclick": "payload"},
    )
    fragments = render_to_fragments(Text("label", style=style, end=""), width=20)
    assert fragments == [("fg:ansired", "label")]
    _assert_safe(fragments, 20)


def test_markdown_hyperlinks_are_inert_label_text():
    fragments = render_to_fragments(
        Markdown("[label](https://invalid.example/clipboard)"), width=40
    )
    assert "label" in fragments_text(fragments)
    assert "invalid.example" not in repr(fragments)
    _assert_safe(fragments, 40)


def test_tabs_expand_by_cells_across_styles_and_reset_at_newlines():
    raw = Segments([Segment("界", Style(color="red")), Segment("\tX\nA\tB", Style(color="blue"))])
    fragments = render_to_fragments(raw, width=12)
    assert fragments_text(fragments) == "界" + " " * 6 + "X\nA" + " " * 7 + "B"
    assert _attrs(fragments, "X").color == "ansiblue"
    _assert_safe(fragments, 12)


@pytest.mark.parametrize("width", [1, 3, 8, 20])
def test_literal_text_tabs_expand_before_rich_wraps(width):
    fragments = render_to_fragments("界\tX\nA\tB", width=width)
    assert "X" in fragments_text(fragments) and "B" in fragments_text(fragments)
    _assert_safe(fragments, width)
    if width == 20:
        assert fragments_text(fragments) == "界" + " " * 6 + "X\nA" + " " * 7 + "B"


def test_rich_text_custom_tab_size_is_respected_without_mutation():
    text = Text("界\tX", style="green", end="", tab_size=4)
    fragments = render_to_fragments(text, width=20)
    assert fragments_text(fragments) == "界  X"
    assert text.plain == "界\tX"
    _assert_safe(fragments, 20)


def test_raw_tabs_and_controls_are_sanitized_before_cropping():
    fragments = render_to_fragments(Segments([Segment("\tX\x1bY")]), width=4)
    assert fragments_text(fragments) == " " * 4
    _assert_safe(fragments, 4)


@pytest.mark.parametrize("width", [0, -1, -100])
def test_nonpositive_width_is_rejected(width):
    with pytest.raises(ValueError, match="positive"):
        render_to_fragments("x", width=width)


@pytest.mark.parametrize("width", [True, False, 1.5, "20", None])
def test_noninteger_width_is_rejected(width):
    with pytest.raises(TypeError, match="integer"):
        render_to_fragments("x", width=width)


def test_fragments_text_accepts_iterables_without_changing_whitespace():
    assert fragments_text(iter([("bold", " a\n"), ("", "\n界 ")])) == " a\n\n界 "
    assert fragments_text([]) == ""


def test_no_stdout_stderr_or_ansi_roundtrip(monkeypatch, capfd):
    def forbidden(*_args, **_kwargs):
        pytest.fail("rendering must not print, serialize ANSI, or parse ANSI")

    monkeypatch.setattr(Console, "print", forbidden)
    monkeypatch.setattr(Console, "_render_buffer", forbidden)
    monkeypatch.setattr(Style, "render", forbidden)
    monkeypatch.setattr(Text, "from_ansi", forbidden)
    for renderable in (
        "literal [red]text[/red]\x1b",
        Text("styled 世界", style="bold red"),
        Syntax("x = 1", "python"),
        Markdown("**bold**"),
        Control.clear(),
    ):
        render_to_fragments(renderable, width=20)
    assert capfd.readouterr() == ("", "")


def test_rendering_is_independent_of_terminal_environment(monkeypatch):
    text = Text("styled", style="bold red on blue", end="")
    expected = render_to_fragments(text, width=20)
    for name, value in {
        "NO_COLOR": "1",
        "TERM": "dumb",
        "COLUMNS": "1",
        "LINES": "1",
        "FORCE_COLOR": "0",
        "JUPYTER_COLUMNS": "1",
    }.items():
        monkeypatch.setenv(name, value)
    assert render_to_fragments(text, width=20) == expected


def test_fresh_import_and_render_are_silent_and_do_not_import_sdks(
    tmp_path, python_child_environment
):
    script = """
import importlib
from pathlib import Path
import sys

forbidden = {"agents", "openai", "litellm", "anthropic", "boto3", "dotenv", "prompt_toolkit"}
assert forbidden.isdisjoint(sys.modules)

class RejectSDKImports:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".", 1)[0] in forbidden:
            raise AssertionError("Unexpected dependency import: " + fullname)
        return None

sys.meta_path.insert(0, RejectSDKImports())
module = importlib.import_module("koder_agent.ui.segments")
assert Path(module.__file__).resolve() == Path(sys.argv[1]).resolve()
from rich.text import Text
assert module.fragments_text(module.render_to_fragments("literal [red]", width=40)) == "literal [red]"
module.render_to_fragments(Text("rich", style="bold red"), width=40)
assert forbidden.isdisjoint(sys.modules)
"""
    uv = shutil.which("uv")
    assert uv is not None, "the installed-runtime test workflow requires uv"
    result = subprocess.run(
        [
            uv,
            "run",
            "--project",
            str(Path(__file__).resolve().parents[2]),
            "--no-sync",
            "--no-config",
            "--no-env-file",
            "--offline",
            "--python",
            sys.executable,
            "python",
            "-c",
            script,
            str(Path(__file__).resolve().parents[2] / "koder_agent/ui/segments.py"),
        ],
        cwd=tmp_path,
        env=python_child_environment,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout == result.stderr == ""


# --- P6 WP1: default foreground and user-message block ----------------------

from koder_agent.ui import theme as _theme  # noqa: E402
from koder_agent.ui.segments import user_message  # noqa: E402


def test_uncolored_text_uses_explicit_terminal_default_foreground():
    # The application style may set a base foreground for the composer; prose
    # must not inherit it (P2-27), so uncolored text is explicitly "default".
    fragments = render_to_fragments(Text("prose", style="bold", end=""), width=20)
    assert fragments == [(f"{_theme.PTK_DEFAULT_FG} bold", "prose")]
    plain = render_to_fragments(Text("prose", style="bold", end=""), width=20, color=False)
    assert plain == [("bold", "prose")]


def _lines_of(fragments):
    lines = [[]]
    for style, text in fragments:
        for index, part in enumerate(text.split("\n")):
            if index:
                lines.append([])
            if part:
                lines[-1].append((style, part))
    return lines


def test_user_message_is_a_full_width_tinted_block_with_one_blank_line_around():
    palette = _theme.THEMES["dark"]
    fragments = render_to_fragments(user_message("hello there", theme=palette), width=30)
    text = fragments_text(fragments)
    assert text.split("\n")[:4] == ["", "› hello there" + " " * 17, "", ""]
    bg = _PTK_STYLE.get_attrs_for_style_str(_theme.ptk_style("user_bg", palette)).bgcolor
    content = _lines_of(fragments)[1]
    assert cell_len("".join(part for _, part in content)) == 30
    assert all(_PTK_STYLE.get_attrs_for_style_str(style).bgcolor == bg for style, _ in content)


def test_user_message_wraps_and_indents_continuation_lines():
    palette = _theme.THEMES["light"]
    fragments = render_to_fragments(
        user_message("first line\nsecond " + "word " * 8, theme=palette), width=24
    )
    lines = fragments_text(fragments).split("\n")
    body = [line for line in lines if line.strip()]
    assert body[0].startswith("› first line")
    assert all(line.startswith("  ") for line in body[1:])
    assert all(cell_len(line) == 24 for line in body)
    assert "second" in body[1]


@pytest.mark.parametrize("palette", ["none", "ansi"])
def test_user_message_without_background_token_is_bold_and_unpadded(palette):
    selected = _theme.THEMES[palette]
    fragments = render_to_fragments(user_message("hi", theme=selected), width=20)
    assert fragments_text(fragments) == "\n› hi\n\n"
    assert all("bg:" not in style for style, _ in fragments)
    assert _attrs(fragments, "hi").bold


def test_user_message_text_is_literal_and_sanitized():
    fragments = render_to_fragments(
        user_message("[bold]x[/bold] \x1b[2J", theme=_theme.THEMES["none"]), width=40
    )
    assert "› [bold]x[/bold] �[2J" in fragments_text(fragments)

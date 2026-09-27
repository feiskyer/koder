"""Semantic theme tokens: detection, conversion and the no-literal-colors rule."""

from __future__ import annotations

import io
import json
import re
import tokenize
from dataclasses import FrozenInstanceError, fields
from pathlib import Path

import pytest
from rich.style import Style

from koder_agent.ui import theme
from koder_agent.ui.theme import Theme

TOKENS = (
    "text",
    "muted",
    "accent",
    "success",
    "error",
    "warning",
    "user_bg",
    "diff_add_bg",
    "diff_del_bg",
    "diff_gutter",
)
BACKGROUND_TOKENS = ("user_bg", "diff_add_bg", "diff_del_bg")


def _set_env(monkeypatch, **values):
    for name in ("NO_COLOR", "TERM", "COLORTERM", "COLORFGBG", "ITERM_PROFILE"):
        monkeypatch.delenv(name, raising=False)
    for name, value in values.items():
        monkeypatch.setenv(name, value)


# --- API shape --------------------------------------------------------------


def test_theme_is_frozen_dataclass_with_semantic_tokens():
    names = {field.name for field in fields(Theme)}
    assert set(TOKENS) | {"code_theme"} <= names
    current = theme.current_theme()
    with pytest.raises(FrozenInstanceError):
        current.accent = "red"  # type: ignore[misc]


@pytest.mark.parametrize("palette", ["light", "dark", "ansi", "none"])
def test_text_token_is_terminal_default_foreground(palette):
    selected = theme.THEMES[palette]
    assert selected.text == ""
    assert theme.ptk_style("text", selected) == ""
    assert theme.rich_style("text", selected) == Style.null()


@pytest.mark.parametrize("palette", ["light", "dark", "ansi"])
def test_color_palettes_define_distinct_status_colors(palette):
    selected = theme.THEMES[palette]
    statuses = {selected.success, selected.error, selected.warning, selected.accent}
    assert len(statuses) == 4
    assert all(theme.ptk_style(name, selected).startswith("fg:") for name in ("success", "error"))


def test_none_palette_has_no_colors():
    selected = theme.THEMES["none"]
    for name in TOKENS:
        assert "fg:" not in theme.ptk_style(name, selected)
        assert "bg:" not in theme.ptk_style(name, selected)
        style = theme.rich_style(name, selected)
        assert style.color is None and style.bgcolor is None


def test_ansi_palette_uses_only_terminal_palette_colors():
    selected = theme.THEMES["ansi"]
    for name in TOKENS:
        assert "#" not in theme.ptk_style(name, selected)


def test_background_tokens_convert_to_ptk_bg():
    selected = theme.THEMES["dark"]
    for name in BACKGROUND_TOKENS:
        style = theme.ptk_style(name, selected)
        assert style.startswith("bg:") and "fg:" not in style


def test_code_theme_is_valid_pygments_style():
    from pygments.styles import get_style_by_name

    for selected in theme.THEMES.values():
        get_style_by_name(selected.code_theme)
    assert theme.code_theme(theme.THEMES["light"]) != theme.code_theme(theme.THEMES["dark"])


def test_unknown_token_is_rejected():
    with pytest.raises(KeyError):
        theme.ptk_style("purple")
    with pytest.raises(KeyError):
        theme.rich_style("code_theme")


def test_defaults_use_current_theme(monkeypatch):
    _set_env(monkeypatch, TERM="xterm-256color", COLORFGBG="0;15")
    theme.reset_theme()
    assert theme.current_theme().name == "light"
    assert theme.ptk_style("accent") == theme.ptk_style("accent", theme.THEMES["light"])
    assert theme.code_theme() == theme.THEMES["light"].code_theme


# --- detection --------------------------------------------------------------


@pytest.mark.parametrize(
    ("env", "expected"),
    [
        ({"TERM": "xterm-256color", "NO_COLOR": "1"}, "none"),
        ({"TERM": "xterm-256color", "NO_COLOR": ""}, "none"),
        ({"TERM": "dumb"}, "none"),
        ({"TERM": "xterm-256color", "COLORFGBG": "15;0"}, "dark"),
        ({"TERM": "xterm-256color", "COLORFGBG": "0;default;15"}, "light"),
        ({"TERM": "xterm-256color", "COLORFGBG": "12;8"}, "dark"),
        ({"TERM": "xterm-256color", "ITERM_PROFILE": "Solarized Light"}, "light"),
        ({"TERM": "xterm-256color", "ITERM_PROFILE": "Dark Background"}, "dark"),
        ({"TERM": "xterm", "COLORFGBG": "0;15"}, "ansi"),
        ({"TERM": "xterm", "COLORTERM": "truecolor", "COLORFGBG": "0;15"}, "light"),
        ({"TERM": "xterm-256color", "KODER_UI_THEME": "ansi"}, "ansi"),
        ({"TERM": "xterm-256color", "KODER_UI_THEME": "light", "NO_COLOR": "1"}, "none"),
    ],
)
def test_detect_theme(monkeypatch, env, expected):
    _set_env(monkeypatch, **env)
    assert theme.detect_theme().name == expected


def test_detection_failure_is_dark_without_backgrounds(monkeypatch):
    _set_env(monkeypatch, TERM="xterm-256color")
    detected = theme.detect_theme()
    assert detected.name == "dark"
    assert detected.has_background is False
    for name in BACKGROUND_TOKENS:
        assert theme.ptk_style(name, detected) == ""
    assert theme.THEMES["dark"].has_background is True


def test_existing_output_theme_setting_is_honoured(monkeypatch, tmp_path):
    _set_env(monkeypatch, TERM="xterm-256color", COLORFGBG="15;0")
    settings = Path.home() / ".koder" / "settings.json"
    settings.parent.mkdir(parents=True, exist_ok=True)
    settings.write_text(json.dumps({"outputStyle": {"theme": "light"}}), encoding="utf-8")
    assert theme.detect_theme().name == "light"
    settings.write_text(json.dumps({"outputStyle": {"theme": "adaptive"}}), encoding="utf-8")
    assert theme.detect_theme().name == "dark"
    settings.write_text("{not json", encoding="utf-8")
    assert theme.detect_theme().name == "dark"


def test_current_theme_is_cached_until_reset(monkeypatch):
    _set_env(monkeypatch, TERM="xterm-256color", COLORFGBG="0;15")
    theme.reset_theme()
    first = theme.current_theme()
    monkeypatch.setenv("COLORFGBG", "15;0")
    assert theme.current_theme() is first
    theme.reset_theme()
    assert theme.current_theme().name == "dark"


def test_ui_tests_do_not_see_real_home():
    assert "ui-home" in str(Path.home())


# --- no color literals outside theme.py ------------------------------------

UI_ROOT = Path(theme.__file__).resolve().parent
_COLOR_NAMES = (
    "black|red|green|yellow|blue|magenta|cyan|white|gray|grey|purple|orange|"
    "bright_black|bright_red|bright_green|bright_yellow|bright_blue|"
    "bright_magenta|bright_cyan|bright_white"
)
_STYLE_WORDS = {
    "bold",
    "dim",
    "italic",
    "underline",
    "reverse",
    "strike",
    "blink",
    "not",
    "on",
    "default",
}
_HEX = re.compile(r"#[0-9a-fA-F]{6}\b|#[0-9a-fA-F]{3}\b")
_PTK_COLOR = re.compile(r"\b(?:bg|fg):")
_ANSI_NAME = re.compile(r"\bansi[a-z]+\b")
_NAMED = re.compile(rf"^(?:{_COLOR_NAMES})$")
_FUNC = re.compile(r"\b(?:rgb|color)\(\d")

# Current offenders (path relative to koder_agent/ui, literal). WP1/WP2 migrate
# these to theme tokens and delete entries; new entries are not allowed.
_ALLOWLIST = {
    ("startup.py", "red"),
    # Rich-to-prompt_toolkit converter: maps ANSI slots 0-15 to PTK names.
    *(
        ("segments.py", name)
        for name in (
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
    ),
}


def _looks_like_color(literal: str) -> bool:
    if _HEX.search(literal) or _PTK_COLOR.search(literal) or _ANSI_NAME.search(literal):
        return True
    if _FUNC.search(literal):
        return True
    words = literal.split()
    if not words or len(words) > 6:
        return False
    if not all(_NAMED.match(word) or word in _STYLE_WORDS for word in words):
        return False
    return any(_NAMED.match(word) for word in words)


def _string_literals(path: Path):
    source = path.read_text(encoding="utf-8")
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.STRING:
            try:
                value = eval(token.string, {}, {})  # noqa: S307 - literal tokens only
            except Exception:
                value = token.string
            if isinstance(value, bytes):
                value = value.decode("latin-1")
            yield token.start[0], str(value)
        elif getattr(tokenize, "FSTRING_MIDDLE", None) == token.type:
            yield token.start[0], token.string


def _offenders():
    found = []
    for path in sorted(UI_ROOT.rglob("*.py")):
        relative = path.relative_to(UI_ROOT).as_posix()
        if relative == "theme.py":
            continue
        for line, literal in _string_literals(path):
            if _looks_like_color(literal):
                found.append((relative, literal, line))
    return found


@pytest.mark.parametrize(
    "literal",
    ["#ff0000", "bg:#123456", "fg:ansired", "bold red", "dim cyan", "on blue", "color(16)"],
)
def test_scanner_flags_color_literals(literal):
    assert _looks_like_color(literal)


@pytest.mark.parametrize(
    "literal",
    [
        "bold",
        "dim",
        "",
        "Ran red tests",
        "reasoning",
        "#1 item",
        "class:toolbar",
        "green tea is nice",
    ],
)
def test_scanner_ignores_non_color_strings(literal):
    assert not _looks_like_color(literal)


def test_no_color_literals_outside_theme():
    new = [
        f"{path}:{line}: {literal!r}"
        for path, literal, line in _offenders()
        if (path, literal) not in _ALLOWLIST
    ]
    assert not new, "use koder_agent.ui.theme tokens instead of color literals:\n" + "\n".join(new)


# --- P6 WP1: Markdown element styles --------------------------------------


@pytest.mark.parametrize("palette", ["light", "dark", "ansi", "none"])
def test_markdown_styles_have_no_backgrounds_and_leave_prose_default(palette):
    selected = theme.THEMES[palette]
    styles = theme.markdown_styles(selected)
    assert styles["markdown.paragraph"] == Style.null()
    assert styles["markdown.text"] == Style.null()
    for name, style in styles.items():
        assert name.startswith("markdown.")
        assert style.bgcolor is None, name
        assert not style.underline, name
    for level in range(1, 7):
        assert styles[f"markdown.h{level}"].bold
    assert styles["markdown.code"].color == theme.rich_style("accent", selected).color
    assert styles["markdown.code_block"] == Style.null()


def test_markdown_rich_theme_is_cached_per_palette():
    dark = theme.THEMES["dark"]
    assert theme.markdown_rich_theme(dark) is theme.markdown_rich_theme(dark)
    assert theme.markdown_rich_theme(dark) is not theme.markdown_rich_theme(theme.THEMES["light"])


def test_ptk_default_foreground_resets_to_terminal_default():
    from prompt_toolkit.styles import Style as PTKStyle

    attrs = PTKStyle.from_dict({"": "#ffffff"}).get_attrs_for_style_str(theme.PTK_DEFAULT_FG)
    assert attrs.color == "default"

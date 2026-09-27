"""Semantic color tokens for the next renderer (single source of truth, §11.2).

Components refer to tokens (``accent``, ``error`` ...) and never to color
literals. Token values are Rich style strings; :func:`ptk_style` converts them
for prompt_toolkit and :func:`rich_style` for Rich.

``text`` is always the terminal's default foreground (an empty style), never a
fixed color, so output stays readable on any background.
"""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass, fields, replace
from functools import lru_cache
from pathlib import Path

from rich.default_styles import DEFAULT_STYLES
from rich.style import Style
from rich.theme import Theme as RichTheme

__all__ = [
    "PTK_DEFAULT_FG",
    "THEMES",
    "TOKENS",
    "Theme",
    "code_theme",
    "current_theme",
    "detect",
    "detect_theme",
    "markdown_rich_theme",
    "markdown_styles",
    "ptk_style",
    "reset_theme",
    "rich_style",
    "token",
]

# prompt_toolkit fragment style that resets to the terminal's own foreground.
# Rendered content carries it explicitly so prose never inherits a base
# foreground from the application style (which forces one for the composer).
PTK_DEFAULT_FG = "fg:default"


@dataclass(frozen=True)
class Theme:
    """A palette of semantic tokens; each value is a Rich style string."""

    name: str
    text: str = ""
    muted: str = "dim"
    accent: str = ""
    success: str = ""
    error: str = ""
    warning: str = ""
    user_bg: str = ""
    diff_add_bg: str = ""
    diff_del_bg: str = ""
    diff_gutter: str = "dim"
    code_theme: str = "monokai"
    # False when the terminal background is unknown: background tokens are
    # empty so nothing paints a block that may clash with the real background.
    has_background: bool = True

    def token(self, name: str) -> str:
        if name not in TOKENS:
            raise KeyError(f"unknown theme token: {name!r}")
        return getattr(self, name)


TOKENS = tuple(
    field.name
    for field in fields(Theme)
    if field.name not in {"name", "code_theme", "has_background"}
)
_BACKGROUND_TOKENS = ("user_bg", "diff_add_bg", "diff_del_bg")

_DARK = Theme(
    name="dark",
    accent="#61afef",
    success="#98c379",
    error="#e06c75",
    warning="#e5c07b",
    user_bg="on #2c313a",
    diff_add_bg="on #1f3a2a",
    diff_del_bg="on #3d2227",
    code_theme="monokai",
)
_LIGHT = Theme(
    name="light",
    accent="#0969da",
    success="#1a7f37",
    error="#cf222e",
    warning="#9a6700",
    user_bg="on #eef1f5",
    diff_add_bg="on #dafbe1",
    diff_del_bg="on #ffebe9",
    code_theme="friendly",
)
# 16-color terminals: only palette slots, which the terminal maps to its own
# (background-appropriate) colors.
_ANSI = Theme(
    name="ansi",
    accent="cyan",
    success="green",
    error="red",
    warning="yellow",
    user_bg="",
    diff_add_bg="on green",
    diff_del_bg="on red",
    code_theme="default",
)
# NO_COLOR / TERM=dumb: attributes only.
_NONE = Theme(
    name="none",
    accent="bold",
    error="bold",
    code_theme="bw",
    has_background=False,
)

THEMES: dict[str, Theme] = {t.name: t for t in (_LIGHT, _DARK, _ANSI, _NONE)}

_TRUECOLOR = {"truecolor", "24bit"}


def _settings_theme() -> str | None:
    """Read the existing ``/theme`` preference (``outputStyle.theme``)."""
    try:
        loaded = json.loads((Path.home() / ".koder" / "settings.json").read_text("utf-8"))
    except Exception:
        return None
    output_style = loaded.get("outputStyle") if isinstance(loaded, dict) else None
    value = output_style.get("theme") if isinstance(output_style, dict) else None
    return value if value in ("light", "dark") else None


def _colorfgbg_theme(value: str) -> str | None:
    parts = value.split(";")
    if len(parts) < 2:
        return None
    try:
        background = int(parts[-1])
    except ValueError:
        return None
    if background in (7, *range(9, 16)):
        return "light"
    if 0 <= background <= 8:
        return "dark"
    return None


def _iterm_theme(profile: str) -> str | None:
    lowered = profile.lower()
    if "light" in lowered:
        return "light"
    if "dark" in lowered:
        return "dark"
    return None


def detect_theme() -> Theme:
    """Choose a palette from the environment and existing settings.

    Order: NO_COLOR / TERM=dumb -> ``none``; ``KODER_UI_THEME`` override;
    16-color terminals -> ``ansi``; ``/theme`` setting; COLORFGBG;
    ITERM_PROFILE. If nothing is known, dark colors without backgrounds.
    """
    environ = os.environ
    term = environ.get("TERM", "")
    if "NO_COLOR" in environ or term == "dumb":
        return _NONE
    override = environ.get("KODER_UI_THEME", "").strip().lower()
    if override in THEMES:
        return THEMES[override]
    colorterm = environ.get("COLORTERM", "").lower()
    if term and "256color" not in term and "direct" not in term and colorterm not in _TRUECOLOR:
        return _ANSI
    name = (
        _settings_theme()
        or _colorfgbg_theme(environ.get("COLORFGBG", ""))
        or _iterm_theme(environ.get("ITERM_PROFILE", ""))
    )
    if name is not None:
        return THEMES[name]
    return replace(_DARK, has_background=False, **{key: "" for key in _BACKGROUND_TOKENS})


_lock = threading.Lock()
_current: Theme | None = None


def current_theme() -> Theme:
    """Detected theme, cached for the process (paint must not re-read files)."""
    global _current
    selected = _current
    if selected is None:
        with _lock:
            if _current is None:
                _current = detect_theme()
            selected = _current
    return selected


def reset_theme() -> None:
    """Forget the cached theme (tests, or after the theme setting changes)."""
    global _current
    with _lock:
        _current = None


@lru_cache(maxsize=256)
def _to_ptk(spec: str) -> str:
    if not spec:
        return ""
    from .segments import _style_tokens

    return _style_tokens(Style.parse(spec), color=True)


def ptk_style(name: str, theme: Theme | None = None) -> str:
    """prompt_toolkit style string for a token (``""`` = terminal default)."""
    return _to_ptk((theme or current_theme()).token(name))


def rich_style(name: str, theme: Theme | None = None) -> Style:
    """Rich Style for a token (``Style.null()`` = terminal default)."""
    spec = (theme or current_theme()).token(name)
    return Style.parse(spec) if spec else Style.null()


def code_theme(theme: Theme | None = None) -> str:
    """Pygments style name for code blocks (render without its background)."""
    return (theme or current_theme()).code_theme


_MARKDOWN_KEYS = tuple(name for name in DEFAULT_STYLES if name.startswith("markdown."))


def markdown_styles(theme: Theme | None = None) -> dict[str, Style]:
    """Rich ``markdown.*`` styles derived from tokens (§11.1 assistant row).

    Prose keeps the terminal default foreground; headings are bold + accent;
    inline code is accent foreground only. No style paints a background or an
    underline, so Rich's built-in colors (black inline-code blocks, magenta
    headings) never reach the terminal. Rich keys this palette does not name
    are reset to a null style rather than inherited.
    """
    selected = theme or current_theme()
    accent = rich_style("accent", selected)
    muted = rich_style("muted", selected)
    bold = Style(bold=True)
    heading = bold + accent
    styles = {name: Style.null() for name in _MARKDOWN_KEYS}
    styles.update(
        {
            "markdown.em": Style(italic=True),
            "markdown.emph": Style(italic=True),
            "markdown.strong": bold,
            "markdown.code": accent,
            "markdown.block_quote": muted,
            "markdown.hr": muted,
            "markdown.h1.border": muted,
            **{f"markdown.h{level}": heading for level in range(1, 8)},
            "markdown.link": accent,
            "markdown.link_url": muted,
            "markdown.s": Style(strike=True),
            "markdown.table.border": muted,
            "markdown.table.header": bold,
            "markdown.kbd": bold,
            "markdown.item.bullet": muted,
            "markdown.item.number": muted,
        }
    )
    return styles


@lru_cache(maxsize=16)
def _markdown_rich_theme(theme: Theme) -> RichTheme:
    return RichTheme(markdown_styles(theme), inherit=False)


def markdown_rich_theme(theme: Theme | None = None) -> RichTheme:
    """Cached Rich theme for :func:`markdown_styles` (push with ``use_theme``)."""
    return _markdown_rich_theme(theme or current_theme())


# Short aliases used in the plan (§12.2).
token = ptk_style
detect = detect_theme

"""Convert Rich renderables to inert prompt_toolkit styled text.

There is no terminal output or ANSI serialization in this module. Styles are
translated through a fixed allowlist; links, metadata and Rich controls never
become prompt_toolkit commands.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from io import StringIO

from rich.cells import cell_len
from rich.color import Color, ColorType
from rich.console import Console, ConsoleOptions, Group, RenderableType
from rich.protocol import rich_cast
from rich.segment import Segment, Segments
from rich.style import Style
from rich.table import Table
from rich.text import Text

from .theme import PTK_DEFAULT_FG, Theme, current_theme

__all__ = ["render_to_fragments", "fragments_text", "sanitize_text", "user_message"]

_TAB_SIZE = 8
_LAYOUT_WHITESPACE = re.compile(r"([\n\t])")
_CONTROL_REPLACEMENTS = {
    code: "\ufffd"
    for code in (*range(32), *range(127, 160), *range(0xD800, 0xE000))
    if code not in (9, 10)
}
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
_ATTRIBUTES = (
    ("bold", "bold"),
    ("dim", "dim"),
    ("italic", "italic"),
    ("reverse", "reverse"),
    ("conceal", "hidden"),
    ("strike", "strike"),
)


def sanitize_text(text: str) -> str:
    """Replace ESC, DEL and C0/C1 controls, except LF and TAB, with visible U+FFFD.

    LF is a layout line break. TAB is allowed here, but the renderer expands it
    to spaces before returning fragments. Replacing one code point with one code
    point preserves Rich span offsets and makes even incomplete/split escape
    sequences inert without interpreting ANSI or OSC payloads.
    """
    return text.translate(_CONTROL_REPLACEMENTS)


class _FragmentConsole(Console):
    """Sanitize Text before Rich measures/wraps it, including nested renderables."""

    def render(
        self, renderable: RenderableType, options: ConsoleOptions | None = None
    ) -> Iterable[Segment]:
        renderable = rich_cast(renderable)
        if isinstance(renderable, str):
            renderable = Text(sanitize_text(renderable))
        elif isinstance(renderable, Text):
            plain = sanitize_text(renderable.plain)
            end = sanitize_text(renderable.end)
            if plain != renderable.plain or end != renderable.end:
                renderable = renderable.copy()
                renderable.plain = plain
                renderable.end = end
        return super().render(renderable, options)


def _safe_segments(segments: Iterable[Segment]) -> Iterable[Segment]:
    """Filter controls and expand raw-segment tabs before render_lines crops."""
    column = 0
    for segment in segments:
        if segment.control is not None:
            continue
        parts = []
        for part in _LAYOUT_WHITESPACE.split(sanitize_text(segment.text)):
            if part == "\t":
                part = " " * (_TAB_SIZE - column % _TAB_SIZE)
                column += len(part)
            elif part == "\n":
                column = 0
            else:
                column += cell_len(part)
            parts.append(part)
        text = "".join(parts)
        if text:
            yield Segment(text, segment.style)


def _color_token(color: Color) -> str:
    if color.type == ColorType.DEFAULT:
        return "default"
    if color.type in (ColorType.STANDARD, ColorType.WINDOWS, ColorType.EIGHT_BIT):
        if color.number is not None and 0 <= color.number < len(_ANSI_COLORS):
            # Do not bake Rich's default terminal palette into application RGB.
            return _ANSI_COLORS[color.number]
    return color.get_truecolor().hex


def _style_tokens(style: Style | None, *, color: bool) -> str:
    if style is None:
        return ""
    tokens = []
    if color:
        for prefix, value in (("fg", style.color), ("bg", style.bgcolor)):
            if value is not None:
                tokens.append(f"{prefix}:{_color_token(value)}")
    for rich_name, ptk_name in _ATTRIBUTES:
        value = getattr(style, rich_name)
        if value is not None:
            tokens.append(ptk_name if value else f"no{ptk_name}")
    # PTK has no double-underline or rapid-blink distinction.
    for name in ("underline", "blink"):
        values = (getattr(style, name), getattr(style, f"{name}2"))
        if any(value is not None for value in values):
            tokens.append(name if any(values) else f"no{name}")
    return " ".join(tokens)


def render_to_fragments(
    renderable: RenderableType, *, width: int, color: bool = True
) -> list[tuple[str, str]]:
    """Render at a positive cell width without writing to stdout, stderr or a TTY.

    Strings are literal Text (no markup, emoji replacement or highlighting),
    without an implicit final newline. Other renderables retain Rich's emitted
    line breaks and wrapping/cropping; no extra line padding is added. Tabs use
    Rich's tab policy for Text, or eight-cell stops for raw segments. Only LF
    survives as a control character in the resulting text.

    ANSI slots 0-15 and default colors stay symbolic. Other indexed colors become
    RGB. ``color=False`` drops foreground/background colors but keeps supported
    text attributes, including explicit false/reset attributes. Unsupported Rich
    decorations (frame, encircle, overline), hyperlinks and metadata are ignored.

    Renderables execute their own Python code; this adapter is not a sandbox for
    an object's arbitrary side effects.
    """
    if isinstance(width, bool) or not isinstance(width, int):
        raise TypeError("width must be an integer")
    if width < 1:
        raise ValueError("width must be positive")
    if isinstance(renderable, str):
        renderable = Text(sanitize_text(renderable), end="")
    console = _FragmentConsole(
        file=StringIO(),
        width=width,
        color_system="truecolor",
        no_color=not color,
        force_terminal=True,
        force_interactive=False,
        force_jupyter=False,
        legacy_windows=False,
        markup=False,
        emoji=False,
        highlight=False,
        tab_size=_TAB_SIZE,
        quiet=True,
        _environ={},
    )
    safe_renderable = Segments(_safe_segments(console.render(renderable)))
    lines = console.render_lines(safe_renderable, pad=False, new_lines=True)
    return [
        (_fragment_style(segment.style, color=color), segment.text)
        for line in lines
        for segment in line
        if segment.control is None and segment.text
    ]


def _fragment_style(style: Style | None, *, color: bool) -> str:
    tokens = _style_tokens(style, color=color)
    if color and (style is None or style.color is None):
        # Uncolored text is the terminal's own foreground (§11.2 ``text``),
        # never the application's base style foreground.
        return f"{PTK_DEFAULT_FG} {tokens}" if tokens else PTK_DEFAULT_FG
    return tokens


def user_message(text: str, *, theme: Theme | None = None) -> RenderableType:
    """A submitted user message block (§11.1): ``› text`` with one blank line around.

    With a background token the whole row is tinted (``user_bg``, padded to the
    full width); when the terminal background is unknown or colors are off the
    text is bold instead, and nothing is padded. Continuation and wrapped lines
    align under the text, not the prompt glyph. The text is literal: no markup.
    """
    selected = theme or current_theme()
    background = selected.user_bg
    style = Style.parse(background) if background else Style(bold=True)
    grid = Table.grid(expand=bool(background))
    grid.add_column(width=2, no_wrap=True)
    grid.add_column(overflow="fold", ratio=1)
    grid.add_row(Text("› ", style=style), Text(sanitize_text(text), style=style))
    if background:
        grid.style = style
    return Group(Text(""), grid, Text(""))


def fragments_text(fragments: Iterable[tuple[str, str]]) -> str:
    """Concatenate already-rendered fragments, ignoring their style strings."""
    return "".join(text for _, text in fragments)

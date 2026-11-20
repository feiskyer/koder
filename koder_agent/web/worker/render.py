"""Turn Rich output written for the terminal into text a browser can show."""

from __future__ import annotations

from io import StringIO
from typing import Any

from rich.console import Console

# Command output is laid out for this many columns; the browser scrolls wider rows.
RENDER_WIDTH = 100


def render_ansi(renderable: Any, *, width: int = RENDER_WIDTH) -> str:
    """ANSI text limited to the 16 palette colors, so the client themes them."""
    if callable(getattr(renderable, "render_section", None)):
        renderable = renderable.render_section(width)
    console = Console(
        file=StringIO(),
        width=width,
        color_system="standard",
        force_terminal=True,
        force_interactive=False,
        force_jupyter=False,
        legacy_windows=False,
        emoji=False,
        highlight=False,
        soft_wrap=False,
        _environ={},
    )
    try:
        console.print(renderable, markup=not isinstance(renderable, str), end="")
    except Exception:
        return str(renderable)
    return "\n".join(line.rstrip() for line in console.file.getvalue().split("\n")).strip("\n")

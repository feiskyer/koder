"""Route Koder-authored Rich output to the terminal host or a plain console."""

from __future__ import annotations

from typing import Any

from rich.console import Console


class _RoutedRenderable:
    """Koder-authored Rich output as the next host paints it.

    The host renders sections with an inert, markup-free console, which is
    right for third-party text but shows ``[dim]…[/dim]`` literally for our
    own markup strings and Panel/Table contents. Render once per paint width
    with markup enabled (as a plain Rich console would) and hand the host plain
    segments; the host still sanitizes them and drops control segments.
    """

    __slots__ = ("renderable",)

    def __init__(self, renderable: Any) -> None:
        self.renderable = renderable

    def render_section(self, width: int, *, detail: bool = False) -> Any:
        from io import StringIO

        from rich.errors import MarkupError
        from rich.segment import Segments
        from rich.text import Text

        console = Console(
            file=StringIO(),
            width=max(1, width),
            color_system="truecolor",
            force_terminal=True,
            force_interactive=False,
            force_jupyter=False,
            legacy_windows=False,
            markup=True,
            emoji=False,
            highlight=False,
            _environ={},
        )
        renderable = self.renderable
        if isinstance(renderable, str):
            try:
                renderable = Text.from_markup(renderable, emoji=False)
            except MarkupError:
                renderable = Text(renderable)
        try:
            lines = console.render_lines(renderable, pad=False, new_lines=True)
        except MarkupError:
            # A Panel/Table with malformed markup content: show it literally.
            return Text(str(getattr(self.renderable, "renderable", self.renderable)))
        # Drop the trailing newline so the section ends where its text ends.
        segments = [segment for line in lines for segment in line]
        if segments and segments[-1].text == "\n":
            segments.pop()
        return Segments(segments)


def next_output_active() -> bool:
    """True while completed output is routed to a mounted next terminal host."""
    from koder_agent.ui import output as ui_output

    return ui_output._output_port.get() is not None


def print_reflowable(console: Console, renderable: Any, **kwargs: Any) -> None:
    """Print a Rich renderable through the mounted host, else the console."""
    from koder_agent.ui import output as ui_output

    routed = renderable
    if renderable is not None and not callable(getattr(renderable, "render_section", None)):
        routed = _RoutedRenderable(renderable)
    if ui_output.route_output(routed):
        return
    console.print(renderable, **kwargs)

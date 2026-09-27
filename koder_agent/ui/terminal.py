"""Next-host VT output without full-screen erase promotion into scrollback."""

from prompt_toolkit.output.base import Output
from prompt_toolkit.output.vt100 import Vt100_Output
from prompt_toolkit.renderer import Renderer


@Output.register
class InlineOutput:
    """Delegate output, replacing PTK's column-zero transient ED operations.

    PTK's renderer calls erase_down at column zero (initial paint, a shrinking
    layout, and Renderer.erase). ED at terminal origin is a full-screen clear;
    terminals such as tmux may save that transient UI in native history.
    Line erasures avoid that extension, never clear scrollback, and leave the
    cursor/attributes where PTK expects them. This is not a general VT parser.
    The Host assumes the normal full-screen scrolling region and exclusively
    owns the saved-cursor slot while mounted; neither arbitrary inherited
    scrolling margins nor a caller's pre-existing saved cursor are promised.
    """

    def __init__(self, output):
        self.output = output

    def __getattr__(self, name):
        return getattr(self.output, name)

    def erase_down(self):
        output = self.output
        size = output.get_size()
        # Save/restore around cursor-down moves; CUP/CUD clamp at the bottom
        # instead of scrolling. PTK enters this method at column zero.
        output.write_raw("\x1b7")
        output.erase_end_of_line()
        for _ in range(max(0, size.rows - 1)):
            output.cursor_down(1)
            output.erase_end_of_line()
        output.write_raw("\x1b8")


def inline_output(output):
    # Native Win32/Dummy outputs keep their own APIs; no VT escapes are sent to
    # them merely because next was requested.
    return InlineOutput(output) if isinstance(output, Vt100_Output) else output


# Terminals known to rewrap existing lines when the window narrows. On these a
# live line wider than the new width occupies more rows than PTK remembers, so
# its relative erase stops short and leaves the top of the old frame behind
# (e.g. a duplicate "● Agent 4 tasks" header). Terminals that truncate instead
# (xterm, the Linux console, screen) must keep PTK's count, or the erase would
# eat committed history above the live region.
_REFLOW_TERM_PROGRAMS = frozenset(
    {"iterm.app", "apple_terminal", "wezterm", "vscode", "ghostty", "kitty", "tabby", "hyper"}
)
RESIZE_REFLOW_ENV = "KODER_TUI_RESIZE_REFLOW"


def terminal_reflows_on_resize(environ=None) -> bool:
    """Whether the hosting terminal rewraps lines on a width change."""
    import os

    env = os.environ if environ is None else environ
    override = env.get(RESIZE_REFLOW_ENV, "").strip().lower()
    if override in {"0", "false", "no", "off"}:
        return False
    if override in {"1", "true", "yes", "on"}:
        return True
    if env.get("TMUX") or env.get("KITTY_WINDOW_ID") or env.get("WT_SESSION"):
        return True
    if env.get("VTE_VERSION") or env.get("ALACRITTY_WINDOW_ID") or env.get("WEZTERM_PANE"):
        return True
    return env.get("TERM_PROGRAM", "").strip().lower() in _REFLOW_TERM_PROGRAMS


class _VisibleBlankStyles(dict):
    """Whether a *blank* cell with a given style string shows anything.

    PTK's own cache also counts a foreground colour, which is invisible on a
    space. Under a theme with a base foreground colour for ``""`` that made
    every padded live row as wide as the terminal, so any narrowing reflow
    rewrapped every row and a bottom-anchored terminal (tmux) pushed the
    frame's top rows into scrollback, beyond the reach of any erase.
    """

    def __init__(self, style_string_to_attrs) -> None:
        super().__init__()
        self.style_string_to_attrs = style_string_to_attrs

    def __missing__(self, style_str: str) -> bool:
        attrs = self.style_string_to_attrs[style_str]
        visible = bool(
            attrs.bgcolor or attrs.underline or attrs.strike or attrs.blink or attrs.reverse
        )
        self[style_str] = visible
        return visible


class _ContentWidthRenderer(Renderer):
    """Renderer that writes each row only up to its last visible cell.

    PTK consults ``_style_string_has_style`` to find a row's last used column;
    whenever PTK (re)builds that cache it is replaced by the visibility-aware
    one, so trailing foreground-only blanks are never written.
    """

    @property
    def _style_string_has_style(self):
        return self.__dict__.get("_visible_blank_styles")

    @_style_string_has_style.setter
    def _style_string_has_style(self, cache) -> None:
        if cache is not None and not isinstance(cache, _VisibleBlankStyles):
            cache = _VisibleBlankStyles(cache.style_string_to_attrs)
        self.__dict__["_visible_blank_styles"] = cache


def reflowed_extra_rows(screen, cursor, new_columns: int, has_style=None) -> int:
    """Rows the frame above ``cursor`` gained when rewrapped to ``new_columns``.

    Mirrors what PTK's screen diff actually wrote per row: cells up to the last
    non-blank or visibly styled character (``get_max_column_index``).
    """
    if screen is None or new_columns <= 0:
        return 0

    def used_cells(row) -> int:
        used = 0
        for index, cell in row.items():
            styled = has_style[cell.style] if has_style is not None else bool(cell.style)
            if cell.char != " " or styled:
                used = max(used, index + max(1, cell.width))
        return used

    extra = 0
    buffer = screen.data_buffer
    for y in range(cursor.y):
        if y in buffer:
            extra += max(0, -(-used_cells(buffer[y]) // new_columns) - 1)
    return extra + max(0, cursor.x) // new_columns


def attach_reflow_aware_resize(app, *, reflows=None) -> None:
    """Keep a narrowing resize from leaving stale live rows behind.

    Rows are written only as wide as their visible content, so on a reflowing
    terminal only genuinely wide text rewraps; a live region that fills the
    pane no longer pushes its top rows into scrollback. ``Application._on_resize``
    then erases by moving up ``renderer._cursor_pos.y`` rows; before it runs,
    add the rows the old frame gained by rewrapping at the new width, so the
    whole superseded live region is erased instead of its first rows surviving
    above the redraw.
    """
    renderer = app.renderer
    if type(renderer) is Renderer:
        cache = renderer.__dict__.pop("_style_string_has_style", None)
        renderer.__class__ = _ContentWidthRenderer
        renderer._style_string_has_style = cache
    original = app._on_resize
    should_adjust = terminal_reflows_on_resize if reflows is None else reflows

    def on_resize() -> None:
        try:
            renderer = app.renderer
            last_size = renderer._last_size
            new_size = app.output.get_size()
            if (
                last_size is not None
                and new_size.columns < last_size.columns
                and renderer._last_screen is not None
                and should_adjust()
            ):
                from prompt_toolkit.data_structures import Point

                cursor = renderer._cursor_pos
                extra = reflowed_extra_rows(
                    renderer._last_screen,
                    cursor,
                    new_size.columns,
                    getattr(renderer, "_style_string_has_style", None),
                )
                if extra:
                    renderer._cursor_pos = Point(x=cursor.x, y=cursor.y + extra)
        except Exception:  # pragma: no cover - never block PTK's own resize
            pass
        original()

    app._on_resize = on_resize

import io

import pytest
from prompt_toolkit.data_structures import Size
from prompt_toolkit.output import DummyOutput
from prompt_toolkit.output.base import Output
from prompt_toolkit.output.vt100 import Vt100_Output

from koder_agent.ui.terminal import InlineOutput, inline_output


def test_non_vt_output_is_not_given_terminal_control_sequences():
    output = DummyOutput()
    assert inline_output(output) is output


@pytest.mark.parametrize("row", [0, 2, 5])
def test_transient_erase_uses_line_erasure_without_native_history_promotion(row):
    pyte = pytest.importorskip("pyte")

    class NativeScreen(pyte.Screen):
        promotions = 0

        def erase_in_display(self, how=0, *args, **kwargs):
            if how == 2 or (how == 0 and self.cursor.x == self.cursor.y == 0):
                self.promotions += 1
            super().erase_in_display(how, *args, **kwargs)

    screen = NativeScreen(40, 6)
    stream = pyte.ByteStream(screen)
    stream.feed("\r\n".join(f"row-{index} queued chrome" for index in range(6)).encode())
    before = list(screen.display)
    stream.feed(f"\x1b[{row + 1};1H".encode())
    sink = io.StringIO()
    output = Vt100_Output(sink, lambda: Size(rows=6, columns=40), enable_cpr=False)
    guarded = inline_output(output)
    assert isinstance(guarded, InlineOutput)
    assert isinstance(guarded, Output)
    guarded.erase_down()
    guarded.flush()
    stream.feed(sink.getvalue().encode())
    assert screen.promotions == 0
    assert screen.display[:row] == before[:row]
    assert all(not line.strip() for line in screen.display[row:])
    assert (screen.cursor.x, screen.cursor.y) == (0, row)
    assert "\x1b[J" not in sink.getvalue()
    assert "\x1b[3J" not in sink.getvalue()


# -- resize on a reflowing terminal -------------------------------------------------


def _screen(rows):
    from prompt_toolkit.layout.screen import Char, Screen

    screen = Screen()
    for y, text in enumerate(rows):
        for x, char in enumerate(text):
            screen.data_buffer[y][x] = Char(char, "")
    screen.height = len(rows)
    return screen


def test_reflowed_extra_rows_counts_lines_wider_than_the_new_width():
    from prompt_toolkit.data_structures import Point

    from koder_agent.ui.terminal import reflowed_extra_rows

    rows = ["● Agent 4 tasks", "x" * 61, "y" * 130, "› draft", "footer " * 20]
    screen = _screen(rows)
    # Rows above the cursor only: 61 -> 2 rows (+1), 130 -> 3 rows (+2).
    assert reflowed_extra_rows(screen, Point(x=7, y=3), 60) == 3
    # A cursor past the new width moves down within its own rewrapped line.
    assert reflowed_extra_rows(screen, Point(x=65, y=3), 60) == 4
    assert reflowed_extra_rows(screen, Point(x=7, y=3), 200) == 0


def test_reflow_detection_uses_known_terminals_and_an_override():
    from koder_agent.ui.terminal import terminal_reflows_on_resize

    assert terminal_reflows_on_resize({"TMUX": "/tmp/tmux-1/default,1,0"})
    assert terminal_reflows_on_resize({"TERM_PROGRAM": "iTerm.app"})
    assert not terminal_reflows_on_resize({"TERM": "xterm-256color"})
    assert not terminal_reflows_on_resize({"TMUX": "x", "KODER_TUI_RESIZE_REFLOW": "0"})
    assert terminal_reflows_on_resize({"KODER_TUI_RESIZE_REFLOW": "1"})


@pytest.mark.parametrize(
    ("reflows", "new_columns", "expected_up"), [(True, 60, 6), (False, 60, 5), (True, 120, 5)]
)
def test_resize_erase_covers_rewrapped_rows_only_when_narrowing_a_reflowing_terminal(
    reflows, new_columns, expected_up
):
    from types import SimpleNamespace

    from prompt_toolkit.data_structures import Point

    from koder_agent.ui.terminal import attach_reflow_aware_resize

    seen = []
    renderer = SimpleNamespace(
        _last_size=Size(rows=32, columns=120),
        _last_screen=_screen(["● Agent 4 tasks"] + ["  ● child"] * 3 + ["✳ " + "s" * 60, "› d"]),
        _cursor_pos=Point(x=3, y=5),
        _attrs_for_style=None,
    )
    app = SimpleNamespace(
        renderer=renderer,
        output=SimpleNamespace(get_size=lambda: Size(rows=32, columns=new_columns)),
        _on_resize=lambda: seen.append(renderer._cursor_pos.y),
    )
    attach_reflow_aware_resize(app, reflows=lambda: reflows)
    app._on_resize()
    assert seen == [expected_up]


# -- a full-pane live region narrowed on a bottom-anchored reflowing terminal -------


def _written_widths(raw: str, rows: int) -> list[int]:
    """Cells the terminal holds per row: one past the last cell written.

    A minimal VT model for PTK's renderer output: CR/LF, CUU/CUD/CUF/CUB,
    DECSC/DECRC and printable text; every other sequence is ignored.
    """
    import re

    from prompt_toolkit.utils import get_cwidth

    widths = [0] * rows
    x = y = 0
    saved = (0, 0)
    token = re.compile(r"\x1b\[([0-9;?]*)([A-Za-z])|\x1b([78])|(\r)|(\n)|([^\x1b\r\n])")
    for match in token.finditer(raw):
        params, final, save, cr, lf, char = match.groups()
        if final:
            count = int(params) if params.isdigit() else 1
            if final == "A":
                y = max(0, y - count)
            elif final == "B":
                y = min(rows - 1, y + count)
            elif final == "C":
                x += count
            elif final == "D":
                x = max(0, x - count)
        elif save == "7":
            saved = (x, y)
        elif save == "8":
            x, y = saved
        elif cr:
            x = 0
        elif lf:
            y = min(rows - 1, y + 1)
        elif char:
            x += get_cwidth(char)
            widths[y] = max(widths[y], x)
    return widths


def _rows_pushed_into_scrollback(widths: list[int], new_columns: int) -> int:
    """tmux-style narrowing keeps the grid bottom-anchored: every row a
    full-pane frame gains by rewrapping pushes one of its rows off the top."""
    return sum(max(0, -(-width // new_columns) - 1) for width in widths)


def _paint_full_pane_frame(texts, *, columns):
    from prompt_toolkit.application import Application
    from prompt_toolkit.application.current import set_app
    from prompt_toolkit.buffer import Buffer
    from prompt_toolkit.document import Document
    from prompt_toolkit.layout import HSplit, Layout, Window
    from prompt_toolkit.layout.controls import BufferControl, FormattedTextControl
    from prompt_toolkit.styles import Style

    from koder_agent.ui.terminal import attach_reflow_aware_resize

    rows = len(texts) + 1
    sink = io.StringIO()
    size = {"now": Size(rows=rows, columns=columns)}
    output = Vt100_Output(sink, lambda: size["now"], enable_cpr=False)
    # Rows carry a window style with only a foreground colour, like the Host's
    # spinner, composer and status line under the adaptive prompt theme.
    composer = Window(
        BufferControl(Buffer(document=Document("› draft", 7))), height=1, style="class:chrome"
    )
    windows = [Window(FormattedTextControl(text), height=1, style="class:chrome") for text in texts]
    app = Application(
        layout=Layout(HSplit([*windows, composer]), focused_element=composer),
        output=inline_output(output),
        style=Style.from_dict({"": "#000000", "chrome": "#777777"}),
        full_screen=False,
    )
    seen = []
    app._on_resize = lambda: seen.append(app.renderer._cursor_pos.y)
    attach_reflow_aware_resize(app, reflows=lambda: True)
    with set_app(app):
        app.renderer.render(app, app.layout)
    return app, _written_widths(sink.getvalue(), rows), size, seen


@pytest.mark.asyncio
async def test_narrowing_a_full_pane_frame_pushes_no_stale_rows_into_scrollback():
    """The resize ghost: invisible fg-only padding made every live row as wide
    as the terminal, so a narrowing reflow pushed the frame's top rows (e.g. a
    running "● Agent 4 tasks" group) into scrollback, where no erase reaches."""
    texts = ["● Agent 4 tasks · 7s"] + [f"  ● Inspect sample {n} · Working" for n in range(6)]
    texts += ["", "✶ Whirring… (4s · esc to interrupt)"]
    app, widths, size, seen = _paint_full_pane_frame(texts, columns=120)
    # Each row holds only its visible content, never the full old width.
    assert max(widths) < 60, widths
    assert _rows_pushed_into_scrollback(widths, 60) == 0

    size["now"] = Size(rows=len(texts) + 1, columns=60)
    app._on_resize()
    # Nothing rewrapped, so PTK's own erase distance reaches the frame top.
    assert seen == [len(texts)]


@pytest.mark.asyncio
async def test_a_genuinely_wide_row_is_still_measured_for_the_resize_erase():
    texts = ["● Agent 4 tasks", "w" * 90, "✶ spinner"]
    app, widths, size, seen = _paint_full_pane_frame(texts, columns=120)
    assert widths[1] == 90 and max(widths[:1] + widths[2:]) < 60, widths
    size["now"] = Size(rows=len(texts) + 1, columns=60)
    app._on_resize()
    assert seen == [len(texts) + 1]

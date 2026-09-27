"""Bound detail cursor/viewport state against actual prompt-toolkit painting."""

import asyncio
from contextlib import asynccontextmanager, suppress
from types import SimpleNamespace

import pytest
import pytest_asyncio
from prompt_toolkit.data_structures import Size
from prompt_toolkit.document import Document
from prompt_toolkit.layout.containers import Window
from prompt_toolkit.layout.controls import FormattedTextControl
from rich.text import Text

from koder_agent.ui.host import _StreamView
from koder_agent.ui.segments import fragments_text
from tests.ui.test_host import mounted_terminal, until


@pytest.mark.parametrize("kind", ["transcript", "interaction"])
@pytest.mark.parametrize("text", ["", "only row", "first row\nlast row"])
@pytest.mark.parametrize("offset", [1000, -1000])
def test_overscrolled_detail_cursor_stays_inside_real_content(kind, text, offset):
    host = SimpleNamespace(
        state=SimpleNamespace(details_open=kind == "transcript", interaction=None),
        interaction_details_open=kind == "interaction",
        detail_scroll=offset,
        visible_fragments=lambda: [("", text)],
    )
    view = _StreamView(host)
    control = FormattedTextControl(
        view.visible_fragments,
        focusable=True,
        get_cursor_position=view.cursor_position,
    )
    window = Window(control, wrap_lines=True)
    content = control.create_content(width=80, height=12)
    # This is the installed toolkit's failing paint path from the measured
    # 10 MiB journey, not a mocked exception handler or a shorter scroll.
    window._scroll_when_linewrapping(content, width=80, height=12)
    assert 0 <= content.cursor_position.y < content.line_count
    assert 0 <= host.detail_scroll < content.line_count


@pytest_asyncio.fixture
async def terminal(monkeypatch):
    monkeypatch.setenv("TERM", "xterm-256color")
    async with mounted_terminal() as mounted:
        yield mounted


@asynccontextmanager
async def details(host, kind, text):
    reader = None
    if kind == "transcript":
        host.add_output(Text(text), text=text)
        await host.flush()
        host.toggle_details()
    else:

        async def read():
            async with host.input_port.session("questionnaire") as lease:
                return await lease.read("Pending owned response", context=text)

        reader = asyncio.create_task(read())
        await until(lambda: host.state.interaction is not None)
        host.response_buffer.set_document(Document("unsubmitted response", cursor_position=4))
        host.toggle_details()
    try:
        yield reader
    finally:
        if host.interaction_details_open or host.state.details_open:
            host.toggle_details()
        if reader is not None:
            host.request_cancel()
            with suppress(EOFError, asyncio.CancelledError):
                await reader


def content_lines(count=100):
    return "\n".join(f"row {index:03} · details source" for index in range(count))


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["interaction"])
async def test_detail_edge_clamps_storage_and_reverse_scroll_is_immediate(terminal, kind):
    _prompt, host, _queue, _pipe, _output = terminal
    draft = Document("keep this draft 中", cursor_position=5)
    host.buffer.set_document(draft)
    async with details(host, kind, content_lines()):
        visible_height = 12
        host.scroll_position(visible_height)
        maximum = max(0, host.stream_view.line_count() - visible_height)
        for _ in range(80):
            host.scroll_details(10)
        assert host.detail_scroll == maximum
        assert host.scroll_position(visible_height) == maximum
        assert 0 <= host.stream_view.cursor_position().y < host.stream_view.line_count()
        host.scroll_details(-10)
        assert host.detail_scroll == maximum - 10
        assert host.scroll_position(visible_height) == maximum - 10
        for _ in range(80):
            host.scroll_details(-10)
        assert host.detail_scroll == 0
        host.scroll_details(10)
        assert host.detail_scroll == 10
        assert host.buffer.document == draft
        if kind == "interaction":
            assert host.response_buffer.document == Document("unsubmitted response", 4)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["interaction"])
async def test_detail_shrink_normalizes_before_applying_reverse_scroll(terminal, kind, monkeypatch):
    _prompt, host, _queue, _pipe, _output = terminal
    draft = Document("retained composer", cursor_position=3)
    host.buffer.set_document(draft)
    async with details(host, kind, content_lines(200)):
        host.scroll_position(10)
        host.scroll_details(10_000)
        monkeypatch.setattr(host, "visible_fragments", lambda: [("", content_lines(40))])
        # Reverse without first painting. An obsolete large offset must not
        # eat this keypress while it is being clamped to the shortened source.
        host.scroll_details(-10)
        assert host.detail_scroll == 20
        assert host.scroll_position(10) == 20
        assert host.stream_view.cursor_position().y == 20
        monkeypatch.setattr(host, "visible_fragments", lambda: [])
        assert host.stream_view.cursor_position().y == 0
        assert host.detail_scroll == 0
        assert host.scroll_position(10) == 0
        host.scroll_details(10_000)
        assert host.detail_scroll == 0
        assert host.buffer.document == draft


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["interaction"])
async def test_real_page_keys_width_changes_and_shrink_keep_the_editor_usable(
    terminal, kind, monkeypatch
):
    _prompt, host, _queue, pipe, output = terminal
    draft = Document("owned draft 中 with cursor", cursor_position=8)
    host.buffer.set_document(draft)
    async with details(host, kind, content_lines(100)):
        initial = host.app.render_counter
        host.invalidate()
        await until(lambda: host.app.render_counter > initial)
        window = next(
            window
            for window in host.app.layout.find_all_windows()
            if window.content is host.stream_control
        )
        assert window.render_info is not None
        maximum = max(0, host.stream_view.line_count() - window.render_info.window_height)
        # Preserve the acceptance journey's eighty PageDown events.
        pipe.send_text("\x1b[6~" * 80)
        await until(lambda: host.detail_scroll == maximum)
        await asyncio.sleep(0.06)
        assert host.detail_scroll == maximum
        pipe.send_text("\x1b[5~")
        # Preserve the existing eight-row PageUp binding; the direct delta
        # tests above deliberately use ten to exercise the clamping API.
        await until(lambda: host.detail_scroll == maximum - 8)
        pipe.send_text("\x1b[6~" * 80)
        await until(lambda: host.detail_scroll == maximum)

        for width in (40, 120, 60):
            output.size = Size(rows=32, columns=width)
            initial = host.app.render_counter
            host.invalidate()
            await until(lambda: host.app.render_counter > initial)
            assert 0 <= host.stream_view.cursor_position().y < host.stream_view.line_count()
            assert host.detail_scroll == host.scroll_position(window.render_info.window_height)

        monkeypatch.setattr(host, "visible_fragments", lambda: [("", "shortened content")])
        initial = host.app.render_counter
        host.invalidate()
        await until(lambda: host.app.render_counter > initial)
        assert host.detail_scroll == 0
        assert host.stream_view.cursor_position().y == 0
        pipe.send_text("\x1b[6~" * 80 + "\x1b[5~" * 80)
        await asyncio.sleep(0.06)
        assert host.detail_scroll == 0
        assert host.app.is_running and host._failure is None
        assert "Press ENTER to continue" not in "".join(output.writes)
        assert host.buffer.document == draft
        if kind == "interaction":
            assert host.response_buffer.document == Document("unsubmitted response", 4)


# -- transcript pager (§11.3 WP8): same journeys, pager-owned position --------


def _pager_block(text):
    from koder_agent.ui.transcript import TranscriptBlock

    return [TranscriptBlock("shrunk", text, lambda _width: [("", text)])]


@pytest.mark.asyncio
async def test_transcript_edge_clamps_and_reverse_scroll_is_immediate(terminal):
    _prompt, host, _queue, _pipe, _output = terminal
    draft = Document("keep this draft 中", cursor_position=5)
    host.buffer.set_document(draft)
    async with details(host, "transcript", content_lines()):
        host.visible_fragments()
        pager = host.pager
        maximum = pager.max_top
        assert maximum > 20
        for _ in range(80):
            host.scroll_details(10)
        assert pager.top == maximum
        assert host.stream_view.cursor_position().y == 0
        assert host.scroll_position(12) == 0
        host.scroll_details(-10)
        assert pager.top == maximum - 10
        for _ in range(80):
            host.scroll_details(-10)
        assert pager.top == 0
        host.scroll_details(10)
        assert pager.top == 10
        assert host.buffer.document == draft


@pytest.mark.asyncio
async def test_transcript_shrink_normalizes_before_applying_reverse_scroll(terminal, monkeypatch):
    _prompt, host, _queue, _pipe, _output = terminal
    draft = Document("retained composer", cursor_position=3)
    host.buffer.set_document(draft)
    async with details(host, "transcript", content_lines(200)):
        host.visible_fragments()
        host.scroll_details(10_000)
        monkeypatch.setattr(host, "_transcript_blocks", lambda: _pager_block(content_lines(60)))
        # Reverse without first painting. An obsolete large offset must not
        # eat this keypress while it is being clamped to the shortened source.
        host.scroll_details(-10)
        assert host.pager.top == host.pager.max_top - 10
        assert host.stream_view.cursor_position().y == 0
        monkeypatch.setattr(host, "_transcript_blocks", lambda: [])
        host.visible_fragments()
        assert host.pager.top == 0
        host.scroll_details(10_000)
        assert host.pager.top == 0
        assert "Nothing to show yet" in fragments_text(host.visible_fragments())
        assert host.buffer.document == draft


@pytest.mark.asyncio
async def test_transcript_page_keys_width_changes_and_shrink_keep_the_editor_usable(
    terminal, monkeypatch
):
    _prompt, host, _queue, pipe, output = terminal
    draft = Document("owned draft 中 with cursor", cursor_position=8)
    host.buffer.set_document(draft)
    async with details(host, "transcript", content_lines(100)):
        initial = host.app.render_counter
        host.invalidate()
        await until(lambda: host.app.render_counter > initial)
        pager = host.pager
        # Preserve the acceptance journey's eighty PageDown events.
        pipe.send_text("\x1b[6~" * 80)
        await until(lambda: pager.top == pager.max_top)
        await asyncio.sleep(0.06)
        assert pager.top == pager.max_top
        pipe.send_text("\x1b[5~")
        await until(lambda: pager.top == pager.max_top - (pager.body_height - 1))
        pipe.send_text("\x1b[6~" * 80)
        await until(lambda: pager.top == pager.max_top)

        window = next(
            window
            for window in host.app.layout.find_all_windows()
            if window.content is host.stream_control
        )
        for width in (40, 120, 60):
            output.size = Size(rows=32, columns=width)
            initial = host.app.render_counter
            host.invalidate()
            await until(lambda: host.app.render_counter > initial)
            assert host.stream_view.cursor_position().y == 0
            assert window.render_info.window_height == host.stream_view.line_count()
            assert 0 <= pager.top <= pager.max_top

        monkeypatch.setattr(host, "_transcript_blocks", lambda: _pager_block("shortened content"))
        initial = host.app.render_counter
        host.invalidate()
        await until(lambda: host.app.render_counter > initial)
        assert pager.top == 0
        pipe.send_text("\x1b[6~" * 80 + "\x1b[5~" * 80)
        await asyncio.sleep(0.06)
        assert pager.top == 0
        assert host.app.is_running and host._failure is None
        assert "Press ENTER to continue" not in "".join(output.writes)
        assert host.buffer.document == draft

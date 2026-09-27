"""Vim mode across turns on the persistent next composer."""

import asyncio

import pytest
import pytest_asyncio
from prompt_toolkit.document import Document
from prompt_toolkit.enums import EditingMode
from prompt_toolkit.key_binding.vi_state import InputMode as ViInputMode

from koder_agent.core.working_indicator import working_indicator
from tests.ui.test_host import capture_stream, mounted_terminal, until


@pytest_asyncio.fixture
async def terminal(monkeypatch):
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.delenv("NO_COLOR", raising=False)
    async with mounted_terminal() as mounted:
        prompt, host, queue, pipe, output = mounted
        host.app.editing_mode = EditingMode.VI
        host.app.vi_state.input_mode = ViInputMode.INSERT
        yield mounted


def _searching(host) -> bool:
    return host.app.layout.is_searching


@pytest.mark.asyncio
async def test_escape_then_ctrl_c_during_a_turn_leaves_slash_for_commands(terminal):
    # Esc in vim insert mode switches to NORMAL (editing first, §3.3); Ctrl+C
    # then interrupts. The next "/" must open the slash menu, not vim search.
    prompt, host, queue, pipe, _output = terminal
    async with capture_stream(prompt, queue) as stream:
        stream.set_cancel_callback(lambda: None)
        pipe.send_text("\x1b")
        await until(lambda: host.app.vi_state.input_mode is ViInputMode.NAVIGATION)
        pipe.send_text("\x03")
        await until(lambda: host.state.mode.value != "running")
    waiting = asyncio.create_task(prompt.get_input())
    try:
        await until(lambda: host._input_waiter is not None)
        assert host.app.vi_state.input_mode is ViInputMode.INSERT
        pipe.send_text("/")
        await until(lambda: host.buffer.text == "/")
        assert not _searching(host)
    finally:
        waiting.cancel()


@pytest.mark.asyncio
async def test_turn_end_keeps_normal_mode_while_editing_a_draft(terminal):
    prompt, host, queue, _pipe, _output = terminal
    host.buffer.set_document(Document("half-edited draft", cursor_position=4))
    async with capture_stream(prompt, queue):
        host.app.vi_state.input_mode = ViInputMode.NAVIGATION
    # The user is mid-edit in NORMAL mode; a finishing turn must not flip it.
    assert host.app.vi_state.input_mode is ViInputMode.NAVIGATION
    assert host.buffer.text == "half-edited draft"


@pytest.mark.asyncio
async def test_ctrl_c_clearing_a_draft_returns_to_insert_mode(terminal):
    _prompt, host, _queue, pipe, _output = terminal
    host.buffer.set_document(Document("some draft", cursor_position=10))
    host.app.vi_state.input_mode = ViInputMode.NAVIGATION
    pipe.send_text("\x03")
    await until(lambda: host.buffer.text == "")
    assert host.app.vi_state.input_mode is ViInputMode.INSERT


def test_spinner_hint_can_name_the_vim_escape_sequence():
    working_indicator.begin()
    try:
        _head, detail = working_indicator.status_parts(esc_label="esc esc to interrupt")
        assert detail.endswith("esc esc to interrupt)")
        _head, detail = working_indicator.status_parts()
        assert detail.endswith("· esc to interrupt)")
    finally:
        working_indicator.finish()

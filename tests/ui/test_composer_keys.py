"""Next composer keys on a real mounted Application (§11.4; D3, D7, P2-16/17/18)."""

from __future__ import annotations

import asyncio
from contextlib import suppress

import pytest
import pytest_asyncio
from prompt_toolkit.completion import WordCompleter
from prompt_toolkit.document import Document
from prompt_toolkit.layout.containers import Window

from koder_agent.core import interactive
from koder_agent.ui.copy import PRESS_CTRL_C_AGAIN
from koder_agent.ui.theme import ptk_style

from .test_host import capture_stream, mounted_terminal, until

UP = "\x1b[A"
DOWN = "\x1b[B"
LEFT = "\x1b[D"
CTRL_C = "\x03"
CTRL_D = "\x04"
CTRL_R = "\x12"
ESC = "\x1b"
BACKSPACE = "\x7f"


@pytest_asyncio.fixture
async def terminal(monkeypatch):
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.delenv("NO_COLOR", raising=False)
    async with mounted_terminal() as mounted:
        prompt, host, *_rest = mounted
        host.app.ttimeoutlen = 0.01
        host.app.timeoutlen = 0.01
        yield mounted


async def settle():
    # One paint cycle: key batches, history reload and redraw run in order.
    await asyncio.sleep(0.08)


async def submit(prompt, host, pipe, text):
    """Submit ``text`` like a user and let the runtime consume it."""
    pipe.send_text(text + "\r")
    assert await asyncio.wait_for(prompt.get_input(), 2) == text
    # A new consumer returns the composer to idle, as the session loop does.
    waiter = asyncio.create_task(prompt.get_input())
    await until(lambda: host._input_waiter is not None)
    return waiter


async def drop(task):
    task.cancel()
    with suppress(asyncio.CancelledError, EOFError):
        await task


# ---------------------------------------------------------------------------
# History recall (D3)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_up_on_empty_draft_recalls_history_and_down_returns(terminal):
    prompt, host, _queue, pipe, _output = terminal
    first = await submit(prompt, host, pipe, "hello one")
    await drop(first)
    second = await submit(prompt, host, pipe, "hello two")
    try:
        await settle()
        pipe.send_text(UP)
        await until(lambda: host.buffer.text == "hello two")
        assert host.buffer.cursor_position == len("hello two")
        pipe.send_text(UP)
        await until(lambda: host.buffer.text == "hello one")
        pipe.send_text(DOWN)
        await until(lambda: host.buffer.text == "hello two")
        pipe.send_text(DOWN)
        await until(lambda: host.buffer.text == "")
    finally:
        await drop(second)


@pytest.mark.asyncio
async def test_up_with_typed_text_moves_in_line_instead_of_recalling(terminal):
    prompt, host, _queue, pipe, _output = terminal
    waiter = await submit(prompt, host, pipe, "earlier prompt")
    try:
        await settle()
        pipe.send_text("typed draft")
        await until(lambda: host.buffer.text == "typed draft")
        pipe.send_text(UP)
        await settle()
        assert host.buffer.text == "typed draft"
        # Editing a recalled entry also stops history browsing.
        host.buffer.set_document(Document(""))
        pipe.send_text(UP)
        await until(lambda: host.buffer.text == "earlier prompt")
        pipe.send_text("!")
        await until(lambda: host.buffer.text == "earlier prompt!")
        pipe.send_text(UP)
        await settle()
        assert host.buffer.text == "earlier prompt!"
    finally:
        await drop(waiter)


@pytest.mark.asyncio
async def test_multiline_recall_moves_through_lines_before_older_history(terminal):
    prompt, host, _queue, pipe, _output = terminal
    first = await submit(prompt, host, pipe, "older")
    await drop(first)
    pipe.send_text("top line\nbottom line")  # \n arrives as Ctrl+J: newline
    await until(lambda: host.buffer.text == "top line\nbottom line")
    pipe.send_text("\r")
    assert await asyncio.wait_for(prompt.get_input(), 2) == "top line\nbottom line"
    waiter = asyncio.create_task(prompt.get_input())
    try:
        await until(lambda: host._input_waiter is not None)
        await settle()
        pipe.send_text(UP)
        await until(lambda: host.buffer.text == "top line\nbottom line")
        assert host.buffer.document.cursor_position_row == 1
        pipe.send_text(UP)  # cursor to the first line, same entry
        await until(lambda: host.buffer.document.cursor_position_row == 0)
        assert host.buffer.text == "top line\nbottom line"
        pipe.send_text(UP)
        await until(lambda: host.buffer.text == "older")
    finally:
        await drop(waiter)


@pytest.mark.asyncio
async def test_history_recall_works_while_a_turn_is_running(terminal):
    prompt, host, queue, pipe, _output = terminal
    waiter = await submit(prompt, host, pipe, "run tests")
    try:
        async with capture_stream(prompt, queue) as stream:
            stream.set_cancel_callback(lambda: None)
            await settle()
            pipe.send_text(UP)
            await until(lambda: host.buffer.text == "run tests")
    finally:
        await drop(waiter)


def _slash_menu(prompt, text):
    from prompt_toolkit.completion import CompleteEvent
    from prompt_toolkit.formatted_text import to_plain_text

    completer = prompt.slash_completer
    return [
        (item.text, to_plain_text(item.display_meta))
        for item in completer.get_completions(Document(text, len(text)), CompleteEvent())
    ]


@pytest.mark.asyncio
async def test_slash_menu_says_commands_wait_for_the_running_turn(terminal):
    prompt, host, queue, pipe, _output = terminal
    idle = _slash_menu(prompt, "/")
    assert idle == [("version", "Show version"), ("help", "Show help")]
    waiter = await submit(prompt, host, pipe, "run tests")
    try:
        async with capture_stream(prompt, queue) as stream:
            stream.set_cancel_callback(lambda: None)
            await settle()
            running = _slash_menu(prompt, "/he")
            assert running == [("help", "runs after this turn · Show help")]
        assert _slash_menu(prompt, "/he") == [("help", "Show help")]
    finally:
        await drop(waiter)


# ---------------------------------------------------------------------------
# Ctrl+R reverse search (D3)
# ---------------------------------------------------------------------------


def _rendered_input_text(host) -> str:
    """What the composer previews while searching (BufferControl preview)."""
    from prompt_toolkit.search import SearchState

    control = host.input_control
    assert control.preview_search()
    query = control.search_buffer_control.buffer.text
    if not query:
        return host.buffer.text
    state = SearchState(text=query, direction=control.search_state.direction)
    return host.buffer.document_for_search(state).text


@pytest.mark.asyncio
async def test_ctrl_r_previews_match_and_enter_accepts_without_submitting(terminal):
    prompt, host, _queue, pipe, _output = terminal
    first = await submit(prompt, host, pipe, "alpha one")
    await drop(first)
    waiter = await submit(prompt, host, pipe, "beta two")
    try:
        await settle()
        pipe.send_text(CTRL_R)
        await until(lambda: host.app.layout.is_searching)
        pipe.send_text("alp")
        await until(lambda: "alpha one" in _rendered_input_text(host))
        pipe.send_text("\r")
        await until(lambda: not host.app.layout.is_searching)
        assert host.buffer.text == "alpha one"
        assert host.buffer.cursor_position == len("alpha one")
        assert host._pending_submission is None
        assert not waiter.done()
    finally:
        await drop(waiter)


@pytest.mark.asyncio
async def test_ctrl_r_escape_restores_the_original_draft(terminal):
    prompt, host, _queue, pipe, _output = terminal
    waiter = await submit(prompt, host, pipe, "alpha one")
    try:
        await settle()
        pipe.send_text("my draft")
        await until(lambda: host.buffer.text == "my draft")
        pipe.send_text(CTRL_R)
        await until(lambda: host.app.layout.is_searching)
        pipe.send_text("alp")
        await until(lambda: "alpha one" in _rendered_input_text(host))
        pipe.send_text(ESC)
        await until(lambda: not host.app.layout.is_searching)
        assert host.buffer.text == "my draft"
    finally:
        await drop(waiter)


# ---------------------------------------------------------------------------
# Ctrl+C ladder and Ctrl+D (D7)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ctrl_c_clears_a_draft_into_history_without_exiting(terminal):
    prompt, host, _queue, pipe, _output = terminal
    pipe.send_text("some draft text")
    await until(lambda: host.buffer.text == "some draft text")
    pipe.send_text(CTRL_C)
    await until(lambda: host.buffer.text == "")
    assert not host.exit_requested
    assert host.accepting
    assert list(prompt.history.get_strings())[-1] == "some draft text"
    await settle()
    pipe.send_text(UP)
    await until(lambda: host.buffer.text == "some draft text")


@pytest.mark.asyncio
async def test_ctrl_c_on_empty_draft_asks_again_then_exits(terminal):
    _prompt, host, _queue, pipe, _output = terminal
    pipe.send_text(CTRL_C)
    await until(lambda: host.notice == PRESS_CTRL_C_AGAIN)
    assert not host.exit_requested
    pipe.send_text(CTRL_C)
    await until(lambda: host.exit_requested)


@pytest.mark.asyncio
async def test_ctrl_c_exit_window_expires(terminal, monkeypatch):
    monkeypatch.setattr(interactive, "EXIT_CONFIRM_SECONDS", 0.05)
    _prompt, host, _queue, pipe, _output = terminal
    pipe.send_text(CTRL_C)
    await until(lambda: host.notice == PRESS_CTRL_C_AGAIN)
    await until(lambda: host.notice == "")
    pipe.send_text(CTRL_C)
    await until(lambda: host.notice == PRESS_CTRL_C_AGAIN)
    assert not host.exit_requested


@pytest.mark.asyncio
async def test_ctrl_c_closes_completion_menu_first(terminal):
    _prompt, host, _queue, pipe, _output = terminal
    host.buffer.completer = WordCompleter(["sample_completion"])
    host.buffer.set_document(Document("sample"))
    host.buffer.start_completion()
    await until(lambda: host.buffer.complete_state is not None)
    pipe.send_text(CTRL_C)
    await until(lambda: host.buffer.complete_state is None)
    assert host.buffer.text == "sample"
    assert not host.exit_requested


@pytest.mark.asyncio
async def test_ctrl_c_interrupts_a_running_turn_and_keeps_the_draft(terminal):
    prompt, host, queue, pipe, _output = terminal
    cancelled = []
    async with capture_stream(prompt, queue) as stream:
        stream.set_cancel_callback(lambda: cancelled.append(True))
        pipe.send_text("draft while running")
        await until(lambda: host.buffer.text == "draft while running")
        pipe.send_text(CTRL_C)
        await until(lambda: cancelled == [True])
        assert host.buffer.text == "draft while running"
        assert not host.exit_requested


@pytest.mark.asyncio
async def test_ctrl_d_exits_only_on_an_empty_draft(terminal):
    _prompt, host, _queue, pipe, _output = terminal
    pipe.send_text("abc" + LEFT + LEFT)
    await until(lambda: host.buffer.cursor_position == 1)
    pipe.send_text(CTRL_D)
    await until(lambda: host.buffer.text == "ac")
    assert not host.exit_requested
    host.buffer.set_document(Document(""))
    pipe.send_text(CTRL_D)
    await until(lambda: host.exit_requested)


# ---------------------------------------------------------------------------
# Paste folding (P2-16)
# ---------------------------------------------------------------------------


def _paste(pipe, text):
    pipe.send_text("\x1b[200~" + text + "\x1b[201~")


@pytest.mark.asyncio
async def test_large_paste_folds_into_one_token_and_submits_exact_text(terminal):
    prompt, host, queue, pipe, _output = terminal
    body = "\n".join(f"pasted line {i} 中文 👩‍💻" for i in range(60))
    pipe.send_text("see ")
    _paste(pipe, body)
    await until(lambda: host.buffer.text == "see [Pasted text #1 +60 lines]")
    assert host._pending_submission is None
    assert not queue.has_pending()
    pipe.send_text(" thanks\r")
    assert await asyncio.wait_for(prompt.get_input(), 2) == f"see {body} thanks"
    assert host.buffer.text == ""
    # History keeps the full text, never the placeholder.
    assert list(prompt.history.get_strings())[-1] == f"see {body} thanks"


@pytest.mark.asyncio
async def test_small_paste_is_inserted_verbatim(terminal):
    _prompt, host, _queue, pipe, _output = terminal
    _paste(pipe, "one\r\ntwo")
    await until(lambda: host.buffer.text == "one\ntwo")


@pytest.mark.asyncio
async def test_backspace_and_ctrl_d_delete_a_paste_token_as_a_unit(terminal):
    _prompt, host, _queue, pipe, _output = terminal
    _paste(pipe, "x" * 900)
    await until(lambda: host.buffer.text == "[Pasted text #1 +1 line]")
    pipe.send_text(BACKSPACE)
    await until(lambda: host.buffer.text == "")
    pipe.send_text("a")
    _paste(pipe, "y" * 900)
    pipe.send_text("b")
    await until(lambda: host.buffer.text == "a[Pasted text #2 +1 line]b")
    host.buffer.cursor_position = 1
    pipe.send_text(CTRL_D)
    await until(lambda: host.buffer.text == "ab")


@pytest.mark.asyncio
async def test_custom_submit_key_sends_the_expanded_paste(monkeypatch, _isolated_user_home):
    import json

    koder_dir = _isolated_user_home / ".koder"
    koder_dir.mkdir(parents=True, exist_ok=True)
    (koder_dir / "keybindings.json").write_text(json.dumps({"submit": "c-s"}))
    monkeypatch.setenv("TERM", "xterm-256color")
    async with mounted_terminal() as (prompt, host, queue, pipe, _output):
        host.app.ttimeoutlen = 0.01
        host.app.timeoutlen = 0.01
        body = "\n".join(f"custom key line {i}" for i in range(40))
        pipe.send_text("see ")
        _paste(pipe, body)
        await until(lambda: host.buffer.text == "see [Pasted text #1 +40 lines]")
        pipe.send_text("\x13")  # Ctrl+S, the user's submit key
        assert await asyncio.wait_for(prompt.get_input(), 2) == f"see {body}"
        assert host.buffer.text == ""
        assert list(prompt.history.get_strings())[-1] == f"see {body}"
        assert not queue.has_pending()


@pytest.mark.asyncio
async def test_ctrl_c_saves_the_expanded_paste_to_history(terminal):
    prompt, host, _queue, pipe, _output = terminal
    body = "z" * 1000
    _paste(pipe, body)
    await until(lambda: host.buffer.text.startswith("[Pasted text"))
    pipe.send_text(CTRL_C)
    await until(lambda: host.buffer.text == "")
    assert list(prompt.history.get_strings())[-1] == body


# ---------------------------------------------------------------------------
# Continuation indent (P2-17), `?` overlay, `!` mode (P2-18)
# ---------------------------------------------------------------------------


def _input_window(host) -> Window:
    return next(
        window
        for window in host.app.layout.find_all_windows()
        if window.content is host.input_control
    )


@pytest.mark.asyncio
async def test_continuation_lines_are_indented_to_the_prompt_width(terminal):
    _prompt, host, _queue, _pipe, _output = terminal
    window = _input_window(host)
    prefix = window.get_line_prefix

    def text(fragments):
        return "".join(part for _style, part, *_ in fragments)

    assert text(prefix(0, 0)) == ""
    assert text(prefix(1, 0)) == "  "
    assert text(prefix(0, 1)) == "  "
    assert text(prefix(3, 2)) == "  "


def test_wrapped_line_metrics_account_for_the_continuation_indent():
    from prompt_toolkit.layout.controls import UIContent

    content = UIContent(get_line=lambda i: [("", "› " + "x" * 8) if i == 0 else ("", "y" * 8)])
    metrics = interactive._InputWindow._wrapped_line_metrics
    # First logical line: prompt + 8 chars in width 10 → one row.
    assert metrics(content, 10, 0, continuation_width=2) == (None, 1)
    # Later lines start after the 2-column indent: 2 + 8 fits in 10.
    assert metrics(content, 10, 1, continuation_width=2) == (None, 1)
    assert metrics(content, 9, 1, continuation_width=2) == (None, 2)
    assert metrics(content, 9, 1, 7, continuation_width=2) == (1, 2)


@pytest.mark.asyncio
async def test_question_mark_on_empty_draft_opens_shortcuts_closed_by_any_key(terminal):
    prompt, host, _queue, pipe, _output = terminal
    pipe.send_text("?")
    await until(lambda: prompt.shortcuts_open)
    assert host.buffer.text == ""
    pipe.send_text("x")
    await until(lambda: not prompt.shortcuts_open)
    assert host.buffer.text == ""  # the closing key is consumed
    for closing_key in (" ", ESC, UP, "q"):
        pipe.send_text("?")
        await until(lambda: prompt.shortcuts_open)
        pipe.send_text(closing_key)
        await until(lambda: not prompt.shortcuts_open)
        await settle()
        assert host.buffer.text == ""
    pipe.send_text("?")
    await until(lambda: prompt.shortcuts_open)
    pipe.send_text(CTRL_C)
    await until(lambda: not prompt.shortcuts_open)
    assert not host.exit_requested
    assert host.notice != PRESS_CTRL_C_AGAIN


@pytest.mark.asyncio
async def test_question_mark_with_text_is_just_a_character(terminal):
    prompt, host, _queue, pipe, _output = terminal
    pipe.send_text("why?")
    await until(lambda: host.buffer.text == "why?")
    assert not prompt.shortcuts_open


def test_shell_mode_prompt_is_colored_only_for_bang_drafts():
    plain = interactive.composer_prompt_fragments("hello")
    shell = interactive.composer_prompt_fragments("!ls")
    assert "".join(text for _style, text in plain) == "› "
    assert "".join(text for _style, text in shell) == "› "
    assert ptk_style("warning") in shell[0][0]
    assert plain[0][0] == ""


@pytest.mark.asyncio
async def test_bang_completion_offers_history_not_shell_keywords(terminal):
    prompt, host, _queue, pipe, _output = terminal
    waiter = await submit(prompt, host, pipe, "!git status")
    try:
        from prompt_toolkit.completion import CompleteEvent

        doc = Document("!", cursor_position=1)
        texts = [c.text for c in prompt.completer.get_completions(doc, CompleteEvent())]
        assert "git status" in texts
        assert not {"if", "then", "fi", "case"} & set(texts)
    finally:
        await drop(waiter)


# ---------------------------------------------------------------------------
# Vim: Esc inside an interaction acts immediately (D10)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_vim_escape_cancels_an_approval_with_one_press(terminal):
    prompt, host, queue, pipe, _output = terminal
    prompt.set_vim_mode(True)
    async with capture_stream(prompt, queue):
        approval = asyncio.create_task(queue.approval_broker.request("Allow command?"))
        try:
            await until(lambda: host.state.interaction is not None)
            pipe.send_text(ESC)
            await until(lambda: host.state.interaction is None)
            assert await asyncio.wait_for(approval, 2) == ""
        finally:
            await drop(approval)


@pytest.mark.asyncio
async def test_vim_navigation_keys_also_close_the_overlay(terminal):
    prompt, _host, _queue, pipe, _output = terminal
    prompt.set_vim_mode(True)
    pipe.send_text(ESC)  # insert → navigation
    await settle()
    pipe.send_text("?")
    await until(lambda: prompt.shortcuts_open)
    pipe.send_text("j")
    await until(lambda: not prompt.shortcuts_open)


@pytest.mark.asyncio
async def test_overlay_renders_the_three_groups(terminal):
    prompt, _host, _queue, pipe, output = terminal
    pipe.send_text("?")
    await until(lambda: prompt.shortcuts_open)
    await settle()
    painted = "".join(str(chunk) for chunk in output.writes)
    for group in ("Compose", "Session", "Details"):
        assert group in painted

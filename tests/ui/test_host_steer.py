"""§13.1 steer and interrupt-and-send on the mounted next host (decision D1).

Enter while a turn runs queues a steer message: it rides on the next tool
result, or is sent when the turn ends. With steer messages pending, Esc
interrupts the turn AND sends them as the next turn, exactly once and only
after the cancel settled. Ctrl+C interrupts and keeps them. Failures keep
them. With nothing pending both keys are plain interrupts.
"""

import asyncio

import pytest
import pytest_asyncio
from agents import FunctionTool
from prompt_toolkit.document import Document
from prompt_toolkit.enums import EditingMode
from prompt_toolkit.key_binding.vi_state import InputMode as ViInputMode

from koder_agent.core.queued_input import QueuePhase, wrap_function_tool_for_queued_input
from koder_agent.ui.contracts import InputMode, SectionKind, SectionPhase
from koder_agent.ui.host import TerminalOperationCancelledError
from tests.ui.test_host import capture_stream, mounted_terminal, until
from tests.ui.test_host_queue import (
    HELD_SUFFIX,
    RUNNING_HEADER,
    assert_no_input,
    next_input,
    section_texts,
    semantic_turn,
)

STEER_FOOTER = "esc interrupt and send · alt+↑ edit"


@pytest_asyncio.fixture
async def terminal(monkeypatch):
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.delenv("NO_COLOR", raising=False)
    async with mounted_terminal() as mounted:
        yield mounted


def submitted(queue, text):
    return [
        event
        for event in queue.recent_events
        if event.text == text and event.phase is QueuePhase.SUBMITTED
    ]


def boundary_tool(queue):
    async def invoke(_ctx, _input):
        return "tool output"

    tool = FunctionTool(
        name="boundary",
        description="fixture",
        params_json_schema={"type": "object", "properties": {}},
        on_invoke_tool=invoke,
    )
    return wrap_function_tool_for_queued_input(tool, queue)


async def settle_idle(prompt, host):
    host.state.set_mode(InputMode.IDLE)
    await assert_no_input(prompt, host)


# -- copy (§13.1 target 1, 3) ----------------------------------------------------


@pytest.mark.asyncio
async def test_running_preview_is_named_steer_and_names_the_esc_action(terminal):
    prompt, host, queue, _pipe, _output = terminal
    async with capture_stream(prompt, queue) as stream:
        queue.enqueue("first steer")
        queue.enqueue("second steer")
        assert host.queue_view.visible_lines() == [
            f"Steer (2) · {RUNNING_HEADER}",
            "↳ first steer",
            "↳ second steer",
            STEER_FOOTER,
        ]
        assert host.interrupt_hint() == "esc to interrupt and send"
        stream.set_cancel_callback(lambda: None)
        assert host.request_cancel()
        # Cancelling: Esc no longer promises a send.
        assert STEER_FOOTER not in host.queue_view.visible_lines()
        assert host.interrupt_hint() == "esc to interrupt"
    # Kept after Ctrl+C-style cancel: the held copy is unchanged (§3.3 c).
    assert host.queue_view.visible_lines()[0] == f"Queued (2) · {HELD_SUFFIX}"


@pytest.mark.asyncio
async def test_interrupt_hint_is_plain_without_pending_steer_and_names_vim_double_escape(
    terminal,
):
    prompt, host, queue, _pipe, _output = terminal
    async with capture_stream(prompt, queue):
        assert host.interrupt_hint() == "esc to interrupt"
        host.app.editing_mode = EditingMode.VI
        host.app.vi_state.input_mode = ViInputMode.INSERT
        assert host.interrupt_hint() == "esc esc to interrupt"
        queue.enqueue("steer")
        assert host.interrupt_hint() == "esc esc to interrupt and send"
        assert host.queue_view.visible_lines()[-1] == "esc esc interrupt and send · alt+↑ edit"
        host.app.vi_state.input_mode = ViInputMode.NAVIGATION
        assert host.interrupt_hint() == "esc to interrupt and send"
        host.app.editing_mode = EditingMode.EMACS


@pytest.mark.asyncio
async def test_only_held_items_while_running_keep_the_queued_header(terminal):
    prompt, host, queue, _pipe, _output = terminal
    async with capture_stream(prompt, queue) as stream:
        queue.enqueue("kept")
        stream.set_cancel_callback(lambda: None)
        host.request_cancel()
    async with capture_stream(prompt, queue):
        assert host.queue_view.visible_lines()[0] == (
            "Queued (1) · kept until you press enter · alt+↑ edit"
        )
        # Held items are not steer: Esc stays a plain interrupt.
        assert host.interrupt_hint() == "esc to interrupt"


# -- D1: Esc = interrupt and send ------------------------------------------------


@pytest.mark.asyncio
async def test_esc_with_pending_steer_sends_it_once_after_the_cancel_settles(terminal):
    prompt, host, queue, _pipe, _output = terminal
    async with capture_stream(prompt, queue) as stream:
        semantic_turn(stream)
        queue.enqueue("steer one")
        queue.enqueue("steer two")
        cancelled = []
        stream.set_cancel_callback(lambda: cancelled.append(True))
        assert host.request_cancel(send_steer=True)
        assert cancelled == [True]
        # Not sent while the cancelled turn is still settling.
        await asyncio.sleep(0.02)
        assert host._pending_submission is None
        assert not host._followups
        assert [entry.text for entry in queue.entries] == ["steer one", "steer two"]
        stream.finish_sections(SectionPhase.CANCELLED)
    assert await next_input(prompt) == "steer one\n\nsteer two"
    users = section_texts(host, SectionKind.USER)
    assert users.count("steer one\n\nsteer two") == 1
    assert "■ Interrupted · tell Koder what to do differently" in section_texts(
        host, SectionKind.NOTICE
    )
    assert not queue.has_pending()
    assert len(submitted(queue, "steer one")) == 1
    await settle_idle(prompt, host)


@pytest.mark.asyncio
async def test_esc_send_keeps_command_items_typed_and_ordered(terminal):
    prompt, host, queue, _pipe, _output = terminal
    async with capture_stream(prompt, queue) as stream:
        for text in ("a", "b", "/status", "c"):
            queue.enqueue(text)
        stream.set_cancel_callback(lambda: None)
        host.request_cancel(send_steer=True)
    assert [await next_input(prompt) for _ in range(3)] == ["a\n\nb", "/status", "c"]


@pytest.mark.asyncio
async def test_esc_with_nothing_pending_is_a_plain_interrupt(terminal):
    prompt, host, queue, _pipe, _output = terminal
    async with capture_stream(prompt, queue) as stream:
        stream.set_cancel_callback(lambda: None)
        assert host.request_cancel(send_steer=True)
        # Typed while cancelling: the Esc did not choose to send it.
        queue.enqueue("typed after esc")
    assert [entry.text for entry in queue.entries] == ["typed after esc"]
    assert queue.has_held()
    await assert_no_input(prompt, host)


@pytest.mark.asyncio
async def test_esc_never_sends_items_held_by_an_earlier_interrupt(terminal):
    prompt, host, queue, _pipe, _output = terminal
    async with capture_stream(prompt, queue) as stream:
        queue.enqueue("stale held")
        stream.set_cancel_callback(lambda: None)
        host.request_cancel()
    async with capture_stream(prompt, queue) as stream:
        queue.enqueue("fresh steer")
        stream.set_cancel_callback(lambda: None)
        host.request_cancel(send_steer=True)
    assert await next_input(prompt) == "fresh steer"
    await settle_idle(prompt, host)
    assert [entry.text for entry in queue.entries] == ["stale held"]
    assert submitted(queue, "stale held") == []


# -- Ctrl+C keeps; failures keep ---------------------------------------------------


@pytest.mark.asyncio
async def test_ctrl_c_interrupts_and_keeps_pending_steer(terminal):
    prompt, host, queue, pipe, _output = terminal
    async with capture_stream(prompt, queue) as stream:
        queue.enqueue("keep me")
        stream.set_cancel_callback(lambda: None)
        pipe.send_text("\x03")
        await until(lambda: host.state.mode is InputMode.CANCELLING)
    assert [entry.text for entry in queue.entries] == ["keep me"]
    assert host.queue_view.visible_lines()[0] == f"Queued (1) · {HELD_SUFFIX}"
    await assert_no_input(prompt, host)
    assert submitted(queue, "keep me") == []


@pytest.mark.asyncio
async def test_ctrl_c_after_esc_downgrades_to_keep_and_esc_never_upgrades(terminal):
    prompt, host, queue, _pipe, _output = terminal
    async with capture_stream(prompt, queue) as stream:
        queue.enqueue("first")
        stream.set_cancel_callback(lambda: None)
        host.request_cancel(send_steer=True)
        host.request_cancel()  # Ctrl+C while cancelling
    assert [entry.text for entry in queue.entries] == ["first"]
    await assert_no_input(prompt, host)

    async with capture_stream(prompt, queue) as stream:
        queue.enqueue("second")
        stream.set_cancel_callback(lambda: None)
        host.request_cancel()  # Ctrl+C first
        host.request_cancel(send_steer=True)  # a later Esc cannot turn it into a send
    assert [entry.text for entry in queue.entries] == ["first", "second"]
    await assert_no_input(prompt, host)


@pytest.mark.asyncio
async def test_esc_then_provider_failure_keeps_the_steer(terminal):
    prompt, host, queue, _pipe, _output = terminal
    with pytest.raises(RuntimeError):
        async with capture_stream(prompt, queue) as stream:
            queue.enqueue("keep after failure")
            stream.set_cancel_callback(lambda: None)
            host.request_cancel(send_steer=True)
            raise RuntimeError("synthetic provider failure")
    assert [entry.text for entry in queue.entries] == ["keep after failure"]
    assert host.queue_view.visible_lines()[0] == f"Queued (1) · {HELD_SUFFIX}"
    await assert_no_input(prompt, host)


@pytest.mark.asyncio
async def test_esc_then_error_reported_as_text_keeps_the_steer(terminal):
    prompt, host, queue, _pipe, _output = terminal
    async with capture_stream(prompt, queue) as stream:
        queue.enqueue("keep after reported error")
        stream.set_cancel_callback(lambda: None)
        host.request_cancel(send_steer=True)
        stream.mark_failed()
        stream.outcome = SectionPhase.FAILED
    assert [entry.text for entry in queue.entries] == ["keep after reported error"]
    await assert_no_input(prompt, host)


@pytest.mark.asyncio
async def test_exit_while_steer_is_pending_never_sends(terminal):
    prompt, host, queue, _pipe, _output = terminal
    async with capture_stream(prompt, queue) as stream:
        queue.enqueue("unsent at exit")
        stream.set_cancel_callback(lambda: None)
        host.request_cancel(send_steer=True)
        host.accepting = False  # the UI is retiring before the cancel settles
    assert submitted(queue, "unsent at exit") == []
    assert [entry.text for entry in queue.entries] == ["unsent at exit"]


# -- races: exactly one delivery -----------------------------------------------------


@pytest.mark.asyncio
async def test_tool_boundary_before_esc_attaches_once_and_esc_sends_nothing(terminal):
    prompt, host, queue, _pipe, _output = terminal
    tool = boundary_tool(queue)
    async with capture_stream(prompt, queue) as stream:
        queue.enqueue("rides the tool result")
        output = await tool.on_invoke_tool(None, "{}")
        assert "rides the tool result" in output
        stream.set_cancel_callback(lambda: None)
        host.request_cancel(send_steer=True)
    await assert_no_input(prompt, host)
    assert submitted(queue, "rides the tool result") == []
    attached = [e for e in queue.recent_events if e.phase is QueuePhase.ATTACHED]
    assert [e.text for e in attached] == ["rides the tool result"]


@pytest.mark.asyncio
async def test_tool_boundary_after_esc_does_not_attach_and_the_send_delivers_once(terminal):
    prompt, host, queue, _pipe, _output = terminal
    tool = boundary_tool(queue)
    async with capture_stream(prompt, queue) as stream:
        queue.enqueue("interrupt and send me")
        stream.set_cancel_callback(lambda: None)
        host.request_cancel(send_steer=True)
        # A tool that finishes while the turn is being cancelled.
        output = await tool.on_invoke_tool(None, "{}")
        assert output == "tool output"
    assert await next_input(prompt) == "interrupt and send me"
    await settle_idle(prompt, host)
    assert not any(e.phase is QueuePhase.ATTACHED for e in queue.recent_events)
    assert len(submitted(queue, "interrupt and send me")) == 1


@pytest.mark.asyncio
async def test_esc_racing_a_normal_turn_end_delivers_exactly_once(terminal):
    prompt, host, queue, _pipe, _output = terminal
    async with capture_stream(prompt, queue) as stream:
        semantic_turn(stream)
        queue.enqueue("only once")
        stream.set_cancel_callback(lambda: None)
        host.request_cancel(send_steer=True)
        # The turn finished normally before the cancel took effect.
        stream.finish_sections(SectionPhase.COMPLETE)
    assert await next_input(prompt) == "only once"
    assert host.send_queued() == 0
    await settle_idle(prompt, host)
    assert len(submitted(queue, "only once")) == 1
    assert section_texts(host, SectionKind.USER).count("only once") == 1


@pytest.mark.asyncio
async def test_next_turn_reopens_the_tool_boundary(terminal):
    prompt, host, queue, _pipe, _output = terminal
    tool = boundary_tool(queue)
    async with capture_stream(prompt, queue) as stream:
        stream.set_cancel_callback(lambda: None)
        host.request_cancel()
    async with capture_stream(prompt, queue):
        queue.enqueue("steer in the next turn")
        assert "steer in the next turn" in await tool.on_invoke_tool(None, "{}")
    await assert_no_input(prompt, host)


# -- focus layers: Esc acts on the turn only when nothing inner consumes it --------


@pytest.mark.asyncio
async def test_esc_first_cancels_a_queue_edit_then_interrupts_and_sends(terminal):
    prompt, host, queue, pipe, _output = terminal
    async with capture_stream(prompt, queue) as stream:
        queue.enqueue("edited steer")
        stream.set_cancel_callback(lambda: None)
        host.retrieve_queued()
        pipe.send_text("\x1b")
        await until(lambda: host._queue_edit is None)
        assert host.state.mode is InputMode.RUNNING
        assert [entry.text for entry in queue.entries] == ["edited steer"]
        pipe.send_text("\x1b")
        await until(lambda: host.state.mode is InputMode.CANCELLING)
    assert await next_input(prompt) == "edited steer"


@pytest.mark.asyncio
async def test_esc_key_interrupts_and_sends(terminal):
    prompt, host, queue, pipe, _output = terminal
    async with capture_stream(prompt, queue) as stream:
        queue.enqueue("sent by esc")
        stream.set_cancel_callback(lambda: None)
        pipe.send_text("\x1b")
        await until(lambda: host.state.mode is InputMode.CANCELLING)
    assert await next_input(prompt) == "sent by esc"
    await settle_idle(prompt, host)


@pytest.mark.asyncio
async def test_vim_insert_first_esc_leaves_insert_second_esc_interrupts_and_sends(terminal):
    prompt, host, queue, pipe, _output = terminal
    host.app.editing_mode = EditingMode.VI
    host.app.vi_state.input_mode = ViInputMode.INSERT
    try:
        async with capture_stream(prompt, queue) as stream:
            queue.enqueue("vim steer")
            stream.set_cancel_callback(lambda: None)
            pipe.send_text("\x1b")
            await until(lambda: host.app.vi_state.input_mode is ViInputMode.NAVIGATION)
            await asyncio.sleep(0.05)
            # The first Esc only left insert mode: the turn is still running.
            assert host.state.mode is InputMode.RUNNING
            assert [entry.text for entry in queue.entries] == ["vim steer"]
            pipe.send_text("\x1b")
            await until(lambda: host.state.mode is InputMode.CANCELLING)
        assert await next_input(prompt) == "vim steer"
    finally:
        host.app.editing_mode = EditingMode.EMACS


@pytest.mark.asyncio
async def test_esc_on_an_approval_denies_it_without_arming_a_send(terminal):
    prompt, host, queue, _pipe, _output = terminal
    broker = queue.approval_broker
    async with capture_stream(prompt, queue) as stream:
        queue.enqueue("pending steer")
        stream.set_cancel_callback(lambda: None)
        request = asyncio.create_task(broker.request("Allow this command?"))
        await until(lambda: host.state.interaction is not None)
        assert host.request_cancel(send_steer=True)
        assert await asyncio.wait_for(request, 2) != "y"
        assert host.state.mode is InputMode.RUNNING
        # A later Ctrl+C: the Esc on the approval must not have armed a send.
        host.request_cancel()
    assert [entry.text for entry in queue.entries] == ["pending steer"]
    await assert_no_input(prompt, host)


# -- foreground commands ------------------------------------------------------------


@pytest.mark.asyncio
async def test_esc_on_a_running_command_sends_pending_steer_and_ctrl_c_keeps_it(terminal):
    prompt, host, queue, _pipe, _output = terminal
    for send, expected in ((True, "after command"), (False, None)):
        started = asyncio.Event()

        async def slow_command():
            queue.enqueue("after command")
            started.set()
            await asyncio.sleep(10)

        task = asyncio.create_task(host.run_operation(slow_command()))
        await started.wait()
        assert host.request_cancel(send_steer=send)
        with pytest.raises(TerminalOperationCancelledError):
            await task
        if expected is not None:
            assert await next_input(prompt) == expected
            host.state.set_mode(InputMode.IDLE)
        else:
            assert [entry.text for entry in queue.entries] == ["after command"]
            await assert_no_input(prompt, host)


@pytest.mark.asyncio
async def test_draft_is_untouched_by_interrupt_and_send(terminal):
    prompt, host, queue, _pipe, _output = terminal
    host.buffer.set_document(Document("my draft", cursor_position=3))
    async with capture_stream(prompt, queue) as stream:
        queue.enqueue("steer")
        stream.set_cancel_callback(lambda: None)
        host.request_cancel(send_steer=True)
    assert await next_input(prompt) == "steer"
    assert host.buffer.text == "my draft"
    assert host.buffer.cursor_position == 3

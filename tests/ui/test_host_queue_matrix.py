"""J10 queue semantic matrix on the mounted next host (§3.3 2026-09-24, §4.1).

Covers the rows test_host_queue.py leaves implicit: failed tools driven by the
real SDK runner and the scheduler's tool wrapper, and session switches while
items are queued, held, claimed or being edited.

Session-switch rule: queued work belongs to the session it was typed in. A
switch banks it with that session (held, never replayed), the new session
starts with an empty queue and a short count-only notice, and returning to
the originating session restores the items held for an explicit Enter.
"""

import asyncio
import json
from copy import copy

import pytest
import pytest_asyncio
from agents import FunctionTool, Runner, function_tool
from agents.exceptions import UserError
from agents.items import ModelResponse
from agents.models.interface import Model
from agents.usage import Usage
from openai.types.responses import (
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputText,
)

from koder_agent.core.queued_input import (
    QUEUED_TOOL_OUTPUT_HEADER,
    QueuedInputManager,
    QueuePhase,
    wrap_function_tool_for_queued_input,
)
from koder_agent.ui.contracts import InputMode, SectionKind
from tests.ui.test_host import capture_stream, claim_all_attached, mounted_terminal, until
from tests.ui.test_host_queue import HELD_SUFFIX, assert_no_input, next_input, section_texts


@pytest_asyncio.fixture
async def terminal(monkeypatch):
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.delenv("NO_COLOR", raising=False)
    async with mounted_terminal() as mounted:
        yield mounted


# -- a real SDK turn: model → tool → model ---------------------------------------


class ScriptedModel(Model):
    """Returns canned outputs; records every model-visible input."""

    def __init__(self, steps, *, before_step=None):
        self.steps = list(steps)
        self.inputs = []
        self.before_step = before_step or {}

    async def get_response(self, *args, **kwargs):
        index = len(self.inputs)
        self.inputs.append(kwargs.get("input", args[1] if len(args) > 1 else None))
        hook = self.before_step.get(index)
        if hook is not None:
            hook()
        step = self.steps.pop(0)
        if isinstance(step, BaseException):
            raise step
        return ModelResponse(output=step, usage=Usage(), response_id=None)

    async def stream_response(self, *args, **kwargs):  # pragma: no cover - unused
        if False:
            yield None
        raise NotImplementedError


def tool_call(name, call_id="call-1"):
    return ResponseFunctionToolCall(
        id=f"fc-{call_id}", call_id=call_id, name=name, arguments="{}", type="function_call"
    )


def message(text):
    return ResponseOutputMessage(
        id="msg-1",
        content=[ResponseOutputText(text=text, type="output_text", annotations=[])],
        role="assistant",
        status="completed",
        type="message",
    )


def tool_outputs(model_input):
    if not isinstance(model_input, list):
        return []
    return [
        str(item.get("output"))
        for item in model_input
        if isinstance(item, dict) and item.get("type") == "function_call_output"
    ]


def model_saw(model, text):
    return any(text in json.dumps(item, default=str) for item in model.inputs)


async def run_turn(prompt, queue, model, tool):
    from agents import Agent

    # Exactly the scheduler's binding: a copied tool wrapped for this queue.
    wrapped = wrap_function_tool_for_queued_input(copy(tool), queue)
    agent = Agent(name="j10", instructions="", model=model, tools=[wrapped])
    async with capture_stream(prompt, queue):
        return await Runner.run(agent, "go")


def phases(queue, text):
    return [event.phase for event in queue.recent_events if event.text == text]


# -- (2) failed-tool turn: attached at the boundary or auto-sent, never both ------


@pytest.mark.asyncio
async def test_raising_tool_attaches_queue_to_its_error_result_and_does_not_resend(terminal):
    prompt, host, queue, _pipe, _output = terminal

    @function_tool
    def flaky() -> str:
        """Fails after the user queued a follow-up."""
        queue.enqueue("typed while the tool failed")
        raise ValueError("disk on fire")

    model = ScriptedModel([[tool_call("flaky")], [message("recovered")]])
    result = await run_turn(prompt, queue, model, flaky)

    assert result.final_output == "recovered"
    [output] = tool_outputs(model.inputs[1])
    # The SDK turned the exception into a normal error result; the queued
    # text rides on that result exactly once.
    assert "error occurred" in output
    assert "disk on fire" not in output
    assert f"[{QUEUED_TOOL_OUTPUT_HEADER}]" in output
    assert output.count("typed while the tool failed") == 1
    assert phases(queue, "typed while the tool failed") == [
        QueuePhase.QUEUED,
        QueuePhase.CLAIMED,
        QueuePhase.ATTACHED,
    ]
    # Attached means consumed: the normal turn end has nothing to auto-send.
    assert not queue.has_pending()
    host.state.set_mode(InputMode.IDLE)
    await assert_no_input(prompt, host)


@pytest.mark.asyncio
async def test_tool_returning_an_error_string_attaches_queue_once(terminal):
    prompt, host, queue, _pipe, _output = terminal

    @function_tool
    def missing() -> str:
        """Reports a failure as ordinary output."""
        queue.enqueue("also check the path")
        return "Error: file not found"

    model = ScriptedModel([[tool_call("missing")], [message("done")]])
    await run_turn(prompt, queue, model, missing)

    [output] = tool_outputs(model.inputs[1])
    assert output.startswith("Error: file not found")
    assert output.count("also check the path") == 1
    assert QueuePhase.SUBMITTED not in phases(queue, "also check the path")
    host.state.set_mode(InputMode.IDLE)
    await assert_no_input(prompt, host)


@pytest.mark.asyncio
async def test_item_queued_after_the_failed_tool_is_auto_sent_not_attached(terminal):
    prompt, host, queue, _pipe, _output = terminal

    @function_tool
    def flaky() -> str:
        """Always fails."""
        raise ValueError("boom")

    # Queued while the model writes its final answer: no tool boundary left.
    model = ScriptedModel(
        [[tool_call("flaky")], [message("final")]],
        before_step={1: lambda: queue.enqueue("after the boundary")},
    )
    await run_turn(prompt, queue, model, flaky)

    assert not model_saw(model, "after the boundary")
    assert await next_input(prompt) == "after the boundary"
    assert section_texts(host, SectionKind.USER).count("after the boundary") == 1
    assert phases(queue, "after the boundary") == [
        QueuePhase.QUEUED,
        QueuePhase.CLAIMED,
        QueuePhase.SUBMITTED,
    ]
    host.state.set_mode(InputMode.IDLE)
    await assert_no_input(prompt, host)


@pytest.mark.asyncio
async def test_tool_failure_that_fails_the_run_holds_the_queue(terminal):
    prompt, host, queue, _pipe, _output = terminal

    async def invoke(_ctx, _input):
        queue.enqueue("keep me for later")
        raise RuntimeError("unhandled tool crash")

    # A raw FunctionTool has no failure_error_function: the SDK fails the run.
    raw = FunctionTool(
        name="raw",
        description="Raw tool",
        params_json_schema={"type": "object", "properties": {}},
        on_invoke_tool=invoke,
    )
    model = ScriptedModel([[tool_call("raw")], [message("never reached")]])
    with pytest.raises(UserError):
        await run_turn(prompt, queue, model, raw)

    assert len(model.inputs) == 1
    assert not model_saw(model, "keep me for later")
    assert [entry.text for entry in queue.entries] == ["keep me for later"]
    assert host.queue_held
    assert host.queue_view.visible_lines()[0] == f"Queued (1) · {HELD_SUFFIX}"
    await assert_no_input(prompt, host)
    # Only an explicit Enter sends it, once.
    waiting = asyncio.create_task(prompt.get_input())
    await until(lambda: host._input_waiter is not None)
    host.submit(host.buffer)
    host.submit(host.buffer)
    assert await asyncio.wait_for(waiting, 2) == "keep me for later"
    assert section_texts(host, SectionKind.USER).count("keep me for later") == 1
    assert not queue.has_pending()


@pytest.mark.asyncio
async def test_unformattable_tool_result_returns_claimed_items_instead_of_losing_them():
    """A claim that provably never reached the result must not vanish."""
    queue = QueuedInputManager()

    class Unprintable:
        def __str__(self):
            raise RuntimeError("cannot render result")

    async def invoke(_ctx, _input):
        queue.enqueue("do not lose me")
        return Unprintable()

    tool = FunctionTool(
        name="odd",
        description="Odd tool",
        params_json_schema={"type": "object", "properties": {}},
        on_invoke_tool=invoke,
    )
    wrap_function_tool_for_queued_input(tool, queue)
    with pytest.raises(RuntimeError, match="cannot render result"):
        await tool.on_invoke_tool(None, "{}")
    # Back in the queue, held for an explicit send (the turn is failing).
    assert [entry.text for entry in queue.entries] == ["do not lose me"]
    assert queue.has_held()
    assert QueuePhase.ATTACHED not in phases(queue, "do not lose me")
    assert queue.claim_pending().entries == ()


# -- (4) session switch: queued work stays with its originating session -----------


async def switch_to(prompt, session_id, queue=None):
    prompt.update_session(session_id)
    return await prompt.start_terminal(queue if queue is not None else QueuedInputManager())


@pytest.mark.asyncio
async def test_switch_while_held_banks_items_with_the_originating_session(terminal):
    prompt, host, queue, _pipe, _output = terminal
    async with capture_stream(prompt, queue) as stream:
        queue.enqueue("held chat")
        queue.enqueue("!ls held")
        stream.set_cancel_callback(lambda: None)
        assert host.request_cancel()
    assert host.queue_held

    other_queue = QueuedInputManager()
    other = await switch_to(prompt, "other", other_queue)
    assert other is not host and host.closed
    assert other_queue.entries == ()
    assert other.queue_view.visible_lines() == []
    # The user sees why the queue emptied, without the other session's text.
    assert other.notice == "2 queued messages kept with the previous session"
    assert "held chat" not in other.notice
    # Enter on the empty composer in the new session sends nothing queued.
    waiting = asyncio.create_task(prompt.get_input())
    await until(lambda: other._input_waiter is not None)
    other.submit(other.buffer)
    await asyncio.sleep(0.05)
    assert not waiting.done()
    waiting.cancel()
    with pytest.raises((asyncio.CancelledError, EOFError)):
        await waiting
    assert section_texts(other, SectionKind.USER) == []

    back_queue = QueuedInputManager()
    back = await switch_to(prompt, "local", back_queue)
    assert [entry.text for entry in back_queue.entries] == ["held chat", "!ls held"]
    assert back.queue_view.visible_lines()[0] == f"Queued (2) · {HELD_SUFFIX}"
    await assert_no_input(prompt, back)
    # (5) the shell item keeps its type after the round trip.
    waiting = asyncio.create_task(prompt.get_input())
    await until(lambda: back._input_waiter is not None)
    back.submit(back.buffer)
    assert await asyncio.wait_for(waiting, 2) == "held chat"
    assert await next_input(prompt) == "!ls held"


@pytest.mark.asyncio
async def test_queued_clear_leaves_later_items_with_the_originating_session(terminal):
    """``/clear`` typed into the queue: items after it do not run in the new session."""
    prompt, host, queue, _pipe, _output = terminal
    async with capture_stream(prompt, queue):
        for text in ("first", "/clear", "after clear", "/status"):
            queue.enqueue(text)
    assert await next_input(prompt) == "first"
    host.state.set_mode(InputMode.IDLE)
    assert await next_input(prompt) == "/clear"
    # The command runs as an operation, then the loop mounts the new session.
    assert await host.run_operation(asyncio.sleep(0, "session_switch_clear:new")) is not None

    new_queue = QueuedInputManager()
    new = await switch_to(prompt, "new", new_queue)
    assert new.notice == "2 queued messages kept with the previous session"
    assert new_queue.entries == ()
    await assert_no_input(prompt, new)
    assert section_texts(new, SectionKind.USER) == []

    back_queue = QueuedInputManager()
    await switch_to(prompt, "local", back_queue)
    assert [entry.text for entry in back_queue.entries] == ["after clear", "/status"]
    assert back_queue.has_held() and not back_queue.has_unheld()


@pytest.mark.asyncio
async def test_switch_with_unheld_items_on_a_shared_queue_does_not_leak(terminal):
    """A scheduler reused across sessions keeps one queue: rotation empties it."""
    prompt, host, queue, _pipe, _output = terminal
    queue.enqueue("typed for session local")
    assert queue.has_unheld()
    new = await switch_to(prompt, "shared", queue)
    assert new.queue_manager is queue
    assert queue.entries == ()
    assert new.notice == "1 queued message kept with the previous session"
    # A later turn in the new session neither attaches nor auto-sends it.
    async with capture_stream(prompt, queue):
        assert claim_all_attached(queue) == []
    new.state.set_mode(InputMode.IDLE)
    await assert_no_input(prompt, new)

    await switch_to(prompt, "local", queue)
    assert [entry.text for entry in queue.entries] == ["typed for session local"]
    assert queue.has_held()


@pytest.mark.asyncio
async def test_switch_while_editing_a_queued_item_keeps_the_edit_with_its_session(terminal):
    from prompt_toolkit.document import Document

    prompt, host, queue, _pipe, _output = terminal
    async with capture_stream(prompt, queue) as stream:
        queue.enqueue("being edited")
        stream.set_cancel_callback(lambda: None)
        assert host.request_cancel()
    host.retrieve_queued()
    assert host.buffer.text == "being edited"
    host.buffer.set_document(Document("being edited, changed"))
    other_queue = QueuedInputManager()
    other = await switch_to(prompt, "other", other_queue)
    assert other_queue.entries == ()
    assert "being edited" not in other.buffer.text
    assert other.notice == "1 queued message kept with the previous session"

    back_queue = QueuedInputManager()
    back = await switch_to(prompt, "local", back_queue)
    # The lease comes back with the unsaved edit; nothing is auto-sent.
    assert back.buffer.text == "being edited, changed"
    assert back_queue.entries == ()
    await assert_no_input(prompt, back)


@pytest.mark.asyncio
async def test_switch_with_nothing_queued_shows_no_notice(terminal):
    prompt, _host, _queue, _pipe, _output = terminal
    other = await switch_to(prompt, "other")
    assert "queued" not in other.notice.lower()

"""Integration review regressions against the mounted, synthetic terminal."""

import asyncio
import json
from contextlib import suppress
from unittest.mock import AsyncMock, Mock

import pytest
import pytest_asyncio
from mcp.types import ElicitRequestFormParams
from prompt_toolkit.document import Document
from rich.text import Text

from koder_agent.ui.contracts import SectionKind
from koder_agent.ui.segments import fragments_text
from tests.ui.test_host import capture_stream, mounted_terminal, until


@pytest_asyncio.fixture
async def terminal(monkeypatch):
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.delenv("NO_COLOR", raising=False)
    async with mounted_terminal() as mounted:
        yield mounted


def screen_text(host):
    screen = host.app.renderer.last_rendered_screen
    if screen is None:
        return ""
    return "\n".join(
        "".join(cells[column].char for column in sorted(cells))
        for _, cells in sorted(screen.data_buffer.items())
    )


QUESTION = {
    "question": "Which framework?",
    "header": "Framework",
    "options": [
        {"label": "React", "description": "Component-based UI"},
        {"label": "Vue", "description": "Progressive framework"},
    ],
}


def registered_question():
    from koder_agent.tools import get_all_tools

    return next(tool for tool in get_all_tools() if tool.name == "ask_user_question")


@pytest.mark.asyncio
async def test_registered_question_uses_mounted_capture_binding(terminal, monkeypatch):
    prompt, host, queue, pipe, _output = terminal
    stdin = Mock(side_effect=AssertionError("question must not read stdin"))
    monkeypatch.setattr("builtins.input", stdin)
    draft = Document("unrelated draft 中", cursor_position=4)
    host.buffer.set_document(draft)
    tool = registered_question()
    async with capture_stream(prompt, queue):
        task = asyncio.create_task(
            tool.on_invoke_tool(None, json.dumps({"questions": json.dumps([QUESTION])}))
        )
        try:
            await until(lambda: host.state.interaction is not None or task.done())
            assert host.state.interaction is not None, await task if task.done() else ""
            visible = fragments_text(host.visible_fragments())
            for text in (
                "Which framework?",
                "Framework",
                "1. React",
                "Component-based UI",
                "2. Vue",
                "Progressive framework",
            ):
                assert text in visible
            await until(lambda: "Which framework?" in screen_text(host))
            # The question uses the approval option list (§11.3): typed text is
            # inert and a digit answers on its own, without Enter.
            assert host.app.layout.current_control is host.option_control
            assert "answer ›" not in screen_text(host)
            first = host.state.interaction.request_id
            pipe.send_text("invalid")
            await asyncio.sleep(0.1)
            assert host.state.interaction.request_id == first and not task.done()
            pipe.send_text("2")
            result = json.loads(await asyncio.wait_for(task, 2))
            assert result == {
                "questions": [QUESTION],
                "answers": {"Which framework?": "Vue"},
            }
            assert host.buffer.document == draft
            assert not queue.has_pending()
            assert "2" not in list(prompt.history.get_strings())
            stdin.assert_not_called()
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("initializing", [False, True])
@pytest.mark.parametrize("enum", [False, True])
async def test_mcp_context_is_visible_before_consent_and_in_details(
    terminal, monkeypatch, initializing, enum
):
    _prompt, host, _queue, pipe, _output = terminal
    host.initializing = initializing
    draft = Document("private unsent draft", cursor_position=5)
    host.buffer.set_document(draft)
    handler = host.elicitation_handler
    monkeypatch.setattr(handler, "_try_hook_auto_response", AsyncMock(return_value=None))
    monkeypatch.setattr(handler, "_dispatch_result_hook", AsyncMock())
    schema = (
        {
            "type": "object",
            "properties": {
                "color": {
                    "type": "string",
                    "description": "Choose a display color",
                    "enum": ["red", "blue"],
                }
            },
            "required": ["color"],
        }
        if enum
        else {}
    )
    message = "Synthetic server requests display configuration."
    task = asyncio.create_task(
        handler(None, ElicitRequestFormParams(message=message, requestedSchema=schema))
    )
    try:
        await until(lambda: host.state.interaction is not None)
        context = fragments_text(host.visible_fragments())
        assert message in context
        if enum:
            assert "Choose a display color" in context
            assert "1. red" in context and "2. blue" in context
        await until(lambda: "Synthetic server requests" in screen_text(host))
        host.toggle_details()
        assert message in fragments_text(host.visible_fragments())
        if enum:
            assert "1. red" in fragments_text(host.visible_fragments())
        assert not task.done()
        host.toggle_details()
        if enum:
            # Choices are an option list: typed text is inert, a digit decides.
            await until(lambda: "› 1. red" in screen_text(host))
            first = host.state.interaction.request_id
            pipe.send_text("invalid")
            await asyncio.sleep(0.05)
            assert host.state.interaction.request_id == first and not task.done()
            pipe.send_text("2")
            await until(
                lambda: (
                    host.state.interaction is not None and "Submit" in host.state.interaction.prompt
                )
            )
            assert message in fragments_text(host.visible_fragments())
        pipe.send_text("\r")
        result = await asyncio.wait_for(task, 2)
        assert result.action == "accept"
        assert result.content == ({"color": "blue"} if enum else None)
        assert host.buffer.document == draft
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("attached", [False, True])
@pytest.mark.parametrize("foreign_thread", [False, True])
@pytest.mark.parametrize("count", [129, 270])
async def test_queue_terminal_batch_is_lossless_once_and_cache_stays_bounded(
    terminal, attached, foreign_thread, count
):
    _prompt, host, queue, _pipe, _output = terminal
    # A duplicate observer must not duplicate semantic user/notice entries.
    remove_duplicate = queue.on_transition(host._queue_changed)
    expected = [f"queued-wave-{index:04}" for index in range(count)]
    for text in expected:
        queue.enqueue(text)
    claim = queue.claim_pending()
    if foreign_thread:
        assert await asyncio.to_thread(queue.finish_claim, claim, attached=attached)
        await asyncio.sleep(0)
    else:
        assert queue.finish_claim(claim, attached=attached)
    await host.flush()
    delivered = [section for section in host.state.sections if section.text in expected]
    assert [section.text for section in delivered] == expected
    assert all(
        section.kind is (SectionKind.USER if attached else SectionKind.NOTICE)
        for section in delivered
    )
    assert len(queue.recent_events) == 128
    assert not queue.has_pending()
    assert not queue.finish_claim(claim, attached=attached)
    host._queue_changed()
    assert [section for section in host.state.sections if section.text in expected] == delivered
    if attached:
        # A short receipt; it does not claim provider delivery (§3.3, §11.5).
        assert host.notice == "Queued message added to the tool result"
    remove_duplicate()


@pytest.mark.asyncio
@pytest.mark.parametrize("modal", ["details", "interaction"])
async def test_scheduled_commit_revalidates_modal_inside_actual_writer(
    terminal, monkeypatch, modal
):
    from koder_agent.ui import host as module

    _prompt, host, _queue, _pipe, _output = terminal
    selected, release, attempted = asyncio.Event(), asyncio.Event(), asyncio.Event()
    original_schedule = module.run_in_terminal
    original_write = module.write_formatted_text
    writes = []
    schedules = []

    async def gated_schedule(callback):
        schedules.append(callback)
        selected.set()
        await release.wait()
        await original_schedule(callback)
        attempted.set()

    def record_write(*args, **kwargs):
        writes.append(args[1])
        original_write(*args, **kwargs)

    monkeypatch.setattr(module, "run_in_terminal", gated_schedule)
    monkeypatch.setattr(module, "write_formatted_text", record_write)
    key = host.add_output(Text("deferred native-history sentinel"))
    reader = None
    try:
        await asyncio.wait_for(selected.wait(), 2)
        if modal == "details":
            host.toggle_details()
        else:

            async def read():
                async with host.input_port.session("question") as lease:
                    return await lease.read("Modal opened after selection")

            reader = asyncio.create_task(read())
            await until(lambda: host.state.interaction is not None)
        release.set()
        await asyncio.wait_for(attempted.wait(), 2)
        assert not host.state.is_committed(key)
        assert not writes
        await asyncio.sleep(0.04)
        assert len(schedules) == 1, "modal deferral must not spin the writer"
        if modal == "details":
            host.toggle_details()
        else:
            host.request_cancel()
            with pytest.raises(EOFError):
                await reader
        await host.flush()
        assert host.state.is_committed(key)
        assert len(writes) == 1
        await host.flush()
        assert len(writes) == 1
    finally:
        release.set()
        if reader is not None:
            reader.cancel()
            with suppress(EOFError, asyncio.CancelledError):
                await reader
        if host.state.details_open:
            host.toggle_details()


@pytest.mark.asyncio
async def test_question_cancellation_joins_actual_host_dispatch_cleanup(terminal, monkeypatch):
    prompt, host, queue, _pipe, _output = terminal
    cleaning, release = asyncio.Event(), asyncio.Event()
    original = host.input_port._dispatch
    draft = Document("retained while cancelling", cursor_position=7)
    host.buffer.set_document(draft)

    async def dispatch(request):
        try:
            return await original(request)
        finally:
            cleaning.set()
            await release.wait()

    monkeypatch.setattr(host.input_port, "_dispatch", dispatch)
    async with capture_stream(prompt, queue):
        task = asyncio.create_task(
            registered_question().on_invoke_tool(
                None, json.dumps({"questions": json.dumps([QUESTION])})
            )
        )
        try:
            await until(lambda: host.state.interaction is not None)
            task.cancel()
            await asyncio.wait_for(cleaning.wait(), 2)
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
            assert host.state.interaction is None
            assert host._response_waiter is None
            assert host.buffer.document == draft
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert not host.input_port._dispatch_tasks
            assert not host.input_port._waiters
            assert not host.input_port._lock.locked()
            assert host.app.is_running
        finally:
            release.set()
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["escape", "retire"])
async def test_question_dismissal_has_no_default_or_partial_answers(terminal, stop):
    prompt, host, queue, pipe, _output = terminal
    questions = [QUESTION, {**QUESTION, "question": "Second decision?"}]
    async with capture_stream(prompt, queue):
        task = asyncio.create_task(
            registered_question().on_invoke_tool(
                None, json.dumps({"questions": json.dumps(questions)})
            )
        )
        try:
            await until(lambda: host.state.interaction is not None)
            first = host.state.interaction.request_id
            pipe.send_text("2\r")
            await until(
                lambda: (
                    host.state.interaction is not None
                    and host.state.interaction.request_id != first
                )
            )
            if stop == "escape":
                pipe.send_text("\x1b")
            else:
                await host.begin_shutdown()
            result = json.loads(await asyncio.wait_for(task, 2))
            assert "error" in result and "answers" not in result
            assert host.state.interaction is None
            assert host._response_waiter is None
            assert not host.input_port._dispatch_tasks
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_late_registered_question_keeps_retired_host_binding():
    from koder_agent.ui.interactions import get_input_port

    release = asyncio.Event()
    captured = []

    async def late():
        captured.append(get_input_port())
        await release.wait()
        return await registered_question().on_invoke_tool(
            None, json.dumps({"questions": json.dumps([QUESTION])})
        )

    async with mounted_terminal() as (prompt, old, queue, _pipe, _output):
        async with capture_stream(prompt, queue):
            task = asyncio.create_task(late())
            await until(lambda: bool(captured))
    assert captured == [old.input_port]
    try:
        async with mounted_terminal() as (_prompt, new, _queue, _pipe, _output):
            release.set()
            result = json.loads(await asyncio.wait_for(task, 2))
            assert "error" in result and "answers" not in result
            assert new.state.interaction is None
            assert new.app.is_running
            assert not old.input_port._dispatch_tasks
    finally:
        release.set()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_questionnaire_holds_port_across_fields_against_mcp_and_approval(
    terminal, monkeypatch
):
    prompt, host, queue, pipe, _output = terminal
    handler = host.elicitation_handler
    monkeypatch.setattr(handler, "_try_hook_auto_response", AsyncMock(return_value=None))
    monkeypatch.setattr(handler, "_dispatch_result_hook", AsyncMock())
    questions = [QUESTION, {**QUESTION, "question": "Second decision?"}]
    async with capture_stream(prompt, queue):
        question = asyncio.create_task(
            registered_question().on_invoke_tool(
                None, json.dumps({"questions": json.dumps(questions)})
            )
        )
        tasks = [question]
        try:
            await until(lambda: host.state.interaction is not None)
            mcp = asyncio.create_task(
                handler(
                    None, ElicitRequestFormParams(message="Concurrent server", requestedSchema={})
                )
            )
            approval = asyncio.create_task(queue.approval_broker.request("Concurrent permission"))
            tasks.extend([mcp, approval])
            await until(lambda: len(host.input_port._waiters) == 2)
            first = host.state.interaction.request_id
            pipe.send_text("1\r")
            await until(
                lambda: (
                    host.state.interaction is not None
                    and host.state.interaction.request_id != first
                )
            )
            assert "Second decision?" in fragments_text(host.visible_fragments())
            assert not mcp.done() and not approval.done()
            pipe.send_text("2\r")
            result = json.loads(await asyncio.wait_for(question, 2))
            assert result["answers"] == {
                "Which framework?": "React",
                "Second decision?": "Vue",
            }
            await until(
                lambda: (
                    host.state.interaction is not None
                    and "Concurrent server" in fragments_text(host.visible_fragments())
                )
            )
            pipe.send_text("n")
            result = await asyncio.wait_for(mcp, 2)
            assert result.action == "decline" and result.content is None
            await until(
                lambda: (
                    host.state.interaction is not None
                    and host.state.interaction.prompt == "Concurrent permission"
                )
            )
            pipe.send_text("n\r")
            assert await asyncio.wait_for(approval, 2) == "n"
            assert not queue.has_pending()
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)


@pytest.mark.asyncio
async def test_mcp_interaction_preempts_transcript_details_and_restores_them(terminal, monkeypatch):
    _prompt, host, _queue, _pipe, _output = terminal
    host.add_output(Text("unrelated transcript"))
    await host.flush()
    host.toggle_details()
    handler = host.elicitation_handler
    monkeypatch.setattr(handler, "_try_hook_auto_response", AsyncMock(return_value=None))
    monkeypatch.setattr(handler, "_dispatch_result_hook", AsyncMock())
    task = asyncio.create_task(
        handler(
            None,
            ElicitRequestFormParams(
                message="Request must be visible over old transcript", requestedSchema={}
            ),
        )
    )
    try:
        await until(lambda: host.state.interaction is not None)
        assert "Request must be visible over old transcript" in fragments_text(
            host.visible_fragments()
        )
        host.request_cancel()
        result = await asyncio.wait_for(task, 2)
        assert result.action == "cancel" and result.content is None
        assert host.state.details_open
        assert host.app.layout.current_control is host.stream_control
        assert "unrelated transcript" in fragments_text(host.visible_fragments())
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        if host.state.details_open:
            host.toggle_details()


@pytest.mark.asyncio
async def test_request_context_starts_at_top_in_a_small_terminal(terminal, monkeypatch):
    from prompt_toolkit.data_structures import Size

    _prompt, host, _queue, _pipe, output = terminal
    output.size = Size(rows=18, columns=60)
    handler = host.elicitation_handler
    monkeypatch.setattr(handler, "_try_hook_auto_response", AsyncMock(return_value=None))
    monkeypatch.setattr(handler, "_dispatch_result_hook", AsyncMock())
    message = "REQUEST-TOP must remain visible"
    task = asyncio.create_task(
        handler(
            None,
            ElicitRequestFormParams(
                message=message + "\n" + "\n".join(f"detail {i}" for i in range(30)),
                requestedSchema={},
            ),
        )
    )
    try:
        await until(lambda: host.state.interaction is not None)
        assert host.stream_view.cursor_position().y == 0
        await until(lambda: "REQUEST-TOP" in screen_text(host))
        host.toggle_details()
        assert "detail 29" in fragments_text(host.visible_fragments())
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_scheduled_writer_reloads_the_current_frontier_order(terminal, monkeypatch):
    from koder_agent.ui import host as module
    from koder_agent.ui.contracts import SectionKey, SectionPhase, SectionSnapshot

    _prompt, host, _queue, _pipe, _output = terminal
    selected, release = asyncio.Event(), asyncio.Event()
    original_schedule = module.run_in_terminal
    original_write = module.write_formatted_text
    writes = []

    async def gated_schedule(callback):
        selected.set()
        await release.wait()
        await original_schedule(callback)

    def record(*args, **kwargs):
        writes.append(fragments_text(args[1]).strip())
        original_write(*args, **kwargs)

    monkeypatch.setattr(module, "run_in_terminal", gated_schedule)
    monkeypatch.setattr(module, "write_formatted_text", record)
    for name in ("first", "second"):
        host.apply_section(
            SectionSnapshot(
                host.state.owner,
                SectionKey("turn", name),
                0,
                SectionKind.NOTICE,
                name,
                SectionPhase.COMPLETE,
            ),
            Text(name),
        )
    try:
        await asyncio.wait_for(selected.wait(), 2)
        host.state.order_pending_turn("turn", {"second": 0, "first": 1})
        release.set()
        await host.flush()
        assert writes == ["second", "first"]
        await host.flush()
        assert writes == ["second", "first"]
    finally:
        release.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("retire", [False, True])
async def test_scheduled_writer_is_safe_through_close_or_retirement(terminal, monkeypatch, retire):
    from koder_agent.ui import host as module

    prompt, host, _queue, _pipe, _output = terminal
    selected, release = asyncio.Event(), asyncio.Event()
    original_schedule = module.run_in_terminal
    original_write = module.write_formatted_text
    writes = []

    async def gated_schedule(callback):
        selected.set()
        await release.wait()
        await original_schedule(callback)

    def record(*args, **kwargs):
        writes.append(args[1])
        original_write(*args, **kwargs)

    monkeypatch.setattr(module, "run_in_terminal", gated_schedule)
    monkeypatch.setattr(module, "write_formatted_text", record)
    key = host.add_output(Text("owned pending result"))
    closing = None
    try:
        await asyncio.wait_for(selected.wait(), 2)
        if retire:
            host.state.retire()
        closing = asyncio.create_task(prompt.aclose())
        await asyncio.sleep(0)
        release.set()
        await asyncio.wait_for(closing, 2)
        assert len(writes) == (0 if retire else 1)
        assert host.state.is_committed(key) is not retire
        assert host.closed and host._run_task.done()
    finally:
        release.set()
        if closing is not None:
            await asyncio.gather(closing, return_exceptions=True)


@pytest.mark.asyncio
async def test_retired_input_cannot_start_a_stream_or_leave_a_ticker(terminal):
    prompt, host, queue, _pipe, _output = terminal
    await host.begin_shutdown()
    before = set(asyncio.all_tasks())
    with pytest.raises(EOFError):
        async with capture_stream(prompt, queue):
            pytest.fail("retired input owner admitted a stream")
    assert host.active_stream is None
    assert not [
        task
        for task in asyncio.all_tasks() - before
        if task.get_name() == "koder-active-frame-tick"
    ]

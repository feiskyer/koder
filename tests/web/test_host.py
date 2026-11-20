"""The web host keeps the terminal host's input, queue and approval contract."""

import asyncio

import pytest

from koder_agent.core.queued_input import QueuedInputManager
from koder_agent.ui.contracts import SectionKind, SectionPhase
from koder_agent.ui.host import TerminalOperationCancelledError
from koder_agent.ui.panels.approvals import approval_prompt, choice_prompt
from koder_agent.web.worker.channel import MemoryChannel
from koder_agent.web.worker.host import WebHost


def _host(stub_prompt):
    channel = MemoryChannel()
    queue = QueuedInputManager()
    return WebHost(stub_prompt, channel, session_id="s1", queue_manager=queue), channel, queue


def _of(channel, message_type):
    return [message for message in channel.sent if message["type"] == message_type]


def _blocks(channel, kind):
    return [m["block"] for m in _of(channel, "block") if m.get("block", {}).get("kind") == kind]


async def _settle():
    for _ in range(5):
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_input_sent_before_the_session_is_ready_is_delivered_once_it_is(stub_prompt):
    host, channel, _ = _host(stub_prompt)
    await host.start()
    channel.feed({"type": "submit", "text": "early prompt"})
    await _settle()
    assert _blocks(channel, "user") == []  # Nothing is admitted before readiness.

    text = await asyncio.wait_for(host.get_input(), 1)

    assert text == "early prompt"
    assert stub_prompt.ready == 1 and stub_prompt.inputs == ["early prompt"]
    assert [block["text"] for block in _blocks(channel, "user")] == ["early prompt"]
    await host.aclose()


@pytest.mark.asyncio
async def test_a_submission_while_idle_is_echoed_and_returned_to_the_waiting_reader(stub_prompt):
    host, channel, _ = _host(stub_prompt)
    reader = asyncio.create_task(host.get_input())
    await _settle()

    host.submit("fix the test", images=["/tmp/a.png"])

    assert await asyncio.wait_for(reader, 1) == "fix the test"
    assert _blocks(channel, "user")[0]["images"] == 1
    assert host.take_images() == ["/tmp/a.png"] and host.take_images() == []
    assert _of(channel, "mode")[-1]["mode"] == "running"
    await host.aclose()


@pytest.mark.asyncio
async def test_input_during_a_turn_is_queued_then_sent_when_the_turn_ends(stub_prompt):
    host, channel, queue = _host(stub_prompt)
    await host.start()
    host._ready = True

    async with host.capture_stream(queue) as stream:
        host.submit("follow up")
        host.submit("/status")
        assert [entry.text for entry in queue.entries] == ["follow up", "/status"]
        assert _blocks(channel, "user") == []
        stream.finish_sections(SectionPhase.COMPLETE)

    assert queue.entries == ()
    assert await asyncio.wait_for(host.get_input(), 1) == "follow up"
    assert await asyncio.wait_for(host.get_input(), 1) == "/status"
    assert [block["text"] for block in _blocks(channel, "user")] == ["follow up", "/status"]
    turn = _of(channel, "turn")
    assert [event["op"] for event in turn] == ["start", "finish"]
    assert turn[1]["outcome"] == "complete"
    await host.aclose()


@pytest.mark.asyncio
async def test_an_interrupted_turn_keeps_queued_input_until_it_is_sent_explicitly(stub_prompt):
    host, channel, queue = _host(stub_prompt)
    await host.start()
    host._ready = True
    cancelled = []

    async with host.capture_stream(queue) as stream:
        stream.set_cancel_callback(lambda: cancelled.append(True))
        host.submit("later")
        assert host.interrupt(send=False) is True
        assert _of(channel, "mode")[-1]["mode"] == "cancelling"
        stream.finish_sections(SectionPhase.CANCELLED)

    assert cancelled == [True]
    assert [(entry.text, entry.held) for entry in queue.entries] == [("later", True)]
    assert _of(channel, "queue")[-1]["entries"][0]["held"] is True
    assert _of(channel, "turn")[-1]["outcome"] == "cancelled"
    reader = asyncio.create_task(host.get_input())
    await _settle()
    assert not reader.done()  # A kept message never starts a turn by itself.

    channel.feed({"type": "queue", "op": "send"})

    assert await asyncio.wait_for(reader, 1) == "later"
    await host.aclose()


@pytest.mark.asyncio
async def test_interrupt_and_send_delivers_the_queue_after_the_interrupt_settles(stub_prompt):
    host, _, queue = _host(stub_prompt)
    await host.start()
    host._ready = True

    async with host.capture_stream(queue) as stream:
        stream.set_cancel_callback(lambda: None)
        host.submit("do this instead")
        host.interrupt(send=True)
        stream.finish_sections(SectionPhase.CANCELLED)

    assert await asyncio.wait_for(host.get_input(), 1) == "do this instead"
    await host.aclose()


@pytest.mark.asyncio
async def test_queued_messages_can_be_edited_and_removed(stub_prompt):
    host, channel, queue = _host(stub_prompt)
    await host.start()
    host._ready = True

    async with host.capture_stream(queue) as stream:
        host.submit("first")
        host.submit("second")
        first, second = queue.entries
        channel.feed({"type": "queue", "op": "edit", "id": first.id, "text": "first, edited"})
        channel.feed({"type": "queue", "op": "remove", "id": second.id})
        await _settle()
        assert [entry.text for entry in queue.entries] == ["first, edited"]
        stream.finish_sections(SectionPhase.COMPLETE)

    assert await asyncio.wait_for(host.get_input(), 1) == "first, edited"
    await host.aclose()


@pytest.mark.asyncio
async def test_an_approval_is_presented_as_data_and_answered_by_its_key(stub_prompt):
    host, channel, queue = _host(stub_prompt)
    await host.start()
    label = approval_prompt(
        tool_name="run_shell",
        target="git commit -am fix",
        reason="Mutating git command",
        rule="git commit:*",
        session=True,
    )

    request = asyncio.create_task(queue.approval_broker.request(label, details="cwd: /repo"))
    opened = await channel.wait_for(lambda m: m["type"] == "request" and m["op"] == "open")
    assert _of(channel, "mode")[-1]["mode"] == "awaiting_input"
    prompt = opened["prompt"]
    assert (opened["kind"], prompt["type"], prompt["tool_name"]) == (
        "approval",
        "approval",
        "run_shell",
    )
    assert [choice["value"] for choice in prompt["choices"]] == ["y", "s", "a", "n"]
    assert prompt["rule"] == "git commit:*" and prompt["details"] == "cwd: /repo"

    channel.feed({"type": "respond", "id": opened["id"], "value": "s"})

    assert await asyncio.wait_for(request, 1) == "s"
    await _settle()
    assert _of(channel, "request")[-1] == {"type": "request", "op": "close", "id": opened["id"]}
    record = _blocks(channel, "notice")[-1]
    assert record["level"] == "success"
    assert record["text"] == "Allowed for this session: run_shell(git commit:*)"
    await host.aclose()


@pytest.mark.asyncio
async def test_dismissing_an_approval_is_a_denial(stub_prompt):
    host, channel, queue = _host(stub_prompt)
    await host.start()
    label = approval_prompt(tool_name="write_file", target="notes.txt")

    request = asyncio.create_task(queue.approval_broker.request(label))
    opened = await channel.wait_for(lambda m: m["type"] == "request" and m["op"] == "open")
    channel.feed({"type": "cancel_request", "id": opened["id"]})

    assert await asyncio.wait_for(request, 1) == ""
    await _settle()
    record = _blocks(channel, "notice")[-1]
    assert record["level"] == "error" and record["text"].startswith("Denied: ")
    await host.aclose()


@pytest.mark.asyncio
async def test_questions_and_secrets_use_the_same_port(stub_prompt):
    host, channel, _ = _host(stub_prompt)
    await host.start()

    async def ask():
        async with host.input_port.session("questionnaire") as lease:
            choice = await lease.read(
                choice_prompt(
                    "Select (1-2): ", question="Which one?", choices=[("A", "1"), ("B", "2")]
                ),
                context="Question 1 of 1",
            )
        async with host.input_port.session("secret") as lease:
            secret = await lease.read("Passphrase: ")
        return choice, secret

    task = asyncio.create_task(ask())
    first = await channel.wait_for(lambda m: m["type"] == "request" and m["op"] == "open")
    assert first["prompt"]["type"] == "options" and first["prompt"]["question"] == "Which one?"
    assert first["context"] == "Question 1 of 1" and first["secret"] is False
    channel.feed({"type": "respond", "id": first["id"], "value": "2"})
    second = await channel.wait_for(
        lambda m: m["type"] == "request" and m["op"] == "open" and m["id"] != first["id"]
    )
    assert (second["kind"], second["secret"], second["prompt"]["type"]) == ("secret", True, "text")
    channel.feed({"type": "respond", "id": second["id"], "value": "hunter2"})

    assert await asyncio.wait_for(task, 1) == ("2", "hunter2")
    assert "hunter2" not in str(channel.sent)  # An answer is never echoed back.
    await host.aclose()


@pytest.mark.asyncio
async def test_a_foreground_command_can_be_stopped_and_reports_cancellation(stub_prompt):
    host, channel, _ = _host(stub_prompt)
    await host.start()
    started = asyncio.Event()

    async def command():
        started.set()
        await asyncio.sleep(30)

    operation = asyncio.create_task(host.run_operation(command()))
    await started.wait()
    assert host.busy and _of(channel, "mode")[-1]["mode"] == "running"

    assert host.interrupt() is True
    with pytest.raises(TerminalOperationCancelledError):
        await asyncio.wait_for(operation, 2)

    assert not host.busy and _of(channel, "mode")[-1]["mode"] == "idle"
    assert await host.run_operation(asyncio.sleep(0, result="ok")) == "ok"
    await host.aclose()


@pytest.mark.asyncio
async def test_command_shell_and_rich_output_become_output_blocks(stub_prompt):
    from rich.panel import Panel

    host, channel, _ = _host(stub_prompt)
    await host.start()

    host.add_output("model: gpt-4.1", kind=SectionKind.COMMAND, text="model: gpt-4.1")
    host.add_output("ok", kind=SectionKind.SHELL, text="ok")
    host.add_output(Panel("[red]No sessions found.[/red]", title="Sessions"))

    command, shell, system = _blocks(channel, "output")
    assert (command["source"], command["text"]) == ("command", "model: gpt-4.1")
    assert (shell["source"], shell["text"]) == ("shell", "ok")
    assert system["source"] == "system" and "No sessions found." in system["ansi"]
    assert "\x1b[31m" in system["ansi"]  # Palette colors survive for the client to theme.
    await host.aclose()


@pytest.mark.asyncio
async def test_stored_history_is_sent_once_as_blocks(stub_prompt):
    host, channel, _ = _host(stub_prompt)
    await host.start()

    host.restore_history([{"role": "user", "content": "earlier"}])
    host.restore_history([{"role": "user", "content": "ignored"}])

    history = _of(channel, "history")
    assert len(history) == 1 and host.history_loaded
    assert [block["text"] for block in history[0]["blocks"]] == ["earlier"]
    await host.aclose()


@pytest.mark.asyncio
async def test_losing_the_gateway_ends_the_session_and_denies_what_is_pending(stub_prompt):
    host, channel, queue = _host(stub_prompt)
    reader = asyncio.create_task(host.get_input())
    await _settle()
    request = asyncio.create_task(
        queue.approval_broker.request(approval_prompt(tool_name="run_shell", target="rm -rf x"))
    )
    await channel.wait_for(lambda m: m["type"] == "request" and m["op"] == "open")

    channel.feed(None)

    with pytest.raises(EOFError):
        await asyncio.wait_for(reader, 1)
    assert await asyncio.wait_for(request, 1) == ""
    assert host.exit_requested and not host.accepting
    await host.begin_shutdown()
    await host.aclose()
    assert host.closed

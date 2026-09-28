"""J11: delegated child agents with mixed outcomes on the mounted next host.

The parent turn runs through the real scheduler, Agents SDK runner and the
real ``task_delegate`` tool. Only the models are scripted: each child is a
real ``Runner.run`` with its own fake model, and the approval child calls a
guarded ``run_shell`` through the production permission wrapper. Keys arrive
through a PTK pipe on the mounted host.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import suppress
from types import SimpleNamespace
from typing import Any

import pytest
import pytest_asyncio
from agents import Agent, FunctionTool
from agents.items import ModelResponse
from agents.models.interface import Model
from agents.usage import Usage
from openai.types.responses import ResponseFunctionToolCall

from koder_agent.harness.hooks.runtime import HookDispatchResult
from koder_agent.harness.permissions.results import PermissionEvaluationResult
from koder_agent.tools.compat import function_tool
from koder_agent.tools.permission_context import (
    reset_tool_permission_context,
    set_tool_permission_context,
)
from koder_agent.tools.task import task_delegate
from koder_agent.ui.contracts import InputMode, SectionPhase
from koder_agent.ui.segments import fragments_text
from tests.ui.test_host import capture_stream, mounted_terminal, until
from tests.ui.test_host_tool_cancel import (
    INTERRUPTED,
    ScriptedModel,
    all_section_text,
    make_scheduler,
    message,
)

BOUND = 5.0
LABELS = ("Summarize docs", "Flaky provider", "Cancelled child", "Needs approval")


def delegate_call(labels=LABELS) -> list:
    tasks = [{"description": label, "prompt": label, "agent_type": None} for label in labels]
    return [
        ResponseFunctionToolCall(
            arguments=json.dumps({"tasks": tasks}),
            call_id="call-delegate",
            name="task_delegate",
            type="function_call",
        )
    ]


def child_tool_call(name: str, arguments: dict, call_id: str) -> list:
    return [
        ResponseFunctionToolCall(
            arguments=json.dumps(arguments), call_id=call_id, name=name, type="function_call"
        )
    ]


def tool_output(items: Any) -> str:
    for item in items if isinstance(items, list) else []:
        if isinstance(item, dict) and item.get("type") == "function_call_output":
            return str(item.get("output"))
    return ""


class ParentModel(ScriptedModel):
    """The scripted streaming parent, recording each call's input items."""

    def __init__(self, steps):
        super().__init__(steps)
        self.inputs: list[Any] = []

    async def stream_response(self, system_instructions, input, *args, **kwargs):
        self.inputs.append(input)
        async for event in super().stream_response():
            yield event


class ChildModel(Model):
    """A non-streaming child model driven by an async ``step(call, input)``."""

    def __init__(self, step):
        self.step = step
        self.calls = 0
        self.inputs: list[Any] = []

    async def get_response(self, system_instructions, input, *args, **kwargs):
        self.calls += 1
        self.inputs.append(input)
        output = await self.step(self.calls, input)
        return ModelResponse(output=output, usage=Usage(), response_id=None)

    def stream_response(self, *args, **kwargs):
        raise NotImplementedError


class ApprovalService:
    """Every guarded call requires approval (the child has no approver)."""

    def __init__(self):
        self.evaluated: list[tuple[str, dict]] = []

    async def evaluate_tool_call_async(self, tool_name, arguments):
        self.evaluated.append((tool_name, dict(arguments)))
        return PermissionEvaluationResult.approval_required(
            tool_name=tool_name, reason="J11 fixture requires approval"
        )

    def add_approval_rule(self, *_args):  # pragma: no cover - must never be reached
        raise AssertionError("no rule may be persisted")


class Fixture:
    def __init__(self, tmp_path, labels=LABELS):
        self.labels = tuple(labels)
        self.marker = tmp_path / "approved-shell-ran"
        self.started: dict[str, asyncio.Event] = {label: asyncio.Event() for label in labels}
        self.release = asyncio.Event()
        self.cancelled: list[str] = []
        self.finished_cleanup: list[str] = []
        self.main_approver_calls: list[tuple[str, dict]] = []
        self.ran: list[str] = []
        self.service = ApprovalService()
        self.models: dict[str, ChildModel] = {}
        self.cleanup_delay = 0.0
        self.steps: dict = {}

        @function_tool
        async def run_shell(command: str) -> str:
            """Guarded shell fixture: must never run without approval."""
            self.ran.append(command)
            self.marker.write_text(command)
            return "SHELL-RAN"

        async def probe(_ctx, _args: str) -> str:
            return "probe-ok"

        self.run_shell = run_shell
        self.probe = FunctionTool(
            name="probe",
            description="Harmless probe",
            params_json_schema={"type": "object", "properties": {}, "additionalProperties": False},
            on_invoke_tool=probe,
        )

    async def main_approver(self, tool_name, arguments, _decision):
        # A plain approver has no managed channel (like headless runs, D4): the main session would allow, but a child
        # request must never get here.
        self.main_approver_calls.append((tool_name, dict(arguments)))
        return "allow"

    async def _hold(self, label: str) -> None:
        self.started[label].set()
        try:
            await self.release.wait()
        except asyncio.CancelledError:
            self.cancelled.append(label)
            if self.cleanup_delay:
                # Uncooperative-ish cleanup: cancellation takes a while.
                await asyncio.shield(asyncio.sleep(self.cleanup_delay))
            self.finished_cleanup.append(label)
            raise

    def mixed_steps(self):
        async def success(call, _input):
            if call == 1:
                await self._hold(LABELS[0])
                return child_tool_call("probe", {}, "child-probe")
            return message("SUCCESS-ANSWER: docs summarized")

        async def failure(_call, _input):
            await self._hold(LABELS[1])
            raise RuntimeError("provider exploded")

        async def cancelled(_call, _input):
            await self._hold(LABELS[2])
            # The child's own run is cancelled (not the parent's).
            asyncio.current_task().cancel()
            await asyncio.sleep(BOUND * 4)
            return message("CANCELLED-CHILD-SHOULD-NOT-ANSWER")

        async def approval(call, input):
            if call == 1:
                await self._hold(LABELS[3])
                return child_tool_call("run_shell", {"command": f"touch {self.marker}"}, "c-sh")
            return message(f"APPROVAL-ANSWER: {tool_output(input)}")

        return dict(zip(LABELS, (success, failure, cancelled, approval)))

    def blocking_steps(self):
        async def blocked(label):
            await self._hold(label)
            return message(f"LATE-CHILD-OUTPUT {label}")

        return {label: (lambda _c, _i, label=label: blocked(label)) for label in self.labels}

    async def create_dev_agent(self, _tools, *, name, instructions_override, **_kwargs):
        # Siblings share fixed instructions; the agent name carries the label.
        # Longest first so "Summarize docs" never matches a longer label's text.
        label = next(label for label in sorted(self.labels, key=len, reverse=True) if label in name)
        model = ChildModel(self.steps[label])
        self.models[label] = model
        return Agent(
            name=name,
            instructions=instructions_override,
            model=model,
            tools=[self.probe, self.run_shell],
        )


def delegate_tasks() -> list[asyncio.Task]:
    return [
        task
        for task in asyncio.all_tasks()
        if task.get_name().startswith("task-delegate:") and not task.done()
    ]


def agent_sections(host) -> list[tuple[Any, Any]]:
    return [
        (section, host._renderables[section.key])
        for section in host.state.sections
        if getattr(host._renderables.get(section.key), "agents", None)
    ]


@pytest_asyncio.fixture
async def j11(monkeypatch, tmp_path):
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("KODER_TASK_DELEGATE_MAX_BATCH_SIZE", "8")
    monkeypatch.setenv("KODER_TASK_DELEGATE_MAX_CONCURRENCY", "4")
    fixture = Fixture(tmp_path)
    monkeypatch.setattr("koder_agent.agentic.create_dev_agent", fixture.create_dev_agent)
    monkeypatch.setattr("koder_agent.tools.get_all_tools", lambda *a, **k: [])
    monkeypatch.setattr(
        "koder_agent.harness.agents.definitions.get_agent_definitions",
        lambda **_kwargs: SimpleNamespace(active_agents=[]),
    )
    # User command hooks must not run (or answer permission requests) here.
    # Return a real "nothing matched" result: once any earlier test has called
    # the real get_all_tools(), task_delegate carries the PreToolUse hook
    # guardrail, which reads the result's ``blocked`` flag.
    monkeypatch.setattr(
        "koder_agent.harness.hooks.runtime.dispatch_command_hooks",
        lambda **_kwargs: HookDispatchResult(matched_hooks=0),
    )
    async with mounted_terminal() as mounted:
        yield fixture, mounted


def start_turn(fixture: Fixture, scheduler, stream) -> asyncio.Task:
    token = set_tool_permission_context(fixture.service, approver=fixture.main_approver)
    try:
        # The task copies this context: the main session's approver is active.
        return asyncio.create_task(scheduler._handle_streaming("delegate", streaming_ui=stream))
    finally:
        reset_tool_permission_context(token)


async def all_started(fixture: Fixture) -> None:
    await asyncio.wait_for(
        asyncio.gather(*(event.wait() for event in fixture.started.values())), BOUND
    )


@pytest.mark.asyncio
async def test_mixed_child_outcomes_render_terminal_rows_and_answers(j11):
    fixture, (prompt, host, queue, _pipe, _output) = j11
    fixture.steps = fixture.mixed_steps()
    parent_model = ParentModel([delegate_call(), message("PARENT-DONE")])
    scheduler = make_scheduler(Agent(name="parent", model=parent_model, tools=[task_delegate]))

    async with capture_stream(prompt, queue) as stream:
        turn = start_turn(fixture, scheduler, stream)
        await all_started(fixture)
        # Four live rows in declared order, all running, under one group.
        await until(
            lambda: len(agent_sections(host)) == 1 and len(agent_sections(host)[0][1].agents) == 4
        )
        (_section, live), *_ = agent_sections(host)
        assert [row["label"] for row in sorted(live.agents, key=lambda r: r["order"])] == list(
            LABELS
        )
        assert {row["status"] for row in live.agents} == {"running"}
        assert host.state.interaction is None
        fixture.release.set()
        response = await asyncio.wait_for(turn, BOUND)

    assert "PARENT-DONE" in response
    assert not scheduler._last_turn_cancelled
    assert parent_model.calls == 2

    # Rows: exact terminal status per child, in declared order.
    ((section, content),) = agent_sections(host)
    rows = sorted(content.agents, key=lambda row: row["order"])
    assert [row["status"] for row in rows] == ["completed", "failed", "cancelled", "completed"]
    assert section.phase is SectionPhase.COMPLETE
    compact = fragments_text(host._fragments(section.key))
    for label, action in zip(LABELS, ("Done", "Failed", "Cancelled", "Done")):
        line = next(line for line in compact.splitlines() if label in line)
        assert action in line, compact

    # Details: each child's final answer or error.
    details = host.details_text()
    assert "SUCCESS-ANSWER: docs summarized" in details
    assert "Error: provider exploded" in details
    assert "Cancelled: the delegated task was cancelled before it finished." in details
    assert "CANCELLED-CHILD-SHOULD-NOT-ANSWER" not in details
    assert "APPROVAL-ANSWER: Permission denied for run_shell" in details
    assert "Status: failed" in details and "Status: cancelled" in details

    # Approval: the child's guarded call was evaluated, required approval and
    # failed closed. Without a managed channel (a plain approver, as in
    # headless runs: D4) the main session's approver (which
    # would allow) was never asked, no approval prompt opened, nothing ran and
    # no rule was persisted. The routed (managed) behavior is pinned below.
    assert fixture.service.evaluated == [("run_shell", {"command": f"touch {fixture.marker}"})]
    assert fixture.main_approver_calls == []
    assert not fixture.marker.exists()
    assert host.state.interaction is None

    # The parent received every child's outcome in its tool result.
    report = tool_output(parent_model.inputs[-1])
    for expected in (
        "## Task 1: Summarize docs\n\nSUCCESS-ANSWER",
        "## Task 2: Flaky provider\n\nError: provider exploded",
        "## Task 3: Cancelled child\n\nCancelled:",
        "## Task 4: Needs approval\n\nAPPROVAL-ANSWER: Permission denied",
    ):
        assert expected in report, report

    assert delegate_tasks() == []
    assert host.state.mode is InputMode.IDLE


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["\x1b", "\x03"], ids=["esc", "ctrl-c"])
async def test_cancelling_parent_cancels_running_children_without_orphans(j11, key):
    fixture, (prompt, host, queue, pipe, _output) = j11
    fixture.steps = fixture.blocking_steps()
    parent_model = ParentModel([delegate_call(), message("SHOULD-NOT-APPEAR")])
    scheduler = make_scheduler(Agent(name="parent", model=parent_model, tools=[task_delegate]))

    async with capture_stream(prompt, queue) as stream:
        turn = start_turn(fixture, scheduler, stream)
        await all_started(fixture)
        await until(lambda: len(delegate_tasks()) == 4)
        pipe.send_text(key)
        response = await asyncio.wait_for(turn, BOUND)

    assert scheduler._last_turn_cancelled
    assert "SHOULD-NOT-APPEAR" not in response
    assert parent_model.calls == 1
    # Every running child was cancelled and finished its cleanup; none orphaned.
    await until(lambda: not delegate_tasks(), timeout=BOUND)
    assert sorted(fixture.cancelled) == sorted(LABELS)
    assert sorted(fixture.finished_cleanup) == sorted(LABELS)

    ((section, content),) = agent_sections(host)
    assert section.phase.terminal
    compact = fragments_text(host._fragments(section.key))
    assert "Working" not in compact, compact
    assert {row["status"] for row in content.agents} <= {"cancelled"}, content.agents
    notices = all_section_text(host)
    assert INTERRUPTED in notices
    assert host.state.mode is InputMode.IDLE and host.active_stream is None

    # No late child output: nothing new is committed after the turn settles.
    settled = len(host.state.sections)
    fixture.release.set()
    await asyncio.sleep(0.3)
    assert len(host.state.sections) == settled
    assert "LATE-CHILD-OUTPUT" not in all_section_text(host)

    pipe.send_text("next prompt\r")
    assert await asyncio.wait_for(prompt.get_input(), 2) == "next prompt"


TERMINAL_MODE_CALLS = (
    "enable_bracketed_paste",
    "disable_bracketed_paste",
    "hide_cursor",
    "show_cursor",
    "reset_attributes",
    "enter_alternate_screen",
    "quit_alternate_screen",
    "enable_mouse_support",
    "disable_mouse_support",
)


def record_terminal_modes(output) -> list[str]:
    calls: list[str] = []
    for name in TERMINAL_MODE_CALLS:
        original = getattr(output, name)

        def recorded(*args, _name=name, _original=original, **kwargs):
            calls.append(_name)
            return _original(*args, **kwargs)

        setattr(output, name, recorded)
    return calls


@pytest.mark.asyncio
@pytest.mark.parametrize("ladder", ["ctrl-c", "eof"])
async def test_parent_exit_while_children_run_tears_down_cleanly(j11, ladder):
    fixture, (prompt, host, queue, pipe, output) = j11
    fixture.steps = fixture.blocking_steps()
    # Child cleanup outlives the parent turn's settle: exit must not wait on
    # it forever, and its late events must not reach the closed terminal.
    fixture.cleanup_delay = 0.5
    parent_model = ParentModel([delegate_call(), message("SHOULD-NOT-APPEAR")])
    scheduler = make_scheduler(Agent(name="parent", model=parent_model, tools=[task_delegate]))

    modes = record_terminal_modes(output)
    press = "\x03" if ladder == "ctrl-c" else "\x04"
    async with capture_stream(prompt, queue) as stream:
        turn = start_turn(fixture, scheduler, stream)
        await all_started(fixture)
        pipe.send_text(press)  # First rung: interrupt the running turn.
        await asyncio.wait_for(turn, BOUND)
    assert scheduler._last_turn_cancelled
    assert host.state.mode is InputMode.IDLE

    exit_input = asyncio.create_task(prompt.get_input())
    await asyncio.sleep(0.05)
    before_exit = len(modes)
    if ladder == "ctrl-c":
        pipe.send_text("\x03")
        await until(lambda: "Ctrl+C again" in (host.notice or ""))
        pipe.send_text("\x03")
    else:
        pipe.send_text("\x04")
    with pytest.raises(EOFError):
        await asyncio.wait_for(exit_input, BOUND)
    assert host.exit_requested
    await asyncio.wait_for(prompt.aclose(), BOUND)
    assert host.closed
    assert host.app is None or not host.app.is_running
    # Exit really happened while children were still finishing cancellation.
    assert delegate_tasks(), "children finished before exit; scenario not exercised"
    # Terminal modes the app enabled are restored on the way out.
    exit_calls = modes[before_exit:]
    assert "show_cursor" in exit_calls and "reset_attributes" in exit_calls, modes
    assert "enable_bracketed_paste" in modes[:before_exit], modes
    assert "disable_bracketed_paste" in exit_calls, modes
    for enable, disable in (
        ("enable_bracketed_paste", "disable_bracketed_paste"),
        ("hide_cursor", "show_cursor"),
        ("enter_alternate_screen", "quit_alternate_screen"),
        ("enable_mouse_support", "disable_mouse_support"),
    ):
        if enable in modes:
            last_enable = len(modes) - 1 - modes[::-1].index(enable)
            assert disable in modes[last_enable:], modes

    writes_at_exit = len(output.writes)
    sections_at_exit = len(host.state.sections)
    # Children finish their (slow) cancellation after exit; none is orphaned
    # and none of their output reaches the terminal.
    await until(lambda: not delegate_tasks(), timeout=BOUND)
    assert sorted(fixture.cancelled) == sorted(LABELS)
    assert sorted(fixture.finished_cleanup) == sorted(LABELS)
    fixture.release.set()
    await asyncio.sleep(0.3)
    assert len(output.writes) == writes_at_exit
    assert len(host.state.sections) == sections_at_exit
    assert "LATE-CHILD-OUTPUT" not in "".join(output.writes)


EXTRA_LABELS = ("Scan tests", "Check lint", "Draft notes", "Review diff")
EIGHT = LABELS + EXTRA_LABELS


def rendered_screen(host) -> list[str]:
    screen = host.app.renderer.last_rendered_screen
    if screen is None:
        return []
    return [
        "".join(cells[column].char for column in sorted(cells)).rstrip()
        for _, cells in sorted(screen.data_buffer.items())
    ]


async def paint(host) -> list[str]:
    painted = asyncio.Event()

    def after_render(_app):
        painted.set()

    host.app.after_render += after_render
    try:
        host.invalidate()
        await asyncio.wait_for(painted.wait(), 2)
    finally:
        host.app.after_render -= after_render
    return rendered_screen(host)


@pytest.mark.asyncio
async def test_eight_children_in_one_call_stay_coherent_at_60x12(j11, monkeypatch, tmp_path):
    """One ``task_delegate`` call with eight children, mixed outcomes, on a
    60x12 terminal resized mid-run: rows stay bounded and in order, nothing
    stale survives the resizes and the parent answer is committed once."""
    from prompt_toolkit.data_structures import Size

    _base, (prompt, host, queue, _pipe, output) = j11
    monkeypatch.setenv("KODER_TASK_DELEGATE_MAX_CONCURRENCY", "8")
    fixture = Fixture(tmp_path, EIGHT)
    monkeypatch.setattr("koder_agent.agentic.create_dev_agent", fixture.create_dev_agent)

    async def success(label):
        await fixture._hold(label)
        return message(f"EXTRA-ANSWER {label}")

    async def failure(label):
        await fixture._hold(label)
        raise RuntimeError(f"extra failure {label}")

    extra = {
        "Scan tests": lambda _c, _i: success("Scan tests"),
        "Check lint": lambda _c, _i: failure("Check lint"),
        "Draft notes": lambda _c, _i: success("Draft notes"),
        "Review diff": lambda _c, _i: success("Review diff"),
    }
    fixture.steps = {**fixture.mixed_steps(), **extra}
    parent_model = ParentModel([delegate_call(EIGHT), message("PARENT-DONE-EIGHT")])
    scheduler = make_scheduler(Agent(name="parent", model=parent_model, tools=[task_delegate]))
    output.size = Size(rows=12, columns=60)

    async with capture_stream(prompt, queue) as stream:
        turn = start_turn(fixture, scheduler, stream)
        await all_started(fixture)
        # All eight run at once, as eight rows of a single group, in order.
        await until(
            lambda: len(agent_sections(host)) == 1 and len(agent_sections(host)[0][1].agents) == 8
        )
        (_section, live), *_ = agent_sections(host)
        ordered = sorted(live.agents, key=lambda row: row["order"])
        assert [row["label"] for row in ordered] == list(EIGHT)
        assert {row["status"] for row in live.agents} == {"running"}
        for size in (Size(rows=12, columns=60), Size(rows=32, columns=120), Size(12, 60)):
            output.size = size
            lines = await paint(host)
            assert len(lines) <= size.rows and all(len(line) <= size.columns for line in lines)
            # The composer is never pushed off a short screen by eight rows.
            assert any(line.lstrip().startswith("›") for line in lines), lines
            # Bounded: the first four rows in declared order plus one summary
            # row for the rest, each exactly once (no stale block from the
            # previous size).
            text = "\n".join(lines)
            shown = [label for label in EIGHT if label in text]
            assert shown == list(LABELS), lines
            assert all(text.count(label) == 1 for label in LABELS), lines
            assert text.count("+4 more agents") == 1, lines
        fixture.release.set()
        response = await asyncio.wait_for(turn, BOUND)

    assert "PARENT-DONE-EIGHT" in response
    assert parent_model.calls == 2
    ((section, content),) = agent_sections(host)
    assert section.phase is SectionPhase.COMPLETE
    rows = sorted(content.agents, key=lambda row: row["order"])
    assert [row["label"] for row in rows] == list(EIGHT)
    assert [row["status"] for row in rows] == [
        "completed",
        "failed",
        "cancelled",
        "completed",
        "completed",
        "failed",
        "completed",
        "completed",
    ]
    compact = fragments_text(host._fragments(section.key))
    assert "Working" not in compact and "running" not in compact.lower(), compact

    # Resize after completion: no stale live block comes back, and the parent
    # answer is committed exactly once.
    for size in (Size(rows=32, columns=120), Size(rows=12, columns=60)):
        output.size = size
        lines = await paint(host)
        assert len(lines) <= size.rows and all(len(line) <= size.columns for line in lines)
        assert not any("esc to interrupt" in line for line in lines), lines
    assert all_section_text(host).count("PARENT-DONE-EIGHT") == 1
    report = tool_output(parent_model.inputs[-1])
    for index, label in enumerate(EIGHT, start=1):
        assert f"## Task {index}: {label}" in report, report
    assert "Error: extra failure Check lint" in report
    assert delegate_tasks() == []
    assert host.state.mode is InputMode.IDLE


# -- §13.3: child approvals routed to the main session (next renderer) -------------


def start_routed_turn(fixture: Fixture, scheduler, stream, queue) -> asyncio.Task:
    """The main session's real approver on the host's managed broker."""
    from koder_agent.harness.permissions.interactive_approver import build_interactive_approver

    approver = build_interactive_approver(approval_broker=queue.approval_broker)
    token = set_tool_permission_context(fixture.service, approver=approver)
    try:
        return asyncio.create_task(scheduler._handle_streaming("delegate", streaming_ui=stream))
    finally:
        reset_tool_permission_context(token)


def shell_steps(fixture: Fixture, labels):
    def step(label):
        async def run(call, input):
            if call == 1:
                return child_tool_call("run_shell", {"command": f"echo {label}"}, f"sh-{call}")
            return message(f"CHILD-DONE {label}: {tool_output(input)}")

        return run

    return {label: step(label) for label in labels}


def decision_notices(host) -> list[str]:
    from koder_agent.ui.contracts import SectionKind

    return [
        section.text
        for section in host.state.sections
        if section.kind is SectionKind.NOTICE and section.text[:1] in {"✔", "✗"}
    ]


ROUTED = ("Needs approval", "Second child")


@pytest.mark.asyncio
async def test_routed_child_requests_show_the_requester_one_at_a_time(j11, monkeypatch, tmp_path):
    _base, (prompt, host, queue, pipe, _output) = j11
    fixture = Fixture(tmp_path, ROUTED)
    monkeypatch.setattr("koder_agent.agentic.create_dev_agent", fixture.create_dev_agent)
    fixture.steps = shell_steps(fixture, ROUTED)
    parent_model = ParentModel([delegate_call(ROUTED), message("PARENT-DONE")])
    scheduler = make_scheduler(Agent(name="parent", model=parent_model, tools=[task_delegate]))
    broker = queue.approval_broker

    async with capture_stream(prompt, queue) as stream:
        turn = start_routed_turn(fixture, scheduler, stream, queue)
        # Both children ask; the shared queue shows exactly one request.
        await until(lambda: broker.pending_count == 2, timeout=BOUND)
        await until(lambda: host.state.interaction is not None)
        first = broker.requester.label
        assert first in ROUTED and not broker.requester.background
        assert host.state.interaction.prompt.requester == first
        await until(lambda: f"Requested by agent: {first}" in "\n".join(rendered_screen(host)))
        pipe.send_text("y")
        await until(lambda: broker.requester is not None and broker.requester.label != first)
        second = broker.requester.label
        await until(
            lambda: (
                host.state.interaction is not None
                and host.state.interaction.prompt.requester == second
            )
        )
        pipe.send_text("n")
        response = await asyncio.wait_for(turn, BOUND)

    assert "PARENT-DONE" in response
    # Allow once ran only the first child's call; the second was denied.
    assert fixture.ran == [f"echo {first}"]
    assert fixture.main_approver_calls == []
    report = tool_output(parent_model.inputs[-1])
    assert f"CHILD-DONE {first}: SHELL-RAN" in report
    assert f"CHILD-DONE {second}: Permission denied for run_shell" in report
    await host.flush()
    assert decision_notices(host) == [
        f"✔ Allowed once for agent {first}: run_shell echo {first}",
        f"✗ Denied for agent {second}: run_shell echo {second}",
    ]
    assert broker.pending_count == 0 and host.state.interaction is None


@pytest.mark.asyncio
async def test_esc_on_a_child_request_denies_it_and_the_turn_continues(j11, monkeypatch, tmp_path):
    _base, (prompt, host, queue, pipe, _output) = j11
    fixture = Fixture(tmp_path, ROUTED[:1])
    monkeypatch.setattr("koder_agent.agentic.create_dev_agent", fixture.create_dev_agent)
    fixture.steps = shell_steps(fixture, ROUTED[:1])
    parent_model = ParentModel([delegate_call(ROUTED[:1]), message("PARENT-DONE")])
    scheduler = make_scheduler(Agent(name="parent", model=parent_model, tools=[task_delegate]))

    async with capture_stream(prompt, queue) as stream:
        turn = start_routed_turn(fixture, scheduler, stream, queue)
        await until(lambda: host.state.interaction is not None, timeout=BOUND)
        pipe.send_text("\x1b")
        response = await asyncio.wait_for(turn, BOUND)

    assert "PARENT-DONE" in response and not scheduler._last_turn_cancelled
    assert fixture.ran == []
    assert "Permission denied for run_shell" in tool_output(parent_model.inputs[-1])


@pytest.mark.asyncio
async def test_ctrl_c_on_a_child_request_cancels_the_parent_and_voids_the_request(
    j11, monkeypatch, tmp_path
):
    _base, (prompt, host, queue, pipe, _output) = j11
    fixture = Fixture(tmp_path, ROUTED)
    monkeypatch.setattr("koder_agent.agentic.create_dev_agent", fixture.create_dev_agent)
    fixture.steps = shell_steps(fixture, ROUTED)
    parent_model = ParentModel([delegate_call(ROUTED), message("SHOULD-NOT-APPEAR")])
    scheduler = make_scheduler(Agent(name="parent", model=parent_model, tools=[task_delegate]))
    broker = queue.approval_broker

    async with capture_stream(prompt, queue) as stream:
        turn = start_routed_turn(fixture, scheduler, stream, queue)
        await until(lambda: broker.pending_count == 2, timeout=BOUND)
        await until(lambda: host.state.interaction is not None)
        shown = broker.requester.label
        stale = broker.request_id
        pipe.send_text("\x03")
        response = await asyncio.wait_for(turn, BOUND)
        # A late answer to the voided request (and to nothing) is discarded.
        assert broker.submit("y", request_id=stale) is False
        assert broker.submit("y") is False

    assert scheduler._last_turn_cancelled
    assert "SHOULD-NOT-APPEAR" not in response
    assert parent_model.calls == 1
    # Every pending child request (shown and queued) was denied and dropped;
    # no prompt remains and nothing ran.
    assert broker.pending_count == 0 and host.state.interaction is None
    await until(lambda: not delegate_tasks(), timeout=BOUND)
    assert fixture.ran == [] and not fixture.marker.exists()
    await host.flush()
    notices = decision_notices(host)
    assert notices == [f"✗ Denied for agent {shown}: run_shell echo {shown}"]
    assert INTERRUPTED in all_section_text(host)
    assert host.state.mode is InputMode.IDLE

    pipe.send_text("next prompt\r")
    assert await asyncio.wait_for(prompt.get_input(), 2) == "next prompt"


@pytest.mark.asyncio
async def test_host_retirement_denies_a_pending_child_request(j11, monkeypatch, tmp_path):
    _base, (prompt, host, queue, pipe, _output) = j11
    fixture = Fixture(tmp_path, ROUTED[:1])
    monkeypatch.setattr("koder_agent.agentic.create_dev_agent", fixture.create_dev_agent)
    fixture.steps = shell_steps(fixture, ROUTED[:1])
    parent_model = ParentModel([delegate_call(ROUTED[:1]), message("PARENT-AFTER-RETIRE")])
    scheduler = make_scheduler(Agent(name="parent", model=parent_model, tools=[task_delegate]))
    broker = queue.approval_broker

    async with capture_stream(prompt, queue) as stream:
        turn = start_routed_turn(fixture, scheduler, stream, queue)
        await until(lambda: host.state.interaction is not None, timeout=BOUND)
        stale = broker.request_id
        await host.begin_shutdown()  # EOF / host retirement
        with suppress_all():
            await asyncio.wait_for(turn, BOUND)
    assert fixture.ran == []
    assert broker.pending_count == 0
    assert broker.submit("y", request_id=stale) is False


def suppress_all():
    return suppress(Exception, asyncio.CancelledError)


@pytest.mark.asyncio
async def test_ctrl_c_on_a_main_session_request_stays_a_plain_denial(j11, monkeypatch, tmp_path):
    """Only a foreground child's request interrupts the parent on Ctrl+C."""
    _base, (prompt, host, queue, pipe, _output) = j11
    fixture = Fixture(tmp_path, ())
    parent_model = ParentModel(
        [child_tool_call("run_shell", {"command": "echo main"}, "main-sh"), message("PARENT-DONE")]
    )
    scheduler = make_scheduler(
        Agent(name="parent", model=parent_model, tools=[task_delegate, fixture.run_shell])
    )

    async with capture_stream(prompt, queue) as stream:
        turn = start_routed_turn(fixture, scheduler, stream, queue)
        await until(lambda: host.state.interaction is not None, timeout=BOUND)
        assert queue.approval_broker.requester is None
        pipe.send_text("\x03")
        response = await asyncio.wait_for(turn, BOUND)

    assert "PARENT-DONE" in response and not scheduler._last_turn_cancelled
    assert fixture.ran == []
    assert "Permission denied for run_shell" in tool_output(parent_model.inputs[-1])

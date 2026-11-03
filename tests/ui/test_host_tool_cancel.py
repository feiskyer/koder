"""J08: Esc during a slow or uncooperative shell tool on the mounted next host.

The whole path is real except the model: a PTK pipe delivers Esc to the
mounted host, the scheduler's streaming turn runs the actual Agents SDK
runner, and the tool runs a real process tree through the harness shell
executor. The fixtures record real PIDs so the test proves the tree is gone.
"""

from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import time
from contextlib import suppress
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio
from agents import Agent, FunctionTool
from agents.models.interface import Model
from openai.types.responses import (
    Response,
    ResponseCompletedEvent,
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputText,
)

from koder_agent.harness.tools import shell_executor
from koder_agent.harness.tools.shell_executor import IS_WINDOWS, BackgroundProcessManager
from koder_agent.ui.contracts import InputMode, SectionKind, SectionPhase
from koder_agent.ui.host import CANCELLING_TURN
from tests.ui.test_host import capture_stream, mounted_terminal, until

pytestmark = pytest.mark.skipif(IS_WINDOWS, reason="process-group semantics are POSIX-only")

INTERRUPTED = "■ Interrupted · tell Koder what to do differently"
LONG = 45
CANCEL_BOUND_SECONDS = 5.0


def pid_alive(pid: int) -> bool:
    stat = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True
    ).stdout.strip()
    return bool(stat) and not stat.startswith("Z")


def read_pids(path: Path) -> list[int]:
    return [int(token) for token in path.read_text().split()] if path.exists() else []


def scenario_command(scenario: str, pids: Path) -> tuple[str, int]:
    if scenario == "cooperative":
        return f"echo $$ >> {pids}; sleep {LONG}; echo LATE-TOOL-OUTPUT", 1
    if scenario == "uncooperative":
        return (
            f"trap '' INT TERM HUP; echo $$ >> {pids}; "
            f'sh -c \'trap "" INT TERM HUP; echo $$ >> {pids}; '
            f"while :; do sleep 1; done; echo LATE-TOOL-OUTPUT' & "
            f"while :; do sleep 1; done",
            2,
        )
    # Grandchildren that outlive their parent: backgrounded, double-forked
    # (reparented to init) and nohup'ed with signals ignored.
    return (
        f"echo $$ >> {pids}; "
        f"sh -c 'echo $$ >> {pids}; sleep {LONG}; echo LATE-TOOL-OUTPUT' & "
        f"(sh -c 'echo $$ >> {pids}; sleep {LONG}' &) ; "
        f"nohup sh -c 'trap \"\" INT TERM HUP; echo $$ >> {pids}; sleep {LONG}' "
        f">/dev/null 2>&1 & wait",
        4,
    )


def _response(output: list, index: int) -> ResponseCompletedEvent:
    return ResponseCompletedEvent(
        response=Response(
            id=f"response-{index}",
            created_at=0.0,
            model="test",
            object="response",
            output=output,
            parallel_tool_calls=True,
            tool_choice="auto",
            tools=[],
        ),
        sequence_number=0,
        type="response.completed",
    )


class ScriptedModel(Model):
    """Each streamed call pops one scripted output list."""

    def __init__(self, steps: list[list]):
        self.steps = list(steps)
        self.calls = 0

    async def get_response(self, *args, **kwargs):
        raise NotImplementedError

    async def stream_response(self, *args, **kwargs):
        self.calls += 1
        yield _response(self.steps.pop(0), self.calls)


def tool_call(command_id: str) -> list:
    return [
        ResponseFunctionToolCall(
            arguments="{}", call_id=command_id, name="slow_shell", type="function_call"
        )
    ]


def message(text: str) -> list:
    return [
        ResponseOutputMessage(
            id="msg-1",
            content=[ResponseOutputText(annotations=[], text=text, type="output_text")],
            role="assistant",
            status="completed",
            type="message",
        )
    ]


def make_scheduler(agent: Agent):
    from agents.memory.session import Session

    from koder_agent.core.scheduler import AgentScheduler

    with (
        patch("koder_agent.core.scheduler.get_all_tools", return_value=[]),
        patch("koder_agent.core.scheduler.get_display_hooks"),
        patch("koder_agent.core.scheduler.ApprovalHooks"),
        patch("koder_agent.core.scheduler.EnhancedSQLiteSession") as session_cls,
    ):
        # A spec prevents AsyncMock from inventing optional SDK generation APIs.
        session = AsyncMock(spec=Session)
        session.session_id = "j08"
        session.db_path = ":memory:"
        session.get_items = AsyncMock(return_value=[])
        session.add_items = AsyncMock(return_value=None)
        session.pop_item = AsyncMock(return_value=None)
        session_cls.return_value = session
        scheduler = AgentScheduler(session_id="j08")
    scheduler.dev_agent = agent
    scheduler.hooks = None
    scheduler._agent_initialized = True
    scheduler._migration_done = True
    scheduler._capture_usage = AsyncMock()
    scheduler._refresh_magic_docs_after_turn = AsyncMock()
    return scheduler


@pytest_asyncio.fixture
async def terminal(monkeypatch, tmp_path):
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setattr(
        shell_executor, "resolve_sandbox_settings", lambda _cwd: SimpleNamespace(enabled=False)
    )
    monkeypatch.setattr(shell_executor, "get_execution_cwd", lambda: tmp_path)
    async with mounted_terminal() as mounted:
        yield mounted


def all_section_text(host) -> str:
    return "\n".join(section.text for section in host.state.sections)


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["cooperative", "uncooperative", "grandchildren"])
async def test_escape_during_shell_tool_kills_tree_and_settles_turn(terminal, tmp_path, scenario):
    prompt, host, queue, pipe, _output = terminal
    pid_file = tmp_path / "pids"
    command, count = scenario_command(scenario, pid_file)
    tool_started = asyncio.Event()

    async def run_slow_shell(_ctx, _args: str) -> str:
        tool_started.set()
        result = await shell_executor.execute_shell_command(command, timeout=120)
        return result.output

    tool = FunctionTool(
        name="slow_shell",
        description="Run the slow fixture command",
        params_json_schema={"type": "object", "properties": {}, "additionalProperties": False},
        on_invoke_tool=run_slow_shell,
    )
    # The second step must never be requested: cancel ends the turn.
    model = ScriptedModel([tool_call("call-1"), message("SHOULD-NOT-APPEAR")])
    scheduler = make_scheduler(Agent(name="j08", model=model, tools=[tool]))

    notices: list[str] = []
    real_set_notice = host.set_notice

    def record_notice(slot, text):
        notices.append(text)
        real_set_notice(slot, text)

    host.set_notice = record_notice

    # A background shell started before the turn must survive the cancel.
    background_pids = tmp_path / "bg"
    background = await shell_executor.execute_shell_command(
        f"echo $$ >> {background_pids}; sleep {LONG}", run_in_background=True
    )
    pids: list[int] = []
    try:
        async with capture_stream(prompt, queue) as stream:
            turn = asyncio.create_task(scheduler._handle_streaming("go", streaming_ui=stream))
            try:
                await asyncio.wait_for(tool_started.wait(), 5)
            except asyncio.TimeoutError:
                if turn.done():
                    pytest.fail(f"Turn ended before the tool started: {turn.result()}")
                raise
            await until(
                lambda: (
                    len(read_pids(pid_file)) >= count
                    and all(pid_alive(pid) for pid in read_pids(pid_file))
                ),
                timeout=10,
            )
            pids = read_pids(pid_file)
            (background_pid,) = read_pids(background_pids)
            assert host.state.mode is InputMode.RUNNING

            started = time.monotonic()
            pipe.send_text("\x1b")
            response = await asyncio.wait_for(turn, CANCEL_BOUND_SECONDS)
            settle = time.monotonic() - started

        assert settle < CANCEL_BOUND_SECONDS
        assert CANCELLING_TURN in notices
        assert stream.cancel_requested
        assert stream.outcome is SectionPhase.CANCELLED
        assert scheduler._last_turn_cancelled
        assert "SHOULD-NOT-APPEAR" not in response
        assert model.calls == 1

        # The whole foreground tree is gone within the bound; nothing escaped.
        async with asyncio.timeout(CANCEL_BOUND_SECONDS):
            while any(pid_alive(pid) for pid in pids):
                await asyncio.sleep(0.02)
        assert pid_alive(background_pid)
        assert background.shell_id in BackgroundProcessManager.list_ids()

        # The turn settled as interrupted and the composer is usable again.
        notice_texts = [s.text for s in host.state.sections if s.kind is SectionKind.NOTICE]
        assert INTERRUPTED in notice_texts
        assert host.notice != CANCELLING_TURN
        assert host.state.mode is InputMode.IDLE
        assert host.active_stream is None

        # No late output from the killed tool reaches the transcript, even
        # after the detached SDK tool task has had time to settle.
        settled_sections = len(host.state.sections)
        await asyncio.sleep(0.5)
        assert len(host.state.sections) == settled_sections
        assert "LATE-TOOL-OUTPUT" not in all_section_text(host)

        pipe.send_text("next prompt\r")
        assert await asyncio.wait_for(prompt.get_input(), 2) == "next prompt"
        assert "LATE-TOOL-OUTPUT" not in all_section_text(host)
    finally:
        with suppress(Exception):
            await BackgroundProcessManager.terminate(background.shell_id)
        for pid in read_pids(pid_file) + read_pids(background_pids):
            with suppress(ProcessLookupError, PermissionError):
                os.kill(pid, signal.SIGKILL)


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["uncooperative", "grandchildren"])
async def test_escape_during_bang_shell_command_kills_tree(terminal, tmp_path, scenario):
    """``!cmd`` runs through ``run_operation``; Esc must stop the same tree."""
    from koder_agent.ui.host import TerminalOperationCancelledError

    prompt, host, _queue, pipe, _output = terminal
    pid_file = tmp_path / "pids"
    command, count = scenario_command(scenario, pid_file)
    notices: list[str] = []
    real_set_notice = host.set_notice

    def record_notice(slot, text):
        notices.append(text)
        real_set_notice(slot, text)

    host.set_notice = record_notice
    try:
        operation = asyncio.create_task(
            host.run_operation(shell_executor.execute_shell_command(command, timeout=120))
        )
        await until(
            lambda: (
                len(read_pids(pid_file)) >= count
                and all(pid_alive(pid) for pid in read_pids(pid_file))
            ),
            timeout=10,
        )
        pids = read_pids(pid_file)
        pipe.send_text("\x1b")
        with pytest.raises(TerminalOperationCancelledError):
            await asyncio.wait_for(operation, CANCEL_BOUND_SECONDS)
        assert "Cancelling command…" in notices
        async with asyncio.timeout(CANCEL_BOUND_SECONDS):
            while any(pid_alive(pid) for pid in pids):
                await asyncio.sleep(0.02)
        assert host.state.mode is InputMode.IDLE
        assert host.notice != "Cancelling command…"
        pipe.send_text("after\r")
        assert await asyncio.wait_for(prompt.get_input(), 2) == "after"
    finally:
        for pid in read_pids(pid_file):
            with suppress(ProcessLookupError, PermissionError):
                os.kill(pid, signal.SIGKILL)

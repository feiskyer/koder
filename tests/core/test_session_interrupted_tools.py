"""Journal of started tool calls so a killed process leaves an honest record."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from koder_agent.core.session import EnhancedSQLiteSession
from koder_agent.core.tool_interruption import (
    INTERRUPTED_TOOL_OUTPUT,
    is_interrupted_tool_output,
)
from koder_agent.harness.memory.compact import replayable_session_items


def _dead_pid() -> int:
    process = subprocess.Popen([sys.executable, "-c", "pass"])
    process.wait()
    return process.pid


@pytest.fixture
def session(tmp_path):
    created = EnhancedSQLiteSession("journal", db_path=str(tmp_path / "s.db"))
    yield created
    created.close()


@pytest.mark.asyncio
async def test_dead_process_call_is_closed_with_interrupted_pair_once(session):
    await session.add_items([{"role": "user", "content": "run it"}])
    await session.record_tool_call_started(
        "call_1", "run_shell", '{"command": "x"}', pid=_dead_pid()
    )

    assert await session.recover_interrupted_tool_calls() == ["call_1"]
    assert await session.recover_interrupted_tool_calls() == []

    items = await session.get_items()
    assert items[1:] == [
        {
            "type": "function_call",
            "call_id": "call_1",
            "name": "run_shell",
            "arguments": '{"command": "x"}',
        },
        {"type": "function_call_output", "call_id": "call_1", "output": INTERRUPTED_TOOL_OUTPUT},
    ]
    assert is_interrupted_tool_output(items[2]["output"])
    # The recovered pair is replayable, so the next provider request is valid.
    assert replayable_session_items(items) == items


@pytest.mark.asyncio
async def test_persisted_result_clears_journal_entry(session):
    await session.record_tool_call_started("call_2", "read_file", "{}", pid=_dead_pid())
    await session.add_items(
        [
            {"type": "function_call", "call_id": "call_2", "name": "read_file", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call_2", "output": "done"},
        ]
    )
    assert await session.recover_interrupted_tool_calls() == []
    assert len(await session.get_items()) == 2


@pytest.mark.asyncio
async def test_existing_result_is_never_duplicated_by_recovery(session, monkeypatch):
    # Simulate a crash between the SDK append and the journal cleanup.
    monkeypatch.setattr(session, "_clear_pending_tool_calls_sync", lambda _ids: None)
    await session.record_tool_call_started("call_3", "read_file", "{}", pid=_dead_pid())
    await session.add_items(
        [
            {"type": "function_call", "call_id": "call_3", "name": "read_file", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "call_3", "output": "done"},
        ]
    )
    assert await session.recover_interrupted_tool_calls() == []
    assert len(await session.get_items()) == 2


@pytest.mark.asyncio
async def test_other_live_process_call_is_left_alone(session, tmp_path):
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        await session.record_tool_call_started("call_4", "run_shell", "{}", pid=sleeper.pid)
        assert await session.recover_interrupted_tool_calls() == []
    finally:
        sleeper.kill()
        sleeper.wait()
    assert await session.recover_interrupted_tool_calls() == ["call_4"]


@pytest.mark.asyncio
async def test_own_process_call_is_recovered_at_run_boundary(session):
    await session.record_tool_call_started("call_5", "run_shell", "{}")
    assert await session.recover_interrupted_tool_calls() == ["call_5"]


@pytest.mark.asyncio
async def test_journal_is_scoped_to_session(tmp_path):
    db_path = str(tmp_path / "s.db")
    first = EnhancedSQLiteSession("first", db_path=db_path)
    second = EnhancedSQLiteSession("second", db_path=db_path)
    try:
        await first.record_tool_call_started("call_6", "run_shell", "{}", pid=_dead_pid())
        assert await second.recover_interrupted_tool_calls() == []
        assert await second.get_items() == []
        assert await first.recover_interrupted_tool_calls() == ["call_6"]
    finally:
        first.close()
        second.close()


def test_windows_liveness_probe_never_signals_the_process(monkeypatch):
    """On Windows os.kill(pid, 0) terminates the target, so it must not be used."""
    from koder_agent.core import session as session_module

    def forbidden_kill(*_args):
        raise AssertionError("os.kill must not be used as a probe on Windows")

    probed = []

    def fake_probe(pid):
        probed.append(pid)
        return pid == 4242

    monkeypatch.setattr(session_module, "_IS_WINDOWS", True)
    monkeypatch.setattr(session_module.os, "kill", forbidden_kill)
    monkeypatch.setattr(session_module, "_windows_pid_alive", fake_probe)

    assert session_module._pid_owned_elsewhere(4242) is True
    assert session_module._pid_owned_elsewhere(4243) is False
    assert session_module._pid_owned_elsewhere(os.getpid()) is False
    assert probed == [4242, 4243]


def test_windows_probe_failure_is_treated_as_not_alive(monkeypatch):
    from koder_agent.core import session as session_module

    def broken_probe(_pid):
        raise AttributeError("no WinDLL")

    monkeypatch.setattr(session_module, "_IS_WINDOWS", True)
    monkeypatch.setattr(session_module.os, "kill", lambda *_a: 1 / 0)
    monkeypatch.setattr(session_module, "_windows_pid_alive", broken_probe)
    assert session_module._pid_owned_elsewhere(4242) is False

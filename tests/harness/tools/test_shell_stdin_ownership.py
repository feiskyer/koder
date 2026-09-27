"""Captured-output commands must never borrow the composer's stdin."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from koder_agent.harness.tools import shell_executor


@pytest.mark.asyncio
@pytest.mark.parametrize("windows", [False, True])
async def test_foreground_commands_disconnect_terminal_stdin(monkeypatch, windows):
    process = SimpleNamespace(communicate=AsyncMock(return_value=(b"ok", b"")), returncode=0)
    spawn = AsyncMock(return_value=process)
    monkeypatch.setattr(shell_executor, "IS_WINDOWS", windows)
    monkeypatch.setattr(
        shell_executor.asyncio,
        "create_subprocess_exec" if windows else "create_subprocess_shell",
        spawn,
    )
    result = await shell_executor._run_foreground_unsandboxed("cat", timeout=2, session_id=None)
    assert result.output == "ok"
    assert spawn.call_args.kwargs.get("stdin") == asyncio.subprocess.DEVNULL


@pytest.mark.asyncio
async def test_foreground_reader_observes_eof_without_any_user_keystrokes():
    result = await shell_executor._run_foreground_unsandboxed(
        "cat; printf 'reader-exited\\n'", timeout=2, session_id=None
    )
    assert result.exit_code == 0
    assert result.output == "reader-exited"

"""SIGHUP/SIGTERM kill running foreground tool trees and still die by signal."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import textwrap
import time

import pytest

from koder_agent.harness import termination
from koder_agent.harness.tools import shell_executor

pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX signals")

_CHILD = textwrap.dedent("""
    import asyncio, signal, sys
    from koder_agent.harness import termination
    from koder_agent.harness.tools.shell_executor import execute_shell_command

    if sys.argv[2] == "ignore":
        signal.signal(signal.SIGHUP, signal.SIG_IGN)
    else:
        signal.signal(signal.SIGHUP, signal.SIG_DFL)
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
    termination.install_termination_handlers()
    asyncio.run(execute_shell_command(
        f"echo $$ > {sys.argv[1]}; exec sleep 60", timeout=120
    ))
    print("tool finished normally")
""")


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _run_until_tool_starts(tmp_path, mode: str) -> tuple[subprocess.Popen, int]:
    pid_file = tmp_path / "tool.pid"
    process = subprocess.Popen(
        [sys.executable, "-c", _CHILD, str(pid_file), mode],
        cwd=tmp_path,
        env={**os.environ, "HOME": str(tmp_path)},
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        if pid_file.exists() and pid_file.read_text().strip():
            return process, int(pid_file.read_text())
        assert process.poll() is None, process.communicate()
        time.sleep(0.05)
    process.kill()
    raise AssertionError("tool never started")


@pytest.mark.parametrize("signum", [signal.SIGHUP, signal.SIGTERM])
def test_signal_kills_foreground_tool_and_exits_by_signal(tmp_path, signum):
    process, tool_pid = _run_until_tool_starts(tmp_path, "default")
    try:
        process.send_signal(signum)
        stdout, _stderr = process.communicate(timeout=10)
        assert process.returncode == -signum, "exit must not be reported as normal"
        assert b"tool finished normally" not in stdout
        deadline = time.monotonic() + 5
        while _pid_alive(tool_pid) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not _pid_alive(tool_pid), "tool process survived koder"
    finally:
        process.kill()
        if _pid_alive(tool_pid):
            os.kill(tool_pid, signal.SIGKILL)


def test_ignored_hangup_is_left_ignored(tmp_path):
    """Under nohup (SIGHUP ignored) koder must not start dying on hangup."""
    process, tool_pid = _run_until_tool_starts(tmp_path, "ignore")
    try:
        process.send_signal(signal.SIGHUP)
        time.sleep(0.5)
        assert process.poll() is None
        assert _pid_alive(tool_pid)
    finally:
        process.kill()
        process.wait(timeout=10)
        if _pid_alive(tool_pid):
            os.kill(tool_pid, signal.SIGKILL)


@pytest.mark.asyncio
async def test_foreground_group_is_tracked_only_while_running(tmp_path, monkeypatch):
    monkeypatch.setattr(shell_executor, "get_execution_cwd", lambda: str(tmp_path))
    seen: list[set[int]] = []
    original = termination.register_foreground_group

    def spy(pid):
        pgid = original(pid)
        seen.append(termination.tracked_foreground_groups())
        return pgid

    monkeypatch.setattr(shell_executor, "register_foreground_group", spy)
    result = await shell_executor.execute_shell_command("true", timeout=10)
    assert result.status == "success"
    assert len(seen) == 1 and len(seen[0]) == 1
    assert os.getpgid(0) not in seen[0]
    assert termination.tracked_foreground_groups() == set()


def test_own_group_is_never_tracked():
    assert termination.register_foreground_group(os.getpid()) is None
    assert termination.tracked_foreground_groups() == set()

"""J08: cancelling foreground shell commands terminates the whole process tree.

Every fixture records real PIDs (the wrapper shell, trapped children and
grandchildren) and the assertions poll ``ps`` for them, so these tests prove
that the processes are gone rather than that a signal was merely sent.
"""

from __future__ import annotations

import asyncio
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from koder_agent.harness.tools import shell_executor
from koder_agent.harness.tools.shell_executor import (
    IS_WINDOWS,
    BackgroundProcessManager,
    execute_powershell_command,
    execute_shell_command,
)

pytestmark = pytest.mark.skipif(IS_WINDOWS, reason="process-group semantics are POSIX-only")

# A cancelled command must settle well inside this bound; the commands
# themselves would otherwise run for 30+ seconds.
CANCEL_BOUND_SECONDS = 5.0
LONG = 45


def pid_alive(pid: int) -> bool:
    """True while ``pid`` exists and is not a zombie awaiting its reaper."""
    stat = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True
    ).stdout.strip()
    return bool(stat) and not stat.startswith("Z")


def read_pids(path: Path) -> list[int]:
    if not path.exists():
        return []
    return [int(token) for token in path.read_text().split()]


async def wait_for_pids(path: Path, count: int, *, timeout: float = 10.0) -> list[int]:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        pids = read_pids(path)
        if len(pids) >= count and all(pid_alive(pid) for pid in pids):
            return pids
        await asyncio.sleep(0.02)
    raise AssertionError(f"fixture never reported {count} live PIDs: {read_pids(path)}")


async def wait_gone(pids: list[int], *, timeout: float = CANCEL_BOUND_SECONDS) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        alive = [pid for pid in pids if pid_alive(pid)]
        if not alive:
            return
        await asyncio.sleep(0.02)
    raise AssertionError(f"descendants survived cancellation: {alive}")


def reap_leftovers(pids: list[int]) -> None:
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass


@pytest.fixture(autouse=True)
def _host_execution(monkeypatch, tmp_path):
    """Run on the host (no sandbox) in a private cwd, independent of user settings."""
    monkeypatch.setattr(
        shell_executor, "resolve_sandbox_settings", lambda _cwd: SimpleNamespace(enabled=False)
    )
    monkeypatch.setattr(shell_executor, "get_execution_cwd", lambda: tmp_path)


async def cancel_and_measure(task: asyncio.Task) -> float:
    started = time.monotonic()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=CANCEL_BOUND_SECONDS + 5)
    return time.monotonic() - started


def fixture_commands(pids: Path) -> dict[str, tuple[str, int]]:
    """Commands keyed by scenario, with the number of PIDs each one records."""
    return {
        # (1) Slow but cooperative: default signal dispositions.
        "cooperative": (f"echo $$ >> {pids}; sleep {LONG}; echo late-output", 1),
        # (2) Uncooperative: every process ignores SIGINT/SIGTERM/SIGHUP.
        "uncooperative": (
            f"trap '' INT TERM HUP; echo $$ >> {pids}; "
            f'sh -c \'trap "" INT TERM HUP; echo $$ >> {pids}; '
            f"while :; do sleep 1; done' & "
            f"while :; do sleep 1; done",
            2,
        ),
        # (3) Grandchildren: backgrounded, double-forked (reparented to init)
        # and nohup'ed descendants that outlive their direct parent.
        "grandchildren": (
            f"echo $$ >> {pids}; "
            f"sh -c 'echo $$ >> {pids}; sleep {LONG}' & "
            f"(sh -c 'echo $$ >> {pids}; sleep {LONG}' &) ; "
            f"nohup sh -c 'trap \"\" INT TERM HUP; echo $$ >> {pids}; sleep {LONG}' "
            f">/dev/null 2>&1 & "
            f"wait",
            4,
        ),
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["cooperative", "uncooperative", "grandchildren"])
async def test_cancel_kills_whole_foreground_tree(tmp_path, scenario):
    pid_file = tmp_path / "pids"
    command, count = fixture_commands(pid_file)[scenario]
    task = asyncio.create_task(execute_shell_command(command, timeout=120))
    pids: list[int] = []
    try:
        pids = await wait_for_pids(pid_file, count)
        elapsed = await cancel_and_measure(task)
        assert elapsed < CANCEL_BOUND_SECONDS, f"cancel took {elapsed:.2f}s"
        await wait_gone(pids)
    finally:
        reap_leftovers(read_pids(pid_file))


@pytest.mark.asyncio
async def test_cancel_during_spawn_still_kills_the_tree(tmp_path, monkeypatch):
    """Esc can land while asyncio is still connecting the child's pipes.

    asyncio's own cleanup for a cancelled spawn SIGKILLs only the direct child
    and then waits for every pipe holder to exit, so a grandchild would keep the
    tool (and its turn settlement) alive for the command's whole duration.
    """
    pid_file = tmp_path / "pids"
    command, count = fixture_commands(pid_file)["uncooperative"]
    real_spawn = asyncio.create_subprocess_shell
    spawning = asyncio.Event()

    async def spawn_then_signal(*args, **kwargs):
        pending = real_spawn(*args, **kwargs)
        spawning.set()
        return await pending

    monkeypatch.setattr(asyncio, "create_subprocess_shell", spawn_then_signal)
    task = asyncio.create_task(execute_shell_command(command, timeout=120))
    try:
        await spawning.wait()
        # Block the loop (so the pipe connection cannot complete and the task
        # stays inside the spawn) until the trapped grandchild exists.
        deadline = time.monotonic() + 10
        while len(read_pids(pid_file)) < count and time.monotonic() < deadline:
            time.sleep(0.01)
        pids = read_pids(pid_file)
        assert len(pids) == count
        elapsed = await cancel_and_measure(task)
        assert elapsed < CANCEL_BOUND_SECONDS, f"cancel took {elapsed:.2f}s"
        await wait_gone(pids)
    finally:
        reap_leftovers(read_pids(pid_file))


@pytest.mark.asyncio
async def test_repeated_cancel_does_not_orphan_the_tree(tmp_path):
    """A second Esc/cancel during kill+drain must not abandon the cleanup."""
    pid_file = tmp_path / "pids"
    command, count = fixture_commands(pid_file)["grandchildren"]
    task = asyncio.create_task(execute_shell_command(command, timeout=120))
    try:
        pids = await wait_for_pids(pid_file, count)
        task.cancel()
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=CANCEL_BOUND_SECONDS + 5)
        await wait_gone(pids)
    finally:
        reap_leftovers(read_pids(pid_file))


@pytest.mark.asyncio
async def test_cancel_returns_even_if_an_escaped_descendant_holds_the_pipe(tmp_path):
    """A descendant that left the process group cannot wedge cancellation.

    It deliberately escaped (new session), so it is not ours to kill; the drain
    must still be bounded instead of waiting for its stdout to close.
    """
    pid_file = tmp_path / "pids"
    escapee = (
        "import os, sys, time\n"
        "if os.fork() == 0:\n"
        "    os.setsid()\n"
        f"    open({str(pid_file)!r}, 'a').write(f'{{os.getpid()}}\\n')\n"
        f"    time.sleep({LONG})\n"
    )
    command = f'echo $$ >> {pid_file}; {sys.executable} -c "{escapee}"; sleep {LONG}'
    task = asyncio.create_task(execute_shell_command(command, timeout=120))
    try:
        pids = await wait_for_pids(pid_file, 2)
        elapsed = await cancel_and_measure(task)
        assert elapsed < CANCEL_BOUND_SECONDS, f"cancel took {elapsed:.2f}s"
        await wait_gone(pids[:1])
    finally:
        reap_leftovers(read_pids(pid_file))


@pytest.mark.asyncio
async def test_foreground_cancel_does_not_kill_background_shells(tmp_path):
    bg_pids = tmp_path / "bg"
    background = await execute_shell_command(
        f"echo $$ >> {bg_pids}; sleep {LONG}", run_in_background=True
    )
    assert background.shell_id is not None
    fg_pids = tmp_path / "fg"
    command, count = fixture_commands(fg_pids)["grandchildren"]
    try:
        (bg_pid,) = await wait_for_pids(bg_pids, 1)
        task = asyncio.create_task(execute_shell_command(command, timeout=120))
        fg = await wait_for_pids(fg_pids, count)
        await cancel_and_measure(task)
        await wait_gone(fg)
        assert pid_alive(bg_pid)
        assert background.shell_id in BackgroundProcessManager.list_ids()
    finally:
        await BackgroundProcessManager.terminate(background.shell_id)
        reap_leftovers(read_pids(fg_pids) + read_pids(bg_pids))


@pytest.mark.asyncio
async def test_powershell_foreground_cancel_kills_the_process(tmp_path, monkeypatch):
    pid_file = tmp_path / "pids"
    fake = tmp_path / "pwsh"
    fake.write_text(
        "#!/bin/sh\n"
        "trap '' INT TERM HUP\n"
        f"echo $$ >> {pid_file}\n"
        f"sh -c 'echo $$ >> {pid_file}; sleep {LONG}' &\n"
        "wait\n"
    )
    fake.chmod(0o755)
    monkeypatch.setattr(shell_executor, "resolve_powershell_executable", lambda: str(fake))
    task = asyncio.create_task(execute_powershell_command("Start-Sleep 60", timeout=120))
    try:
        pids = await wait_for_pids(pid_file, 2)
        elapsed = await cancel_and_measure(task)
        assert elapsed < CANCEL_BOUND_SECONDS, f"cancel took {elapsed:.2f}s"
        await wait_gone(pids)
    finally:
        reap_leftovers(read_pids(pid_file))

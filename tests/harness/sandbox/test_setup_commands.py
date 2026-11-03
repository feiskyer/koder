"""SETUP command behavior with a real local SDK and workspace authority.

These tests do not claim version 1 Unix-local or Docker isolation. The local SDK
owns actual command processes and files; the control's backend termination is a
test adapter that closes that SDK workspace.
"""

from __future__ import annotations

import asyncio
import json
import os
import signal
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from agents.sandbox.errors import ExecTimeoutError

from koder_agent.harness.permissions.modes import PermissionMode
from koder_agent.harness.sandbox.audit import EventLog
from koder_agent.harness.sandbox.backend_control import BackendControlError
from koder_agent.harness.sandbox.config import BootstrapStep, SandboxConfigV1
from koder_agent.harness.sandbox.control import (
    ControlDeniedError,
    ExecutionPlan,
    StopResult,
    WorkspaceControl,
    WorkspaceIdentity,
)
from koder_agent.harness.sandbox.setup_commands import run_setup_command
from koder_agent.harness.session_env import set_session_env_var
from koder_agent.tools.permission_context import (
    reset_tool_permission_context,
    set_tool_permission_context,
)
from tests.harness.sandbox.test_sdk_binding import binding as binding


@pytest_asyncio.fixture
async def setup(binding, tmp_path, monkeypatch):
    runtime = binding.runtime
    await runtime.prepare()
    session = await runtime.workspace.start()
    root = Path(session.state.manifest.root)
    audit = EventLog(tmp_path / "setup-control.sqlite")
    records = []
    processes = {}
    spawn = asyncio.create_subprocess_exec

    async def tracked_spawn(*args, **kwargs):
        process = await spawn(*args, **kwargs)
        if kwargs.get("start_new_session"):
            processes[process.pid] = process
        return process

    # Record the public Process objects created by this test's SDK operations;
    # PID-only observations are not reused as authority after a process exits.
    monkeypatch.setattr(asyncio, "create_subprocess_exec", tracked_spawn)

    async def persist(record):
        records.append(record)

    async def terminate():
        for process in tuple(processes.values()):
            if process.returncode is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            await process.wait()
        await runtime.workspace.aclose()
        return StopResult(
            "confirmed-deleted", "test-owned processes and local SDK workspace closed"
        )

    owner = WorkspaceControl(
        WorkspaceIdentity("setup-runtime", runtime.history.session_id, "main", "setup-generation"),
        ExecutionPlan("local-test-adapter", runtime.digest, SandboxConfigV1(), "HostToolsOnly"),
        audit=audit,
        persist=persist,
        terminate=terminate,
    )
    await owner.begin_start()
    await owner.enter_setup()
    original_control, original_plan = runtime.control, runtime.execution_plan
    runtime.control, runtime.execution_plan = owner, owner.plan
    try:
        yield SimpleNamespace(
            **vars(binding),
            owner=owner,
            session=session,
            root=root,
            records=records,
            processes=processes,
        )
    finally:
        await owner.emergency_stop()
        await owner.aclose()
        await audit.aclose()
        runtime.control, runtime.execution_plan = original_control, original_plan


def command(code, *arguments, timeout=5, network="none"):
    return BootstrapStep(
        "command", network, argv=("python3", "-c", code, *arguments), timeout_seconds=timeout
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("exit_code", [0, 7])
async def test_command_returns_actual_exit_and_preserves_working_copy(setup, exit_code):
    env = setup
    target = env.root / "repo" / "created file.json"
    code = (
        "import json,sys; from pathlib import Path; "
        "Path(sys.argv[1]).write_text(json.dumps({'cwd':str(Path.cwd()),'arg':sys.argv[2]})); "
        f"raise SystemExit({exit_code})"
    )
    result = await run_setup_command(
        env.runtime,
        command(code, "${WORKSPACE}/repo/created file.json", "space and ' quote"),
    )
    assert result == exit_code
    assert json.loads(target.read_text()) == {
        "cwd": str(env.root / "repo"),
        "arg": "space and ' quote",
    }
    assert (env.root / "repo/sample.txt").read_text() == "before\n"
    assert (env.origin / "sample.txt").read_text() == "before\n"
    assert not (env.origin / target.name).exists()
    assert not env.owner._activities
    assert any(record["had_active_operations"] for record in env.records)


@pytest.mark.asyncio
async def test_command_uses_private_environment_file_and_cleans_it(setup, monkeypatch):
    env = setup
    value = "synthetic environment ' value"
    set_session_env_var(env.history.session_id, "SETUP_INPUT", value)
    calls = []
    execute = env.session.exec

    async def record(*args, **kwargs):
        calls.append((args, kwargs))
        return await execute(*args, **kwargs)

    monkeypatch.setattr(env.session, "exec", record)
    result = await run_setup_command(
        env.runtime,
        command(
            "import os; from pathlib import Path; Path('env.txt').write_text(os.environ['SETUP_INPUT'])"
        ),
    )
    assert result == 0
    assert (env.root / "repo/env.txt").read_text() == value
    assert value not in repr(calls)
    assert list((env.root / env.runtime._command_environment_directory).iterdir()) == []
    assert not env.owner._activities


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["proxy", "fetch"])
async def test_unsupported_step_rejected_before_session_or_permission(setup, monkeypatch, kind):
    env = setup
    start = AsyncMock(side_effect=AssertionError("rejected step borrowed session"))
    authorize = AsyncMock(side_effect=AssertionError("rejected step reached approval"))
    monkeypatch.setattr(env.runtime.workspace, "start", start)
    monkeypatch.setattr(env.runtime, "_authorize", authorize)
    step = (
        command("pass", network="proxy")
        if kind == "proxy"
        else BootstrapStep("fetch_artifact", "host_tools")
    )
    with pytest.raises(BackendControlError if kind == "proxy" else ValueError):
        await run_setup_command(env.runtime, step)
    start.assert_not_awaited()
    authorize.assert_not_awaited()


@pytest.mark.asyncio
async def test_current_tool_denial_prevents_command_and_environment(setup):
    env = setup
    token = set_tool_permission_context(
        env.permissions,
        approver=AsyncMock(),
        denied_tools={"run_shell": "setup explicitly denied"},
    )
    try:
        with pytest.raises(PermissionError, match="setup explicitly denied"):
            await run_setup_command(
                env.runtime, command("from pathlib import Path; Path('denied').touch()")
            )
    finally:
        reset_tool_permission_context(token)
    assert not (env.root / "repo/denied").exists()
    assert not (env.root / env.runtime._command_environment_directory).exists()
    assert not env.owner._activities


@pytest.mark.asyncio
async def test_epoch_changed_during_approval_never_starts_command(setup):
    env = setup
    env.permissions.mode = PermissionMode.DEFAULT
    approved = []

    async def approve(tool, args, decision):
        approved.append(tool)
        env.owner.revoke_access("changed-during-approval")
        return True

    token = set_tool_permission_context(env.permissions, approver=approve)
    try:
        with pytest.raises(ControlDeniedError):
            await run_setup_command(
                env.runtime, command("from pathlib import Path; Path('stale').touch()")
            )
    finally:
        reset_tool_permission_context(token)
    assert approved == ["run_shell"]
    assert not (env.root / "repo/stale").exists()
    assert not env.owner._activities


@pytest.mark.asyncio
async def test_package_paths_and_writable_setup_follow_command_approval(setup, monkeypatch):
    env = setup
    package = env.root / ".koder/capabilities/tools"
    package.mkdir(parents=True)
    events = []
    authorize = env.runtime._authorize

    async def approve(*args, **kwargs):
        await authorize(*args, **kwargs)
        events.append("approved")

    async def writable(package_id, recheck):
        assert package_id == "tools"
        recheck()
        events.append("writable")

    with monkeypatch.context() as scoped:
        scoped.setattr(env.runtime, "_authorize", approve)
        scoped.setattr(env.runtime, "package_path", AsyncMock(return_value=str(package)))
        scoped.setattr(
            env.runtime,
            "capability_packages",
            SimpleNamespace(
                enable_setup_writes=writable,
                packages={"tools": SimpleNamespace(root=".koder/capabilities/tools")},
            ),
        )
        result = await run_setup_command(
            env.runtime,
            command(
                "import sys; from pathlib import Path; Path(sys.argv[1]).write_text(str(Path.cwd()))",
                "${PACKAGE}/built.txt",
            ),
            package_id="tools",
        )
    assert result == 0 and events == ["approved", "writable"]
    assert (package / "built.txt").read_text() == str(package)


@pytest.mark.asyncio
@pytest.mark.parametrize("restriction", ["sibling", "explicit-deny", "custom-protected"])
async def test_package_setup_exception_preserves_other_metadata_and_explicit_denials(
    setup, monkeypatch, restriction
):
    env = setup
    relative = ".koder/capabilities/tools"
    package = env.root / relative
    package.mkdir(parents=True)
    sibling = package.parent / "other"
    sibling.mkdir()
    target = "../other/result" if restriction == "sibling" else "result"
    with monkeypatch.context() as scoped:
        if restriction == "explicit-deny":
            scoped.setattr(
                env.runtime, "policy", replace(env.runtime.policy, deny_write=(".koder",))
            )
        elif restriction == "custom-protected":
            scoped.setattr(
                env.runtime, "policy", replace(env.runtime.policy, protected_paths=(".koder",))
            )
        scoped.setattr(env.runtime, "package_path", AsyncMock(return_value=str(package)))
        writable = AsyncMock()
        scoped.setattr(
            env.runtime,
            "capability_packages",
            SimpleNamespace(
                packages={"tools": SimpleNamespace(root=relative)}, enable_setup_writes=writable
            ),
        )
        with pytest.raises(PermissionError, match="protected path"):
            await run_setup_command(
                env.runtime,
                BootstrapStep("command", "none", argv=("touch", target)),
                package_id="tools",
            )
        writable.assert_not_awaited()
        assert not (package / "result").exists() and not (sibling / "result").exists()


@pytest.mark.asyncio
async def test_invalid_command_timeout_leaves_no_private_environment(setup):
    env = setup
    set_session_env_var(env.history.session_id, "SETUP_INPUT", "synthetic")
    with pytest.raises(ValueError, match="timeout exceeds"):
        await run_setup_command(
            env.runtime, command("pass", timeout=env.owner.limits.max_command_timeout_seconds + 1)
        )
    assert not (env.root / env.runtime._command_environment_directory).exists()
    assert not env.owner._activities


async def started_pid(env):
    path = env.root / "repo/command.pid"
    async with asyncio.timeout(2):
        while True:
            if path.exists() and (value := path.read_text()).isdecimal():
                pid = int(value)
                group = os.getpgid(pid)
                assert group != os.getpgrp()
                assert group in env.processes
                return pid
            await asyncio.sleep(0.01)


async def process_gone(pid):
    async with asyncio.timeout(2):
        while True:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return
            await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_cancelled_command_cleans_environment_and_caller_stops_process(setup):
    env = setup
    set_session_env_var(env.history.session_id, "SETUP_INPUT", "synthetic")
    code = (
        "import os,time; from pathlib import Path; "
        "Path('command.pid').write_text(str(os.getpid())); "
        "time.sleep(10); Path('late').touch()"
    )
    task = asyncio.create_task(run_setup_command(env.runtime, command(code, timeout=20)))
    try:
        pid = await started_pid(env)
        assert env.owner._activities
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not (env.root / "repo/late").exists()
        assert list((env.root / env.runtime._command_environment_directory).iterdir()) == []
        assert not env.owner._activities
        # Cancellation of this SDK operation does not prove process termination.
        # Initial preparation/maintenance owns domain cleanup after the error.
        stopped = await env.owner.emergency_stop("setup-cancelled")
        assert stopped.status == "confirmed-deleted"
        await process_gone(pid)
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await env.owner.emergency_stop("test-cleanup")


@pytest.mark.asyncio
async def test_host_command_deadline_returns_observed_kill_exit_and_stops_process(setup):
    env = setup
    code = (
        "import os,time; from pathlib import Path; "
        "Path('command.pid').write_text(str(os.getpid())); "
        "time.sleep(10); Path('late').touch()"
    )
    task = asyncio.create_task(run_setup_command(env.runtime, command(code, timeout=0.5)))
    try:
        pid = await started_pid(env)
        assert await task in (-signal.SIGKILL, 128 + signal.SIGKILL)
        assert env.owner._stop_task is not None
        await env.owner._stop_task
        assert "command_deadline" in env.owner.lock_reasons
        await process_gone(pid)
        assert not (env.root / "repo/late").exists()
        assert not env.owner._activities
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await env.owner.emergency_stop("test-cleanup")


@pytest.mark.asyncio
async def test_sdk_timeout_exception_propagates_without_replay(setup, monkeypatch):
    env = setup
    now = env.owner._clock()
    # Isolate the actual SDK timeout from the separately tested host timer.
    monkeypatch.setattr(env.owner, "_clock", lambda: now)
    code = (
        "import os,time; from pathlib import Path; "
        "Path('command.pid').write_text(str(os.getpid())); "
        "time.sleep(10); Path('late').touch()"
    )
    task = asyncio.create_task(run_setup_command(env.runtime, command(code, timeout=0.5)))
    try:
        pid = await started_pid(env)
        with pytest.raises(ExecTimeoutError):
            await task
        await process_gone(pid)
        assert not (env.root / "repo/late").exists()
        assert not env.owner._activities
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await env.owner.emergency_stop("test-cleanup")


@pytest.mark.asyncio
async def test_failed_launch_cleans_actual_staged_environment(setup, monkeypatch):
    env = setup
    set_session_env_var(env.history.session_id, "SETUP_INPUT", "synthetic")
    execute = env.session.exec
    staged = []

    async def fail_launch(*args, **kwargs):
        if kwargs.get("shell") == ["sh", "-c"]:
            staged.extend((env.root / env.runtime._command_environment_directory).iterdir())
            raise RuntimeError("synthetic launch transport failure")
        return await execute(*args, **kwargs)

    monkeypatch.setattr(env.session, "exec", fail_launch)
    with pytest.raises(RuntimeError, match="launch transport failure"):
        await run_setup_command(env.runtime, command("pass"))
    assert len(staged) == 1 and not staged[0].exists()
    assert not env.owner._activities


@pytest.mark.asyncio
async def test_revocation_after_environment_staging_prevents_command(setup, monkeypatch):
    from koder_agent.harness.sandbox import setup_commands

    env = setup
    set_session_env_var(env.history.session_id, "SETUP_INPUT", "synthetic")
    prepare = setup_commands.prepare_command_environment
    staged = []

    async def revoke_after_staging(*args, **kwargs):
        wrapped, path = await prepare(*args, **kwargs)
        staged.append(env.root / path)
        env.owner.revoke_access("changed-during-launch")
        return wrapped, path

    monkeypatch.setattr(setup_commands, "prepare_command_environment", revoke_after_staging)
    with pytest.raises(ControlDeniedError):
        await run_setup_command(
            env.runtime, command("from pathlib import Path; Path('stale').touch()")
        )
    assert len(staged) == 1 and not staged[0].exists()
    assert not (env.root / "repo/stale").exists()
    assert not env.owner._activities


@pytest.mark.asyncio
async def test_command_concurrency_limit_precedes_environment_staging(setup):
    env = setup
    set_session_env_var(env.history.session_id, "SETUP_INPUT", "synthetic")
    activities = []
    try:
        for _ in range(env.owner.limits.max_concurrent_commands):
            activities.append(await env.owner.begin_activity(command=True, timeout=5))
        with pytest.raises(ControlDeniedError, match="concurrency limit"):
            await run_setup_command(env.runtime, command("pass"))
        assert not (env.root / env.runtime._command_environment_directory).exists()
    finally:
        for activity in activities:
            await env.owner.end_activity(activity)


@pytest.mark.asyncio
async def test_read_only_policy_refuses_mutation_before_command_approval(setup, monkeypatch):
    env = setup
    authorize = AsyncMock(side_effect=AssertionError("read-only mutation reached approval"))
    with monkeypatch.context() as scoped:
        scoped.setattr(env.runtime, "policy", replace(env.runtime.policy, mode="read-only"))
        scoped.setattr(env.runtime, "_authorize", authorize)
        with pytest.raises(PermissionError, match="read-only"):
            await run_setup_command(
                env.runtime,
                BootstrapStep("command", "none", argv=("touch", "readonly-denied")),
            )
    authorize.assert_not_awaited()
    assert not (env.root / "repo/readonly-denied").exists()


@pytest.mark.asyncio
async def test_setup_command_cannot_run_with_a_run_phase_admission(setup, monkeypatch):
    env = setup

    async def done():
        pass

    await env.owner.seal_setup(cleanup_processes=done, apply_run_policy=done)
    with monkeypatch.context() as scoped:
        start = AsyncMock(side_effect=AssertionError("RUN command borrowed compute"))
        scoped.setattr(env.runtime.workspace, "start", start)
        with pytest.raises(ControlDeniedError):
            await run_setup_command(env.runtime, command("pass"))
        start.assert_not_awaited()

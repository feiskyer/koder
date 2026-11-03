from __future__ import annotations

import asyncio
import io
import json
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from agents.sandbox.sandboxes.unix_local import UnixLocalSandboxClient

from koder_agent.harness.checkpoint import CheckpointStore, WorkspaceCheckpointStore
from koder_agent.harness.permissions.modes import PermissionMode
from koder_agent.harness.permissions.persistence import PermissionStore
from koder_agent.harness.permissions.service import PermissionService
from koder_agent.harness.sandbox.audit import EventLog
from koder_agent.harness.sandbox.control import StopResult, WorkspaceControl, WorkspaceIdentity
from koder_agent.harness.sandbox.manifest import prepare_manifest
from koder_agent.harness.sandbox.sdk_binding import ManagedSandbox
from koder_agent.harness.sandbox.sessions import SandboxWorkspace
from koder_agent.harness.sandbox.workspace_io import WorkspaceFiles
from koder_agent.harness.sandbox_settings import resolve_sandbox_policy
from koder_agent.tools.file_state import ReadFileState
from koder_agent.tools.permission_context import (
    reset_tool_permission_context,
    set_tool_permission_context,
)


@pytest_asyncio.fixture
async def operation(tmp_path, monkeypatch):
    origin = tmp_path / "project"
    (origin / ".koder").mkdir(parents=True)
    (origin / "sample.txt").write_text("before\n")
    (origin / ".koder/settings.json").write_text(
        json.dumps({"sandbox": {"version": 1, "enabled": True, "backend": "docker"}})
    )
    monkeypatch.chdir(origin)
    policy = resolve_sandbox_policy(origin)
    runtime = ManagedSandbox(
        origin=origin,
        history=SimpleNamespace(session_id="operation-admission"),
        state=SimpleNamespace(policy=policy, backend="docker"),
        allowed_tools=[
            SimpleNamespace(name=name)
            for name in ("read_file", "write_file", "edit_file", "run_shell", "shell_output")
        ],
        data_root=tmp_path / "state",
        control_runtime=SimpleNamespace(),
    )

    async def done(*args):
        pass

    async def terminate():
        return StopResult("confirmed-deleted", "synthetic")

    prepared = await prepare_manifest(
        origin=origin, staging_parent=tmp_path / "inputs", authorize_read=done
    )
    prepared.manifest.root = str(tmp_path / "compute")
    workspace = SandboxWorkspace(
        client=UnixLocalSandboxClient(inherit_host_environment=False), manifest=prepared.manifest
    )
    runtime.prepared, runtime.workspace = prepared, workspace
    runtime.prepare = AsyncMock()
    audit = EventLog(tmp_path / "audit.sqlite")
    owner = WorkspaceControl(
        WorkspaceIdentity("test", "operation-admission", "main", "generation"),
        runtime._declared_execution_plan(),
        audit=audit,
        persist=done,
        terminate=terminate,
    )
    runtime.control = owner
    runtime.files = WorkspaceFiles(
        workspace=workspace,
        prepared=prepared,
        read_state=ReadFileState(),
        checkpoints=WorkspaceCheckpointStore("operation", root=tmp_path / "checkpoints"),
        authorize=runtime._authorize,
        authorize_export=runtime._host_authorize,
        operation_scope=runtime.operation_scope,
    )
    await owner.begin_start()
    await owner.enter_setup()
    await owner.seal_setup(cleanup_processes=done, apply_run_policy=done)
    session = await workspace.start()
    permissions = PermissionService.default(
        workspace_root=origin,
        mode=PermissionMode.DEFAULT,
        store=PermissionStore(tmp_path / "host-permissions.json"),
    )
    for name in runtime.allowed:
        permissions.add_rule(name, "ask", "*")
    try:
        yield SimpleNamespace(
            runtime=runtime,
            owner=owner,
            permissions=permissions,
            session=session,
            origin=origin,
            compute=tmp_path / "compute",
            root=tmp_path,
        )
    finally:
        await owner.emergency_stop()
        await owner.aclose()
        await workspace.aclose()
        await audit.aclose()
        prepared.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["patch", "read", "rewind", "export", "stdin"])
@pytest.mark.parametrize("transition", ["allow", "lock", "lock-clear"])
async def test_approval_keeps_operation_epoch_and_blocks_stale_effects(
    operation, action, transition
):
    runtime, owner = operation.runtime, operation.owner
    entered, release = asyncio.Event(), asyncio.Event()

    async def approve(tool, args, decision):
        if action != "export" or tool == "write_file":
            entered.set()
            await release.wait()
        return True

    token = set_tool_permission_context(operation.permissions, approver=approve)
    task = None
    try:
        if action == "read":
            authorize = runtime.files.authorize

            async def pending_read(tool, args):
                await authorize(tool, args)
                entered.set()
                await release.wait()

            runtime.files.authorize = pending_read
        if action == "rewind":
            runtime.files.checkpoints.record_content("repo/sample.txt", 2, b"older\n")
        if action == "export":
            await operation.session.write("repo/sample.txt", io.BytesIO(b"remote change\n"))
        if action == "stdin":
            started = await operation.session.pty_exec_start(
                'read line; printf "%s" "$line" > repo/stdin.txt',
                shell=["sh", "-c"],
                tty=True,
                yield_time_s=0,
            )
            runtime._processes[started.process_id] = "read line"

        async def invoke():
            if action == "patch":
                return await runtime.files.apply_patch(
                    "*** Begin Patch\n*** Add File: result.txt\n+approved\n*** End Patch\n"
                )
            if action == "read":
                return await runtime.files.read("sample.txt")
            if action == "rewind":
                return await runtime.files.rewind(1)
            if action == "export":
                return await runtime.files.export(
                    ["sample.txt"],
                    host_checkpoints=CheckpointStore("host", root=operation.root / "checkpoints"),
                )
            tool = next(tool for tool in runtime.tools if tool.name == "write_stdin")
            result = await tool.on_invoke_tool(
                None, json.dumps({"session_id": started.process_id, "chars": "approved\n"})
            )
            if transition != "allow":
                assert "Error:" in result or "denied" in result.lower() or "authority" in result
            return result

        task = asyncio.create_task(invoke())
        await asyncio.wait_for(entered.wait(), 3)
        if transition != "allow":
            await owner.lock_network("operator_lock")
            if transition == "lock-clear":
                await owner.clear_lock("operator_lock")
        release.set()
        if transition != "allow" and action != "stdin":
            with pytest.raises(PermissionError):
                await asyncio.wait_for(task, 3)
        else:
            await asyncio.wait_for(task, 3)
        allowed = transition == "allow"
        assert (operation.compute / "repo/result.txt").exists() is (allowed and action == "patch")
        assert (operation.compute / "repo/stdin.txt").exists() is (allowed and action == "stdin")
        assert (operation.origin / "sample.txt").read_text() == (
            "remote change\n" if allowed and action == "export" else "before\n"
        )
        if action == "rewind":
            assert (operation.compute / "repo/sample.txt").read_text() == (
                "older\n" if allowed else "before\n"
            )
    finally:
        release.set()
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)
        reset_tool_permission_context(token)


@pytest.mark.asyncio
async def test_batch_cannot_recapture_epoch_between_authorizations(operation):
    runtime = operation.runtime
    original = runtime.files.authorize

    async def authorize(tool, args):
        await original(tool, args)
        await operation.owner.lock_network("operator_lock")
        await operation.owner.clear_lock("operator_lock")

    runtime.files.authorize = authorize
    operation.permissions.mode = PermissionMode.BYPASS
    token = set_tool_permission_context(operation.permissions)
    try:
        with pytest.raises(PermissionError):
            await runtime.files.apply_patch(
                "*** Begin Patch\n*** Add File: a.txt\n+a\n*** Add File: b.txt\n+b\n*** End Patch\n"
            )
        assert not (operation.compute / "repo/a.txt").exists()
        assert not (operation.compute / "repo/b.txt").exists()
    finally:
        reset_tool_permission_context(token)


@pytest.mark.asyncio
async def test_export_rechecks_original_ticket_after_staged_bytes_load(operation, monkeypatch):
    from koder_agent.harness.sandbox import workspace_io

    entered, release = threading.Event(), threading.Event()
    original = workspace_io._candidate_bytes

    def pending_candidate(*args):
        data = original(*args)
        entered.set()
        assert release.wait(3)
        return data

    monkeypatch.setattr(workspace_io, "_candidate_bytes", pending_candidate)
    await operation.session.write("repo/sample.txt", io.BytesIO(b"remote change\n"))
    operation.permissions.mode = PermissionMode.BYPASS
    token = set_tool_permission_context(operation.permissions)
    task = asyncio.create_task(
        operation.runtime.files.export(
            ["sample.txt"],
            host_checkpoints=CheckpointStore("host", root=operation.root / "checkpoints"),
        )
    )
    try:
        assert await asyncio.to_thread(entered.wait, 3)
        await operation.owner.lock_network("operator_lock")
        await operation.owner.clear_lock("operator_lock")
        release.set()
        with pytest.raises(PermissionError):
            await task
        assert (operation.origin / "sample.txt").read_text() == "before\n"
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
        reset_tool_permission_context(token)


@pytest.mark.asyncio
@pytest.mark.parametrize("transition", ["allow", "deadline", "lock"])
async def test_closing_memory_operation_uses_bounded_preservation_lease(
    operation, monkeypatch, transition
):
    owner, runtime = operation.owner, operation.runtime
    entered, release = asyncio.Event(), asyncio.Event()

    async def approve(*args):
        entered.set()
        await release.wait()
        return True

    await owner.begin_close(preservation_timeout_seconds=5)
    closing = runtime._closing_compute.set(True)
    permission = set_tool_permission_context(operation.permissions, approver=approve)
    task = asyncio.create_task(
        runtime.files.apply_patch(
            "*** Begin Patch\n*** Add File: memory.txt\n+preserved\n*** End Patch\n"
        )
    )
    try:
        await asyncio.wait_for(entered.wait(), 3)
        if transition == "deadline":
            clock = owner._clock
            monkeypatch.setattr(owner, "_clock", lambda: clock() + 10)
        elif transition == "lock":
            await owner.lock_network("operator_lock")
        release.set()
        if transition != "allow":
            with pytest.raises(PermissionError, match="preservation"):
                await task
        else:
            assert await task == "Done!"
        assert (operation.compute / "repo/memory.txt").exists() is (transition == "allow")
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
        reset_tool_permission_context(permission)
        runtime._closing_compute.reset(closing)


@pytest.mark.asyncio
async def test_command_rechecks_after_async_policy_validation(operation, monkeypatch):
    from koder_agent.harness.sandbox import sdk_binding
    from koder_agent.harness.tools import shell_executor

    runtime = operation.runtime
    calls = 0

    async def check_policy():
        nonlocal calls
        calls += 1
        if calls == 2:
            await operation.owner.lock_network("operator_lock")
            await operation.owner.clear_lock("operator_lock")

    monkeypatch.setattr(runtime, "check_policy", check_policy)
    monkeypatch.setattr(runtime, "_authorize", AsyncMock())
    monkeypatch.setattr(sdk_binding, "is_excluded_command", lambda *args, **kwargs: True)
    execute = AsyncMock(return_value=SimpleNamespace(output="", exit_code=0))
    monkeypatch.setattr(shell_executor, "execute_shell_command", execute)
    with pytest.raises(PermissionError), runtime.invocation(None):
        await runtime._command("printf changed > host.txt", None, False, 1000, 1000, 5)
    execute.assert_not_awaited()

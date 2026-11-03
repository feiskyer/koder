from __future__ import annotations

import asyncio
import json
import os
import shlex
import signal
import socket
import sys
import tarfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from agents import Model, ModelResponse, Runner, Usage
from agents.testing import ScriptedModel, assistant_message, function_call
from openai.types.responses import (
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputText,
)

from koder_agent.core.scheduler import AgentScheduler
from koder_agent.core.session import EnhancedSQLiteSession
from koder_agent.harness.permissions.modes import PermissionMode
from koder_agent.harness.permissions.persistence import PermissionStore
from koder_agent.harness.permissions.service import PermissionService
from koder_agent.harness.sandbox.sdk_binding import ManagedSandbox
from koder_agent.tools.permission_context import (
    reset_tool_permission_context,
    set_tool_permission_context,
)


@pytest_asyncio.fixture
async def binding(tmp_path, monkeypatch):
    if sys.platform == "win32":
        pytest.skip("local binding integration requires POSIX")
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    origin = tmp_path / "origin"
    origin.mkdir()
    (origin / "sample.txt").write_text("before\n")
    (origin / ".koder").mkdir()
    settings = origin / ".koder" / "settings.local.json"
    settings.write_text(
        json.dumps({"sandbox": {"enabled": True, "backend": "unix-local", "networkAccess": True}})
    )
    monkeypatch.chdir(origin)
    permissions = PermissionService.default(
        workspace_root=origin,
        mode=PermissionMode.ACCEPT_EDITS,
        store=PermissionStore(tmp_path / "host-permissions.json"),
    )
    approvals = []

    async def approve(tool, args, decision):
        approvals.append((tool, args, decision))
        return True

    token = set_tool_permission_context(permissions, approver=approve)
    history = EnhancedSQLiteSession("sandbox-fixture", db_path=tmp_path / "history.db")
    allowed = [
        SimpleNamespace(name=name)
        for name in (
            "read_file",
            "write_file",
            "edit_file",
            "run_shell",
            "shell_output",
            "list_directory",
        )
    ]
    runtime = await ManagedSandbox.from_settings(
        origin=origin, history=history, allowed_tools=allowed, data_root=tmp_path / "runtime"
    )

    async def invoke(name, args):
        tool = next(tool for tool in runtime.tools if tool.name == name)
        return await tool.on_invoke_tool(None, json.dumps(args))

    try:
        yield SimpleNamespace(
            runtime=runtime,
            history=history,
            origin=origin,
            permissions=permissions,
            approvals=approvals,
            invoke=invoke,
            settings=settings,
        )
    finally:
        await runtime.aclose()
        history.close()
        reset_tool_permission_context(token)


@pytest.mark.asyncio
async def test_bound_tools_read_patch_and_execute_in_one_remote_workspace(binding):
    result = await binding.invoke("read_file", {"path": "sample.txt"})
    assert "before" in result
    result = await binding.invoke(
        "apply_patch",
        {
            "patch": "*** Begin Patch\n*** Update File: sample.txt\n@@\n-before\n+after\n*** End Patch\n"
        },
    )
    assert result == "Done!"
    result = json.loads(await binding.invoke("exec_command", {"cmd": "cat sample.txt"}))
    assert "after" in result["output"]
    assert (binding.origin / "sample.txt").read_text() == "before\n"
    await binding.runtime.export(["sample.txt"])
    assert (binding.origin / "sample.txt").read_text() == "after\n"


@pytest.mark.asyncio
async def test_startup_rejection_survives_managed_cleanup(binding, monkeypatch):
    from koder_agent.harness.sandbox import sdk_binding
    from koder_agent.harness.sandbox.backend_control import BackendControlError
    from koder_agent.harness.sandbox.sessions import SandboxSessionError, SandboxWorkspace

    client = SimpleNamespace(create=AsyncMock(side_effect=BackendControlError("image rejected")))
    monkeypatch.setattr(
        sdk_binding, "create_backend_client_and_options", lambda *_args, **_kwargs: (client, None)
    )
    runtime = binding.runtime
    with pytest.raises(
        SandboxSessionError, match="sandbox startup failed \\(BackendControlError\\)"
    ):
        try:
            await runtime.prepare()
        finally:
            await runtime.aclose()
    assert isinstance(runtime.workspace, SandboxWorkspace)
    client.create.assert_awaited_once()
    assert runtime.workspace._lifetime.done()
    assert runtime.workspace._close_task.done()
    assert not (runtime.data_root / "state.json").exists()
    assert not list((runtime.data_root / "inputs").iterdir())


@pytest.mark.asyncio
async def test_stop_before_compute_creation_cancels_pending_preparation(binding):
    entered, release = asyncio.Event(), asyncio.Event()
    created = []

    async def delayed_preparation():
        entered.set()
        await release.wait()
        created.append("compute")

    runtime = binding.runtime
    runtime._preparing = asyncio.create_task(delayed_preparation())
    await entered.wait()
    result = await runtime._terminate_compute()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await runtime._preparing
    assert result.status == "confirmed-deleted"
    assert not created
    assert runtime.closed


@pytest.mark.asyncio
async def test_export_saves_each_baseline_and_snapshot_revision_in_runtime_record(binding):
    import hashlib

    runtime = binding.runtime
    await binding.invoke("exec_command", {"cmd": "printf exported > sample.txt"})
    await runtime.export(["sample.txt"])
    record = json.loads((runtime.data_root / "state.json").read_text())
    assert (
        record["imported"]["repo/sample.txt"]["sha256"] == hashlib.sha256(b"exported").hexdigest()
    )
    assert record["content"]["revision"] == 1
    assert record["content"]["exports"][0]["items"][0]["status"] == "applied"
    descriptor = await runtime.snapshot()
    record = json.loads((runtime.data_root / "state.json").read_text())
    assert record["snapshots"][descriptor["id"]]["content_revision"] == 1


@pytest.mark.asyncio
async def test_export_baseline_survives_close_and_recovery(binding):
    from tests.harness.sandbox.test_recovery import invoke, new_runtime

    runtime = binding.runtime
    await binding.invoke("exec_command", {"cmd": "printf exported > sample.txt"})
    await runtime.export(["sample.txt"])
    await runtime.aclose()
    resumed = await new_runtime(binding, data_root=runtime.data_root)
    try:
        assert "exported" in await invoke(resumed, "read_file", path="sample.txt")
        assert not resumed.files.content.reconciliation_required
        await resumed.export(["sample.txt"])
        assert (binding.origin / "sample.txt").read_text() == "exported"
    finally:
        await resumed.aclose()


@pytest.mark.asyncio
async def test_old_snapshot_cannot_export_new_baseline_even_after_another_close(binding):
    from tests.harness.sandbox.test_recovery import invoke, new_runtime

    runtime = binding.runtime
    await runtime.prepare()
    old = await runtime.snapshot()
    await binding.invoke("exec_command", {"cmd": "printf exported > sample.txt"})
    await runtime.export(["sample.txt"])
    await runtime.aclose()
    resumed = await new_runtime(binding, data_root=runtime.data_root)
    try:
        await resumed.recover(old["id"])
        assert "before" in await invoke(resumed, "read_file", path="sample.txt")
        assert resumed.files.content.reconciliation_required
        with pytest.raises(ValueError, match="reconciliation-required"):
            await resumed.export(["sample.txt"])
        await resumed.snapshot()
    finally:
        await resumed.aclose()
    resumed_again = await new_runtime(binding, data_root=runtime.data_root)
    try:
        await resumed_again.prepare()
        assert resumed_again.files.content.reconciliation_required
        with pytest.raises(ValueError, match="reconciliation-required"):
            await resumed_again.export(["sample.txt"])
        assert (binding.origin / "sample.txt").read_text() == "exported"
    finally:
        await resumed_again.aclose()


@pytest.mark.asyncio
async def test_snapshot_revision_is_captured_before_a_concurrent_export(binding, monkeypatch):
    runtime = binding.runtime
    await runtime.prepare()
    captured = asyncio.Event()
    release = asyncio.Event()
    checkpoint = runtime.snapshot_store.checkpoint

    async def delayed_checkpoint(session):
        snapshot = await checkpoint(session)
        captured.set()
        await release.wait()
        return snapshot

    monkeypatch.setattr(runtime.snapshot_store, "checkpoint", delayed_checkpoint)
    snapshot_task = asyncio.create_task(runtime.snapshot())
    export_task = None
    try:
        await asyncio.wait_for(captured.wait(), 3)
        await binding.invoke("exec_command", {"cmd": "printf exported > sample.txt"})
        export_task = asyncio.create_task(runtime.export(["sample.txt"]))
        done, _ = await asyncio.wait((export_task,), timeout=0.05)
        assert not done
        assert (binding.origin / "sample.txt").read_text() == "before\n"
        release.set()
        descriptor = await snapshot_task
        await export_task
        record = json.loads((runtime.data_root / "state.json").read_text())
        assert record["snapshots"][descriptor["id"]]["content_revision"] == 0
        assert record["content"]["revision"] == 1
        assert (binding.origin / "sample.txt").read_text() == "exported"
    finally:
        release.set()
        await asyncio.gather(
            snapshot_task, *([export_task] if export_task else []), return_exceptions=True
        )


@pytest.mark.asyncio
async def test_workspace_commands_receive_current_session_environment(binding):
    from koder_agent.harness.session_env import (
        clear_session_env,
        delete_session_env_var,
        set_session_env_var,
    )

    set_session_env_var(binding.history.session_id, "WORKSPACE_INPUT", "first")
    result = json.loads(
        await binding.invoke("exec_command", {"cmd": 'printf "%s" "${WORKSPACE_INPUT-unset}"'})
    )
    assert result["output"] == "first"
    set_session_env_var(binding.history.session_id, "WORKSPACE_INPUT", "second")
    await binding.runtime.run_config()
    result = json.loads(
        await binding.invoke("exec_command", {"cmd": 'printf "%s" "$WORKSPACE_INPUT"'})
    )
    assert result["output"] == "second"
    delete_session_env_var(binding.history.session_id, "WORKSPACE_INPUT")
    result = json.loads(
        await binding.invoke("exec_command", {"cmd": 'printf "%s" "${WORKSPACE_INPUT-unset}"'})
    )
    assert result["output"] == "unset"
    set_session_env_var(binding.history.session_id, "WORKSPACE_INPUT", "cleared")
    clear_session_env(binding.history.session_id)
    result = json.loads(
        await binding.invoke("exec_command", {"cmd": 'printf "%s" "${WORKSPACE_INPUT-unset}"'})
    )
    assert result["output"] == "unset"


@pytest.mark.asyncio
@pytest.mark.parametrize("entrypoint", ["shell", "skill"])
async def test_explicit_workloads_merge_defaults_and_current_session_values(binding, entrypoint):
    from koder_agent.harness.session_env import set_session_env_var

    runtime = binding.runtime
    await runtime.prepare()
    previous = runtime.backend_control
    runtime.backend_control = SimpleNamespace(
        workload_environment={"DEFAULT_INPUT": "image", "HOME": "/default", "PATH": "/bin"}
    )
    set_session_env_var(binding.history.session_id, "HOME", "/session-home")
    set_session_env_var(binding.history.session_id, "PATH", "/usr/bin:/bin")
    command = 'printf "%s|%s|%s" "$DEFAULT_INPUT" "$HOME" "$PATH"'
    try:
        if entrypoint == "shell":
            result = json.loads(await binding.invoke("exec_command", {"cmd": command}))["output"]
        else:
            result = (await runtime.execute_owned_argv(["sh", "-c", command])).stdout.decode()
        assert result == "image|/session-home|/usr/bin:/bin"
    finally:
        runtime.backend_control = previous


@pytest.mark.asyncio
async def test_workload_environment_reserves_only_phase_credentials_and_proxy(binding, monkeypatch):
    from koder_agent.harness.session_env import set_session_env_var

    runtime = binding.runtime
    with monkeypatch.context() as patch:
        patch.setattr(runtime, "control", object())
        patch.setattr(
            runtime,
            "backend_control",
            SimpleNamespace(workload_environment={"PATH": "/image/bin", "HOME": "/image/home"}),
        )
        patch.setattr(
            runtime,
            "phase_environment",
            AsyncMock(
                return_value={
                    "TOKEN": "marker",
                    "HTTP_PROXY": "proxy",
                    "SSL_CERT_FILE": "ca",
                    "NODE_EXTRA_CA_CERTS": "ca",
                }
            ),
        )
        set_session_env_var(binding.history.session_id, "HOME", "/session/home")
        values = await runtime.workload_environment({"PATH": "/package/bin"})
        assert values == {
            "PATH": "/package/bin",
            "HOME": "/session/home",
            "TOKEN": "marker",
            "HTTP_PROXY": "proxy",
            "SSL_CERT_FILE": "ca",
            "NODE_EXTRA_CA_CERTS": "ca",
        }
        for name in ("TOKEN", "HTTP_PROXY", "SSL_CERT_FILE", "NODE_EXTRA_CA_CERTS"):
            with pytest.raises(ValueError, match="credentials/proxy"):
                await runtime.workload_environment({name: "override"})


@pytest.mark.asyncio
async def test_session_environment_is_data_and_stays_out_of_commands_and_snapshots(
    binding, monkeypatch
):
    from koder_agent.harness.session_env import session_env_file, set_session_env_var

    value = "sensitive value '$HOME'; $(touch injected)"
    set_session_env_var(binding.history.session_id, "SESSION_API_KEY", value)
    assert session_env_file(binding.history.session_id).stat().st_mode & 0o777 == 0o600
    monkeypatch.setenv("OPAQUE_HOST_SECRET", "host-only-secret")
    set_session_env_var("another-session", "OTHER_SESSION_VALUE", "other-session-secret")
    await binding.runtime.prepare()
    session = await binding.runtime.workspace.start()
    original = session.pty_exec_start

    async def observe(*args, **kwargs):
        assert "sensitive value" not in str(args)
        assert len(await session.ls(binding.runtime._command_environment_directory)) == 1
        # Snapshot while the environment file still exists, before the child consumes it.
        snapshot = await binding.runtime.snapshot()
        with tarfile.open(Path(snapshot["base_path"]) / f"{snapshot['id']}.tar") as archive:
            assert not any(
                name.removeprefix("./").split("/")[0]
                == binding.runtime._command_environment_directory
                for name in archive.getnames()
            )
            for member in archive.getmembers():
                if member.isfile():
                    with archive.extractfile(member) as stream:
                        assert value.encode() not in stream.read(), member.name
        return await original(*args, **kwargs)

    monkeypatch.setattr(session, "pty_exec_start", observe)
    result = json.loads(
        await binding.invoke(
            "exec_command",
            {
                "cmd": 'printf "%s|%s|%s" "$SESSION_API_KEY" "${OPAQUE_HOST_SECRET-unset}" "${OTHER_SESSION_VALUE-unset}"'
            },
        )
    )
    assert result["output"] == value + "|unset|unset"
    assert await binding.runtime.files._read_bytes("repo/injected") is None
    assert await binding.runtime.files._read_bytes("injected") is None
    assert await session.ls(binding.runtime._command_environment_directory) == []
    assert value not in (binding.runtime.data_root / "state.json").read_text()


@pytest.mark.asyncio
async def test_running_command_keeps_its_start_environment(binding):
    from koder_agent.harness.session_env import set_session_env_var

    set_session_env_var(binding.history.session_id, "WORKSPACE_INPUT", "first")
    code = "import os; print('READY',flush=True); input(); print(os.environ['WORKSPACE_INPUT'],flush=True)"
    started = json.loads(
        await binding.invoke(
            "exec_command", {"cmd": "python3 -c " + shlex.quote(code), "tty": True, "timeout": 10}
        )
    )
    assert "READY" in started["output"] and started["session_id"] is not None, started
    set_session_env_var(binding.history.session_id, "WORKSPACE_INPUT", "second")
    await binding.runtime.run_config()
    finished = json.loads(
        await binding.invoke("write_stdin", {"session_id": started["session_id"], "chars": "\n"})
    )
    assert "first" in finished["output"] and "second" not in finished["output"], finished


@pytest.mark.asyncio
async def test_e2b_pty_replaces_its_interactive_parent_and_reports_command_exit(
    binding, monkeypatch
):
    await binding.runtime.prepare()
    session = await binding.runtime.workspace.start()
    original = session.pty_exec_start
    binding.runtime.state = replace(binding.runtime.state, backend="e2b")

    async def interactive_parent(*args, shell=True, user=None, **options):
        command = shlex.join(str(arg) for arg in args)
        if shell:
            command = shlex.join(
                [*(shell if isinstance(shell, list) else ["sh", "-lc"]), str(args[0])]
            )
        assert user is None
        return await original(
            command + "; printf PARENT_STILL_RUNNING; sleep 30",
            shell=["sh", "-c"],
            **options,
        )

    monkeypatch.setattr(session, "pty_exec_start", interactive_parent)
    result = json.loads(await binding.invoke("exec_command", {"cmd": "exit 7", "tty": True}))
    assert result["exit_code"] == 7 and result["session_id"] is None, result
    assert "PARENT_STILL_RUNNING" not in result["output"]


@pytest.mark.asyncio
async def test_synchronous_commands_receive_session_environment(binding, monkeypatch):
    from koder_agent.harness.session_env import set_session_env_var

    set_session_env_var(binding.history.session_id, "WORKSPACE_INPUT", "synchronous")
    await binding.runtime.prepare()
    session = await binding.runtime.workspace.start()
    monkeypatch.setattr(session, "supports_pty", lambda: False)
    result = json.loads(
        await binding.invoke(
            "exec_command", {"cmd": 'printf "%s" "$WORKSPACE_INPUT"', "timeout": 5}
        )
    )
    assert result["stdout"] == "synchronous" and result["exit_code"] == 0, result


@pytest.mark.asyncio
async def test_failed_command_start_removes_staged_environment(binding, monkeypatch):
    from koder_agent.harness.session_env import set_session_env_var

    set_session_env_var(binding.history.session_id, "WORKSPACE_INPUT", "private")
    await binding.runtime.prepare()
    session = await binding.runtime.workspace.start()
    monkeypatch.setattr(
        session, "pty_exec_start", AsyncMock(side_effect=RuntimeError("transport failed"))
    )
    result = await binding.invoke("exec_command", {"cmd": "true"})
    assert result.startswith("Error:"), result
    assert await session.ls(binding.runtime._command_environment_directory) == []


@pytest.mark.asyncio
async def test_host_exclusion_receives_the_same_session_overrides(binding):
    from koder_agent.harness.session_env import set_session_env_var

    set_session_env_var(binding.history.session_id, "WORKSPACE_INPUT", "host-scoped")
    command = 'printf "%s" "$WORKSPACE_INPUT"'
    binding.settings.write_text(
        json.dumps(
            {
                "sandbox": {
                    "enabled": True,
                    "backend": "unix-local",
                    "networkAccess": True,
                    "excludedCommands": [command],
                }
            }
        )
    )
    runtime = await ManagedSandbox.from_settings(
        origin=binding.origin,
        history=binding.history,
        allowed_tools=[SimpleNamespace(name=name) for name in binding.runtime.allowed],
        data_root=binding.runtime.data_root / "excluded",
    )
    try:
        tool = next(tool for tool in runtime.tools if tool.name == "exec_command")
        result = json.loads(await tool.on_invoke_tool(None, json.dumps({"cmd": command})))
        assert result["execution"] == "configured host exclusion"
        assert "host-scoped" in result["output"] and result["exit_code"] == 0, result
    finally:
        await runtime.aclose()


@pytest.mark.asyncio
async def test_background_handle_survives_turn_and_is_not_shared(binding):
    started = json.loads(
        await binding.invoke(
            "exec_command",
            {
                "cmd": "while [ ! -f finish ]; do sleep 0.01; done; printf complete",
                "yield_time_ms": 0,
                "timeout": 10,
            },
        )
    )
    assert started["session_id"] is not None
    config = await binding.runtime.run_config()
    assert config.sandbox.session is await binding.runtime.workspace.start()
    await binding.invoke("exec_command", {"cmd": "touch finish"})
    result = json.loads(await binding.invoke("write_stdin", {"session_id": started["session_id"]}))
    assert "complete" in result["output"]
    rejected = await binding.invoke("write_stdin", {"session_id": -1})
    assert "does not belong" in rejected


@pytest.mark.asyncio
@pytest.mark.parametrize("tty", [False, True])
async def test_command_deadline_survives_yield_and_stops_children(binding, tty):
    started = json.loads(
        await binding.invoke(
            "exec_command",
            {
                "cmd": "(sleep 2; printf late > timed-out) & wait",
                "timeout": 1,
                "yield_time_ms": 0,
                "tty": tty,
            },
        )
    )
    assert started["session_id"] is not None
    await binding.runtime.run_config()
    independent = json.loads(
        await binding.invoke(
            "exec_command", {"cmd": "sleep 1.5; printf independent", "yield_time_ms": 0}
        )
    )
    result = json.loads(
        await binding.invoke(
            "write_stdin", {"session_id": started["session_id"], "yield_time_ms": 3000}
        )
    )
    assert result["exit_code"] in (-9, 137), result
    assert "timed out after 1 seconds" in result["output"]
    other = json.loads(
        await binding.invoke(
            "write_stdin", {"session_id": independent["session_id"], "yield_time_ms": 3000}
        )
    )
    assert other["exit_code"] == 0 and "independent" in other["output"], other
    await asyncio.sleep(1)
    assert await binding.runtime.files._read_bytes("repo/timed-out") is None


@pytest.mark.asyncio
async def test_timed_pty_keeps_terminal_input_and_exit_status(binding):
    code = "import os; print(os.isatty(0), flush=True); print(input(),flush=True); exit(7)"
    started = json.loads(
        await binding.invoke(
            "exec_command",
            {"cmd": "python3 -c " + shlex.quote(code), "tty": True, "timeout": 10},
        )
    )
    assert "True" in started["output"] and started["session_id"] is not None, started
    result = json.loads(
        await binding.invoke(
            "write_stdin", {"session_id": started["session_id"], "chars": "hello\n"}
        )
    )
    assert "hello" in result["output"] and result["exit_code"] == 7, result


@pytest.mark.asyncio
async def test_close_kills_timed_command_before_its_deadline(binding):
    started = json.loads(
        await binding.invoke(
            "exec_command", {"cmd": "printf '%s\\n' $$; exec sleep 30", "timeout": 30}
        )
    )
    child = int(started["output"].strip())
    assert started["session_id"] is not None
    try:
        await binding.runtime.aclose()
        for _ in range(20):
            try:
                os.kill(child, 0)
            except ProcessLookupError:
                break
            await asyncio.sleep(0.1)
        else:
            pytest.fail("workspace close left the timed command running")
    finally:
        try:
            os.kill(child, signal.SIGKILL)
        except ProcessLookupError:
            pass


@pytest.mark.asyncio
async def test_synchronous_backend_stops_command_at_execution_deadline(binding, monkeypatch):
    await binding.runtime.prepare()
    session = await binding.runtime.workspace.start()
    monkeypatch.setattr(session, "supports_pty", lambda: False)
    result = json.loads(
        await binding.invoke(
            "exec_command", {"cmd": "sleep 2; printf late > sync-timeout", "timeout": 1}
        )
    )
    assert result["exit_code"] in (-9, 137), result
    assert "timed out" in result["stderr"] and result["session_id"] is None
    await asyncio.sleep(1.5)
    assert await binding.runtime.files._read_bytes("repo/sync-timeout") is None


@pytest.mark.asyncio
async def test_remote_always_allow_rule_does_not_modify_host_permission_store(binding):
    binding.permissions.mode = PermissionMode.DEFAULT

    async def approve(tool, args, decision):
        return True if "degradation" in decision.reason else "always"

    token = set_tool_permission_context(binding.permissions, approver=approve)
    try:
        await binding.invoke("read_file", {"path": "sample.txt"})
        await binding.invoke(
            "apply_patch",
            {
                "patch": "*** Begin Patch\n*** Update File: sample.txt\n@@\n-before\n+after\n*** End Patch\n"
            },
        )
        assert binding.runtime.permission_store.load()["rules"]["edit_file"]["allow"]
        assert not binding.permissions.store.path.exists()
    finally:
        reset_tool_permission_context(token)


@pytest.mark.asyncio
async def test_policy_change_prevents_next_remote_mutation(binding):
    await binding.invoke("read_file", {"path": "sample.txt"})
    binding.settings.write_text(json.dumps({"sandbox": {"enabled": False}}))
    result = await binding.invoke("exec_command", {"cmd": "touch forbidden"})
    assert "settings changed" in result
    assert not (binding.origin / "forbidden").exists()


class _Model(Model):
    def __init__(self):
        self.calls = 0
        self.schemas = []

    async def get_response(self, **kwargs):
        self.calls += 1
        self.schemas.append({tool.name for tool in kwargs["tools"]})
        if self.calls in {1, 3}:
            command = "printf marker > shared.txt" if self.calls == 1 else "cat shared.txt"
            output = [
                ResponseFunctionToolCall(
                    type="function_call",
                    name="exec_command",
                    call_id=f"call-{self.calls}",
                    arguments=json.dumps({"cmd": command}),
                )
            ]
        else:
            output = [
                ResponseOutputMessage(
                    type="message",
                    id=f"message-{self.calls}",
                    role="assistant",
                    status="completed",
                    content=[ResponseOutputText(type="output_text", text="done", annotations=[])],
                )
            ]
        return ModelResponse(output=output, usage=Usage(), response_id=None)

    async def stream_response(self, **kwargs):
        raise NotImplementedError
        yield


@pytest.mark.asyncio
async def test_real_runner_observes_one_remote_tool_set_and_same_session_across_turns(binding):
    model = _Model()
    agent = binding.runtime.agent(name="fixture", model=model, tools=binding.runtime.tools)
    first = await Runner.run(
        agent, "create", session=binding.history, run_config=await binding.runtime.run_config()
    )
    assert first.final_output == "done"
    session_id = binding.runtime.workspace.serialize_state()["session_id"]
    second = await Runner.run(
        agent, "read", session=binding.history, run_config=await binding.runtime.run_config()
    )
    assert second.final_output == "done"
    assert binding.runtime.workspace.serialize_state()["session_id"] == session_id
    assert all("exec_command" in schema and "run_shell" not in schema for schema in model.schemas)
    assert "marker" in str(second.to_input_list())
    assert not (binding.origin / "shared.txt").exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ("plain", "stream", "stream-json"))
async def test_scheduler_uses_real_factory_and_persistent_sandbox(binding, monkeypatch, mode):
    from koder_agent.agentic import agent as factory
    from koder_agent.harness.config.schema import RuntimeConfig
    from koder_agent.mcp import MCPServerSet

    model = ScriptedModel(
        [
            [function_call("exec_command", {"cmd": "printf marker > shared.txt"}, call_id="write")],
            [assistant_message("done")],
            [function_call("exec_command", {"cmd": "cat shared.txt"}, call_id="read")],
            [assistant_message("done")],
        ]
    )
    model.context_window = 128000
    monkeypatch.setattr(
        factory, "load_mcp_servers", AsyncMock(side_effect=lambda **_: MCPServerSet())
    )
    monkeypatch.setattr(factory, "get_config", lambda: RuntimeConfig())
    monkeypatch.setattr(
        factory,
        "get_model_client_snapshot",
        lambda *_: {
            "model_name": "gpt-4.1",
            "native_openai": True,
            "context_window": 128000,
            "max_output_tokens": 1024,
            "api_key": "synthetic",
            "base_url": "http://127.0.0.1:1/v1",
        },
    )
    monkeypatch.setattr(factory, "PreflightOpenAIResponsesModel", lambda **_: model)
    monkeypatch.setattr(AgentScheduler, "_generate_title_background", AsyncMock())
    scheduler = AgentScheduler(
        session_id=f"actual-sandbox-scheduler-{mode}",
        project_root=binding.origin,
        permission_service=binding.permissions,
        approver=lambda *args: _allow(),
        streaming=mode == "stream",
    )
    events = []

    async def run(prompt):
        if mode == "stream-json":
            return await scheduler.handle_stream_json(prompt, on_event=events.append)
        return await scheduler.handle(prompt, render_output=False)

    try:
        assert await run("create") == "done"
        original = scheduler.sandbox.workspace.serialize_state()["session_id"]
        await scheduler._sandbox_run_config("retry same turn")
        assert scheduler.sandbox.files.checkpoint == 1
        assert await run("read") == "done"
        assert scheduler.sandbox.files.checkpoint == 2
        assert scheduler.sandbox.workspace.serialize_state()["session_id"] == original
        assert "marker" in str(await scheduler.session.get_items())
        schemas = [{tool.name for tool in call.tools} for call in model.calls]
        assert all("exec_command" in schema and "run_shell" not in schema for schema in schemas)
        model.assert_complete()
        if mode == "stream-json":
            assert events
        assert not (binding.origin / "shared.txt").exists()
    finally:
        await scheduler.cleanup()


async def _allow():
    return True


@pytest.mark.asyncio
async def test_readonly_mode_rejects_mutating_sandbox_tool(binding):
    binding.permissions.mode = PermissionMode.PLAN
    await binding.invoke("read_file", {"path": "sample.txt"})
    result = await binding.invoke(
        "apply_patch",
        {"patch": "*** Begin Patch\n*** Add File: denied.txt\n+blocked\n*** End Patch\n"},
    )
    assert "plan mode" in result
    assert not (binding.origin / "denied.txt").exists()


@pytest.mark.asyncio
async def test_image_tool_returns_sdk_image_without_touching_host_files(binding):
    import base64

    from agents.tool import ToolOutputImage

    (binding.origin / "pixel.png").write_bytes(
        base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jY8kAAAAASUVORK5CYII="
        )
    )
    result = await binding.invoke("view_image", {"path": "pixel.png"})
    assert isinstance(result, ToolOutputImage)
    assert result.image_url.startswith("data:image/png;base64,")


@pytest.mark.asyncio
async def test_two_managed_children_use_independent_sandboxes(binding, monkeypatch):
    from koder_agent.agentic import agent as factory
    from koder_agent.harness.agents import service as service_module
    from koder_agent.harness.agents.definitions import AgentDefinition
    from koder_agent.harness.config.schema import RuntimeConfig
    from koder_agent.harness.paths import harness_home_dir
    from koder_agent.mcp import MCPServerSet

    models = []

    def model_factory(**_):
        model = ScriptedModel(
            [
                [function_call("exec_command", {"cmd": "cat sample.txt"}, call_id="read")],
                [assistant_message("child done")],
            ]
        )
        models.append(model)
        return model

    monkeypatch.setattr(
        factory, "load_mcp_servers", AsyncMock(side_effect=lambda **_: MCPServerSet())
    )
    monkeypatch.setattr(factory, "get_config", lambda: RuntimeConfig())
    monkeypatch.setattr(
        factory,
        "get_model_client_snapshot",
        lambda *_: {
            "model_name": "gpt-4.1",
            "native_openai": True,
            "context_window": 128000,
            "max_output_tokens": 1024,
            "api_key": "synthetic",
            "base_url": "http://127.0.0.1:1/v1",
        },
    )
    monkeypatch.setattr(factory, "PreflightOpenAIResponsesModel", model_factory)
    monkeypatch.setattr(service_module, "_deny_approver", AsyncMock(return_value=True))
    service = service_module.AgentService(
        permission_service=binding.permissions, output_root=binding.origin.parent / "children"
    )
    definition = AgentDefinition(
        agent_type="sandbox-child", when_to_use="test", system_prompt="test", source="built-in"
    )
    state_root = harness_home_dir() / "sandboxes"
    before = set(state_root.glob("*/state.json"))
    try:
        results = await asyncio.gather(
            *[
                service.run_sync(agent_definition=definition, prompt="read", cwd=binding.origin)
                for _ in range(2)
            ]
        )
        assert results == ["child done", "child done"]
        records = [
            json.loads(path.read_text()) for path in set(state_root.glob("*/state.json")) - before
        ]
        assert len(records) == 2
        assert len({record["sandbox_state"]["session_id"] for record in records}) == 2
        for model in models:
            model.assert_complete()
            assert "before" in str(model.last_call.input)
    finally:
        await service.aclose()


@pytest.mark.asyncio
async def test_cancelled_setup_cleans_inputs_and_can_restart(binding, monkeypatch):
    started = asyncio.Event()
    cancelled = asyncio.Event()
    original = binding.runtime._read_source

    async def block(_path):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    monkeypatch.setattr(binding.runtime, "_read_source", block)
    preparing = asyncio.create_task(binding.runtime.prepare())
    await asyncio.wait_for(started.wait(), timeout=2)
    preparing.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(preparing, timeout=2)
    assert cancelled.is_set()
    assert not list((binding.runtime.data_root / "inputs").iterdir())
    monkeypatch.setattr(binding.runtime, "_read_source", original)
    assert "before" in await binding.invoke("read_file", {"path": "sample.txt"})


@pytest.mark.asyncio
async def test_legacy_shell_pretool_hook_still_blocks_sandbox_command(binding):
    from koder_agent.harness.paths import harness_home_dir

    settings = harness_home_dir() / "settings.json"
    settings.parent.mkdir(parents=True, exist_ok=True)
    settings.write_text(
        json.dumps(
            {
                "hooks": {
                    "PreToolUse": [
                        {
                            "matcher": "^run_shell$",
                            "hooks": [
                                {"type": "command", "command": "printf blocked-by-hook >&2; exit 2"}
                            ],
                        }
                    ]
                }
            }
        )
    )
    result = await binding.invoke("exec_command", {"cmd": "touch blocked.txt"})
    assert "blocked-by-hook" in result
    session = await binding.runtime.workspace.start()
    test = await session.exec("test ! -e repo/blocked.txt", shell=True)
    assert test.exit_code == 0


@pytest.mark.asyncio
async def test_slash_export_uses_separate_host_authorization(binding):
    from koder_agent.harness.commands.interactive import HarnessInteractiveCommandHandler

    await binding.invoke("read_file", {"path": "sample.txt"})
    await binding.invoke(
        "apply_patch",
        {
            "patch": "*** Begin Patch\n*** Update File: sample.txt\n@@\n-before\n+after\n*** End Patch\n"
        },
    )
    scheduler = SimpleNamespace(
        sandbox=binding.runtime,
        permission_service=binding.permissions,
        approver=lambda *args: _allow(),
    )
    handler = HarnessInteractiveCommandHandler(emit_console=False)
    output = await handler._execute_sandbox(scheduler, ["export", "sample.txt"])
    assert "Exported sandbox files" in output
    assert (binding.origin / "sample.txt").read_text() == "after\n"


@pytest.mark.asyncio
async def test_saved_state_omits_ephemeral_and_secret_environment_values(binding):
    from agents.sandbox.manifest import EnvEntry, StrEnvValue

    await binding.runtime.prepare()
    session = await binding.runtime.workspace.start()
    session.state.manifest.environment.value.update(
        {
            "OPENAI_API_KEY": "synthetic-secret-not-to-persist",
            "TRANSIENT_VALUE": EnvEntry(
                value=StrEnvValue(value="synthetic-ephemeral-value"), ephemeral=True
            ),
            "PUBLIC_INFO": "visible",
        }
    )
    await binding.runtime.aclose()
    text = (binding.runtime.data_root / "state.json").read_text()
    assert "synthetic-secret-not-to-persist" not in text
    assert "synthetic-ephemeral-value" not in text
    assert (
        json.loads(text)["sandbox_state"]["manifest"]["environment"]["value"]["PUBLIC_INFO"]
        == "visible"
    )


@pytest.mark.asyncio
async def test_cleanup_failure_still_saves_recovery_state(binding, monkeypatch):
    from koder_agent.harness.sandbox.sessions import SandboxSessionError

    runtime = await ManagedSandbox.from_settings(
        origin=binding.origin,
        history=binding.history,
        allowed_tools=[SimpleNamespace(name="read_file")],
        data_root=binding.origin.parent / "failed-close",
    )
    await runtime.prepare()
    session = await runtime.workspace.start()
    original_delete = runtime.workspace._client.delete
    monkeypatch.setattr(
        runtime.workspace._client,
        "delete",
        AsyncMock(side_effect=RuntimeError("synthetic-cleanup-secret")),
    )
    try:
        with pytest.raises(SandboxSessionError, match="deletion failed"):
            await runtime.aclose()
        text = (runtime.data_root / "state.json").read_text()
        payload = json.loads(text)
        assert payload["status"] == "cleanup_failed"
        assert payload["sandbox_state"]["session_id"]
        assert "synthetic-cleanup-secret" not in text
    finally:
        await original_delete(session)


@pytest.mark.asyncio
async def test_readonly_sandbox_policy_rejects_patch_even_after_degradation_consent(binding):
    from koder_agent.harness.sandbox.enforcement import sandbox_policy_digest
    from koder_agent.harness.sandbox.policy import SandboxPolicy

    config = {"enabled": True, "backend": "unix-local", "networkAccess": True, "mode": "read-only"}
    binding.settings.write_text(json.dumps({"sandbox": config}))
    binding.runtime.policy = SandboxPolicy.from_config(config)
    binding.runtime.digest = sandbox_policy_digest(binding.runtime.policy)
    await binding.invoke("read_file", {"path": "sample.txt"})
    output = await binding.invoke(
        "apply_patch",
        {
            "patch": "*** Begin Patch\n*** Update File: sample.txt\n@@\n-before\n+after\n*** End Patch\n"
        },
    )
    assert "read-only sandbox policy" in output
    assert "before" in await binding.invoke("read_file", {"path": "sample.txt"})


@pytest.mark.asyncio
async def test_workspace_can_run_an_authorized_inline_script(binding):
    raw = await binding.invoke("exec_command", {"cmd": "python -c 'print(20 + 22)'"})
    assert raw.startswith("{"), raw
    result = json.loads(raw)
    assert result["exit_code"] == 0
    assert "42" in result["output"]


@pytest.mark.asyncio
async def test_partial_remote_read_keeps_line_numbers_and_cannot_authorize_patch(binding):
    (binding.origin / "lines.txt").write_text("one\ntwo\nthree\n")
    output = await binding.invoke("read_file", {"path": "lines.txt", "offset": 2, "limit": 1})
    assert "2|two" in output
    assert "1|one" not in output
    result = await binding.invoke(
        "apply_patch",
        {
            "patch": "*** Begin Patch\n*** Update File: lines.txt\n@@\n-two\n+changed\n*** End Patch\n"
        },
    )
    assert "read the complete current file" in result


@pytest.mark.asyncio
async def test_configured_exclusion_runs_on_host_with_separate_authority(binding):
    from koder_agent.harness.sandbox.enforcement import sandbox_policy_digest
    from koder_agent.harness.sandbox.policy import SandboxPolicy

    config = {
        "enabled": True,
        "backend": "unix-local",
        "networkAccess": True,
        "excludedCommands": ["touch host-only.txt"],
    }
    binding.settings.write_text(json.dumps({"sandbox": config}))
    binding.runtime.policy = SandboxPolicy.from_config(config)
    binding.runtime.digest = sandbox_policy_digest(binding.runtime.policy)
    output = json.loads(await binding.invoke("exec_command", {"cmd": "touch host-only.txt"}))
    assert output["execution"] == "configured host exclusion"
    assert (binding.origin / "host-only.txt").exists()
    session = await binding.runtime.workspace.start()
    assert (await session.exec("test ! -e repo/host-only.txt", shell=True)).exit_code == 0
    assert not binding.runtime.permission_store.path.exists()


async def _configured_runtime(binding, **extra):
    settings = {"enabled": True, "backend": "unix-local", "networkAccess": True, **extra}
    binding.settings.write_text(json.dumps({"sandbox": settings}))
    return await ManagedSandbox.from_settings(
        origin=binding.origin,
        history=binding.history,
        allowed_tools=[SimpleNamespace(name=name) for name in binding.runtime.allowed],
        data_root=binding.runtime.data_root / "configured",
    )


@pytest.mark.asyncio
async def test_preview_serves_real_sandbox_artifact_and_rejects_undeclared_ports(binding):
    import httpx

    from koder_agent.harness.commands.interactive import HarnessInteractiveCommandHandler

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    runtime = await _configured_runtime(binding, exposedPorts=[port])
    try:
        await runtime.run_config()
        tool = next(tool for tool in runtime.tools if tool.name == "exec_command")
        # Give the fixture its MIME mapping; the local sandbox intentionally denies
        # reading the host's /etc/apache2/mime.types database.
        server = (
            "from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer;"
            "SimpleHTTPRequestHandler.extensions_map['.txt']='text/plain';"
            f"ThreadingHTTPServer(('127.0.0.1',{port}),SimpleHTTPRequestHandler).serve_forever()"
        )
        result = json.loads(
            await tool.on_invoke_tool(
                None,
                json.dumps(
                    {
                        "cmd": "python3 -c " + shlex.quote(server),
                        "yield_time_ms": 100,
                    }
                ),
            )
        )
        assert result["session_id"] is not None
        preview = next(tool for tool in runtime.tools if tool.name == "preview_url")
        url = await preview.on_invoke_tool(None, json.dumps({"port": port}))
        assert url == f"http://127.0.0.1:{port}/"
        async with httpx.AsyncClient(trust_env=False) as client:
            for attempt in range(50):
                try:
                    response = await client.get(url + "sample.txt")
                    break
                except httpx.ConnectError:
                    if attempt == 49:
                        raise
                    await asyncio.sleep(0.02)
                except httpx.TransportError as error:
                    session = await runtime.workspace.start()
                    update = await session.pty_write_stdin(
                        session_id=result["session_id"],
                        chars="",
                        yield_time_s=0.1,
                        max_output_tokens=3000,
                    )
                    pytest.fail(f"preview request failed: {error}\n{update.output.decode()}")
        assert response.status_code == 200
        assert response.text == "before\n"
        assert await runtime.preview(port, scheme="ws") == f"ws://127.0.0.1:{port}/"
        with pytest.raises(PermissionError, match="declared"):
            await runtime.preview(port + 1 if port < 65535 else 1)
        handler = HarnessInteractiveCommandHandler(emit_console=False)
        output = await handler._execute_sandbox(
            SimpleNamespace(sandbox=runtime, permission_service=binding.permissions, approver=None),
            ["preview", str(port)],
        )
        assert output == url
    finally:
        await runtime.aclose()
    async with httpx.AsyncClient(trust_env=False) as client:
        with pytest.raises(httpx.TransportError):
            await client.get(url)


@pytest.mark.asyncio
async def test_explicit_manifest_environment_is_used_but_not_persisted(binding, monkeypatch):
    monkeypatch.setenv("KODER_SANDBOX_REFERENCE_TEST", "synthetic-referenced-value")
    runtime = await _configured_runtime(
        binding,
        manifest={
            "environment": {"value": {"OPAQUE_VALUE": {"$env": "KODER_SANDBOX_REFERENCE_TEST"}}}
        },
    )
    try:
        await runtime.prepare()
        session = await runtime.workspace.start()
        result = await session.exec('printf "%s" "$OPAQUE_VALUE"', shell=True)
        assert result.stdout == b"synthetic-referenced-value"
        assert session.state.manifest.environment.normalized()["OPAQUE_VALUE"].ephemeral
    finally:
        await runtime.aclose()
    assert "synthetic-referenced-value" not in (runtime.data_root / "state.json").read_text()


@pytest.mark.asyncio
async def test_unix_local_rejects_account_provisioning_before_creating_workspace(binding):
    with pytest.raises(ValueError, match="account provisioning"):
        await _configured_runtime(binding, runAs="worker")
    assert not (binding.runtime.data_root / "configured").exists()


@pytest.mark.asyncio
async def test_workspace_config_controls_manifest_cwd_and_live_policy_digest(binding):
    runtime = await _configured_runtime(
        binding,
        importProject=False,
        cwd="work",
        manifest={
            "entries": {
                "work": {
                    "type": "dir",
                    "children": {"note.txt": {"type": "file", "content": "configured workspace"}},
                }
            }
        },
    )
    try:
        await runtime.prepare()
        assert runtime.cwd == "work"
        assert not runtime.prepared.imported
        tool = next(tool for tool in runtime.tools if tool.name == "read_file")
        text = await tool.on_invoke_tool(None, json.dumps({"path": "note.txt"}))
        assert "configured workspace" in text
        settings = json.loads(binding.settings.read_text())
        settings["sandbox"]["cwd"] = "elsewhere"
        binding.settings.write_text(json.dumps(settings))
        with pytest.raises(PermissionError, match="settings changed"):
            await runtime.check_policy()
    finally:
        await runtime.aclose()


@pytest.mark.asyncio
async def test_shell_mode_uses_the_existing_command_adapter(binding):
    assert await _configured_runtime(binding, executionMode="shell") is None


@pytest.mark.asyncio
async def test_remote_tools_pass_execution_identity_to_provider_operations(binding, monkeypatch):
    from agents.sandbox.types import User

    await binding.runtime.prepare()
    runtime = binding.runtime
    session = await runtime.workspace.start()
    runtime.run_as = runtime.files.user = User(name="sandbox-worker")
    operations = []
    for name in ("read", "write", "rm", "mkdir", "ls", "pty_exec_start", "exec"):
        original = getattr(session, name)

        def spy(operation, implementation):
            async def invoke(*args, user=None, **kwargs):
                operations.append((operation, user))
                # Exercise the real local operation without attempting host account changes.
                return await implementation(*args, **kwargs)

            return invoke

        monkeypatch.setattr(session, name, spy(name, original))
    await binding.invoke("read_file", {"path": "sample.txt"})
    patch_result = await binding.invoke(
        "apply_patch",
        {
            "patch": "*** Begin Patch\n*** Update File: sample.txt\n@@\n-before\n+after\n*** End Patch\n"
        },
    )
    assert patch_result == "Done!"
    await binding.invoke("list_directory", {})
    await binding.invoke("exec_command", {"cmd": "printf identity"})
    monkeypatch.setattr(session, "supports_pty", lambda: False)
    await binding.invoke("exec_command", {"cmd": "printf identity"})
    expected = {"read", "write", "ls", "pty_exec_start", "exec"}
    assert expected <= {name for name, user in operations if user == runtime.run_as}

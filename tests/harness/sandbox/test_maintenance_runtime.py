"""Maintenance with real Unix SDK commands; process sealing uses a test adapter."""

from __future__ import annotations

import asyncio
import json
import os
import signal
from dataclasses import replace
from types import SimpleNamespace

import pytest
import pytest_asyncio

from koder_agent.auth.vault import (
    CredentialRecord,
    SecretRef,
    SecretStore,
    UnlockSource,
    VaultRevisionError,
)
from koder_agent.harness.sandbox.backend_control import BackendControlError
from koder_agent.harness.sandbox.config import CredentialBinding
from koder_agent.harness.sandbox.control import ControlDeniedError, Phase
from koder_agent.harness.sandbox.egress import EgressGate
from koder_agent.harness.sandbox.sessions import SandboxSessionError
from koder_agent.tools.permission_context import (
    reset_tool_permission_context,
    set_tool_permission_context,
)
from tests.harness.sandbox.test_sdk_binding import binding as binding
from tests.harness.sandbox.test_setup_commands import process_gone, started_pid
from tests.harness.sandbox.test_setup_commands import setup as setup


@pytest_asyncio.fixture
async def maintenance(setup):
    env = setup
    runtime, owner = env.runtime, env.owner
    events = []
    watcher_release = asyncio.Event()
    state = SimpleNamespace(fail_seal=False, drain_watcher=False)

    async def seal(workspace):
        assert workspace is runtime.workspace
        events.append(("seal", owner.phase, owner.epoch))
        if state.fail_seal:
            raise BackendControlError("test adapter could not confirm process stop")
        for process in tuple(env.processes.values()):
            if process.returncode is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            await process.wait()
        if state.drain_watcher:
            state.drain_watcher = False
            watcher_release.set()
            await asyncio.wait_for(asyncio.gather(*tuple(runtime._command_watchers)), timeout=3)
            # A normal watcher retires authority before maintenance gets its
            # seal receipt, while completed command output remains readable.
            assert not runtime._command_activities
            assert runtime._processes

    async def verify(workspace):
        assert workspace is runtime.workspace
        events.append(("verify", owner.phase, owner.epoch))

    async def command_running(workspace, process_id):
        await watcher_release.wait()
        return False

    async def noop():
        pass

    await owner.seal_setup(cleanup_processes=noop, apply_run_policy=noop)
    previous = runtime.backend_control
    runtime.backend_control = SimpleNamespace(
        seal=seal,
        verify=verify,
        command_running=command_running,
        workload_environment={},
    )
    try:
        yield SimpleNamespace(**vars(env), events=events, adapter=state)
    finally:
        watcher_release.set()
        await asyncio.gather(*tuple(runtime._command_watchers), return_exceptions=True)
        runtime.backend_control = previous


def write_command(name="installed", *, exit_code=0):
    return (
        "python3",
        "-c",
        "from pathlib import Path; "
        f"p=Path({name!r}); p.write_text(p.read_text()+'run\\n' if p.exists() else 'run\\n'); "
        f"raise SystemExit({exit_code})",
    )


def saved_maintenance(env):
    return json.loads((env.runtime.data_root / "state.json").read_text())["control"]["maintenance"]


@pytest.mark.asyncio
async def test_approved_command_preserves_workspace_and_deadline_then_reseals(maintenance):
    env = maintenance
    runtime, owner = env.runtime, env.owner
    workspace, plan, identity = runtime.workspace, owner.plan, owner.identity
    before_epoch, expires = owner.epoch, owner.absolute_expires_at
    (env.root / "repo/sample.txt").write_text("existing sandbox work\n")
    env.approvals.clear()

    result = await runtime.maintain(write_command(), timeout=5)

    assert result.exit_code == 0 and result.stage == "complete"
    assert (env.root / "repo/installed").read_text() == "run\n"
    assert (env.root / "repo/sample.txt").read_text() == "existing sandbox work\n"
    assert (env.origin / "sample.txt").read_text() == "before\n"
    assert runtime.workspace is workspace and owner.plan is plan and owner.identity == identity
    assert owner.absolute_expires_at == expires
    assert owner.model_allowed and not owner._activities
    assert env.events == [
        ("seal", Phase.SEALING, before_epoch + 1),
        ("seal", Phase.SEALING, before_epoch + 2),
        ("verify", Phase.SEALING, before_epoch + 2),
    ]
    assert [name for name, _, _ in env.approvals] == ["sandbox_setup"]
    assert env.approvals[0][1]["absolute_expires_at"] == expires
    assert saved_maintenance(env)["operation_id"] == result.operation_id
    assert saved_maintenance(env)["cleanup_outcome"] == "confirmed"


@pytest.mark.asyncio
@pytest.mark.parametrize("denial", ["decline", "sandbox_setup", "run_shell"])
async def test_denial_never_enters_setup_or_executes(maintenance, denial):
    env = maintenance
    before = env.owner.serialize()

    async def approve(*args):
        return denial != "decline"

    token = set_tool_permission_context(
        env.permissions,
        approver=approve,
        denied_tools={} if denial == "decline" else {denial: "operator denied maintenance"},
    )
    try:
        with pytest.raises(PermissionError):
            await env.runtime.maintain(write_command())
    finally:
        reset_tool_permission_context(token)
    assert env.owner.serialize() == before
    assert not env.events and not (env.root / "repo/installed").exists()


@pytest.mark.asyncio
async def test_nonzero_exit_is_saved_and_never_replayed(maintenance):
    env = maintenance
    argv = write_command(exit_code=7)
    with pytest.raises(ControlDeniedError, match="status 7"):
        await env.runtime.maintain(argv)
    saved = saved_maintenance(env)
    assert saved["stage"] == "failed" and saved["setup_outcome"] == "failed"
    assert saved["exit_code"] == 7 and saved["cleanup_outcome"] == "confirmed"
    assert env.owner.phase == Phase.LOCKED and not env.owner.model_allowed
    with pytest.raises(ControlDeniedError):
        await env.runtime.maintain(argv)
    assert (env.root / "repo/installed").read_text() == "run\n"
    assert saved_maintenance(env) == saved


@pytest.mark.asyncio
async def test_unsettled_command_start_is_rejected_before_approval(maintenance):
    env = maintenance
    activity = await env.owner.begin_activity(command=True)
    env.approvals.clear()
    try:
        with pytest.raises(SandboxSessionError, match="Finish active calls and command starts"):
            await env.runtime.maintain(write_command())
        assert env.owner.phase == Phase.RUN and env.owner.maintenance is None
        assert not env.events and not env.approvals
    finally:
        await env.owner.end_activity(activity)


@pytest.mark.asyncio
@pytest.mark.parametrize("confirmed", [False, True])
async def test_background_handles_retire_only_after_confirmed_seal(maintenance, confirmed):
    env = maintenance
    result = json.loads(
        await env.invoke(
            "exec_command",
            {
                "cmd": "python3 -c 'import time; print(\"ready\", flush=True); time.sleep(30)'",
                "yield_time_ms": 100,
            },
        )
    )
    process_id = result["session_id"]
    assert process_id is not None and result["exit_code"] is None
    assert process_id in env.runtime._processes
    activity = env.runtime._command_activities[process_id]
    env.adapter.fail_seal = not confirmed
    env.adapter.drain_watcher = confirmed
    if confirmed:
        await env.runtime.maintain(write_command())
        assert process_id not in env.runtime._processes
        assert process_id not in env.runtime._command_activities
        assert activity not in env.owner._activities
        assert (env.root / "repo/installed").read_text() == "run\n"
    else:
        with pytest.raises(BackendControlError, match="could not confirm"):
            await env.runtime.maintain(write_command())
        assert process_id in env.runtime._processes
        assert env.runtime._command_activities[process_id] == activity
        assert activity in env.owner._activities
        assert not (env.root / "repo/installed").exists()
        assert saved_maintenance(env)["cleanup_outcome"] == "unknown"


@pytest.mark.asyncio
async def test_cancelled_maintenance_stops_its_real_command_before_returning(maintenance):
    env = maintenance
    task = asyncio.create_task(
        env.runtime.maintain(
            (
                "python3",
                "-c",
                "import os,time; from pathlib import Path; "
                "Path('command.pid').write_text(str(os.getpid())); "
                "time.sleep(10); Path('late').touch()",
            ),
            timeout=20,
        )
    )
    try:
        pid = await started_pid(env)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await process_gone(pid)
        assert env.owner.phase == Phase.LOCKED and not env.owner._activities
        assert not (env.root / "repo/late").exists()
        record = saved_maintenance(env)
        assert record["reason"] == "maintenance_cancelled"
        assert record["setup_outcome"] == "unknown"
        assert record["cleanup_outcome"] == "confirmed"
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("replacement_phase", ["quiesce", "setup"])
async def test_independent_vault_replacement_is_not_adopted(
    maintenance, tmp_path, monkeypatch, replacement_phase
):
    env = maintenance
    runtime, owner = env.runtime, env.owner
    path = tmp_path / "maintenance-vault/vault.enc"
    vault, writer = SecretStore(path), SecretStore(path)
    ref = SecretRef("maintenance/synthetic")
    await vault.unlock(UnlockSource.passphrase(b"maintenance test passphrase"))
    await vault.put(CredentialRecord(ref, "original synthetic value"))
    await writer.unlock(UnlockSource.passphrase(b"maintenance test passphrase"))
    gate = EgressGate(vault)
    binding = CredentialBinding(
        "synthetic",
        "sandbox_env",
        ref.uri,
        ("synthetic.invalid",),
        ("run",) if replacement_phase == "quiesce" else ("setup",),
        env="MAINTENANCE_TOKEN",
    )
    owner.plan = replace(owner.plan, config=replace(owner.plan.config, credentials=(binding,)))
    runtime.execution_plan = owner.plan
    monkeypatch.setattr(runtime, "control_runtime", SimpleNamespace(vault=vault, egress=gate))
    await runtime._prepare_phase_access()
    seal = runtime.backend_control.seal
    reads = []
    get = vault.get

    async def read(ref, expected_revision=None):
        record = await get(ref, expected_revision)
        reads.append(record.revision)
        return record

    async def replace_after_revocation(workspace):
        await seal(workspace)
        target = "quiescing" if replacement_phase == "quiesce" else "sealing"
        if owner.maintenance.stage == target:
            await writer.put(CredentialRecord(ref, "replacement synthetic value"), 1)

    monkeypatch.setattr(vault, "get", read)
    monkeypatch.setattr(runtime.backend_control, "seal", replace_after_revocation)
    try:
        with pytest.raises(VaultRevisionError):
            await runtime.maintain(write_command())
        assert owner.phase == Phase.LOCKED and not owner.model_allowed
        assert saved_maintenance(env)["stage"] == "failed"
        assert 2 not in reads
        assert (env.root / "repo/installed").exists() == (replacement_phase == "setup")
        assert (await writer.get(ref)).revision == 2
    finally:
        await gate.aclose()
        await writer.lock()
        await vault.lock()

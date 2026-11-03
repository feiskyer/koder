"""Daytona owner/lifecycle contracts without optional SDK installation or accounts."""

from __future__ import annotations

import ast
import base64
import io
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from agents.extensions.sandbox.daytona.sandbox import (
    DaytonaSandboxClientOptions,
    DaytonaSandboxSession,
)
from agents.sandbox import Manifest
from agents.sandbox.session.manager import Instrumentation
from agents.sandbox.snapshot import resolve_snapshot
from agents.sandbox.types import ExecResult, User

from koder_agent.harness.sandbox import daytona_control as dc
from koder_agent.harness.sandbox.backend_control import (
    BackendControl,
    BackendControlError,
    prepare_backend_plan,
)
from koder_agent.harness.sandbox.control import Phase, StopResult
from koder_agent.harness.sandbox.policy import SandboxPolicy

IMAGE = "docker.io/example/fixture@sha256:" + "a" * 64


class NotFound(Exception):
    pass


class Params(SimpleNamespace):
    model_fields = dict.fromkeys(
        (
            "ttl_minutes",
            "domain_allow_list",
            "network_block_all",
            "labels",
            "network_allow_list",
            "name",
            "public",
            "os_user",
            "env_vars",
            "auto_stop_interval",
            "auto_pause_interval",
            "auto_delete_interval",
            "volumes",
            "secrets",
        )
    )


class Native:
    def __init__(self, adapter):
        self.id = "sandbox-owned"
        self.name = adapter.name_for(adapter.owner)
        self.labels = {"koder_workspace_generation": adapter.owner, "daytona-language": "python"}
        self.state, self.user, self.public = "started", "root", False
        self.volumes = []
        self.cpu, self.memory, self.disk = 1, 2, 3
        self.network_block_all = True
        self.network_allow_list = self.domain_allow_list = None
        self.auto_destroy_at = datetime.fromtimestamp(time.time() + 420, timezone.utc).isoformat()
        self.refresh_data = AsyncMock()
        self.process = SimpleNamespace(
            create_session=AsyncMock(),
            execute_session_command=AsyncMock(
                return_value=SimpleNamespace(stdout="ok", stderr="", exit_code=0)
            ),
            delete_session=AsyncMock(),
        )
        self.fs = SimpleNamespace(upload_file=AsyncMock(), delete_file=AsyncMock())

    async def update_network_settings(
        self, *, request_timeout, network_block_all, network_allow_list, domain_allow_list
    ):
        self.network_block_all = network_block_all
        self.network_allow_list = network_allow_list
        self.domain_allow_list = domain_allow_list

    async def delete(self, *, timeout, wait):
        assert wait and timeout > 0
        self.state = "destroyed"


@pytest.fixture(autouse=True)
def synthetic_sdk(monkeypatch):
    sdk = SimpleNamespace(
        CreateSandboxFromImageParams=Params,
        Resources=SimpleNamespace,
        AsyncSandbox=Native,
        SandboxState=SimpleNamespace(STARTED="started", DESTROYED="destroyed"),
        SessionExecuteRequest=SimpleNamespace,
        DaytonaNotFoundError=NotFound,
    )
    monkeypatch.setattr(dc, "_sdk", lambda: sdk)


def configured(*, network=None, limits=None, **options):
    policy = SandboxPolicy.from_config(
        {
            "enabled": True,
            "version": 1,
            "backend": "daytona",
            "network": network or {"mode": "disabled"},
            "limits": {"workspaceTtlSeconds": 600, **(limits or {})},
        }
    )
    plan, adapter = prepare_backend_plan(policy, SimpleNamespace(backend="daytona"))
    api = SimpleNamespace(
        _api_key="synthetic-daytona-key",
        _jwt_token=None,
        _api_url="https://daytona.test/api",
        _organization_id=None,
        create=AsyncMock(),
        get=AsyncMock(),
        close=AsyncMock(),
    )
    original = SimpleNamespace(_daytona=api, _instrumentation=Instrumentation(), _dependencies=None)
    client, opts = adapter.configure(
        original, DaytonaSandboxClientOptions(image=IMAGE, **options), Manifest(root="/workspace")
    )
    adapter.owner = "owned-generation"
    native = Native(adapter)
    api.create.return_value = api.get.return_value = native
    return plan, adapter, client, opts, native


def session_for(adapter, native):
    state = dc._ControlledState(
        manifest=Manifest(root="/workspace"),
        sandbox_id=native.id,
        koder_owner=adapter.owner,
        image=IMAGE,
        snapshot=resolve_snapshot(None, "fixture"),
    )
    return dc._ControlledSession(adapter=adapter, state=state, sandbox=native)


@pytest.mark.asyncio
async def test_creation_verifies_native_bounds_before_preparation_and_never_replays():
    _, adapter, client, options, native = configured(
        limits={"resources": {"cpu": 1, "memoryMiB": 2048}}
    )
    adapter.control = SimpleNamespace(absolute_expires_at=time.time() + 550)
    events = []
    native.refresh_data.side_effect = lambda **kwargs: events.append("readback")
    adapter.prepare_process_domain = AsyncMock(side_effect=lambda: events.append("prepare"))
    session = await client.create(
        manifest=Manifest(root="/workspace", users=(User(name=dc.WORKLOAD_USER),)), options=options
    )
    assert isinstance(adapter, BackendControl)
    assert events == ["readback", "prepare"]
    request = adapter.client.create.call_args.args[0]
    assert request.network_block_all is True and request.public is False
    assert request.os_user == "root" and request.env_vars == dc._CONTROL_ENV
    assert request.name == adapter.name_for(adapter.owner)
    assert request.labels == {"koder_workspace_generation": adapter.owner}
    assert request.resources.cpu == 1 and request.resources.memory == 2
    assert 1 <= request.ttl_minutes <= 8
    assert request.auto_delete_interval == request.auto_stop_interval == 0
    assert request.volumes == [] and request.secrets == {}
    assert session.state.koder_owner == adapter.owner
    assert not session.state.workspace_root_ready

    async def existing_account(*argv):
        if argv[0] == "useradd":
            raise AssertionError("controlled workload account was already provisioned")

    session._inner._exec_checked_nonzero = existing_account
    session._inner.mkdir = AsyncMock()
    session._inner._apply_manifest = AsyncMock(wraps=session._inner._apply_manifest)
    await session._inner._start_workspace()
    session._inner._apply_manifest.assert_awaited_once_with(provision_accounts=False)
    with pytest.raises(BackendControlError, match="replayed"):
        await adapter.allocate()
    assert adapter.client.create.await_count == 1


@pytest.mark.asyncio
async def test_create_timeout_retains_unknown_allocation_until_owner_cleanup():
    _, adapter, _, _, native = configured(create_timeout=1)

    async def pending(*args, **kwargs):
        raise TimeoutError("synthetic ambiguous allocation")

    adapter.client.create.side_effect = pending
    with pytest.raises(TimeoutError):
        await adapter.allocate()
    assert adapter.allocation_started and adapter.sandbox is None
    context = await adapter.allocation_context()
    assert context["sandbox_name"] == native.name and "synthetic-daytona-key" not in json.dumps(
        context
    )
    adapter.client.get.side_effect = NotFound("not visible yet")
    assert (await adapter.terminate(None, None)).status == "unconfirmed"
    adapter.client.get.side_effect = None  # A late allocation is discovered under the same owner.
    assert (await adapter.terminate(None, None)).status == "confirmed-deleted"
    assert native.state == "destroyed"


@pytest.mark.asyncio
async def test_delete_failure_and_owner_mismatch_never_claim_success():
    _, adapter, client, _, native = configured()
    adapter.sandbox, adapter.allocation_started = native, True
    native.delete = AsyncMock(side_effect=RuntimeError("native failure"))
    assert (await adapter.terminate(None, None)).status == "unconfirmed"
    with pytest.raises(BackendControlError, match="not confirmed"):
        await client.delete(SimpleNamespace())
    native.delete.assert_awaited()
    native.delete.reset_mock()
    native.labels["koder_workspace_generation"] = "foreign"
    assert (await adapter.terminate(None, None)).status == "unconfirmed"
    native.delete.assert_not_awaited()


@pytest.mark.asyncio
async def test_saved_context_and_absence_require_creation_settlement():
    _, adapter, _, _, native = configured()
    context = await adapter.allocation_context()
    adapter.client.get.side_effect = NotFound()
    assert (
        await adapter.terminate_by_owner(adapter.owner, expected_context=context)
    ).status == "unconfirmed"
    assert (
        await adapter.terminate_by_owner(
            adapter.owner, creation_settled=True, expected_context=context
        )
    ).status == "confirmed-deleted"
    adapter.client.get.reset_mock()
    wrong = {**context, "credential_fingerprint": "different-account"}
    assert (
        await adapter.terminate_by_owner(
            adapter.owner, creation_settled=True, expected_context=wrong
        )
    ).status == "unconfirmed"
    adapter.client.get.assert_not_awaited()
    adapter.client.get.side_effect = None
    assert (
        await adapter.terminate_by_owner(
            adapter.owner, expected_context={**context, "sandbox_id": "foreign"}
        )
    ).status == "unconfirmed"
    assert native.state == "started"


@pytest.mark.asyncio
async def test_phase_network_readback_and_revocation_seal_owned_processes():
    _, adapter, _, _, native = configured(
        network={
            "transport": "native",
            "mode": "restricted",
            "allowedHosts": ["api.example.test", "203.0.113.5"],
        }
    )
    adapter.sandbox = native
    adapter.control = SimpleNamespace(phase=Phase.RUN)
    await adapter.control_updated({})
    assert native.network_block_all is False
    assert native.network_allow_list == "203.0.113.5/32"
    assert native.domain_allow_list == "api.example.test"
    adapter.seal = AsyncMock()
    adapter.control.phase = Phase.LOCKED
    adapter._revoke()
    await adapter._revoke_task
    assert native.network_block_all is True
    assert native.domain_allow_list == native.network_allow_list == ""
    adapter.seal.assert_awaited_once()


@pytest.mark.asyncio
async def test_native_policy_mismatch_deletes_compute_instead_of_publishing():
    _, adapter, _, _, native = configured()
    adapter.sandbox = native
    native.network_block_all = False
    native.update_network_settings = AsyncMock()  # An accepted request did not change native state.
    adapter.terminate = AsyncMock(return_value=StopResult("unconfirmed", "synthetic"))
    with pytest.raises(BackendControlError, match="readback"):
        await adapter.control_updated({})
    adapter.terminate.assert_awaited_once()


@pytest.mark.asyncio
async def test_create_rejects_extended_expiry_before_any_guest_command():
    _, adapter, client, options, native = configured()
    native.auto_destroy_at = datetime.fromtimestamp(time.time() + 3600, timezone.utc).isoformat()
    adapter.prepare_process_domain = AsyncMock()
    with pytest.raises(BackendControlError, match="expiry"):
        await client.create(manifest=Manifest(root="/workspace"), options=options)
    adapter.prepare_process_domain.assert_not_awaited()
    assert native.state == "destroyed"


@pytest.mark.asyncio
async def test_recovery_requires_matching_tar_receipt_before_deleting_or_creating(monkeypatch):
    _, adapter, client, _, native = configured()
    state = session_for(adapter, native).state
    state.koder_owner = "previous-generation"
    monkeypatch.setattr(dc._ControlledState, "assert_path_grants_rebound", lambda self: None)
    adapter.recovery_context = {"owner": "wrong", "sandbox_id": native.id}
    with pytest.raises(BackendControlError, match="owned workspace tar"):
        await client.resume(state)
    adapter.client.create.assert_not_awaited()
    adapter.client.get.assert_not_awaited()


@pytest.mark.asyncio
async def test_sdk_file_io_is_binary_and_executes_as_declared_user():
    _, adapter, _, _, native = configured()
    adapter.sandbox = native
    inner = session_for(adapter, native)
    inner._validate_path_access = AsyncMock(side_effect=lambda path, **kwargs: Path(path))
    content = b"\x00\xff binary"
    adapter._exec = AsyncMock(
        return_value=ExecResult(stdout=base64.b64encode(content), stderr=b"", exit_code=0)
    )
    assert (
        await inner.read("/workspace/owned", user=User(name=dc.WORKLOAD_USER))
    ).read() == content
    argv = adapter._exec.call_args.args[0]
    assert argv[:3] == ("/usr/bin/python3", "-I", adapter.launcher_path)
    assert json.loads(argv[3])["user"] == dc.WORKLOAD_USER
    await inner.write("/workspace/owned", io.BytesIO(content), user=dc.WORKLOAD_USER)
    transfer = native.fs.upload_file.call_args.args[1]
    assert transfer.startswith("/root/koder-control/input-")
    launch = json.loads(adapter._exec.call_args.args[0][3])
    assert launch["input"] == transfer and launch["user"] == dc.WORKLOAD_USER
    native.fs.delete_file.assert_awaited_once_with(transfer, request_timeout=30)
    with pytest.raises(BackendControlError, match="unowned"):
        inner._prepare_exec_command("true", shell=False, user="another-user")


@pytest.mark.asyncio
async def test_native_execution_requires_exit_and_keeps_control_environment_clean():
    _, adapter, _, _, native = configured()
    adapter.sandbox = native
    adapter.workload_environment = {"LD_PRELOAD": "/workspace/untrusted"}
    assert (await adapter._exec(["true"])).ok()
    command = native.process.execute_session_command.call_args.args[1].command
    assert "exec /usr/bin/env -i" in command and "LD_PRELOAD" not in command
    native.process.execute_session_command.return_value.exit_code = None
    adapter.terminate = AsyncMock(return_value=StopResult("confirmed-deleted", "synthetic"))
    with pytest.raises(BackendControlError, match="observed exit"):
        await adapter._exec(["true"])
    adapter.terminate.assert_awaited_once()


@pytest.mark.asyncio
async def test_pty_replaces_root_shell_before_exposing_workload_input(monkeypatch):
    _, adapter, _, _, native = configured()
    inner = session_for(adapter, native)
    observed = []

    async def start(self, *command, user, **kwargs):
        observed.extend(self._prepare_exec_command(*command, user=user, shell=False))

    monkeypatch.setattr(DaytonaSandboxSession, "pty_exec_start", start)
    await inner.pty_exec_start("/bin/sh", tty=True, user=dc.WORKLOAD_USER)
    assert observed[:4] == ["exec", "/usr/bin/python3", "-I", adapter.launcher_path]
    assert json.loads(observed[4])["user"] == dc.WORKLOAD_USER
    assert inner._prepare_exec_command("true", shell=False, user=None) == ["true"]
    with pytest.raises(BackendControlError, match="workload identity"):
        await inner.pty_exec_start("/bin/sh", tty=True, user="root")


@pytest.mark.asyncio
async def test_bounded_read_acquires_only_requested_prefix_and_declared_user():
    _, adapter, _, _, native = configured()
    inner = session_for(adapter, native)
    inner._validate_path_access = AsyncMock(return_value=Path("/workspace/file"))
    session = SimpleNamespace(
        _inner=inner,
        exec=AsyncMock(return_value=ExecResult(stdout=b"AP8=", stderr=b"", exit_code=0)),
    )
    workspace = SimpleNamespace(start=AsyncMock(return_value=session))
    result = await adapter.read_bounded(
        workspace, Path("/workspace/file"), user=dc.WORKLOAD_USER, max_bytes=2, timeout=1
    )
    assert result == b"\x00\xff"
    assert session.exec.call_args.args[-1] == "2"
    assert session.exec.call_args.kwargs["user"] == dc.WORKLOAD_USER
    with pytest.raises(ValueError):
        await adapter.read_bounded(
            workspace, Path("/workspace/file"), user=None, max_bytes=0, timeout=1
        )
    assert workspace.start.await_count == 1


def test_unsupported_provider_bounds_are_rejected_before_allocation():
    for limits, match in (
        ({"resources": {"pids": 8}}, "PID"),
        ({"resources": {"cpu": 0.5}}, "integer"),
        ({"resources": {"memoryMiB": 256}}, "GiB"),
        ({"workspaceTtlSeconds": None}, "finite"),
    ):
        with pytest.raises(BackendControlError, match=match):
            configured(limits=limits)
    _, adapter, _, _, _ = configured()
    adapter.check_required_capabilities(workspace_stdio=True)
    assert not adapter.allocation_started


def test_restricted_plan_does_not_silently_accept_finer_host_rules():
    with pytest.raises(BackendControlError, match="host-deny"):
        configured(
            network={
                "transport": "native",
                "mode": "enabled",
                "deniedHosts": ["private.example.test"],
            }
        )


def test_old_sdk_missing_native_ttl_is_rejected_before_allocation(monkeypatch):
    monkeypatch.setattr(
        Params,
        "model_fields",
        {key: value for key, value in Params.model_fields.items() if key != "ttl_minutes"},
    )
    with pytest.raises(BackendControlError, match="native TTL/network"):
        configured()


@pytest.mark.asyncio
async def test_missing_process_domain_stops_creation_before_inputs_and_deletes_allocation():
    _, adapter, client, options, native = configured()
    adapter.control = SimpleNamespace(absolute_expires_at=time.time() + 550)
    adapter._root_command = AsyncMock(
        return_value=ExecResult(
            stdout=b'{"error":"workload process domain requires a writable cgroup v2 mount"}',
            stderr=b"",
            exit_code=0,
        )
    )
    adapter._exec = AsyncMock()
    with pytest.raises(BackendControlError, match="Daytona process domain: .*writable cgroup v2"):
        await client.create(manifest=Manifest(root="/workspace"), options=options)
    adapter._root_command.assert_awaited_once()
    adapter._exec.assert_not_awaited()
    native.fs.upload_file.assert_not_awaited()
    assert native.state == "destroyed"


@pytest.mark.asyncio
async def test_prepare_joins_workload_before_privilege_drop_and_seal_requires_kernel_evidence():
    _, adapter, _, _, native = configured()
    adapter.sandbox = native
    success = ExecResult(
        stdout=json.dumps({"path": adapter.cgroup_path, "populated": False}).encode(),
        stderr=b"",
        exit_code=0,
    )
    adapter._root_command = AsyncMock(return_value=success)
    adapter._exec = AsyncMock(return_value=ExecResult(stdout=b"", stderr=b"", exit_code=0))
    await adapter.prepare_process_domain()
    installation = ast.parse(adapter._root_command.call_args_list[1].args[0])
    launcher = next(
        node.args[0].value
        for node in ast.walk(installation)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "write_text"
        and isinstance(node.args[0], ast.Constant)
        and "os.execvp" in str(node.args[0].value)
    )
    tree = ast.parse(launcher)
    join = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Subscript)
        and isinstance(node.func.slice, ast.Constant)
        and node.func.slice.value == "join"
    )
    drop = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "setuid"
    )
    nnp = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "prctl"
    )
    assert join.lineno < nnp.lineno < drop.lineno
    adapter._root_command.return_value = ExecResult(
        stdout=b'{"error":"workload process domain remains populated after cgroup.kill"}',
        stderr=b"",
        exit_code=0,
    )
    with pytest.raises(BackendControlError, match="remains populated after cgroup.kill"):
        await adapter.seal(None)

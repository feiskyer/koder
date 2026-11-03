"""Blaxel control contracts using provider models and fake HTTP, without an account."""

from __future__ import annotations

import ast
import asyncio
import copy
import io
import json
import shlex
import tarfile
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

pytest.importorskip("blaxel.core.sandbox")

from agents.extensions.sandbox.blaxel.sandbox import (  # noqa: E402
    BlaxelSandboxClient,
    BlaxelSandboxClientOptions,
)
from agents.sandbox import Manifest  # noqa: E402
from agents.sandbox.snapshot import resolve_snapshot  # noqa: E402
from agents.sandbox.types import ExecResult, User  # noqa: E402
from blaxel.core.client.client import Client  # noqa: E402
from blaxel.core.sandbox.client.models import ProcessResponse  # noqa: E402

from koder_agent.harness.sandbox.backend_control import (  # noqa: E402
    BackendControl,
    BackendControlError,
    prepare_backend_plan,
)
from koder_agent.harness.sandbox.blaxel_control import (  # noqa: E402
    WORKLOAD_USER,
    _ControlledState,
    _validate_archive,
)
from koder_agent.harness.sandbox.control import Phase, StopResult  # noqa: E402
from koder_agent.harness.sandbox.policy import SandboxPolicy  # noqa: E402


@pytest.fixture(autouse=True)
def no_external_http(monkeypatch):
    async def blocked(*args, **kwargs):
        raise AssertionError("Blaxel control tests require fake HTTP transport")

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", blocked)


def configured(*, network=None, limits=None, options=None):
    policy = SandboxPolicy.from_config(
        {
            "enabled": True,
            "version": 1,
            "backend": "blaxel",
            "network": network or {"mode": "disabled"},
            "limits": limits or {},
        }
    )
    plan, adapter = prepare_backend_plan(policy, SimpleNamespace(backend="blaxel"))
    client, options = adapter.configure(
        BlaxelSandboxClient(token="synthetic-key"),
        options or BlaxelSandboxClientOptions(),
        Manifest(root="/workspace"),
    )
    adapter.owner = "owned-generation"
    adapter._context = {
        "base_url": "https://blaxel.test/v0",
        "run_url": "https://run.blaxel.test",
        "workspace": "synthetic-workspace",
        "credential_fingerprint": "synthetic-fingerprint",
    }
    adapter._headers = {
        "X-Blaxel-Authorization": "Bearer synthetic-key",
        "X-Blaxel-Workspace": "synthetic-workspace",
    }
    return plan, adapter, client, options


class Provider:
    def __init__(self, adapter):
        self.adapter, self.record = adapter, None
        self.requests = []
        self.delete_status = 200
        self.on_create = self.on_update = None
        adapter.client = Client(
            base_url="https://blaxel.test/v0",
            headers=adapter._headers,
            raise_on_unexpected_status=False,
            httpx_args={"transport": httpx.MockTransport(self.handle), "trust_env": False},
        )

    def handle(self, request):
        self.requests.append(request)
        if request.method == "POST":
            assert request.url.params["createIfNotExist"] == "false"
            self.record = json.loads(request.content)
            self.record["metadata"].update(
                workspace="synthetic-workspace", createdAt="2026-11-10T00:00:00Z"
            )
            self.record["status"] = "DEPLOYED"
            if self.on_create:
                self.on_create(self.record)
        elif request.method == "PUT":
            self.record = json.loads(request.content)
            if self.on_update:
                self.on_update(self.record)
        elif request.method == "DELETE":
            if self.delete_status != 200:
                return httpx.Response(
                    self.delete_status,
                    json={"code": self.delete_status, "error": "fixture-delete-failed"},
                )
            self.record["status"] = "TERMINATED"
        if self.record is None:
            return httpx.Response(404, json={"code": 404, "error": "not-found"})
        return httpx.Response(200, json=self.record)


async def created(**kwargs):
    plan, adapter, client, options = configured(**kwargs)
    provider = Provider(adapter)
    adapter.prepare_process_domain = AsyncMock()
    session = await client.create(
        manifest=Manifest(root="/workspace", users=(User(name=WORKLOAD_USER),)), options=options
    )
    return plan, adapter, client, options, provider, session


@pytest.mark.asyncio
async def test_create_installs_native_bounds_before_workspace_start(monkeypatch):
    _, adapter, _, _, provider, session = await created(
        limits={"resources": {"cpu": 1, "memoryMiB": 2048}}
    )
    assert isinstance(adapter, BackendControl)
    request = json.loads(provider.requests[0].content)
    spec = request["spec"]
    assert spec["network"]["firewall"] == {"rulesets": ["proxy"]}
    assert spec["network"]["allowedDomains"] == []
    assert spec["network"]["forbiddenDomains"] == ["*"]
    assert spec["runtime"]["memory"] == 2048
    expires = datetime.fromisoformat(spec["runtime"]["expires"]).timestamp()
    assert time.time() < expires <= time.time() + 60
    assert spec["runtime"]["ports"] == [] and spec["volumes"] == []
    assert request["metadata"]["labels"] == {"koder_workspace_generation": adapter.owner}
    assert (
        adapter.sandbox.config.force_url
        == f"https://run.blaxel.test/synthetic-workspace/sandboxes/{adapter.name_for(adapter.owner)}"
    )
    assert session.state.koder_owner == adapter.owner and session.state.koder_created_at
    adapter.prepare_process_domain.assert_awaited_once()

    async def existing_account(*argv):
        if argv[0] == "useradd":
            raise RuntimeError("workload user already exists")

    monkeypatch.setattr(session._inner, "_exec_checked_nonzero", existing_account)
    monkeypatch.setattr(session._inner, "mkdir", AsyncMock())
    await session._inner._start_workspace()
    with pytest.raises(BackendControlError, match="replayed"):
        await adapter.allocate()
    assert sum(r.method == "POST" for r in provider.requests) == 1
    await adapter.aclose()


@pytest.mark.asyncio
async def test_phase_policy_replacement_and_revoke_seal():
    _, adapter, _, _, provider, _ = await created(
        network={
            "transport": "native",
            "setup": {"mode": "disabled"},
            "mode": "restricted",
            "allowedHosts": ["api.example.test"],
            "deniedHosts": ["blocked.example.test"],
        }
    )
    adapter.control = SimpleNamespace(phase=Phase.RUN, remaining_lease_seconds=lambda: 40)
    await adapter.control_updated({})
    policy = provider.record["spec"]["network"]
    assert policy["allowedDomains"] == ["api.example.test"]
    assert policy["forbiddenDomains"] == ["blocked.example.test"]
    assert policy["firewall"] == {"rulesets": ["proxy"]}
    assert adapter._expires_at <= time.time() + 40
    adapter.seal = AsyncMock()
    adapter.control.phase = Phase.LOCKED
    adapter._revoke()
    await adapter._revoke_task
    assert provider.record["spec"]["network"]["forbiddenDomains"] == ["*"]
    adapter.seal.assert_awaited_once()
    await adapter.aclose()


@pytest.mark.asyncio
async def test_native_policy_or_expiry_drift_fails_before_commands():
    _, adapter, _, _, provider, session = await created()
    provider.record["spec"]["network"]["firewall"]["rulesets"] = ["default"]
    with pytest.raises(BackendControlError, match="firewall"):
        await adapter.verify_session(session)
    provider.record["spec"]["network"] = copy.deepcopy(adapter._applied_network)
    provider.record["spec"]["runtime"]["expires"] = datetime.fromtimestamp(
        time.time() + 600, UTC
    ).isoformat()
    with pytest.raises(BackendControlError, match="expiry"):
        await adapter.verify_session(session)
    await adapter.aclose()


@pytest.mark.asyncio
async def test_delete_http_error_is_unconfirmed_and_retry_observes_termination():
    _, adapter, client, _, provider, session = await created()
    provider.delete_status = 500
    assert (await adapter.terminate(None, None)).status == "unconfirmed"
    with pytest.raises(BackendControlError, match="not confirmed"):
        await client.delete(session)
    provider.delete_status = 200
    result = await adapter.terminate(None, None)
    assert result.status == "confirmed-deleted"
    assert provider.record["status"] == "TERMINATED"
    assert provider.requests[-1].method == "GET"
    await adapter.aclose()


@pytest.mark.asyncio
async def test_unknown_create_absence_retains_cleanup_until_owned_late_result():
    _, adapter, _, _ = configured()
    provider = Provider(adapter)
    adapter.allocation_started = True
    context = await adapter.allocation_context()
    result = await adapter.terminate_by_owner(adapter.owner, expected_context=context)
    assert result.status == "unconfirmed" and "unsettled" in result.reason
    adapter.allocation_started = False
    await adapter.allocate()
    adapter.sandbox = None  # Lost create result, while the provider retained its owner metadata.
    assert (
        await adapter.terminate_by_owner(adapter.owner, expected_context=context)
    ).status == "confirmed-deleted"
    assert provider.record["status"] == "TERMINATED"
    await adapter.aclose()


@pytest.mark.asyncio
async def test_changed_account_or_recreated_name_never_deletes():
    _, adapter, _, _, provider, _ = await created()
    context = {**(await adapter.allocation_context()), **adapter.allocation_identity()}
    other = {**context, "workspace": "another-workspace"}
    assert (
        await adapter.terminate_by_owner(adapter.owner, expected_context=other)
    ).status == "unconfirmed"
    provider.record["metadata"]["createdAt"] = "2026-11-10T00:00:01Z"
    assert (
        await adapter.terminate_by_owner(adapter.owner, expected_context=context)
    ).status == "unconfirmed"
    assert not any(r.method == "DELETE" for r in provider.requests)
    await adapter.aclose()


@pytest.mark.asyncio
async def test_failed_network_readback_closes_compute_on_revocation():
    _, adapter, _, _, provider, _ = await created()
    adapter.control = SimpleNamespace(phase=Phase.LOCKED, remaining_lease_seconds=lambda: 30)
    provider.on_update = lambda record: record["spec"]["network"].update(forbiddenDomains=[])
    adapter.seal = AsyncMock()
    with pytest.raises(BackendControlError, match="firewall"):
        await adapter._close_access()
    assert provider.record["status"] == "TERMINATED"
    adapter.seal.assert_not_called()
    await adapter.aclose()


@pytest.mark.asyncio
async def test_cancellation_waits_for_late_create_and_keeps_identity():
    _, adapter, _, _ = configured()
    Provider(adapter)
    real_api, started, release = adapter._api, asyncio.Event(), asyncio.Event()

    async def delayed(operation, **kwargs):
        result = await real_api(operation, **kwargs)
        if operation == "create":
            started.set()
            await release.wait()
        return result

    adapter._api = delayed
    task = asyncio.create_task(adapter.allocate())
    await asyncio.wait_for(started.wait(), timeout=2)
    task.cancel()
    await asyncio.sleep(0)
    assert not task.done()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert adapter.allocation_identity()["created_at"]
    assert (await adapter.terminate(None, None)).status == "confirmed-deleted"
    await adapter.aclose()


@pytest.mark.asyncio
async def test_command_uses_native_seconds_cwd_and_unprivileged_launcher():
    _, adapter, _, _, _, session = await created()
    adapter.sandbox.process.exec = AsyncMock(
        return_value=ProcessResponse.from_dict(
            {
                "command": "pwd",
                "completed_at": "Tue, 10 Nov 2026 00:00:01 GMT",
                "started_at": "Tue, 10 Nov 2026 00:00:00 GMT",
                "logs": "ok",
                "name": "fixture-command",
                "working_dir": "/workspace",
                "pid": "123",
                "status": "completed",
                "exit_code": 0,
                "stdout": "ok",
                "stderr": "",
            }
        )
    )
    result = await session.exec("pwd", shell=False, user=User(name=WORKLOAD_USER), timeout=7)
    request = adapter.sandbox.process.exec.call_args.args[0]
    assert request["timeout"] == 7 and request["working_dir"] == "/workspace"
    assert shlex.split(request["command"])[:3] == ["/usr/bin/python3", "-I", adapter.launcher_path]
    assert result.stdout == b"ok"
    assert not session.supports_pty()
    with pytest.raises(BackendControlError, match="identity"):
        await session.exec("id", user="nobody")
    await adapter.aclose()


@pytest.mark.asyncio
async def test_unknown_command_timeout_terminates_whole_domain_without_recursion():
    _, adapter, _, _, provider, _ = await created()
    adapter.sandbox.process.exec = AsyncMock(side_effect=TimeoutError)
    with pytest.raises(TimeoutError):
        await adapter._exec(["sleep", "99"], timeout=1)
    assert provider.record["status"] == "TERMINATED"
    assert adapter.sandbox.process.exec.await_count == 1
    await adapter.aclose()


@pytest.mark.asyncio
async def test_revocation_closes_network_even_when_unlock_invalidates_run_epoch():
    _, adapter, _, _, provider, _ = await created(
        network={"transport": "native", "mode": "restricted", "allowedHosts": ["api.example.test"]}
    )
    adapter.control = SimpleNamespace(phase=Phase.RUN, remaining_lease_seconds=lambda: 30)
    adapter.seal = AsyncMock()
    await adapter._close_access()
    assert provider.record["spec"]["network"]["forbiddenDomains"] == ["*"]
    await adapter._update_native(network=adapter._applied_network)
    assert provider.record["spec"]["network"]["forbiddenDomains"] == ["*"]
    await adapter.control_updated({})
    assert provider.record["spec"]["network"]["allowedDomains"] == ["api.example.test"]
    await adapter.aclose()


@pytest.mark.asyncio
async def test_replaced_named_resource_cannot_receive_a_command():
    _, adapter, _, _, provider, _ = await created()
    adapter.sandbox.process.exec = AsyncMock()
    provider.record["metadata"]["createdAt"] = "2026-11-10T00:00:02Z"
    with pytest.raises(BackendControlError, match="identity changed"):
        await adapter._exec(["id"])
    adapter.sandbox.process.exec.assert_not_called()
    await adapter.aclose()


@pytest.mark.asyncio
async def test_binary_read_and_write_run_file_access_as_declared_user():
    _, adapter, _, _, _, session = await created()
    inner = session._inner
    inner._validate_path_access = AsyncMock(side_effect=lambda path, **_: Path(path))
    adapter._root_command = AsyncMock(return_value=ExecResult(stdout=b"", stderr=b"", exit_code=0))
    adapter.sandbox.fs.read_binary = AsyncMock(return_value=b"\x00\xff\n")
    adapter.sandbox.fs.write_binary = AsyncMock()
    stream = await inner.read(Path("/workspace/input"), user=WORKLOAD_USER)
    assert stream.read() == b"\x00\xff\n"
    read_script = adapter._root_command.call_args_list[0].args[0]
    assert adapter.launcher_path in read_script and "/workspace/input" in read_script
    assert adapter.sandbox.fs.read_binary.call_args.args[0].startswith(
        "/root/koder-control/transfer-"
    )
    adapter._root_command.reset_mock()
    await inner.write(Path("/workspace/output"), io.BytesIO(b"\xff\x00"), user=WORKLOAD_USER)
    assert adapter.sandbox.fs.write_binary.call_args.args[1] == b"\xff\x00"
    write_script = adapter._root_command.call_args_list[0].args[0]
    assert adapter.launcher_path in write_script and "/workspace/output" in write_script
    await adapter.aclose()


@pytest.mark.asyncio
async def test_bounded_read_checks_limits_before_start_and_limits_guest_read():
    _, adapter, _, _, _, session = await created()
    workspace = SimpleNamespace(start=AsyncMock(return_value=session))
    with pytest.raises(ValueError):
        await adapter.read_bounded(
            workspace, Path("/workspace/f"), user=WORKLOAD_USER, max_bytes=0, timeout=1
        )
    workspace.start.assert_not_called()
    session._inner._validate_path_access = AsyncMock(return_value=Path("/workspace/f"))
    adapter._root_command = AsyncMock()
    adapter.sandbox.fs.read_binary = AsyncMock(return_value=b"abc")
    assert (
        await adapter.read_bounded(
            workspace, Path("/workspace/f"), user=WORKLOAD_USER, max_bytes=3, timeout=1
        )
        == b"abc"
    )
    assert "f.read(3)" in adapter._root_command.call_args_list[0].args[0]
    await adapter.aclose()


@pytest.mark.asyncio
async def test_workspace_archive_excludes_paths_with_spaces():
    _, adapter, _, _, _, session = await created()
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w"):
        pass
    session._inner._persist_workspace_skip_relpaths = lambda: {Path("private tokens")}
    session._inner._exec_internal = AsyncMock(
        return_value=ExecResult(stdout=b"", stderr=b"", exit_code=0)
    )
    adapter._remove_temporary = AsyncMock()
    adapter.sandbox.fs.read_binary = AsyncMock(return_value=archive.getvalue())
    await session._inner.persist_workspace()
    assert "--exclude=./private tokens" in session._inner._exec_internal.call_args.args
    await adapter.aclose()


@pytest.mark.asyncio
async def test_recovery_rejects_missing_snapshot_without_replaying_create():
    _, adapter, client, options = configured()
    state = _ControlledState(
        session_id="00000000-0000-0000-0000-000000000001",
        manifest=Manifest(root="/workspace"),
        snapshot=resolve_snapshot(None, "empty"),
        sandbox_name="koder-old",
        image=options.image,
        region=options.region,
        koder_owner="old",
        koder_created_at="old-time",
    )
    adapter.recovery_context = {
        "owner": "old",
        "created_at": "old-time",
        "sandbox_name": "koder-old",
    }
    adapter.allocate = AsyncMock()
    with pytest.raises(BackendControlError, match="tar receipt"):
        await client.resume(state)
    adapter.allocate.assert_not_called()


@pytest.mark.asyncio
async def test_recovery_deletes_old_owner_before_creating_from_tar(monkeypatch):
    _, adapter, client, options = configured()
    snapshot = resolve_snapshot(None, "restorable")
    monkeypatch.setattr(type(snapshot), "restorable", AsyncMock(return_value=True))
    state = _ControlledState(
        session_id="00000000-0000-0000-0000-000000000001",
        manifest=Manifest(root="/workspace"),
        snapshot=snapshot,
        sandbox_name="koder-old",
        image=options.image,
        region=options.region,
        koder_owner="old",
        koder_created_at="old-time",
    )
    adapter.recovery_context = {
        "owner": "old",
        "created_at": "old-time",
        "sandbox_name": "koder-old",
    }
    order = []

    async def terminate(*args, **kwargs):
        order.append("delete")
        return StopResult("confirmed-deleted", "fixture")

    adapter.terminate_by_owner = terminate
    client.create = AsyncMock(side_effect=lambda **kwargs: order.append("create"))
    await client.resume(state)
    assert order == ["delete", "create"]
    assert client.create.call_args.kwargs["snapshot"] is snapshot


def test_unsupported_dimensions_fail_before_allocation():
    with pytest.raises(BackendControlError, match="coupled"):
        configured(limits={"resources": {"cpu": 1, "memoryMiB": 4096}})
    with pytest.raises(BackendControlError, match="PID"):
        configured(limits={"resources": {"pids": 100}})
    _, adapter, _, _ = configured()
    adapter.check_required_capabilities(workspace_stdio=True)
    with pytest.raises(BackendControlError, match="pause"):
        configured(options=BlaxelSandboxClientOptions(pause_on_exit=True))


def test_archive_refuses_setuid_and_external_symlink():
    for mode, link in ((0o4755, None), (0o644, "/etc/shadow")):
        stream = io.BytesIO()
        with tarfile.open(fileobj=stream, mode="w") as archive:
            entry = tarfile.TarInfo("entry")
            entry.mode = mode
            if link:
                entry.type, entry.linkname = tarfile.SYMTYPE, link
            archive.addfile(entry)
        with pytest.raises(Exception):
            _validate_archive(stream)


@pytest.mark.asyncio
async def test_resource_change_requires_new_compute():
    plan, adapter, _, _ = configured()
    new_plan = replace(
        plan,
        config=replace(
            plan.config,
            limits=replace(
                plan.config.limits, resources=replace(plan.config.limits.resources, memory_mib=2048)
            ),
        ),
    )
    with pytest.raises(BackendControlError, match="new allocation"):
        await adapter.apply_limits(new_plan)


@pytest.mark.asyncio
async def test_missing_process_domain_stops_creation_before_inputs_and_deletes_allocation():
    _, adapter, client, options = configured()
    provider = Provider(adapter)
    adapter._root_command = AsyncMock(
        return_value=ExecResult(
            stdout=b'{"error":"workload process domain requires a writable cgroup v2 mount"}',
            stderr=b"",
            exit_code=0,
        )
    )
    adapter._exec = AsyncMock()
    with pytest.raises(BackendControlError, match="Blaxel process domain: .*writable cgroup v2"):
        await client.create(manifest=Manifest(root="/workspace"), options=options)
    adapter._root_command.assert_awaited_once()
    adapter._exec.assert_not_awaited()
    assert provider.record["status"] == "TERMINATED"


@pytest.mark.asyncio
async def test_prepare_joins_workload_before_privilege_drop_and_seal_requires_kernel_evidence():
    _, adapter, _, _ = configured()
    adapter.sandbox = SimpleNamespace()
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

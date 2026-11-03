"""Modal control contracts against the installed SDK shapes, without account access."""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import modal
import pytest
from agents.extensions.sandbox.modal.sandbox import (
    ModalImageSelector,
    ModalSandboxClient,
    ModalSandboxClientOptions,
)
from agents.sandbox import Manifest
from agents.sandbox.snapshot import LocalSnapshot, resolve_snapshot
from agents.sandbox.types import ExecResult, User

from koder_agent.harness.sandbox.authority import constrain_plan
from koder_agent.harness.sandbox.backend_control import (
    BackendControl,
    BackendControlError,
    prepare_backend_plan,
)
from koder_agent.harness.sandbox.control import Phase, StopResult
from koder_agent.harness.sandbox.modal_control import (
    WORKLOAD_USER,
    _ControlledSession,
    _ControlledState,
)
from koder_agent.harness.sandbox.policy import SandboxPolicy
from koder_agent.harness.sandbox.process_domain import process_domain_path


def configured(*, network=None, limits=None, create_timeout=None):
    policy = SandboxPolicy.from_config(
        {
            "enabled": True,
            "version": 1,
            "backend": "modal",
            "network": network or {"mode": "disabled"},
            "limits": {"workspaceTtlSeconds": 600, **(limits or {})},
        }
    )
    plan, adapter = prepare_backend_plan(policy, SimpleNamespace(backend="modal"))
    client, options = adapter.configure(
        ModalSandboxClient(image=ModalImageSelector.from_id("im-fixture")),
        ModalSandboxClientOptions("synthetic-app", sandbox_create_timeout_s=create_timeout),
        Manifest(root="/workspace"),
    )
    adapter.owner = "owned-generation"
    adapter._context = {
        "server_url": "https://modal.test",
        "app_id": "ap-fixture",
        "app_name": "synthetic-app",
        "environment": "test",
    }
    adapter.client = SimpleNamespace(server_url="https://modal.test")
    adapter.app = SimpleNamespace(app_id="ap-fixture")
    return plan, adapter, client, options


def sandbox(adapter):
    return SimpleNamespace(
        object_id="sb-owned",
        get_tags=SimpleNamespace(
            aio=AsyncMock(return_value={"koder_workspace_generation": adapter.owner})
        ),
        poll=SimpleNamespace(aio=AsyncMock(return_value=None)),
        terminate=SimpleNamespace(aio=AsyncMock()),
        _experimental_set_outbound_network_policy=SimpleNamespace(aio=AsyncMock()),
    )


@pytest.mark.asyncio
async def test_creation_has_native_bounds_before_any_workspace_start(monkeypatch):
    _, adapter, client, options = configured(limits={"resources": {"cpu": 1, "memoryMiB": 256}})
    native = sandbox(adapter)
    create = AsyncMock(return_value=native)
    monkeypatch.setattr(modal.Sandbox.create, "aio", create)
    adapter.prepare_process_domain = AsyncMock()
    session = await client.create(
        manifest=Manifest(root="/workspace", users=(User(name=WORKLOAD_USER),)), options=options
    )
    assert isinstance(adapter, BackendControl)
    request = create.call_args.kwargs
    assert request["block_network"] is True and request["inbound_cidr_allowlist"] == []
    assert request["cpu"] == (1.0, 1.0) and request["memory"] == (256, 256)
    assert 0 < request["timeout"] <= 600
    assert request["name"] == adapter.name_for(adapter.owner)
    assert request["tags"] == {"koder_workspace_generation": adapter.owner}
    assert request["include_oidc_identity_token"] is False
    assert request["runtime"] == "vm"
    assert session.state.koder_owner == adapter.owner and session.state.image_id == "im-fixture"
    assert not session._inner._running  # verify did not enter SDK start/materialize.
    adapter.prepare_process_domain.assert_awaited_once()

    async def existing_account(*argv):
        if argv[0] == "useradd":
            raise RuntimeError("workload user already exists")

    monkeypatch.setattr(session._inner, "_exec_checked_nonzero", existing_account)
    monkeypatch.setattr(session._inner, "mkdir", AsyncMock())
    await session._inner._start_workspace()
    with pytest.raises(BackendControlError, match="replayed"):
        await adapter.allocate()
    assert create.await_count == 1


@pytest.mark.asyncio
async def test_native_phase_switch_and_revoke_close_existing_domain():
    _, adapter, _, _ = configured(
        network={
            "transport": "native",
            "setup": {"mode": "disabled"},
            "mode": "restricted",
            "allowedHosts": ["api.example.test", "203.0.113.2"],
        }
    )
    adapter.sandbox = sandbox(adapter)
    adapter.control = SimpleNamespace(phase=Phase.RUN)
    adapter._root_command = AsyncMock(
        return_value=ExecResult(
            stdout=json.dumps(
                {"path": process_domain_path(adapter.owner), "populated": False}
            ).encode(),
            stderr=b"",
            exit_code=0,
        )
    )
    await adapter.control_updated({})
    setter = adapter.sandbox._experimental_set_outbound_network_policy.aio
    assert setter.call_args.kwargs == {
        "outbound_cidr_allowlist": ["203.0.113.2/32"],
        "outbound_domain_allowlist": ["api.example.test"],
    }
    parent, _, _, _ = configured(
        network={
            "transport": "native",
            "setup": {"mode": "disabled"},
            "mode": "restricted",
            "allowedHosts": ["api.example.test"],
        }
    )
    adapter.plan = constrain_plan(adapter.plan, bounds=(parent,))
    await adapter.control_updated({})
    assert setter.call_args.kwargs == {
        "outbound_cidr_allowlist": [],
        "outbound_domain_allowlist": ["api.example.test"],
    }
    adapter.control.phase = Phase.LOCKED
    adapter._revoke()
    await adapter._revoke_task
    assert setter.call_args.kwargs == {
        "outbound_cidr_allowlist": [],
        "outbound_domain_allowlist": [],
    }
    adapter._root_command.assert_awaited_once()


@pytest.mark.asyncio
async def test_delete_failure_retains_owner_and_retry_confirms_native_exit(monkeypatch):
    _, adapter, _, _ = configured()
    native = sandbox(adapter)
    adapter.sandbox, adapter.allocation_started = native, True
    listed = [native]

    async def lookup(app_name, name, **kwargs):
        assert app_name == "synthetic-app" and name == adapter.name_for(adapter.owner)
        assert kwargs["environment_name"] == "test"
        if not listed:
            raise modal.exception.NotFoundError("synthetic absent sandbox")
        return listed[0]

    monkeypatch.setattr(modal.Sandbox.from_name, "aio", lookup)
    native.terminate.aio.side_effect = RuntimeError("synthetic remote failure")
    result = await adapter.terminate(None, None)
    assert result.status == "unconfirmed" and adapter.sandbox is native

    async def terminate(*, wait):
        assert wait is True
        native.poll.aio.return_value = 0
        listed.clear()
        return 0

    native.terminate.aio.side_effect = terminate
    assert (await adapter.terminate(None, None)).status == "confirmed-deleted"
    context = await adapter.allocation_context()
    assert (
        await adapter.terminate_by_owner(adapter.owner, expected_context=context)
    ).status == "unconfirmed"
    assert (
        await adapter.terminate_by_owner(
            adapter.owner, expected_context=context, creation_settled=True
        )
    ).status == "confirmed-deleted"


@pytest.mark.asyncio
async def test_create_timeout_keeps_late_allocation_responsibility(monkeypatch):
    _, adapter, _, _ = configured(create_timeout=0.01)

    async def pending(*args, **kwargs):
        assert kwargs["tags"]["koder_workspace_generation"] == adapter.owner
        await asyncio.Event().wait()

    monkeypatch.setattr(modal.Sandbox.create, "aio", pending)
    with pytest.raises(TimeoutError):
        await adapter.allocate()
    assert adapter.allocation_started and adapter.sandbox is None
    assert (await adapter.allocation_context())["sandbox_name"] == adapter.name_for(adapter.owner)
    with pytest.raises(BackendControlError, match="unresolved"):
        await adapter.seal(None)


@pytest.mark.asyncio
async def test_sdk_file_operations_use_the_actual_workload_launcher(monkeypatch):
    _, adapter, _, _ = configured()
    native = sandbox(adapter)
    adapter.sandbox = native
    state = _ControlledState(
        app_name="synthetic-app",
        manifest=Manifest(root="/workspace"),
        sandbox_id=native.object_id,
        koder_owner=adapter.owner,
        snapshot=resolve_snapshot(None, "modal-test"),
    )
    session = _ControlledSession(adapter=adapter, state=state, sandbox=native)
    session._validate_path_access = AsyncMock(side_effect=lambda path, **kwargs: Path(path))
    session.mkdir = AsyncMock()
    adapter._exec = AsyncMock(
        return_value=ExecResult(stdout=b"owned bytes", stderr=b"", exit_code=0)
    )
    assert (
        await session.read(Path("/workspace/owned"), user=User(name=WORKLOAD_USER))
    ).read() == b"owned bytes"
    argv = adapter._exec.call_args.args[0]
    assert argv[:3] == ("/usr/bin/python3", "-I", adapter.launcher_path)
    assert argv[3:] == ("cat", "--", "/workspace/owned")
    await session.write(Path("/workspace/owned"), io.BytesIO(b"new"), user=WORKLOAD_USER)
    assert adapter._exec.call_args.args[0][:3] == ["/usr/bin/python3", "-I", adapter.launcher_path]
    assert adapter._exec.call_args.kwargs["stdin"] == b"new"
    with pytest.raises(BackendControlError, match="unowned"):
        session._prepare_exec_command("true", shell=False, user="someone-else")


def test_plan_rejects_unavailable_native_bounds_without_allocating():
    with pytest.raises(BackendControlError, match="PID"):
        configured(limits={"resources": {"pids": 20}})
    with pytest.raises(BackendControlError, match="finite"):
        configured(limits={"workspaceTtlSeconds": None})
    _, adapter, _, _ = configured()
    adapter.check_required_capabilities(workspace_stdio=True)
    assert not adapter.allocation_started


@pytest.mark.asyncio
async def test_recovery_requires_old_owner_termination_and_the_frozen_image(tmp_path):
    _, adapter, client, _ = configured()
    adapter.control = SimpleNamespace(
        identity=SimpleNamespace(session_id="session", node_id="node")
    )
    old_context = {
        **adapter._context,
        "owner": "old-generation",
        "sandbox_name": adapter.name_for("old-generation"),
    }
    record = {
        "control": {"identity": {"generation": "old-generation"}},
        "sandbox_state": {"image_id": "im-fixture"},
    }
    allocation = {
        "generation": "old-generation",
        "session_id": "session",
        "node_id": "node",
        "backend_context": old_context,
        "resource_ids": {"sandbox_id": "sb-old"},
    }
    adapter._image = SimpleNamespace(object_id="im-different")
    with pytest.raises(BackendControlError, match="immutable image"):
        await adapter.prepare_recovery(record, data_root=tmp_path, allocations=[allocation])
    adapter._image = None
    await adapter.prepare_recovery(record, data_root=tmp_path, allocations=[allocation])
    snapshot = LocalSnapshot(id="workspace", base_path=tmp_path)
    await snapshot.persist(io.BytesIO(b"synthetic workspace snapshot"))
    state = _ControlledState(
        app_name="synthetic-app",
        image_id="im-fixture",
        manifest=Manifest(root="/workspace"),
        snapshot=snapshot,
        sandbox_id="sb-old",
        koder_owner="old-generation",
    )
    adapter.terminate_by_owner = AsyncMock(return_value=StopResult("unconfirmed", "uncertain"))
    client.create = AsyncMock(return_value="fresh controlled workspace")
    with pytest.raises(BackendControlError, match="old compute termination"):
        await client.resume(state)
    client.create.assert_not_awaited()
    adapter.terminate_by_owner.return_value = StopResult("confirmed-deleted", "native termination")
    assert await client.resume(state) == "fresh controlled workspace"
    assert client.create.call_args.kwargs["snapshot"] is snapshot
    assert state.sandbox_id == "sb-old"

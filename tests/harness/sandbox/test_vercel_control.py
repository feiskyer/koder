"""Vercel control contract with real SDK types and a synthetic native API."""

from __future__ import annotations

import ast
import asyncio
import json
import time
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx2
import pytest
from agents.extensions.sandbox.vercel import VercelSandboxClient, VercelSandboxClientOptions
from agents.sandbox import Manifest
from agents.sandbox.types import User
from vercel.sandbox import NetworkPolicyReadback, SandboxApiError

from koder_agent.harness.sandbox.backend_control import BackendControlError, prepare_backend_plan
from koder_agent.harness.sandbox.control import Phase
from koder_agent.harness.sandbox.policy import SandboxPolicy
from koder_agent.harness.sandbox.vercel_control import (
    WORKLOAD_USER,
    _ControlledProvider,
    native_network_policy,
)


def configured(**values):
    policy = SandboxPolicy.from_config(
        {"enabled": True, "version": 1, "backend": "vercel", **values}
    )
    return prepare_backend_plan(policy, SimpleNamespace(backend="vercel"))


def credentials(monkeypatch):
    value = SimpleNamespace(
        token="synthetic-vercel-token", project_id="project-test", team_id="team-test"
    )
    monkeypatch.setattr("vercel.oidc.credentials.get_credentials", lambda **kwargs: value)
    return value


class NativeExecution:
    def __init__(self):
        self.id = "execution-one"
        self.status = "running"
        self.started_at = int(time.time() * 1000)
        self.execution_time_limit = timedelta(seconds=59)
        self.network_policy = NetworkPolicyReadback(mode="deny-all")
        self.vcpus, self.memory = 2, 1024
        self.stops = self.extensions = 0
        self.commands = []

    async def refresh(self):
        return self

    async def stop(self):
        self.stops += 1
        self.status = "stopped"

    async def extend_execution_time_limit(self, duration):
        self.extensions += 1
        self.execution_time_limit += duration

    async def update_network_policy(self, policy):
        self.network_policy = NetworkPolicyReadback(
            mode=policy.mode, allowed_domains=tuple(policy.allow), subnets=policy.subnets
        )

    async def create_process(self, command, args, **kwargs):
        self.commands.append((command, args, kwargs))
        output = "native command\n"
        if args and "_koder_domain['report_operation']" in args[-1]:
            path = ast.literal_eval(ast.parse(args[-1]).body[-1].value.args[1])
            output = json.dumps({"path": path, "populated": False})
        return SimpleNamespace(
            communicate=AsyncMock(return_value=(output, "")),
            returncode=0,
            kill=AsyncMock(),
        )


class NativeAPI:
    def __init__(self):
        self.execution = NativeExecution()
        self.requests = []
        self.destroyed = False
        self.name = None
        self.gate = None
        self.native = None
        self.aclose = AsyncMock()

    async def create_sandbox(self, **kwargs):
        self.requests.append(kwargs)
        if self.gate is not None:
            await self.gate.wait()
        self.name = kwargs["name"]
        self.execution.execution_time_limit = kwargs["execution_time_limit"]
        await self.execution.update_network_policy(kwargs["network_policy"])
        self.native = SimpleNamespace(
            name=self.name,
            current_session=self.execution,
            current_session_id=self.execution.id,
            tags=kwargs["tags"],
            project_id="project-test",
            persistent=False,
            routes=(),
            image=kwargs["image"],
            destroy=self.destroy,
        )
        return self.native

    async def destroy(self, **kwargs):
        assert self.execution.status == "stopped"
        assert kwargs == {"delete_orphan_snapshots": False}
        self.destroyed = True

    async def get_sandbox(self, *, name):
        if self.destroyed or self.native is None:
            raise SandboxApiError(httpx2.Response(404), "synthetic absent resource")
        assert name == self.name
        return self.native


async def attach(adapter, monkeypatch):
    credentials(monkeypatch)
    native = NativeAPI()
    monkeypatch.setattr("vercel.sandbox.SandboxClient.create", lambda **kwargs: native)
    client, options = adapter.configure(
        VercelSandboxClient(), VercelSandboxClientOptions(), Manifest()
    )
    await adapter.allocation_context()
    return native, client, options


def test_native_policy_preserves_deny_and_refuses_unrepresentable_controls():
    plan, adapter = configured(
        network={
            "transport": "native",
            "mode": "restricted",
            "allowedHosts": ["api.test", "blocked.test"],
            "deniedHosts": ["blocked.test"],
        },
        limits={"resources": {"cpu": 2, "memoryMiB": 1024}},
    )
    assert set(native_network_policy(plan, plan.config.network.run).allow) == {"api.test"}
    _, options = adapter.configure(VercelSandboxClient(), VercelSandboxClientOptions(), Manifest())
    assert options.resources == {"vcpus": 2, "memory": 1024}
    assert options.network_policy == "deny-all"
    with pytest.raises(BackendControlError, match="PID"):
        configured(limits={"resources": {"pids": 32}})
    with pytest.raises(BackendControlError, match="fine-grained"):
        configured(
            network={
                "transport": "native",
                "mode": "restricted",
                "allowedHosts": ["api.test"],
                "rules": [{"id": "r", "host": "api.test"}],
            }
        )


@pytest.mark.asyncio
async def test_owned_create_phase_update_and_delete_use_exact_native_execution(monkeypatch):
    plan, adapter = configured(
        network={"transport": "native", "mode": "restricted", "allowedHosts": ["api.test"]}
    )
    revokers = []
    owner = SimpleNamespace(
        identity=SimpleNamespace(generation="owner-one"),
        phase=Phase.STARTING,
        remaining_lease_seconds=lambda: 600,
        emergency_stop=AsyncMock(),
        add_revoker=lambda callback: (revokers.append(callback), lambda: revokers.remove(callback))[
            1
        ],
    )
    adapter.bind_control(owner)
    native, client, options = await attach(adapter, monkeypatch)
    monkeypatch.setattr(adapter, "prepare_process_domain", AsyncMock())
    monkeypatch.setattr(adapter, "start_lease", lambda: None)
    before = await adapter.allocation_context()
    session = await client.create(
        manifest=Manifest(users=(User(name=WORKLOAD_USER),)), options=options
    )

    async def existing_account(*argv):
        if argv[0] == "useradd":
            raise RuntimeError("workload user already exists")

    monkeypatch.setattr(session._inner, "_exec_checked_nonzero", existing_account)
    await session._inner._start_workspace()
    assert await adapter.allocation_context() == before
    request = native.requests[0]
    assert request["tags"] == {"koder_workspace_generation": "owner-one"}
    assert request["network_policy"].mode == "deny-all"
    assert request["persistent"] is False and request["destroy"] is False
    assert "synthetic-vercel-token" not in repr(request)
    assert session._inner._prepare_exec_command("id", shell=False, user=WORKLOAD_USER)[:3] == [
        "/usr/bin/python3",
        "-I",
        adapter.launcher_path,
    ]
    result = await session._inner._exec_internal("id", timeout=2)
    assert result.stdout == b"native command\n" and result.exit_code == 0
    assert native.execution.commands[-1][2]["sudo"] is True
    assert native.execution.commands[-1][2]["kill_after"] == 2
    owner.phase = Phase.RUN
    await adapter.control_updated({})
    assert native.execution.network_policy.allowed_domains == ("api.test",)
    await adapter.verify_session(session)
    monkeypatch.setattr(adapter, "seal", AsyncMock())
    owner.phase = Phase.LOCKED
    revokers[0]()
    await adapter.control_updated({})
    adapter.seal.assert_awaited_once()
    assert native.execution.network_policy.mode == "deny-all"
    native.native.current_session_id = "different-execution"
    with pytest.raises(BackendControlError, match="ownership"):
        await adapter.verify_session(session)
    result = await adapter.terminate(None, session)
    assert result.status == "unconfirmed" and not native.destroyed
    native.native.current_session_id = native.execution.id
    await session._inner.shutdown()
    await client.delete(session)
    assert native.execution.stops == 1 and native.destroyed
    await adapter.aclose()


@pytest.mark.asyncio
async def test_native_lease_extends_only_within_owner_deadline_and_stops_on_tightening(monkeypatch):
    _, adapter = configured()
    native, _, options = await attach(adapter, monkeypatch)
    adapter.sandbox = _ControlledProvider(
        native,
        await native.create_sandbox(
            name=adapter.name_for(adapter.owner),
            execution_time_limit=timedelta(seconds=10),
            network_policy=adapter.network_policy(),
            tags={"koder_workspace_generation": adapter.owner},
            image="synthetic-image",
        ),
        adapter,
    )
    remaining = 40
    adapter.control = SimpleNamespace(remaining_lease_seconds=lambda: remaining)
    await adapter._apply_lease()
    assert native.execution.extensions == 1
    assert native.execution.execution_time_limit.total_seconds() <= 40
    remaining = 5
    with pytest.raises(BackendControlError, match="cannot be shortened"):
        await adapter._apply_lease()
    assert native.execution.stops == 1
    await adapter.aclose()


@pytest.mark.asyncio
async def test_cancelled_create_keeps_late_resource_identity_and_unknown_absence(monkeypatch):
    _, adapter = configured()
    native, _, options = await attach(adapter, monkeypatch)
    context = await adapter.allocation_context()
    result = await adapter.terminate_by_owner(adapter.owner, expected_context=context)
    assert result.status == "unconfirmed"
    native.gate = asyncio.Event()
    task = asyncio.create_task(adapter.allocate(options))
    while not native.requests:
        await asyncio.sleep(0)
    task.cancel()
    native.gate.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert adapter.allocation_identity() == {"sandbox_id": "execution-one"}
    assert await adapter.allocation_context() == context
    result = await adapter.terminate(None, None)
    assert result.status == "confirmed-deleted"
    await adapter.aclose()

"""Real ManagedSandbox /vault grants with local-only compute preparation.

Only compute allocation/preparation uses a declared no-process test double.
Policy resolution/checks, plans, control, Vault, MCP SDK/TLS, connection owners,
session commands, artifact text handling and auth cleanup are production paths.
"""

from __future__ import annotations

import asyncio
import json
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from agents import RunConfig, Runner, function_tool
from agents.testing import ScriptedModel, assistant_message, function_call

import koder_agent.mcp as mcp
from koder_agent.agentic.agent import create_dev_agent
from koder_agent.core.session import EnhancedSQLiteSession
from koder_agent.harness.auth.vault_commands import vault_session_command
from koder_agent.harness.checkpoint import WorkspaceCheckpointStore
from koder_agent.harness.sandbox.control import (
    ControlDeniedError,
    ExecutionPlan,
    SandboxControlRuntime,
    StopResult,
    WorkspaceControl,
    WorkspaceIdentity,
)
from koder_agent.harness.sandbox.manifest import prepare_manifest
from koder_agent.harness.sandbox.sdk_binding import ManagedSandbox
from koder_agent.harness.sandbox.workspace_io import WorkspaceFiles
from koder_agent.harness.sandbox_settings import SandboxSettingsState, resolve_sandbox_policy
from koder_agent.mcp.server_config import MCPExecution
from koder_agent.tools.permission_context import (
    reset_tool_permission_context,
    set_tool_permission_context,
)
from koder_agent.tools.tool_search import deferred_tool_scope, tool_search
from tests.core.test_mcp_schema_refresh import model_snapshot as model_snapshot
from tests.core.test_mcp_schema_refresh import scheduler_for
from tests.harness.sandbox.test_mcp_auth import binding as binding
from tests.mcp.test_managed_http import fixture as fixture


class NoProcessCompute:
    """Explicit substitute for allocation/snapshot only; never launches compute."""

    def __init__(self):
        self.emergency_result = None
        self.closed = False
        self.seals = 0
        self.state_available = True

    def serialize_state(self):
        return {"manifest": {"entries": {}}, "snapshot": {"id": "no-process-test-double"}}

    async def aclose(self):
        self.closed = True
        self.emergency_result = StopResult("confirmed-deleted", "no-process-test-double")

    async def seal(self, workspace):
        assert workspace is self
        self.seals += 1

    async def closed_result(self, workspace):
        assert workspace is self and self.closed
        return self.emergency_result


async def done(*args):
    pass


@pytest_asyncio.fixture
async def runtime_binding(binding, tmp_path, monkeypatch):
    env = binding
    origin = tmp_path / "managed-project"
    (origin / ".koder").mkdir(parents=True)
    settings = origin / ".koder/settings.local.json"
    settings_data = {
        "sandbox": {
            "enabled": True,
            "version": 1,
            "backend": "docker",
            "importProject": False,
            "network": {
                "mode": "restricted",
                "allowedHosts": ["mcp.test"],
                "rules": [
                    {
                        "id": "mcp",
                        "host": "mcp.test",
                        "port": env.port,
                        "methods": ["GET", "POST", "DELETE"],
                        "allowedNetworks": ["127.0.0.1/32"],
                        "requestTimeoutSeconds": 10,
                        "readTimeoutSeconds": 5,
                    }
                ],
            },
        },
    }
    settings.write_text(json.dumps(settings_data))
    monkeypatch.chdir(origin)
    policy = resolve_sandbox_policy(origin)
    state = SandboxSettingsState(
        enabled=True,
        auto_allow_bash_if_sandboxed=False,
        excluded_commands=(),
        enabled_platforms=None,
        settings_path=settings,
        policy_locked=False,
        platform="fixture",
        platform_supported=True,
        platform_enabled=True,
        dependency_errors=(),
        backend="docker",
        policy=policy,
    )
    controls = SandboxControlRuntime(audit_path=tmp_path / "managed-audit.sqlite", vault=env.vault)
    controls._egress = env.gate
    history = EnhancedSQLiteSession("mcp-runtime-session", db_path=tmp_path / "history.sqlite")
    runtime = ManagedSandbox(
        origin=origin,
        history=history,
        state=state,
        allowed_tools=[],
        data_root=tmp_path / "managed-runtime",
        control_runtime=controls,
    )
    compute = NoProcessCompute()

    async def prepare_compute():
        await runtime.check_policy()
        runtime.prepared = await prepare_manifest(
            origin=origin,
            staging_parent=tmp_path / "inputs",
            authorize_read=done,
            import_project=False,
        )
        runtime.workspace = compute
        runtime.backend_control = compute
        runtime.files = WorkspaceFiles(
            workspace=compute,
            prepared=runtime.prepared,
            read_state=history.file_read_state,
            checkpoints=WorkspaceCheckpointStore("remote", root=runtime.data_root / "checkpoints"),
            authorize=runtime._authorize,
            authorize_export=runtime._host_authorize,
            cwd="",
        )

        async def persist(record):
            (tmp_path / "managed-control.json").write_text(json.dumps(record))

        async def terminate():
            await compute.aclose()
            return compute.emergency_result

        plan = ExecutionPlan(
            "no-process-test-double",
            runtime.digest,
            policy.enhancement,
            "HostToolsOnly",
            required_mcp=runtime._required_mcp,
        )
        owner = WorkspaceControl(
            WorkspaceIdentity(controls.runtime_id, history.session_id, "main", "test-generation"),
            plan,
            audit=controls.audit_for(policy.enhancement.audit),
            persist=persist,
            terminate=terminate,
        )
        runtime.control = owner
        runtime.execution_plan = plan
        controls.register(owner)
        await owner.begin_start()
        await owner.enter_setup()
        await owner.seal_setup(cleanup_processes=done, apply_run_policy=done)

    # Keep prepare()/prepare_for_mcp() and all runtime auth methods real.
    monkeypatch.setattr(runtime, "_prepare", prepare_compute)
    config = env.config.model_copy(
        update={"execution": MCPExecution(location="host", required=True)}
    )
    manager = SimpleNamespace(
        list_servers=AsyncMock(return_value=[config]),
        revalidate_project_config=lambda _: True,
    )
    monkeypatch.setattr(mcp, "MCPServerManager", lambda: manager)
    monkeypatch.setattr(mcp, "_load_plugin_mcp_configs", lambda: [])
    monkeypatch.setattr(mcp, "get_allowed_channels", lambda: [])
    owners = []

    async def load():
        owner = await mcp.load_mcp_servers(sandbox=runtime)
        owners.append(owner)
        return owner

    async def command(*args):
        return await vault_session_command(controls, list(args), sandbox=runtime)

    try:
        yield SimpleNamespace(
            **vars(env),
            runtime=runtime,
            controls=controls,
            history=history,
            compute=compute,
            selected_config=config,
            config_manager=manager,
            load=load,
            command=command,
            owners=owners,
            settings=settings,
            settings_data=settings_data,
        )
    finally:
        await runtime.aclose()
        assert all(owner.is_closed for owner in owners)
        assert not runtime._mcp_owners and not runtime._mcp_close_tasks
        assert runtime._mcp_auth is None or runtime._mcp_auth._close_task.done()
        if runtime.workspace is not None:
            assert compute.closed
        await controls.aclose()
        history.close()


@pytest.mark.asyncio
async def test_session_bind_restores_required_original_runtime_owner(runtime_binding, monkeypatch):
    env = runtime_binding
    original_get = env.vault.get
    blocked_get = AsyncMock(side_effect=AssertionError("unbound runtime read a secret"))
    monkeypatch.setattr(env.vault, "get", blocked_get)
    owner = await env.load()
    assert isinstance(env.runtime, ManagedSandbox)
    assert owner.pending_servers == (env.selected_config.name,)
    assert owner in env.runtime._mcp_owners and env.runtime.control is not None
    assert env.requests == []
    blocked_get.assert_not_awaited()
    assert await env.runtime.mcp_oauth_required(env.selected_config)
    with pytest.raises(ControlDeniedError, match="required MCP"):
        await env.runtime.run_config()
    control, compute = env.runtime.control, env.runtime.workspace
    monkeypatch.setattr(env.vault, "get", original_get)
    result = await env.command("bind-mcp", env.selected_config.name)
    assert result.startswith("MCP OAuth bound:")
    assert env.runtime.control is control and env.runtime.workspace is compute
    assert len(env.runtime._mcp_owners) == 1 and env.runtime._mcp_owners[0] is owner
    assert control.model_allowed and owner.schema_revision == 1
    assert env.runtime.mcp_oauth_consumer(env.selected_config) is not None
    assert not await env.runtime.mcp_oauth_required(env.selected_config)
    assert (await owner[0].call_tool("echo", {})).content[0].text == "HTTP_MCP_OK"


@pytest.mark.asyncio
async def test_content_update_does_not_bind_credential_pending_mcp(runtime_binding, monkeypatch):
    env = runtime_binding
    owner = await env.load()
    blocked_get = AsyncMock(side_effect=AssertionError("content update read an unbound secret"))
    monkeypatch.setattr(env.vault, "get", blocked_get)
    epoch = env.runtime.control.epoch

    async def update(recheck):
        recheck()
        return "operator update completed"

    assert await env.runtime._update_content_owned(update) == "operator update completed"
    assert env.runtime.control.epoch == epoch + 1
    assert owner.pending_servers == (env.selected_config.name,) and not owner
    assert env.requests == [] and env.runtime.mcp_oauth_consumer(env.selected_config) is None
    blocked_get.assert_not_awaited()
    with pytest.raises(ControlDeniedError, match="required MCP"):
        env.runtime.control.require_model()


@pytest.mark.asyncio
async def test_rebind_connection_failure_keeps_required_gate_closed(runtime_binding):
    env = runtime_binding
    owner = await env.load()
    await env.command("bind-mcp", env.selected_config.name)
    previous = env.runtime.mcp_oauth_consumer(env.selected_config)
    transport = owner[0]._koder_current_transport()
    epoch = env.runtime.control.epoch
    owner.reconnection_managers[env.selected_config.name].config.max_attempts = 1

    async def broken(_request, _body):
        return 500, {"error": "synthetic reconnect failure"}

    env.routes["/mcp"] = broken
    try:
        result = await env.command("rebind-mcp", env.selected_config.name)
        assert result.startswith("MCP OAuth binding failed:")
        assert env.runtime.control.epoch == epoch
        assert not env.runtime.control.model_allowed
        assert previous._revoked and transport.session is None
        assert previous._close_task.done() and not previous._owned
        assert (
            owner.reconnection_managers[env.selected_config.name]._retirement_owner.pending_count
            == 0
        )
        assert owner.pending_servers == (env.selected_config.name,)
        assert not owner.is_closed
    finally:
        env.routes.pop("/mcp")


@pytest.mark.asyncio
@pytest.mark.parametrize("fail_second", [False, True])
async def test_multiple_owner_binding_publishes_ready_only_after_all(
    runtime_binding, monkeypatch, fail_second
):
    env = runtime_binding
    owners = [await env.load(), await env.load()]
    restored = []
    for index, owner in enumerate(owners):
        original = owner.restore_authorized_server

        async def restore(*args, _index=index, _original=original, **kwargs):
            assert kwargs["mark_ready"] is False
            assert not env.runtime.control.model_allowed
            if fail_second and _index == 1:
                raise ConnectionError("second owner did not connect")
            result = await _original(*args, **kwargs)
            assert not env.runtime.control.model_allowed
            restored.append(_index)
            return result

        monkeypatch.setattr(owner, "restore_authorized_server", restore)
    result = await env.command("bind-mcp", env.selected_config.name)
    assert restored == ([0] if fail_second else [0, 1])
    assert env.runtime.control.model_allowed is not fail_second
    assert result.startswith("MCP OAuth binding failed:" if fail_second else "MCP OAuth bound:")
    assert all(not owner.is_closed for owner in owners)
    if fail_second:
        assert owners[0].schema_revision == 1
        assert owners[1].pending_servers == (env.selected_config.name,)


@pytest.mark.asyncio
async def test_refused_rebind_preserves_existing_grant_and_ready(runtime_binding, monkeypatch):
    env = runtime_binding
    owner = await env.load()
    await env.command("bind-mcp", env.selected_config.name)
    previous = env.runtime.mcp_oauth_consumer(env.selected_config)
    transport = owner[0]._koder_current_transport()
    blocked_get = AsyncMock(side_effect=AssertionError("denied rebind read a secret"))
    monkeypatch.setattr(env.vault, "get", blocked_get)

    async def decline(*args):
        return False

    token = set_tool_permission_context(env.permissions, approver=decline)
    try:
        result = await env.command("rebind-mcp", env.selected_config.name)
    finally:
        reset_tool_permission_context(token)
    assert "not authorized" in result
    assert env.runtime.mcp_oauth_consumer(env.selected_config) is previous and not previous._revoked
    assert owner[0]._koder_current_transport() is transport
    assert env.runtime.control.model_allowed
    blocked_get.assert_not_awaited()


@pytest.mark.asyncio
async def test_activity_started_during_approval_prevents_grant_replacement(
    runtime_binding, monkeypatch
):
    env = runtime_binding
    await env.load()
    await env.command("bind-mcp", env.selected_config.name)
    previous = env.runtime.mcp_oauth_consumer(env.selected_config)
    activity = None
    blocked_get = AsyncMock(side_effect=AssertionError("active-operation rebind read a secret"))
    monkeypatch.setattr(env.vault, "get", blocked_get)

    async def start_operation(*args):
        nonlocal activity
        activity = await env.runtime.control.begin_activity()
        return True

    token = set_tool_permission_context(env.permissions, approver=start_operation)
    try:
        result = await env.command("rebind-mcp", env.selected_config.name)
        assert "active workspace operations" in result
        assert env.runtime.mcp_oauth_consumer(env.selected_config) is previous
        assert not previous._revoked and env.runtime.control.model_allowed
        blocked_get.assert_not_awaited()
    finally:
        reset_tool_permission_context(token)
        if activity is not None:
            await env.runtime.control.end_activity(activity)


@pytest.mark.asyncio
async def test_status_reads_no_secret_and_external_vault_revoke_clears_ready(
    runtime_binding, monkeypatch
):
    env = runtime_binding
    await env.load()
    pending = await env.command("mcp-status")
    assert "authorization required; connection pending" in pending
    await env.command("bind-mcp", env.selected_config.name)
    snapshot = await env.adapter.load()
    blocked_get = AsyncMock(side_effect=AssertionError("status read a secret"))
    monkeypatch.setattr(env.vault, "get", blocked_get)
    requests = len(env.requests)
    result = await env.command("mcp-status", env.selected_config.name)
    assert "owner=current" in result and "does not refresh" in result
    blocked_get.assert_not_awaited()
    assert len(env.requests) == requests
    await env.vault.remove(snapshot.record.ref, expected_revision=snapshot.record.revision)
    assert not env.runtime.control.model_allowed
    assert env.runtime.mcp_oauth_consumer(env.selected_config) is None
    result = await env.command("mcp-status", env.selected_config.name)
    assert "owner=revoked" in result
    assert len(env.requests) == requests


@pytest.mark.asyncio
async def test_policy_change_during_approval_uses_real_settings_validation(
    runtime_binding, monkeypatch
):
    env = runtime_binding
    await env.load()
    blocked_get = AsyncMock(side_effect=AssertionError("changed policy read a secret"))
    monkeypatch.setattr(env.vault, "get", blocked_get)

    async def change_settings(*args):
        data = deepcopy(env.settings_data)
        data["sandbox"]["network"]["rules"][0]["maxRequestBytes"] = 1024
        env.settings.write_text(json.dumps(data))
        return True

    token = set_tool_permission_context(env.permissions, approver=change_settings)
    try:
        result = await env.command("bind-mcp", env.selected_config.name)
    finally:
        reset_tool_permission_context(token)
    assert "sandbox settings changed" in result
    assert "policy_changed" in env.runtime.control.lock_reasons
    blocked_get.assert_not_awaited()
    assert env.requests == []


@pytest.mark.asyncio
async def test_same_agent_refresh_invokes_bound_mcp_via_real_sdk(runtime_binding, model_snapshot):
    env = runtime_binding
    owner = await env.load()

    @function_tool
    def builtin() -> str:
        return "preserved builtin"

    with deferred_tool_scope():
        agent = await create_dev_agent([builtin], _mcp_servers=owner)
        original_tools = list(agent.tools)
        scheduler = scheduler_for(agent, env.history)
        model = ScriptedModel(
            [
                [function_call("mcp__selected__echo", {}, call_id="after-bind")],
                [assistant_message("bound MCP called")],
            ]
        )
        agent.model = model
        identity = (id(agent), id(env.history), id(owner), env.runtime.control.identity)
        assert not any(tool.name.startswith("mcp__") for tool in agent.tools)
        assert (await env.command("bind-mcp", env.selected_config.name)).startswith(
            "MCP OAuth bound:"
        )
        assert await scheduler.refresh_mcp_tools()
        assert agent.tools[0] is original_tools[0]
        assert json.loads(tool_search("select:mcp__selected__echo"))["matches"] == [
            "mcp__selected__echo"
        ]
        env.runtime.control.require_model()
        result = await Runner.run(
            agent,
            "call bound echo",
            session=env.history,
            run_config=RunConfig(tracing_disabled=True),
        )
        assert result.final_output == "bound MCP called"
        assert "HTTP_MCP_OK" in str(model.last_call.input)
        assert identity == (id(agent), id(env.history), id(owner), env.runtime.control.identity)


@pytest.mark.asyncio
async def test_content_update_reuses_grant_through_real_runtime_control_and_mcp_owner(
    runtime_binding, monkeypatch
):
    from koder_agent.harness.sandbox.control import Phase
    from koder_agent.mcp.oauth_session import MCPOAuthConsumerDeniedError

    env = runtime_binding
    owner = await env.load()
    assert (await env.command("bind-mcp", env.selected_config.name)).startswith("MCP OAuth bound:")
    runtime, control = env.runtime, env.runtime.control
    old = runtime.mcp_oauth_consumer(env.selected_config)
    handle = owner[0]
    transport = handle._koder_current_transport()
    epoch, approvals = control.epoch, len(env.approvals)
    observed = []
    begin = runtime._mcp_auth.begin_transition
    wait = runtime._mcp_auth.wait_transition

    def observe_begin(*args, **kwargs):
        assert control._authority_lock.locked()
        assert control._content_update_active
        assert control.phase == Phase.RUN and control.epoch == epoch
        assert not control.model_allowed
        token = begin(*args, **kwargs)
        assert env.selected_config.name not in control.ready_mcp
        assert old._revoked
        observed.append("captured under authority lock")
        return token

    async def observe_wait(token):
        assert control.phase == Phase.SEALING and control.epoch == epoch + 1
        assert old._revoked and not control.model_allowed
        await wait(token)
        observed.append("settled after phase revocation")

    monkeypatch.setattr(runtime._mcp_auth, "begin_transition", observe_begin)
    monkeypatch.setattr(runtime._mcp_auth, "wait_transition", observe_wait)

    async def content_operation(recheck):
        recheck()
        assert control._authority_lock.locked()
        assert control.phase == Phase.SEALING and control.epoch == epoch + 1
        assert old._close_task.done() and transport.session is None
        assert not control.model_allowed
        observed.append("content while old transport retired")
        return "confirmed-content-result"

    result = await runtime._update_content_owned(content_operation)
    assert result == "confirmed-content-result"
    assert observed == [
        "captured under authority lock",
        "settled after phase revocation",
        "content while old transport retired",
    ]
    assert control.phase == Phase.RUN and control.epoch == epoch + 1
    assert control.model_allowed and not control._content_update_active
    assert len(env.approvals) == approvals
    assert runtime._mcp_owners[0] is owner and owner[0] is handle
    assert handle._koder_current_transport() is not transport
    assert runtime.mcp_oauth_consumer(env.selected_config) is not old
    with pytest.raises(MCPOAuthConsumerDeniedError):
        await old.prepare_request("POST", env.selected_config.url, (), b"{}")
    assert (await handle.call_tool("echo", {})).content[0].text == "HTTP_MCP_OK"
    assert env.compute.seals >= 1


@pytest.mark.asyncio
@pytest.mark.parametrize("mutation", ["remove", "replace"])
async def test_vault_revocation_during_ready_publication_cannot_reopen_model_gate(
    runtime_binding, monkeypatch, mutation
):
    env = runtime_binding
    owner = await env.load()
    runtime, control = env.runtime, env.runtime.control
    epoch = control.epoch
    saving, release = asyncio.Event(), asyncio.Event()
    original_ready, original_persist = runtime.mcp_ready, control._persist
    publishing_task = None

    async def observe_ready(name):
        nonlocal publishing_task
        publishing_task = asyncio.current_task()
        try:
            return await original_ready(name)
        finally:
            publishing_task = None

    async def pause_persistence(record):
        if asyncio.current_task() is publishing_task:
            saving.set()
            await release.wait()
        await original_persist(record)

    monkeypatch.setattr(runtime, "mcp_ready", observe_ready)
    monkeypatch.setattr(control, "_persist", pause_persistence)
    binding_task = asyncio.create_task(env.command("bind-mcp", env.selected_config.name))
    try:
        await asyncio.wait_for(saving.wait(), 5)
        assert owner.schema_revision == 1 and len(owner) == 1
        assert any(
            body and json.loads(body).get("method") == "tools/list"
            for request, body in env.requests
            if request.target == b"/mcp"
        )
        consumer = runtime.mcp_oauth_consumer(env.selected_config)
        assert consumer is not None and not consumer._revoked
        snapshot = await env.adapter.load()
        if mutation == "remove":
            await env.vault.remove(snapshot.record.ref, expected_revision=snapshot.record.revision)
        else:
            await env.vault.put_record(snapshot.record, expected_revision=snapshot.record.revision)
        assert consumer._revoked
        assert env.selected_config.name not in control.ready_mcp
        assert control.epoch == epoch
        release.set()
        result = await binding_task
        observed = {
            "reported_bound": result.startswith("MCP OAuth bound:"),
            "model_allowed": control.model_allowed,
            "consumer_revoked": consumer._revoked,
        }
        assert observed == {
            "reported_bound": False,
            "model_allowed": False,
            "consumer_revoked": True,
        }
    finally:
        release.set()
        await asyncio.gather(binding_task, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("mutation", ["remove", "replace"])
async def test_optional_revocation_after_restore_cannot_report_binding_success(
    runtime_binding, monkeypatch, mutation
):
    env = runtime_binding
    env.selected_config.execution = env.selected_config.execution.model_copy(
        update={"required": False}
    )
    owner = await env.load()
    runtime, control = env.runtime, env.runtime.control
    assert not runtime._required_mcp and control.model_allowed
    assert owner.pending_servers == (env.selected_config.name,)
    original_restore = owner.restore_authorized_server
    revoked = []

    async def revoke_after_restore(*args, **kwargs):
        server = await original_restore(*args, **kwargs)
        assert owner.schema_revision == 1
        assert any(
            body and json.loads(body).get("method") == "tools/list"
            for request, body in env.requests
            if request.target == b"/mcp"
        )
        consumer = runtime.mcp_oauth_consumer(env.selected_config)
        assert consumer is not None and not consumer._revoked
        snapshot = await env.adapter.load()
        if mutation == "remove":
            await env.vault.remove(snapshot.record.ref, expected_revision=snapshot.record.revision)
        else:
            await env.vault.put_record(snapshot.record, expected_revision=snapshot.record.revision)
        assert consumer._revoked
        revoked.append(consumer)
        return server

    monkeypatch.setattr(owner, "restore_authorized_server", revoke_after_restore)
    result = await env.command("bind-mcp", env.selected_config.name)
    observed = {
        "reported_binding_failed": result.startswith("MCP OAuth binding failed:"),
        "model_allowed": control.model_allowed,
        "consumer_revoked": len(revoked) == 1 and revoked[0]._revoked,
    }
    assert observed == {
        "reported_binding_failed": True,
        "model_allowed": True,
        "consumer_revoked": True,
    }

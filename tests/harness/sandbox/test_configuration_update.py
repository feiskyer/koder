"""Public reload uses real workspace commands and a synthetic backend boundary."""

from __future__ import annotations

import json
import sys
from copy import copy, deepcopy
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from koder_agent.harness.commands.sandbox_control import maintenance_command
from koder_agent.harness.sandbox.authority import AuthorityBound
from koder_agent.harness.sandbox.content import ContentLedger
from koder_agent.harness.sandbox.control import ExecutionPlan, Phase, StopResult, WorkspaceControl
from koder_agent.harness.sandbox.enforcement import sandbox_policy_digest
from koder_agent.harness.sandbox.policy import SandboxPolicy
from koder_agent.tools.permission_context import (
    reset_tool_permission_context,
    set_tool_permission_context,
)
from tests.harness.sandbox.test_capability_refresh import package_refresh as package_refresh
from tests.harness.sandbox.test_input_refresh import refresh as refresh
from tests.harness.sandbox.test_maintenance_runtime import (
    maintenance as maintenance,
)
from tests.harness.sandbox.test_maintenance_runtime import (
    setup as setup,
)
from tests.harness.sandbox.test_maintenance_runtime import (
    write_command,
)
from tests.harness.sandbox.test_package_preparation import DECLARATION
from tests.harness.sandbox.test_package_refresh_runtime import runtime_package as runtime_package
from tests.harness.sandbox.test_sdk_binding import binding as binding


async def configure(
    runtime,
    monkeypatch,
    *,
    backend="docker",
    capabilities=None,
    bootstrap=None,
    credentials=None,
    transport="host_tools",
    proxy_route=None,
):
    raw = {
        "enabled": True,
        "version": 1,
        "backend": backend,
        "network": {"transport": transport, "deniedHosts": ["denied.test"]},
        "limits": {"workspaceTtlSeconds": 300},
    }
    if proxy_route is not None:
        raw["network"]["proxyRoute"] = proxy_route
    for name, value in (
        ("capabilities", capabilities),
        ("bootstrap", bootstrap),
        ("credentials", credentials),
    ):
        if value is not None:
            raw[name] = deepcopy(value)
    policy = SandboxPolicy.from_config(raw)
    runtime.policy, runtime.digest = policy, sandbox_policy_digest(policy)
    runtime.state = replace(runtime.state, policy=policy, backend=backend)
    runtime.control.plan = replace(
        runtime.control.plan,
        backend=backend,
        policy_digest=runtime.digest,
        config=policy.enhancement,
        network_path="ForcedProxy" if transport == "proxy" else "HostToolsOnly",
    )
    runtime.execution_plan = runtime.control.plan
    runtime.control._narrow_deadlines()
    runtime.control.phase = Phase.SETUP
    await runtime.control.seal_setup(cleanup_processes=AsyncMock(), apply_run_policy=AsyncMock())
    runtime.backend_control.apply_limits = AsyncMock()
    runtime.control_runtime = SimpleNamespace()
    runtime._prepare_phase_access = AsyncMock()
    runtime.request_saved_allocation_cleanup = AsyncMock()
    candidate_adapter = SimpleNamespace(check_required_capabilities=Mock(), aclose=AsyncMock())

    def compile_plan(current, state):
        path = (
            "ForcedProxy" if current.enhancement.network.transport == "proxy" else "HostToolsOnly"
        )
        return ExecutionPlan(
            backend, sandbox_policy_digest(current), current.enhancement, path
        ), candidate_adapter

    monkeypatch.setattr(
        "koder_agent.harness.sandbox.configuration_update.prepare_backend_plan", compile_plan
    )
    settings = runtime.origin / ".koder/settings.local.json"
    settings.write_text(json.dumps({"sandbox": raw}))

    def changed():
        new = deepcopy(raw)
        new["network"].update(mode="restricted", allowedHosts=["api.test"])
        new["network"]["setup"] = {"mode": "restricted", "allowedHosts": ["install.test"]}
        settings.write_text(json.dumps({"sandbox": new}))
        return new

    return raw, settings, changed


@pytest.mark.asyncio
async def test_public_reload_from_policy_lock_keeps_work_budget_deadline_and_bounds(
    maintenance, monkeypatch
):
    env = maintenance
    runtime, owner = env.runtime, env.owner
    _, _, changed = await configure(runtime, monkeypatch)
    parent_bound = AuthorityBound("delegating-policy", owner.plan.config)
    owner.plan = replace(owner.plan, authority_bounds=(parent_bound,))
    runtime.execution_plan = owner.plan
    previous_plan = owner.plan
    (env.root / "repo/sample.txt").write_text("workspace edit")
    budget = runtime.prepared.input_budget
    before_budget = budget.summary()
    deadline = owner.absolute_expires_at
    changed()
    with pytest.raises(PermissionError, match="settings changed"):
        await runtime.check_policy()
    assert owner.lock_reasons == {"policy_changed"}
    epoch = owner.epoch
    env.approvals.clear()

    output = await maintenance_command(
        runtime, ["--reload", "--timeout", "5", "--", *write_command()]
    )

    assert owner.maintenance is not None and owner.maintenance.stage == "complete", output
    assert owner.model_allowed and owner.epoch == epoch + 3
    assert owner.plan.policy_digest != previous_plan.policy_digest
    assert owner.plan.authority_bounds == (parent_bound,)
    assert (env.root / "repo/sample.txt").read_text() == "workspace edit"
    assert (env.root / "repo/installed").read_text() == "run\n"
    assert (env.origin / "sample.txt").read_text() == "before\n"
    assert runtime.prepared.input_budget is budget and budget.summary() == before_budget
    assert owner.absolute_expires_at == deadline
    assert runtime.execution_plan is owner.plan
    await runtime.check_policy()
    runtime.backend_control.apply_limits.assert_awaited_once_with(owner.plan)
    payload = env.approvals[0][1]["configuration_reload"]
    assert payload["previous_network"]["run"]["mode"] == "disabled"
    assert payload["requested_network"]["run"]["allowed_hosts"] == ("api.test",)
    assert payload["requested_network"]["setup"]["allowed_hosts"] == ("install.test",)
    assert "configuration reload:" in output


@pytest.mark.asyncio
async def test_reload_decline_and_changed_approval_never_start_setup(maintenance, monkeypatch):
    env = maintenance
    runtime = env.runtime
    _, settings, changed = await configure(runtime, monkeypatch)
    requested = changed()
    old_plan = runtime.control.plan

    async def decline(*_args):
        return False

    token = set_tool_permission_context(env.permissions, approver=decline)
    try:
        with pytest.raises(PermissionError, match="not approved"):
            await runtime.reload_configuration(write_command())
    finally:
        reset_tool_permission_context(token)
    assert runtime.control.plan is old_plan and runtime.control.maintenance is None

    async def edit_during_approval(*_args):
        requested["network"]["allowedHosts"] = ["other.test"]
        settings.write_text(json.dumps({"sandbox": requested}))
        return True

    token = set_tool_permission_context(env.permissions, approver=edit_during_approval)
    try:
        with pytest.raises(PermissionError, match="changed after"):
            await runtime.reload_configuration(write_command())
    finally:
        reset_tool_permission_context(token)
    assert runtime.control.plan is old_plan and runtime.control.maintenance is None
    assert not (env.root / "repo/installed").exists()


@pytest.mark.asyncio
async def test_reload_revokes_oauth_and_keeps_required_mcp_pending(maintenance, monkeypatch):
    env = maintenance
    runtime = env.runtime
    _, _, changed = await configure(runtime, monkeypatch)
    changed()
    owner = runtime.control
    owner.plan = replace(owner.plan, required_mcp=("account",))
    runtime.execution_plan = owner.plan
    owner.ready_mcp.add("account")
    helper = SimpleNamespace(
        _transition=None,
        revoke=Mock(),
        abort_transition=AsyncMock(),
        status=Mock(return_value=[]),
        consumer=Mock(return_value=object()),
    )
    runtime._mcp_auth = helper
    runtime._mcp_configurations = (
        SimpleNamespace(name="account", oauth=True, url="https://account.test"),
    )
    runtime._mcp_configs = ("synthetic-mcp-identity",)
    runtime._required_mcp = ("account",)
    connection = SimpleNamespace(
        server_names={"account"},
        is_closed=False,
        begin_oauth_migration=Mock(return_value=None),
        wait_oauth_migration=AsyncMock(),
        suspend_for_workspace=AsyncMock(),
        reinitialize=AsyncMock(),
    )
    runtime._mcp_owners.append(connection)
    try:
        result = await runtime.reload_configuration()
        assert result.stage == "complete" and owner.phase == Phase.RUN
        assert not owner.model_allowed and "account" not in owner.ready_mcp
        assert "account" in runtime._mcp_migration_pending
        helper.revoke.assert_called_once()
        helper.abort_transition.assert_awaited()
        connection.begin_oauth_migration.assert_called_once_with(runtime, "account")
        # Current RUN admission is available for an explicit bind; it does not grant models.
        owner.capture()
    finally:
        runtime._mcp_owners.remove(connection)
        runtime._mcp_auth = None


@pytest.mark.asyncio
@pytest.mark.parametrize("shared_settings", [False, True])
async def test_reload_retires_child_credentials_and_rebinds_parent_bounds(
    maintenance, monkeypatch, shared_settings
):
    runtime = maintenance.runtime
    _, _, changed = await configure(runtime, monkeypatch)
    child = copy(runtime)
    child.node_id = "child"
    child.control = WorkspaceControl(
        replace(runtime.control.identity, node_id="child", generation="child"),
        replace(runtime.control.plan, policy_digest="child-policy"),
        parent=runtime.control,
        audit=runtime.control.audit,
        persist=AsyncMock(),
        terminate=AsyncMock(return_value=StopResult("confirmed-deleted", "test")),
    )
    await child.control.begin_start()
    await child.control.enter_setup()
    await child.control.seal_setup(cleanup_processes=AsyncMock(), apply_run_policy=AsyncMock())
    child.execution_plan = child.control.plan
    child.authority_parent, child.authority_children = runtime, set()
    child.backend_control = SimpleNamespace(seal=AsyncMock(), apply_limits=AsyncMock())
    child._mcp_owners, child._legacy_mcp_uses = [], {}
    child._mcp_configurations, child._mcp_configs = (), ()
    child._command_activities, child._processes = {}, {}
    child._command_watchers = set()
    child._save_record = AsyncMock()
    child._provider_auth = None
    child._mcp_auth = SimpleNamespace(
        _transition=None, revoke=Mock(), abort_transition=AsyncMock(), status=Mock(return_value=[])
    )
    if not shared_settings:
        child.origin = child.settings_origin = runtime.origin.parent / "child-settings"
        (child.origin / ".koder").mkdir(parents=True)
        (child.origin / ".koder/settings.local.json").write_text(
            json.dumps({"sandbox": child.policy.raw})
        )
    runtime.authority_children.add(child)
    previous = child.control.capture()
    expires = child.control.absolute_expires_at
    child_plan = child.control.plan
    changed()
    await runtime.control.lock_network("policy_changed")
    try:
        output = await maintenance_command(runtime, ["--reload"])
        assert runtime.control.maintenance.stage == "complete", output
        assert child.control.absolute_expires_at == expires
        assert child.control.plan.policy_digest == child_plan.policy_digest
        child._mcp_auth.revoke.assert_called_once()
        child._mcp_auth.abort_transition.assert_awaited()
        child.backend_control.seal.assert_awaited()
        if shared_settings:
            assert "Child child remains locked" in output
            assert child.control.lock_reasons == {"policy_changed"}
            assert not child.control.model_allowed
            child.control.capture_configuration()
            with pytest.raises(PermissionError, match="settings changed"):
                await child.check_policy()
            child.backend_control.apply_limits.assert_not_awaited()
        else:
            assert child.control.model_allowed
            await child.check_policy()
            assert any(
                bound.policy_digest == runtime.control.plan.policy_digest
                and bound.config.network == runtime.control.plan.config.network
                for bound in child.control.plan.authority_bounds
            )
            child.backend_control.apply_limits.assert_awaited_once_with(child.control.plan)
        with pytest.raises(PermissionError):
            child.control.recheck(previous)
        approval = maintenance.approvals[-1][1]["configuration_reload"]
        assert [item["node_id"] for item in approval["affected_workspaces"]] == [
            runtime.node_id,
            child.control.identity.node_id,
        ]
    finally:
        runtime.authority_children.discard(child)
        await child.control.emergency_stop()


@pytest.mark.asyncio
async def test_reload_rejects_backend_and_manifest_topology_changes(maintenance, monkeypatch):
    runtime = maintenance.runtime
    _, settings, changed = await configure(runtime, monkeypatch)
    raw = changed()
    raw["backend"] = "e2b"
    settings.write_text(json.dumps({"sandbox": raw}))
    with pytest.raises(ValueError, match="backend"):
        await runtime.reload_configuration()
    raw["backend"] = "docker"
    raw["manifest"] = {"changed": {"content": "unapproved"}}
    settings.write_text(json.dumps({"sandbox": raw}))
    with pytest.raises(ValueError, match="source/declaration"):
        await runtime.reload_configuration()
    assert runtime.control.maintenance is None


@pytest.mark.asyncio
@pytest.mark.parametrize("package_refresh", [DECLARATION], indirect=True)
async def test_reload_reprepares_current_workspace_without_source_refresh(
    runtime_package, monkeypatch
):
    runtime, env, _ = runtime_package
    _, _, changed = await configure(runtime, monkeypatch, backend="unix-local")
    runtime.backend_control.verify = AsyncMock()
    runtime.backend_control.workload_environment = {}
    runtime.backend_control.preparation_environment = AsyncMock(
        return_value={"test_adapter": "unix-sdk", "python": sys.version}
    )
    monkeypatch.setattr(
        runtime,
        "_read_source",
        AsyncMock(side_effect=AssertionError("host sources must not be read")),
    )
    monkeypatch.setattr(runtime, "_save_content_record", env.service.persist)
    source_revision = env.package.record["revision"]
    budget = runtime.prepared.input_budget
    before_budget = budget.summary()
    root = env.session.state.manifest.root
    from pathlib import Path

    package = Path(root) / env.workspace_path
    package.chmod(package.stat().st_mode | 0o200)
    (package / "value.bin").chmod(0o644)
    (package / "value.bin").write_bytes(b"workspace edit")
    (package / "work.txt").write_text("keep me")
    (env.entry.package / "value.bin").write_bytes(b"host changed")
    changed()

    result = await runtime.reload_configuration()

    assert result.stage == "complete"
    assert (package / "deps/installed").read_bytes() == b"workspace edit"
    assert (package / "work.txt").read_text() == "keep me"
    assert (env.entry.package / "value.bin").read_bytes() == b"host changed"
    assert env.package.record["revision"] == source_revision
    context = env.package.record["preparation_context"]
    assert context["environment"]["policy_digest"] == runtime.control.plan.policy_digest
    assert "work.txt" in context["input_files"]
    assert runtime.prepared.input_budget is budget and budget.summary() == before_budget
    assert runtime.files.content.package_preparations[-1]["status"] == "complete"
    ContentLedger(
        runtime.prepared, owner=runtime.files.content.owner, state=runtime.files.content.state()
    )


@pytest.mark.asyncio
async def test_failed_reload_is_not_replayed(maintenance, monkeypatch):
    env = maintenance
    _, _, changed = await configure(env.runtime, monkeypatch)
    changed()
    with pytest.raises(PermissionError, match="status 7"):
        await env.runtime.reload_configuration(write_command(exit_code=7))
    record = env.owner.maintenance
    assert record.stage == "failed" and record.setup_outcome == "failed"
    assert env.owner.phase == Phase.LOCKED
    with pytest.raises(PermissionError):
        await env.runtime.reload_configuration(write_command())
    assert env.owner.maintenance == record
    assert (env.root / "repo/installed").read_text() == "run\n"

"""ManagedSandbox parent/child auth orchestration with real MCP SDK and TLS.

Only initial compute preparation and backend operations use NoProcessCompute.
These tests establish runtime tree continuation, not Agent.as_tool/native-graph
construction or real compute isolation, installation, and resource enforcement.
"""

from __future__ import annotations

import json
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import pytest_asyncio

import koder_agent.mcp as mcp
from koder_agent.auth.vault import VaultRevisionError
from koder_agent.core.session import EnhancedSQLiteSession
from koder_agent.harness.auth.vault_commands import vault_session_command
from koder_agent.harness.checkpoint import WorkspaceCheckpointStore
from koder_agent.harness.sandbox.control import (
    ExecutionPlan,
    Phase,
    WorkspaceControl,
    WorkspaceIdentity,
)
from koder_agent.harness.sandbox.manifest import prepare_manifest
from koder_agent.harness.sandbox.sdk_binding import ManagedSandbox
from koder_agent.harness.sandbox.workspace_io import WorkspaceFiles
from koder_agent.harness.sandbox_settings import resolve_sandbox_policy
from koder_agent.mcp.oauth_session import MCPOAuthConsumerDeniedError
from tests.harness.sandbox.test_mcp_auth import binding as binding
from tests.harness.sandbox.test_mcp_runtime_auth import (
    NoProcessCompute,
    done,
)
from tests.harness.sandbox.test_mcp_runtime_auth import (
    runtime_binding as runtime_binding,
)
from tests.mcp.test_managed_http import fixture as fixture


class TreeCompute(NoProcessCompute):
    """No-process backend substitute including rebind's apply_limits contract."""

    def __init__(self):
        super().__init__()
        self.applied_plans = []

    async def apply_limits(self, plan):
        self.applied_plans.append(plan)


@pytest_asyncio.fixture
async def runtime_tree(runtime_binding, tmp_path, monkeypatch):
    env = runtime_binding
    root_owner = await env.load()
    assert (await env.command("bind-mcp", env.selected_config.name)).startswith("MCP OAuth bound:")
    nodes = [SimpleNamespace(runtime=env.runtime, owner=root_owner, compute=env.compute)]
    children = []

    async def add_child(parent, name):
        origin = tmp_path / name
        (origin / ".koder").mkdir(parents=True)
        settings = origin / ".koder/settings.local.json"
        data = deepcopy(env.settings_data)
        # Distinct declared limits force genuine inherited plan reconstruction.
        data["sandbox"]["limits"] = {
            "maxConcurrentCommands": parent.runtime.policy.enhancement.limits.max_concurrent_commands
            + 1
        }
        settings.write_text(json.dumps(data))
        policy = resolve_sandbox_policy(origin)
        state = replace(env.runtime.state, settings_path=settings, policy=policy)
        history = EnhancedSQLiteSession(name, db_path=tmp_path / (name + "-history.sqlite"))
        runtime = ManagedSandbox(
            origin=origin,
            history=history,
            state=state,
            allowed_tools=[],
            data_root=tmp_path / (name + "-runtime"),
            control_runtime=env.controls,
            node_id=name,
        )
        runtime.bind_authority(parent.runtime)
        compute = TreeCompute()
        child = SimpleNamespace(runtime=runtime, compute=compute, history=history, owner=None)
        children.append(child)

        async def prepare_compute():
            await runtime.check_policy()
            await parent.runtime.prepare()
            runtime.prepared = await prepare_manifest(
                origin=origin,
                staging_parent=tmp_path / (name + "-inputs"),
                authorize_read=done,
                import_project=False,
            )
            runtime.workspace = runtime.backend_control = compute
            runtime.files = WorkspaceFiles(
                workspace=compute,
                prepared=runtime.prepared,
                read_state=history.file_read_state,
                checkpoints=WorkspaceCheckpointStore(
                    "remote", root=runtime.data_root / "checkpoints"
                ),
                authorize=runtime._authorize,
                authorize_export=runtime._host_authorize,
                cwd="",
            )

            async def persist(record):
                (tmp_path / (name + "-control.json")).write_text(json.dumps(record))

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
            control = WorkspaceControl(
                WorkspaceIdentity(
                    env.controls.runtime_id, history.session_id, name, name + "-generation"
                ),
                plan,
                parent=parent.runtime.control,
                audit=env.controls.audit_for(policy.enhancement.audit),
                persist=persist,
                terminate=terminate,
            )
            runtime.control, runtime.execution_plan = control, control.plan
            env.controls.register(control)
            await control.begin_start()
            await control.enter_setup()
            await control.seal_setup(cleanup_processes=done, apply_run_policy=done)

        monkeypatch.setattr(runtime, "_prepare", prepare_compute)
        child.owner = await mcp.load_mcp_servers(sandbox=runtime)
        assert child.owner.pending_servers == (env.selected_config.name,)
        assert runtime.mcp_oauth_consumer(env.selected_config) is None
        approvals = len(env.approvals)
        result = await vault_session_command(
            env.controls, ["bind-mcp", env.selected_config.name], sandbox=runtime
        )
        assert result.startswith("MCP OAuth bound:"), result
        assert len(env.approvals) == approvals + 1
        assert child.owner.pending_servers == () and runtime.control.model_allowed
        nodes.append(child)
        return child

    try:
        child = await add_child(nodes[0], "runtime-child")
        await add_child(child, "runtime-grandchild")
        yield SimpleNamespace(env=env, nodes=nodes)
    finally:
        for child in reversed(children):
            await child.runtime.aclose()
            if child.owner is not None:
                assert child.owner.is_closed
            assert child.compute.closed
            assert not child.runtime._mcp_owners and not child.runtime._mcp_close_tasks
            if child.runtime._mcp_auth is not None:
                assert child.runtime._mcp_auth._close_task.done()
            child.history.close()


@pytest.mark.asyncio
async def test_actual_runtime_tree_content_refresh_preserves_independent_grants(
    runtime_tree, monkeypatch
):
    env, nodes = runtime_tree.env, runtime_tree.nodes
    config = env.selected_config
    old = [node.runtime.mcp_oauth_consumer(config) for node in nodes]
    transports = [node.owner[0]._koder_current_transport() for node in nodes]
    controls = [node.runtime.control for node in nodes]
    identities = [control.identity for control in controls]
    plans = [control.plan for control in controls]
    epochs = [control.epoch for control in controls]
    expiries = [control.absolute_expires_at for control in controls]
    approvals = deepcopy(env.approvals)
    assert len(approvals) == 3
    assert [scope["identity"] for _, scope in approvals] == [
        {
            "runtime_id": identity.runtime_id,
            "session_id": identity.session_id,
            "node_id": identity.node_id,
            "generation": identity.generation,
        }
        for identity in identities
    ]
    assert len({consumer.admission for consumer in old}) == 3
    for node in nodes:
        assert (await node.owner[0].call_tool("echo", {})).content[0].text == "HTTP_MCP_OK"
    events, tokens = [], {}

    for index, node in enumerate(nodes):
        helper = node.runtime._mcp_auth
        begin = helper.begin_transition
        wait = helper.wait_transition
        finish = helper.finish_transition
        reinitialize = node.owner.reinitialize

        def observe_begin(*args, _index=index, _begin=begin, **kwargs):
            assert controls[0]._authority_lock.locked() and controls[0]._content_update_active
            assert controls[_index].phase == Phase.RUN
            assert controls[_index].epoch == epochs[_index]
            assert not controls[_index].model_allowed
            assert kwargs["parent_transition"] is (tokens[_index - 1] if _index else None)
            token = _begin(*args, **kwargs)
            tokens[_index] = token
            events.append(("capture", _index))
            return token

        async def observe_wait(token, _index=index, _wait=wait):
            assert controls[0].phase == Phase.SEALING
            assert controls[_index].phase == (Phase.SEALING if _index == 0 else Phase.LOCKED)
            assert all(consumer._revoked for consumer in old)
            await _wait(token)
            events.append(("wait", _index))

        async def observe_finish(token, _index=index, _finish=finish):
            assert controls[0]._content_update_active
            assert controls[_index].phase == Phase.RUN
            assert controls[_index].epoch == epochs[_index] + (1 if _index == 0 else 2)
            if _index:
                assert tokens[_index - 1].finished_admission == controls[_index - 1].capture()
                assert not controls[_index]._content_update_active
            result = await _finish(token)
            events.append(("finish", _index))
            return result

        async def observe_reinitialize(runtime, _index=index, _reinitialize=reinitialize):
            assert runtime is nodes[_index].runtime
            assert ("finish", _index) in events
            assert runtime.mcp_oauth_consumer(config) is not None
            events.append(("reinitialize", _index))
            return await _reinitialize(runtime)

        monkeypatch.setattr(helper, "begin_transition", observe_begin)
        monkeypatch.setattr(helper, "wait_transition", observe_wait)
        monkeypatch.setattr(helper, "finish_transition", observe_finish)
        monkeypatch.setattr(node.owner, "reinitialize", observe_reinitialize)

    for index, node in enumerate(nodes[1:], 1):
        refresh = node.runtime.refresh_parent_authority

        async def observe_parent_refresh(*, restart_auth=None, _index=index, _refresh=refresh):
            assert callable(restart_auth)
            assert controls[_index].phase == Phase.LOCKED
            assert controls[_index].lock_reasons == {"ancestor_revoked"}
            events.append(("refresh_parent_authority", _index))
            return await _refresh(restart_auth=restart_auth)

        monkeypatch.setattr(node.runtime, "refresh_parent_authority", observe_parent_refresh)

    async def content_operation(recheck):
        recheck()
        assert controls[0].phase == Phase.SEALING
        assert all(control.phase == Phase.LOCKED for control in controls[1:])
        assert all(not control.model_allowed for control in controls)
        assert all(consumer._revoked and consumer._close_task.done() for consumer in old)
        assert all(transport.session is None for transport in transports)
        events.append(("content", 0))
        return "confirmed runtime content update"

    result = await nodes[0].runtime._update_content_owned(content_operation)
    assert result == "confirmed runtime content update"
    assert events == [
        ("capture", 0),
        ("capture", 1),
        ("capture", 2),
        ("wait", 0),
        ("wait", 1),
        ("wait", 2),
        ("content", 0),
        ("finish", 0),
        ("reinitialize", 0),
        ("refresh_parent_authority", 1),
        ("finish", 1),
        ("reinitialize", 1),
        ("refresh_parent_authority", 2),
        ("finish", 2),
        ("reinitialize", 2),
    ]
    assert env.approvals == approvals
    for index, node in enumerate(nodes):
        control = node.runtime.control
        assert control is controls[index] and control.identity == identities[index]
        assert node.runtime.workspace is node.compute
        assert control.plan == plans[index]
        assert (control.plan.declared_config or control.plan.config) == (
            plans[index].declared_config or plans[index].config
        )
        assert control.absolute_expires_at == expiries[index]
        assert control.epoch == epochs[index] + (1 if index == 0 else 2)
        assert control.model_allowed and not control._content_update_active
        assert node.runtime._mcp_owners == [node.owner]
        assert node.owner[0]._koder_current_transport() is not transports[index]
        assert node.runtime.mcp_oauth_consumer(config) is not old[index]
        with pytest.raises(MCPOAuthConsumerDeniedError):
            await old[index].prepare_request("POST", config.url, (), b"{}")
        assert (await node.owner[0].call_tool("echo", {})).content[0].text == "HTTP_MCP_OK"
        assert node.compute.seals >= 1
        if index:
            assert node.compute.applied_plans == [control.plan]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["ancestor-lock", "vault-replacement"])
async def test_actual_runtime_tree_does_not_continue_after_mid_update_revocation(
    runtime_tree, failure
):
    env, nodes = runtime_tree.env, runtime_tree.nodes
    config = env.selected_config
    old = [node.runtime.mcp_oauth_consumer(config) for node in nodes]
    approvals = deepcopy(env.approvals)
    requests_after_content = None

    async def content_operation(recheck):
        nonlocal requests_after_content
        assert all(not node.runtime.control.model_allowed for node in nodes)
        assert all(consumer._revoked for consumer in old)
        requests_after_content = len(env.requests)
        if failure == "ancestor-lock":
            await nodes[0].runtime.control.lock_network("manual")
        else:
            snapshot = await env.adapter.load()
            await env.adapter.replace(snapshot, snapshot.tokens)
        recheck()
        return "content stopped before authorization resume"

    with pytest.raises(PermissionError if failure == "ancestor-lock" else VaultRevisionError):
        await nodes[0].runtime._update_content_owned(content_operation)
    assert requests_after_content is not None and len(env.requests) == requests_after_content
    assert env.approvals == approvals
    for node, consumer in zip(nodes, old):
        assert not node.runtime.control.model_allowed
        assert node.runtime.mcp_oauth_consumer(config) is None
        assert node.runtime._mcp_auth._transition is None
        assert config.name not in node.runtime.control.ready_mcp
        assert node.owner[0]._koder_current_transport().session is None
        with pytest.raises(MCPOAuthConsumerDeniedError):
            await consumer.prepare_request("POST", config.url, (), b"{}")

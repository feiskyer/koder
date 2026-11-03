"""Native Agent.as_tool consumes node-bound MCP OAuth through the real TLS SDK.

Only backend enforcement uses the existing Unix test adapter: actual SDK local
workspace creation/deletion runs, without claiming OS isolation or Docker proof.
"""

from __future__ import annotations

import asyncio
import json
from copy import deepcopy
from dataclasses import asdict

import pytest
from agents.testing import ScriptedModel, assistant_message, function_call
from mcp.shared.exceptions import MCPError

from koder_agent.core.scheduler import AgentScheduler
from koder_agent.harness.agents.definitions import AgentDefinitionsResult, parse_agent_from_json
from koder_agent.harness.agents.runtime_context import get_runtime_agent_session
from koder_agent.harness.agents.service import AgentService
from koder_agent.harness.commands.interactive import HarnessInteractiveCommandHandler
from koder_agent.harness.sandbox.control import (
    ControlDeniedError,
    ExecutionPlan,
    SandboxControlRuntime,
    current_workspace_owner,
)
from koder_agent.harness.sandbox.enforcement import sandbox_policy_digest
from koder_agent.mcp import oauth
from koder_agent.mcp.oauth_session import MCPOAuthConsumerDeniedError
from koder_agent.tools.permission_context import (
    reset_tool_permission_context,
    set_tool_permission_context,
)
from tests.core.test_mcp_schema_refresh import model_snapshot as model_snapshot
from tests.harness.sandbox.test_artifact_native import _Approvals, _UnixTestControl
from tests.harness.sandbox.test_mcp_auth import binding as binding
from tests.mcp.test_managed_http import fixture as fixture

ROOT = "root/intake"
CHILD = "root/intake/ask_worker/worker"


@pytest.mark.asyncio
async def test_native_child_pending_bind_call_revoke_and_explicit_restore(
    binding, model_snapshot, tmp_path, monkeypatch, record_property
):
    env = binding
    origin = tmp_path / "native-project"
    origin.mkdir()
    monkeypatch.chdir(origin)
    sandbox = {
        "enabled": True,
        "version": 1,
        "backend": "unix-local",
        "importProject": False,
        "limits": {"workspaceTtlSeconds": 300},
        "network": {
            "mode": "restricted",
            "transport": "host_tools",
            "allowedHosts": ["mcp.test"],
            "rules": [
                {
                    "id": "mcp",
                    "host": "mcp.test",
                    "port": env.port,
                    "methods": ["GET", "POST", "DELETE"],
                    "allowedNetworks": ["127.0.0.1/32"],
                }
            ],
        },
    }
    root = parse_agent_from_json(
        "intake",
        {
            "description": "Delegate to the controlled child.",
            "prompt": "Ask worker.",
            "tools": ["Agent(worker)"],
            "sandbox": sandbox,
            "agentTools": {"ask_worker": "worker"},
        },
    )
    child = parse_agent_from_json(
        "worker",
        {
            "description": "Call the bound MCP.",
            "prompt": "Call selected echo.",
            "tools": ["mcp__selected__echo"],
            "sandbox": deepcopy(sandbox),
            "mcpServers": [
                {
                    "selected": {
                        "type": "http",
                        "url": env.config.url,
                        "oauth": env.config.oauth,
                        "execution": {"location": "host", "required": True},
                    }
                }
            ],
        },
    )
    available = AgentDefinitionsResult([root, child], [root, child])
    observations = []

    class ObservedModel(ScriptedModel):
        async def get_response(self, *args, **kwargs):
            observations.append((self, current_workspace_owner(), get_runtime_agent_session()))
            return await super().get_response(*args, **kwargs)

    parent_model = ObservedModel(
        [
            [function_call("ask_worker", {"input": "call echo"}, call_id="delegate-first")],
            [assistant_message("parent first complete")],
            [function_call("ask_worker", {"input": "call echo again"}, call_id="delegate-second")],
            [assistant_message("parent restored complete")],
        ]
    )
    child_model = ObservedModel(
        [
            [function_call("mcp__selected__echo", {}, call_id="echo-first")],
            [assistant_message("child first complete")],
            [function_call("mcp__selected__echo", {}, call_id="echo-second")],
            [assistant_message("child restored complete")],
        ]
    )
    models = iter([parent_model, child_model])
    monkeypatch.setattr("koder_agent.agentic.agent.RetryingLitellmModel", lambda **_: next(models))

    def backend_plan(policy, state, *, prepared_plan=None):
        assert state.backend == "unix-local"
        plan = prepared_plan or ExecutionPlan(
            state.backend, sandbox_policy_digest(policy), policy.enhancement, "HostToolsOnly"
        )
        return plan, _UnixTestControl(plan)

    monkeypatch.setattr(
        "koder_agent.harness.sandbox.backend_control.prepare_backend_plan", backend_plan
    )
    controls = SandboxControlRuntime(audit_path=tmp_path / "native-audit.sqlite", vault=env.vault)
    controls._egress = env.gate
    service = AgentService(output_root=tmp_path / "agent-output", sandbox_runtime=controls)
    approvals = _Approvals()
    scheduler = AgentScheduler(
        session_id="native-mcp-oauth",
        project_root=origin,
        agent_definition=root,
        agent_service=service,
        permission_service=env.permissions,
        approver=approvals,
    )
    scheduler.agent_definitions = available
    handler = HarnessInteractiveCommandHandler(
        emit_console=False, agent_service=service, permission_service=env.permissions
    )
    permission = set_tool_permission_context(env.permissions, approver=approvals)
    owned = []
    try:
        async with asyncio.timeout(30):
            await scheduler._ensure_agent_initialized()
            graph = scheduler.composition
            node = graph.nodes[CHILD]
            runtime = node.sandbox
            parent_runtime = graph.nodes[ROOT].sandbox
            owner = node.agent._koder_mcp_servers
            (selected_config,) = runtime._mcp_configurations
            owned.extend((parent_runtime, runtime))
            assert graph.active_node is graph.nodes[ROOT]
            assert runtime is not parent_runtime and runtime.authority_parent is parent_runtime
            assert runtime.history is not parent_runtime.history
            assert owner.pending_servers == ("selected",) and not env.requests
            with node.scope(), pytest.raises(ControlDeniedError, match="required MCP"):
                await runtime.run_config()
            # A valid server name in the wrong node grants nothing and makes no request.
            result = await handler._execute_vault(scheduler, ["node", ROOT, "bind-mcp", "selected"])
            assert "Select one exact MCP server name from this prepared workspace" in result
            assert not env.requests and runtime.mcp_oauth_consumer(selected_config) is None
            approvals.calls.clear()
            result = await handler._execute_vault(
                scheduler, ["node", CHILD, "bind-mcp", "selected"]
            )
            assert result.startswith("MCP OAuth bound: selected")
            grants = [item for item in approvals.calls if item["tool"] == "sandbox_mcp_oauth"]
            assert len(grants) == 1 and grants[0]["owner"] is runtime
            assert grants[0]["session"] is runtime.history
            first_consumer = runtime.mcp_oauth_consumer(selected_config)
            assert first_consumer.owner is runtime.control
            assert parent_runtime.mcp_oauth_consumer(selected_config) is None
            first_transport = owner[0]._koder_current_transport()
            first_connection = first_transport._koder_connection
            identity = runtime.control.identity
            deadline = runtime.control.absolute_expires_at
            workspace = runtime.workspace
            first = await graph.run("Delegate the first echo.")
            assert first.final_output == "parent first complete"
            assert "HTTP_MCP_OK" in str(child_model.last_call.input)
            assert "child first complete" in str(parent_model.last_call.input)
            assert graph.active_node is graph.nodes[ROOT]
            await handler._execute_vault(scheduler, ["lock"])
            assert not runtime.control.model_allowed
            await first_consumer.aclose()
            assert first_consumer._watcher.done() and not first_consumer._connections
            before = len(env.requests)
            with node.scope(), pytest.raises(ControlDeniedError, match="required MCP"):
                await runtime.run_config()
            with node.scope(), pytest.raises(MCPError, match="Connection closed"):
                await first_transport.call_tool("echo", {})
            assert len(env.requests) == before
            await handler._execute_vault(scheduler, ["unlock"])
            assert not runtime.control.model_allowed and len(env.requests) == before
            result = await handler._execute_vault(
                scheduler, ["node", CHILD, "rebind-mcp", "selected"]
            )
            assert result.startswith("MCP OAuth bound: selected")
            assert first_transport.session is None and first_connection._task.done()
            exited = first_connection._task.exception()
            assert isinstance(exited, BaseExceptionGroup)
            assert first_consumer.expected_disconnect(exited)
            assert not first_consumer.expected_disconnect(
                ExceptionGroup("mixed cleanup failure", [exited, RuntimeError("unknown cleanup")])
            )
            assert not first_consumer.expected_disconnect(
                MCPOAuthConsumerDeniedError("MCP OAuth consumer was revoked")
            )
            grants = [item for item in approvals.calls if item["tool"] == "sandbox_mcp_oauth"]
            assert len(grants) == 2 and all(item["owner"] is runtime for item in grants)
            second_consumer = runtime.mcp_oauth_consumer(selected_config)
            assert second_consumer is not first_consumer
            assert not second_consumer.expected_disconnect(exited)
            second = await graph.run("Delegate the restored echo.")
            assert second.final_output == "parent restored complete"
            assert "HTTP_MCP_OK" in str(child_model.last_call.input)
            assert runtime.control.identity == identity and runtime.workspace is workspace
            assert runtime.control.absolute_expires_at == deadline
            assert all(
                owner is (runtime if model is child_model else parent_runtime)
                for model, owner, _ in observations
            )
            assert all(
                history is (runtime.history if model is child_model else parent_runtime.history)
                for model, _, history in observations
            )
            business = [
                (request, json.loads(body))
                for request, body in env.requests
                if request.method == b"POST" and request.target == b"/mcp"
            ]
            calls = [
                (request, body) for request, body in business if body["method"] == "tools/call"
            ]
            assert len(calls) == 2 and all(body["params"]["name"] == "echo" for _, body in calls)
            assert all(
                dict(request.headers)[b"authorization"] == b"Bearer synthetic-access-old"
                for request, _ in business
            )
            assert not oauth._token_file(env.adapter.identity).exists()
            record_property("native_child", CHILD)
            record_property("identity", json.dumps(asdict(identity)))
            record_property("workspace_preserved", True)
            record_property("explicit_child_grants", len(grants))
            record_property(
                "mcp_post_methods", json.dumps([body["method"] for _, body in business])
            )
            record_property("model_owner_observations", len(observations))
            record_property("stale_sdk_denied_without_upstream", True)
            record_property("only_selected_revoked_exit_acknowledged", True)
    finally:
        await scheduler.cleanup()
        await service.aclose()
        await controls.aclose()
        reset_tool_permission_context(permission)
    for runtime in owned:
        assert runtime.closed and not runtime._mcp_owners and not runtime._mcp_close_tasks
        if runtime._mcp_auth is not None:
            assert runtime._mcp_auth._close_task.done()
        if runtime.workspace is not None:
            assert runtime.workspace._close_task.done() and runtime.workspace._delete_task.done()
    assert second_consumer._revoked and not second_consumer.expected_disconnect(exited)
    record_property("native_graph_and_sdk_resources_closed", True)

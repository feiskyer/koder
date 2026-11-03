"""Native Agent.as_tool consumes exact-node Provider OAuth over owned TLS.

The existing Unix test adapter controls only backend enforcement: real SDK
workspace creation/deletion runs, without claiming OS isolation or Docker proof.
"""

from __future__ import annotations

import asyncio
import json
from copy import deepcopy
from dataclasses import asdict

import pytest
from agents.testing import ScriptedModel, assistant_message, function_call

from koder_agent.agentic.agent import RetryingLitellmModel
from koder_agent.auth import client_integration, oauth_session, providers
from koder_agent.auth.oauth_session import OAuthConsumerDeniedError
from koder_agent.auth.oauth_vault import ProviderOAuthVault
from koder_agent.auth.token_storage import OAuthVaultRequiredError
from koder_agent.core.scheduler import AgentScheduler
from koder_agent.harness.agents.definitions import AgentDefinitionsResult, parse_agent_from_json
from koder_agent.harness.agents.runtime_context import get_runtime_agent_session
from koder_agent.harness.agents.service import AgentService
from koder_agent.harness.commands.interactive import HarnessInteractiveCommandHandler
from koder_agent.harness.permissions.modes import PermissionMode
from koder_agent.harness.permissions.service import PermissionService
from koder_agent.harness.sandbox import provider_auth
from koder_agent.harness.sandbox.control import (
    ExecutionPlan,
    SandboxControlRuntime,
    current_workspace_owner,
)
from koder_agent.harness.sandbox.enforcement import sandbox_policy_digest
from koder_agent.tools.permission_context import (
    reset_tool_permission_context,
    set_tool_permission_context,
)
from tests.auth.providers.test_stream_usage import HANDLERS, MODELS, _wrapper_call_args
from tests.auth.test_oauth_vault import setup as setup
from tests.auth.test_oauth_vault_refresh import sdk_logging as sdk_logging
from tests.auth.test_oauth_vault_refresh import sdk_state as sdk_state
from tests.auth.test_oauth_vault_refresh import server as server
from tests.auth.test_oauth_vault_refresh import tokens
from tests.auth.test_oauth_vault_refresh import unexpected_native_calls as unexpected_native_calls
from tests.harness.hooks.test_workspace_oauth import offline_model_budget as offline_model_budget
from tests.harness.sandbox.test_artifact_native import _Approvals, _UnixTestControl

ROOT = "root/intake"
CHILD = "root/intake/ask_worker/worker"
OTHER = "root/intake/ask_other/other"
PROVIDER = "claude"


@pytest.mark.asyncio
@pytest.mark.parametrize("server", [True], indirect=True)
async def test_native_provider_child_bind_revoke_and_explicit_restore(
    setup, server, sdk_state, tmp_path, monkeypatch, record_property
):
    source, vault, _secure = setup
    credential = tokens(PROVIDER, fresh=True)
    source.save(credential)
    adapter = ProviderOAuthVault(source, vault)
    await adapter.migrate(PROVIDER)
    monkeypatch.setattr(client_integration, "get_token_storage", lambda: source)
    monkeypatch.setattr(provider_auth, "get_token_storage", lambda: source)
    monkeypatch.setattr(provider_auth, "provider_origins", lambda _: (server.base,))
    monkeypatch.setattr(providers, f"_{PROVIDER}_oauth_llm", HANDLERS[PROVIDER]())
    origin = tmp_path / "native-project"
    origin.mkdir()
    monkeypatch.chdir(origin)
    sandbox = {
        "enabled": True,
        "version": 1,
        "backend": "unix-local",
        "importProject": False,
        "limits": {"workspaceTtlSeconds": 300},
        "network": {"mode": "disabled", "transport": "host_tools"},
    }
    root = parse_agent_from_json(
        "intake",
        {
            "description": "Delegate to an explicitly authorized child.",
            "prompt": "Ask worker.",
            "model": MODELS[PROVIDER],
            "tools": ["Agent(worker,other)"],
            "sandbox": sandbox,
            "agentTools": {"ask_worker": "worker", "ask_other": "other"},
        },
    )
    children = [
        parse_agent_from_json(
            name,
            {
                "description": "Use the selected Provider OAuth grant.",
                "prompt": "Reply to the synthetic request.",
                "model": MODELS[PROVIDER],
                "tools": [],
                "sandbox": deepcopy(sandbox),
            },
        )
        for name in ("worker", "other")
    ]
    definitions = [root, *children]
    observations = []

    class ObservedProviderModel(RetryingLitellmModel):
        async def get_response(self, *args, **kwargs):
            observations.append(
                (
                    current_workspace_owner(),
                    get_runtime_agent_session(),
                    oauth_session._consumers.get(),
                )
            )
            return await super().get_response(*args, **kwargs)

    parent_model = ScriptedModel(
        [
            [function_call("ask_worker", {"input": "synthetic first request"}, call_id="first")],
            [assistant_message("parent first complete")],
            [
                function_call(
                    "ask_worker", {"input": "synthetic restored request"}, call_id="restored"
                )
            ],
            [assistant_message("parent restored complete")],
        ]
    )
    created = []

    def model_factory(**kwargs):
        model = ObservedProviderModel(**kwargs) if created else parent_model
        created.append(model)
        return model

    monkeypatch.setattr("koder_agent.agentic.agent.RetryingLitellmModel", model_factory)

    def backend_plan(policy, state, *, prepared_plan=None):
        assert state.backend == "unix-local"
        plan = prepared_plan or ExecutionPlan(
            state.backend, sandbox_policy_digest(policy), policy.enhancement, "HostToolsOnly"
        )
        return plan, _UnixTestControl(plan)

    monkeypatch.setattr(
        "koder_agent.harness.sandbox.backend_control.prepare_backend_plan", backend_plan
    )
    controls = SandboxControlRuntime(audit_path=tmp_path / "native-audit.sqlite", vault=vault)
    service = AgentService(output_root=tmp_path / "agent-output", sandbox_runtime=controls)
    permissions = PermissionService.default(workspace_root=origin, mode=PermissionMode.BYPASS)
    approvals = _Approvals()
    scheduler = AgentScheduler(
        session_id="native-provider-oauth",
        project_root=origin,
        agent_definition=root,
        agent_service=service,
        permission_service=permissions,
        approver=approvals,
    )
    scheduler.agent_definitions = AgentDefinitionsResult(definitions, definitions)
    handler = HarnessInteractiveCommandHandler(
        emit_console=False, agent_service=service, permission_service=permissions
    )
    permission = set_tool_permission_context(permissions, approver=approvals)
    owned = []
    try:
        async with asyncio.timeout(30):
            await scheduler._ensure_agent_initialized()
            graph = scheduler.composition
            parent, node, other = (graph.nodes[key] for key in (ROOT, CHILD, OTHER))
            runtime = node.sandbox
            owned.extend(item.sandbox for item in (parent, node, other))
            for prepared in (parent, node, other):
                with prepared.scope():
                    await prepared.sandbox.prepare()
            assert graph.active_node is parent
            assert runtime.authority_parent is parent.sandbox
            assert runtime.history is not parent.sandbox.history
            assert isinstance(node.agent.model, RetryingLitellmModel)
            assert runtime._provider_auth is None and not server.requests
            identity = runtime.control.identity
            deadline = runtime.control.absolute_expires_at
            workspace = runtime.workspace

            # Valid grants in the parent and sibling cannot authorize this model.
            for key, foreign in ((ROOT, parent), (OTHER, other)):
                result = await handler._execute_vault(
                    scheduler, ["node", key, "bind-provider", PROVIDER]
                )
                assert result.startswith("Provider OAuth bound: claude")
                with foreign.scope(), pytest.raises(OAuthVaultRequiredError):
                    await node.agent.model.get_response(**_wrapper_call_args())
                assert not server.requests and runtime._provider_auth is None
            result = await handler._execute_vault(
                scheduler, ["node", CHILD, "bind-provider", PROVIDER]
            )
            assert result.startswith("Provider OAuth bound: claude")
            consumer = runtime._provider_auth._consumer
            assert consumer is not parent.sandbox._provider_auth._consumer
            assert consumer is not other.sandbox._provider_auth._consumer
            grants = [item for item in approvals.calls if item["tool"] == "sandbox_provider_oauth"]
            assert [item["owner"] for item in grants] == [parent.sandbox, other.sandbox, runtime]
            assert grants[-1]["session"] is runtime.history
            assert grants[-1]["arguments"]["identity"] == asdict(identity)
            assert grants[-1]["arguments"]["origins"] == [server.base]
            assert credential.access_token not in json.dumps(grants[-1]["arguments"])
            first = await graph.run("Delegate the first provider request.")
            assert first.final_output == "parent first complete"
            assert "Hello" in str(parent_model.last_call.input)
            assert len(server.requests) == 1

            assert await handler._execute_vault(scheduler, ["lock"]) == (
                "Vault locked; dependent workspace access was revoked."
            )
            with pytest.raises((OAuthConsumerDeniedError, OAuthVaultRequiredError)):
                await node.agent.model.get_response(**_wrapper_call_args())
            assert len(server.requests) == 1 and not consumer._sessions
            await handler._execute_vault(scheduler, ["unlock"])
            # Unlock and another node's new grant do not restore the child.
            for key, foreign in ((ROOT, parent), (OTHER, other)):
                result = await handler._execute_vault(
                    scheduler, ["node", key, "rebind-provider", PROVIDER]
                )
                assert result.startswith("Provider OAuth bound: claude")
                with (
                    foreign.scope(),
                    pytest.raises((OAuthConsumerDeniedError, OAuthVaultRequiredError)),
                ):
                    await node.agent.model.get_response(**_wrapper_call_args())
                assert len(server.requests) == 1
            result = await handler._execute_vault(
                scheduler, ["node", CHILD, "rebind-provider", PROVIDER]
            )
            assert result.startswith("Provider OAuth bound: claude")
            second = await graph.run("Delegate the restored provider request.")
            assert second.final_output == "parent restored complete"
            assert "Hello" in str(parent_model.last_call.input)
            assert graph.active_node is parent and graph.nodes[CHILD] is node
            assert runtime.control.identity == identity and runtime.workspace is workspace
            assert runtime.control.absolute_expires_at == deadline
            grants = [item for item in approvals.calls if item["tool"] == "sandbox_provider_oauth"]
            child_grants = [item for item in grants if item["owner"] is runtime]
            assert len(child_grants) == 2
            assert all(item["session"] is runtime.history for item in child_grants)
            assert all(item["arguments"]["identity"] == asdict(identity) for item in child_grants)
            assert all(
                owner is runtime and history is runtime.history
                for owner, history, _ in observations
            )
            assert [item["path"] for item in server.requests] == ["/model/claude/messages"] * 2
            assert all(
                item["auth"] == f"Bearer {credential.access_token}" for item in server.requests
            )
            assert not source._get_token_path(PROVIDER).exists()
            assert credential.access_token.encode() not in vault.path.read_bytes()
            record_property("native_child", CHILD)
            record_property("identity", json.dumps(asdict(identity)))
            record_property("explicit_child_grants", len(child_grants))
            record_property("provider_tls_requests", len(server.requests))
            record_property("parent_and_sibling_grants_not_borrowed", True)
            record_property("unlock_without_child_rebind_denied", True)
            record_property("workspace_and_deadline_preserved", True)
    finally:
        await scheduler.cleanup()
        await service.aclose()
        await controls.aclose()
        reset_tool_permission_context(permission)
    for runtime in owned:
        assert runtime.closed and not runtime._mcp_owners and not runtime._mcp_close_tasks
        assert runtime._provider_auth._close_task.done()
        assert runtime.workspace._close_task.done() and runtime.workspace._delete_task.done()
    record_property("native_graph_and_sdk_resources_closed", True)

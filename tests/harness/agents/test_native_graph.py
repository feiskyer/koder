from __future__ import annotations

from dataclasses import replace
from unittest.mock import AsyncMock

import pytest
from agents.testing import ScriptedModel, assistant_message, function_call

from koder_agent.core.scheduler import AgentScheduler
from koder_agent.harness.agents.definitions import AgentDefinitionsResult, parse_agent_from_json
from koder_agent.harness.commands.interactive import HarnessInteractiveCommandHandler
from tests.harness.sandbox.test_run_state import patch_provider
from tests.harness.sandbox.test_sdk_binding import binding as binding


def definitions():
    intake = parse_agent_from_json(
        "intake",
        {
            "description": "delegate",
            "prompt": "Delegate to worker.",
            "sandbox": False,
            "tools": ["Agent(worker)"],
            "handoffs": ["worker"],
        },
    )
    worker = parse_agent_from_json(
        "worker",
        {
            "description": "work",
            "prompt": "Read the private packet.",
            "tools": ["Read", "Bash"],
            "sandbox": {
                "enabled": True,
                "backend": "unix-local",
                "networkAccess": True,
                "importProject": False,
                "manifest": {"entries": {"packet": {"type": "file", "content": "native packet"}}},
            },
        },
    )
    return AgentDefinitionsResult([intake, worker], [intake, worker])


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_scheduler_native_handoff_executes_independent_workspace_and_adopts_worker(
    binding, monkeypatch, streaming
):
    root = ScriptedModel([[function_call("transfer_to_worker", {}, call_id="delegate")]])
    child = ScriptedModel(
        [
            [function_call("read_file", {"path": "packet"}, call_id="read")],
            [assistant_message("native finished")],
            [assistant_message("worker continues")],
        ]
    )
    root.context_window = 200_000
    child.context_window = 80_000
    child.model = "native-worker-80k"
    models = iter([root, child])
    patch_provider(monkeypatch, lambda **_: next(models))
    monkeypatch.setattr(AgentScheduler, "_generate_title_background", AsyncMock())
    available = definitions()
    scheduler = AgentScheduler(
        session_id="native-main",
        streaming=streaming,
        project_root=binding.origin,
        agent_definition=available.active_agents[0],
        permission_service=binding.permissions,
        approver=AsyncMock(return_value=True),
    )
    scheduler.agent_definitions = available
    try:
        assert await scheduler.handle("delegate", render_output=False) == "native finished"
        assert "native packet" in str(child.last_call.input)
        assert scheduler.dev_agent.name == "root/worker"
        assert scheduler._context_model_name == "native-worker-80k"
        assert scheduler._auto_compact.context_window == 80_000
        assert scheduler._auto_compact.should_compact(100_000)
        assert not (binding.origin / "packet").exists()
        assert await scheduler.handle("continue", render_output=False) == "worker continues"
    finally:
        await scheduler.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("edge", ["handoff", "tool"])
async def test_review_named_task_delegate_builds_native_edges(binding, monkeypatch, edge):
    from koder_agent.tools.agent import agent_tool
    from koder_agent.tools.task import TaskModel, _task_delegate_impl

    shared_invoke = agent_tool.on_invoke_tool

    # Explicitly approve the synthetic Unix-local degradation in this child.
    monkeypatch.setattr(
        "koder_agent.harness.agents.service._deny_approver", AsyncMock(return_value=True)
    )

    available = definitions()
    parent, worker = available.active_agents
    if edge == "tool":
        parent = replace(parent, handoffs=None, agent_tools={"ask_worker": "worker"})
        available = AgentDefinitionsResult([parent, worker], [parent, worker])
    root = ScriptedModel(
        [
            [
                function_call(
                    "transfer_to_worker" if edge == "handoff" else "ask_worker",
                    {} if edge == "handoff" else {"input": "read"},
                    call_id="delegate",
                )
            ],
            [assistant_message("task graph finished")],
        ]
    )
    child = ScriptedModel(
        [
            [function_call("read_file", {"path": "packet"}, call_id="read")],
            [assistant_message("task graph finished")],
        ]
    )
    models = iter([root, child])
    patch_provider(monkeypatch, lambda **_: next(models))
    monkeypatch.setattr(
        "koder_agent.harness.agents.definitions.get_agent_definitions", lambda **_: available
    )
    output = await _task_delegate_impl(
        TaskModel(description="native", prompt="read", agent_type="intake")
    )
    assert "task graph finished" in output, output
    assert "native packet" in str(child.last_call.input)
    assert agent_tool.on_invoke_tool is shared_invoke


@pytest.mark.asyncio
async def test_review_failed_handoff_keeps_selected_model_for_next_turn(binding, monkeypatch):
    class FailsOnce(ScriptedModel):
        failed = False

        async def get_response(self, *args, **kwargs):
            if not self.failed:
                self.failed = True
                raise RuntimeError("synthetic worker failure")
            return await super().get_response(*args, **kwargs)

    root = ScriptedModel([[function_call("transfer_to_worker", {}, call_id="delegate")]])
    child = FailsOnce([[assistant_message("worker recovered")]])
    root.context_window = 200_000
    child.context_window = 80_000
    child.model = "native-worker-80k"
    models = iter([root, child])
    patch_provider(monkeypatch, lambda **_: next(models))
    monkeypatch.setattr(AgentScheduler, "_generate_title_background", AsyncMock())
    available = definitions()
    scheduler = AgentScheduler(
        session_id="native-failure",
        streaming=False,
        project_root=binding.origin,
        agent_definition=available.active_agents[0],
        permission_service=binding.permissions,
        approver=AsyncMock(return_value=True),
    )
    scheduler.agent_definitions = available
    try:
        await scheduler.handle("delegate", render_output=False)
        assert scheduler.dev_agent.name == "root/worker"
        assert scheduler._auto_compact.context_window == 80_000
        assert await scheduler.handle("continue", render_output=False) == "worker recovered"
    finally:
        await scheduler.cleanup()


@pytest.mark.asyncio
@pytest.mark.parametrize("approved", [True, False])
async def test_native_cli_resumes_parent_owned_child_approval_and_exports_selected_node(
    binding, monkeypatch, approved
):
    available = definitions()
    parent, worker = available.active_agents
    parent = replace(parent, handoffs=None, agent_tools={"ask_worker": "worker"})
    worker = replace(worker, sandbox={**worker.sandbox, "deferredTools": ["exec_command"]})
    available = AgentDefinitionsResult([parent, worker], [parent, worker])
    first_models = iter(
        [
            ScriptedModel([[function_call("ask_worker", {"input": "write"}, call_id="delegate")]]),
            ScriptedModel(
                [
                    [
                        function_call(
                            "exec_command", {"cmd": "printf once >> effect"}, call_id="effect"
                        )
                    ]
                ]
            ),
        ]
    )
    patch_provider(monkeypatch, lambda **_: next(first_models))
    monkeypatch.setattr(AgentScheduler, "_generate_title_background", AsyncMock())

    def scheduler():
        result = AgentScheduler(
            session_id="native-cli",
            project_root=binding.origin,
            agent_definition=parent,
            permission_service=binding.permissions,
            approver=AsyncMock(return_value=True),
        )
        result.agent_definitions = available
        return result

    first = scheduler()
    try:
        assert "paused for approval" in await first.handle("write", render_output=False)
        assert first._last_turn_paused
        approval_id = first.composition.pending_run.data["approvals"][0]["id"]
    finally:
        await first.cleanup()
    second_models = iter(
        [
            ScriptedModel([[assistant_message("parent finished")]]),
            ScriptedModel([[assistant_message("child finished")]]),
        ]
    )
    patch_provider(monkeypatch, lambda **_: next(second_models))
    resumed = scheduler()
    handler = HarnessInteractiveCommandHandler(emit_console=False)
    try:
        assert approval_id in await handler._execute_sandbox(resumed, ["approvals"])
        assert "paused for approval" in await handler._execute_sandbox(resumed, ["continue"])
        assert resumed._last_turn_paused
        assert not resumed._last_turn_errored
        assert all(
            node.sandbox is None or node.sandbox.workspace is None
            for node in resumed.composition.nodes.values()
        )
        assert "Decision saved" in await handler._execute_sandbox(
            resumed, ["approve" if approved else "reject", approval_id]
        )
        assert await handler._execute_sandbox(resumed, ["continue"]) == "parent finished"
        assert not resumed._last_turn_paused
        key = "root/intake/ask_worker/worker"
        assert key in await handler._execute_sandbox(resumed, ["nodes"])
        runtime = resumed.composition.nodes[key].sandbox
        assert await runtime.files._read_bytes("effect") == (b"once" if approved else None)
        if approved:
            assert "Exported" in await handler._execute_sandbox(
                resumed, ["node", key, "export", "effect"]
            )
            assert (binding.origin / "effect").read_text() == "once"
    finally:
        await resumed.cleanup()


@pytest.mark.asyncio
async def test_native_agent_plan_scope_blocks_host_shell_after_handoff(binding, monkeypatch):
    available = definitions()
    parent, worker = available.active_agents
    parent = replace(parent, permission_mode="plan")
    worker = replace(worker, sandbox=False)
    available = AgentDefinitionsResult([parent, worker], [parent, worker])
    root = ScriptedModel([[function_call("transfer_to_worker", {}, call_id="delegate")]])
    child = ScriptedModel(
        [
            [function_call("run_shell", {"command": "touch forbidden"}, call_id="bad-shell")],
            [assistant_message("blocked")],
        ]
    )
    models = iter([root, child])
    patch_provider(monkeypatch, lambda **_: next(models))
    monkeypatch.setattr(AgentScheduler, "_generate_title_background", AsyncMock())
    scheduler = AgentScheduler(
        session_id="native-plan",
        agent_definition=parent,
        project_root=binding.origin,
        permission_service=binding.permissions,
        approver=AsyncMock(return_value=True),
    )
    scheduler.agent_definitions = available
    try:
        assert await scheduler.handle("read only", render_output=False) == "blocked"
        assert "plan mode" in str(child.last_call.input)
        assert not (binding.origin / "forbidden").exists()
    finally:
        await scheduler.cleanup()


@pytest.mark.parametrize("field,value", [("handoffs", "worker"), ("agentTools", ["worker"])])
def test_native_definition_fields_reject_malformed_shapes(field, value):
    with pytest.raises(ValueError):
        parse_agent_from_json("bad", {"description": "bad", "prompt": "bad", field: value})


def test_plugin_definitions_cannot_inject_native_delegation():
    item = parse_agent_from_json(
        "plugin",
        {
            "description": "untrusted",
            "prompt": "untrusted",
            "handoffs": ["worker"],
            "agentTools": {"ask": "worker"},
        },
        source="plugin",
    )
    assert item.handoffs is None and item.agent_tools is None


@pytest.mark.asyncio
async def test_native_resumed_child_only_turn_counts_each_model_request_once(binding, monkeypatch):
    from agents import Usage

    from koder_agent.harness.sandbox.run_state import CONTINUE_SANDBOX_RUN
    from tests.core.test_usage_collector import _wrapper_request

    class ObservedModel(ScriptedModel):
        async def get_response(self, **kwargs):
            _wrapper_request("koder-test/model", 100)
            result = await super().get_response(**kwargs)
            result.usage = Usage(requests=1, input_tokens=100, output_tokens=10, total_tokens=110)
            return result

    parent, worker = definitions().active_agents
    parent = replace(parent, handoffs=None, agent_tools={"ask_worker": "worker"})
    worker = replace(worker, sandbox={**worker.sandbox, "deferredTools": ["exec_command"]})
    models = iter(
        [
            ObservedModel([[function_call("ask_worker", {"input": "work"}, call_id="delegate")]]),
            ObservedModel(
                [
                    [function_call("exec_command", {"cmd": "printf first"}, call_id="first")],
                    [function_call("exec_command", {"cmd": "printf second"}, call_id="second")],
                ]
            ),
        ]
    )
    patch_provider(monkeypatch, lambda **_: next(models))
    monkeypatch.setattr(AgentScheduler, "_generate_title_background", AsyncMock())
    scheduler = AgentScheduler(
        session_id="native-usage",
        project_root=binding.origin,
        agent_definition=parent,
        permission_service=binding.permissions,
        approver=AsyncMock(return_value=True),
    )
    scheduler.agent_definitions = AgentDefinitionsResult([parent, worker], [parent, worker])
    try:
        await scheduler.handle("work", render_output=False)
        assert scheduler.usage_tracker.summary().model_request_count == 2
        approval = scheduler.composition.pending_run.data["approvals"][0]["id"]
        await scheduler.composition.save_run_decision(approval, True)
        await scheduler.handle(CONTINUE_SANDBOX_RUN, render_output=False)
        assert scheduler._last_turn_paused
        assert scheduler.usage_tracker.summary().model_request_count == 3
        operations = scheduler.usage_tracker.get_per_operation_usage()
        assert operations["main"].model_request_count == 1
        assert operations["subagent"].model_request_count == 2
    finally:
        await scheduler.cleanup()


@pytest.mark.asyncio
async def test_native_mcp_denial_applies_to_repeated_child_calls(binding, monkeypatch):
    from types import SimpleNamespace

    from agents import FunctionTool

    from koder_agent.agentic import agent as factory
    from koder_agent.harness.permissions.results import PermissionEvaluationResult
    from koder_agent.mcp.file_bridge_call import MCPToolBinding

    effect = AsyncMock(return_value="forbidden side effect")

    async def mcp_tools(_servers, guardrails, **_):
        tools = [
            FunctionTool(
                name="mcp__private__write",
                description="Write through a remote service",
                params_json_schema={
                    "type": "object",
                    "properties": {},
                    "additionalProperties": False,
                },
                on_invoke_tool=effect,
                tool_input_guardrails=list(guardrails),
            )
        ]
        tools[0]._koder_mcp_binding = MCPToolBinding(SimpleNamespace(name="private"), "write")
        return tools

    parent, worker = definitions().active_agents
    parent = replace(parent, handoffs=None, agent_tools={"ask_worker": "worker"})
    worker = replace(worker, tools=["mcp__private__write"], sandbox=False)
    models = iter(
        [
            ScriptedModel(
                [
                    [function_call("ask_worker", {"input": "first"}, call_id="first")],
                    [function_call("ask_worker", {"input": "second"}, call_id="second")],
                    [assistant_message("denials handled")],
                ]
            ),
            ScriptedModel(
                [
                    [function_call("mcp__private__write", {}, call_id="private-first")],
                    [function_call("mcp__private__write", {}, call_id="private-second")],
                ]
            ),
        ]
    )
    patch_provider(monkeypatch, lambda **_: next(models))
    monkeypatch.setattr(factory, "_build_prefixed_mcp_tools", mcp_tools)
    monkeypatch.setattr(AgentScheduler, "_generate_title_background", AsyncMock())
    evaluate = binding.permissions.evaluate_tool_call

    def policy(tool_name, arguments):
        if tool_name == "mcp__private__write":
            return PermissionEvaluationResult.deny(
                tool_name=tool_name, reason="remote writes denied", mode=binding.permissions.mode
            )
        return evaluate(tool_name, arguments)

    monkeypatch.setattr(binding.permissions, "evaluate_tool_call", policy)
    scheduler = AgentScheduler(
        session_id="native-mcp-denial",
        project_root=binding.origin,
        agent_definition=parent,
        permission_service=binding.permissions,
        approver=AsyncMock(return_value=True),
    )
    scheduler.agent_definitions = AgentDefinitionsResult([parent, worker], [parent, worker])
    try:
        assert await scheduler.handle("try both", render_output=False) == "denials handled"
        assert effect.await_count == 0
        group = scheduler.composition.groups["root/intake/ask_worker"]
        assert group.pending_call is None
        history = await group.history.get_items()
        calls = {item["call_id"] for item in history if item.get("type") == "function_call"}
        outputs = {
            item["call_id"] for item in history if item.get("type") == "function_call_output"
        }
        assert len(group.nodes["worker"].agent.model.calls) == 2
        assert calls <= outputs
    finally:
        await scheduler.cleanup()


@pytest.mark.asyncio
async def test_agent_service_runs_native_graph_definitions(binding, monkeypatch):
    from koder_agent.harness.agents import service as service_module
    from koder_agent.harness.agents.definitions import get_agent_definitions

    directory = binding.origin / ".koder" / "agents"
    directory.mkdir()
    (directory / "coordinator.md").write_text(
        "---\nname: coordinator\ndescription: Coordinate\ntools: [Agent]\nsandbox: false\nhandoffs: [worker]\n---\nDelegate."
    )
    (directory / "worker.md").write_text(
        "---\nname: worker\ndescription: Work\ntools: [Read]\nsandbox:\n  backend: unix-local\n  networkAccess: true\n---\nRead sample.txt."
    )
    models = iter(
        [
            ScriptedModel([[function_call("transfer_to_worker", {}, call_id="transfer")]]),
            ScriptedModel(
                [
                    [function_call("read_file", {"path": "sample.txt"}, call_id="read")],
                    [assistant_message("service graph complete")],
                ]
            ),
        ]
    )
    patch_provider(monkeypatch, lambda **_: next(models))
    monkeypatch.setattr(service_module, "_deny_approver", AsyncMock(return_value=True))
    selected = next(
        item
        for item in get_agent_definitions(cwd=binding.origin).active_agents
        if item.agent_type == "coordinator"
    )
    service = service_module.AgentService(
        permission_service=binding.permissions, output_root=binding.origin.parent / "agents"
    )
    try:
        assert (
            await service.run_sync(agent_definition=selected, prompt="delegate", cwd=binding.origin)
            == "service graph complete"
        )
    finally:
        await service.aclose()


@pytest.mark.asyncio
async def test_native_fresh_can_replace_changed_configuration_without_restoring_it(
    binding, monkeypatch
):
    from koder_agent.harness.sandbox.sessions import SandboxSessionError

    parent, worker = definitions().active_agents
    worker = replace(worker, sandbox=False)
    phase = ["old graph"]
    created = []

    def model_factory(**_):
        created.append(phase[0])
        return ScriptedModel([[assistant_message(phase[0])]])

    patch_provider(monkeypatch, model_factory)
    monkeypatch.setattr(AgentScheduler, "_generate_title_background", AsyncMock())

    def make_scheduler(child):
        scheduler = AgentScheduler(
            session_id="native-fresh",
            project_root=binding.origin,
            agent_definition=parent,
            permission_service=binding.permissions,
            approver=AsyncMock(return_value=True),
        )
        scheduler.agent_definitions = AgentDefinitionsResult([parent, child], [parent, child])
        return scheduler

    first = make_scheduler(worker)
    try:
        assert await first.handle("start", render_output=False) == "old graph"
        previous = first.composition.data_root
    finally:
        await first.cleanup()

    phase[0] = "new graph"
    second = make_scheduler(replace(worker, system_prompt="Changed worker instructions"))
    try:
        with pytest.raises(SandboxSessionError, match="configuration or owner changed"):
            await second._ensure_agent_initialized()
        count = len(created)
        handler = HarnessInteractiveCommandHandler(emit_console=False)
        assert "fresh workspaces" in await handler._execute_sandbox(second, ["fresh"])
        assert len(created) == count
        assert (previous / "state.json").is_file()
        assert await second.handle("continue", render_output=False) == "new graph"
        assert second.composition.data_root != previous
    finally:
        await second.cleanup()

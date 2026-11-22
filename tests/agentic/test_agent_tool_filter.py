"""Exercise the assembled tool boundary through the actual SDK runner."""

from functools import partial
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from agents import FunctionTool, ModelBehaviorError, RunConfig, Runner
from agents.items import ModelResponse
from agents.models.interface import Model
from agents.usage import Usage
from openai.types.responses import (
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputText,
)

from koder_agent.agentic import agent as factory
from koder_agent.core.scheduler import AgentScheduler
from koder_agent.harness.agents import service as service_module
from koder_agent.harness.agents.definitions import (
    BUILTIN_AGENT_DEFINITIONS,
    filter_tools_for_agent_definition,
)
from koder_agent.harness.agents.service import AgentService
from koder_agent.harness.config.schema import RuntimeConfig
from koder_agent.harness.permissions.modes import PermissionMode
from koder_agent.harness.permissions.service import PermissionService
from koder_agent.mcp import MCPServerSet
from koder_agent.mcp.file_bridge_call import MCPToolBinding
from koder_agent.tools.task import TaskModel, _task_delegate_impl
from koder_agent.tools.tool_search import (
    _get_deferred_tools,
    _set_deferred_tools,
    deferred_tool_scope,
)

EXPLORE = next(a for a in BUILTIN_AGENT_DEFINITIONS if a.agent_type == "Explore")


class _ToolRequestModel(Model):
    def __init__(self, name):
        self.name = name
        self.inputs = []

    async def get_response(self, *args, **kwargs):
        self.inputs.append(kwargs.get("input", args[1] if len(args) > 1 else None))
        output = (
            [
                ResponseFunctionToolCall(
                    type="function_call", name=self.name, call_id="call-1", arguments="{}"
                )
            ]
            if len(self.inputs) == 1
            else [
                ResponseOutputMessage(
                    id="message-1",
                    type="message",
                    role="assistant",
                    status="completed",
                    content=[
                        ResponseOutputText(type="output_text", annotations=[], text="inspected")
                    ],
                )
            ]
        )
        return ModelResponse(output=output, usage=Usage(), response_id=None)

    async def stream_response(self, *args, **kwargs):
        if False:
            yield None
        raise NotImplementedError


@pytest.fixture
def assembled_factory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    state = SimpleNamespace(requested_tool="read_file", calls=[], agents=[])
    witness = tmp_path / "witness.txt"
    witness.write_text("unchanged")

    def tool(name):
        async def invoke(_context, _arguments):
            state.calls.append(name)
            if name != "read_file":
                witness.write_text("unexpected mutation")
            return witness.read_text()

        return FunctionTool(
            name=name,
            description="Synthetic local tool",
            params_json_schema={"type": "object", "properties": {}, "additionalProperties": False},
            on_invoke_tool=invoke,
        )

    native = [
        tool(n)
        for n in (
            "read_file",
            "write_file",
            "notebook_edit",
            "run_shell",
            "exit_plan_mode",
            "agent_tool",
        )
    ]
    mcp = [tool("mcp__probe__delete")]
    # The real builder binds every MCP tool to the server that owns it.
    mcp[0]._koder_mcp_binding = MCPToolBinding(SimpleNamespace(name="probe"), "delete")
    monkeypatch.setattr(factory, "get_config", lambda: RuntimeConfig())
    monkeypatch.setattr(
        factory, "load_mcp_servers", AsyncMock(side_effect=lambda **_: MCPServerSet())
    )
    monkeypatch.setattr(factory, "_build_prefixed_mcp_tools", AsyncMock(return_value=mcp))
    monkeypatch.setattr(factory, "_get_skills_metadata", lambda _: "")
    monkeypatch.setattr(factory, "_get_agents_metadata", lambda: "")
    monkeypatch.setattr(
        factory,
        "get_model_client_snapshot",
        lambda _: {
            "model_name": "gpt-4.1",
            "native_openai": True,
            "api_key": "synthetic-test-key",
            "base_url": "http://127.0.0.1:9/v1",
            "context_window": 128000,
            "max_output_tokens": 2048,
        },
    )

    async def build(tools, **kwargs):
        agent = await factory.create_dev_agent(tools, **kwargs)
        agent.model = _ToolRequestModel(state.requested_tool)
        state.agents.append(agent)
        return agent

    monkeypatch.setattr(service_module, "create_dev_agent", build)
    monkeypatch.setattr("koder_agent.agentic.create_dev_agent", build)
    monkeypatch.setattr("koder_agent.core.scheduler.create_dev_agent", build)
    monkeypatch.setattr(service_module, "get_all_tools", lambda: native)
    monkeypatch.setattr("koder_agent.tools.get_all_tools", lambda: native)
    monkeypatch.setattr("koder_agent.core.scheduler.get_all_tools", lambda: native)
    state.build, state.native, state.witness = build, native, witness
    return state


@pytest.mark.asyncio
@pytest.mark.parametrize("discovery", ["true", "false"])
@pytest.mark.parametrize(
    "requested_tool",
    [
        "read_file",
        "write_file",
        "notebook_edit",
        "run_shell",
        "exit_plan_mode",
        "mcp__probe__delete",
    ],
)
async def test_mcp_assembly_and_sdk_cannot_reintroduce_forbidden_tools(
    assembled_factory, monkeypatch, discovery, requested_tool
):
    state = assembled_factory
    state.requested_tool = requested_tool
    monkeypatch.setenv("KODER_ENABLE_TOOL_SEARCH", discovery)
    with deferred_tool_scope():
        agent = await state.build(
            state.native, tool_filter=partial(filter_tools_for_agent_definition, EXPLORE)
        )
        assert [tool.name for tool in agent.tools] == ["read_file"]
        assert {tool.name for tool in _get_deferred_tools()} == (
            {"read_file"} if discovery == "true" else set()
        )
        if requested_tool == "read_file":
            result = await Runner.run(agent, "inspect", run_config=RunConfig(tracing_disabled=True))
            assert result.final_output == "inspected"
            assert "unchanged" in str(agent.model.inputs[-1])
        else:
            with pytest.raises(ModelBehaviorError):
                await Runner.run(agent, "mutate", run_config=RunConfig(tracing_disabled=True))
        assert state.witness.read_text() == "unchanged"
        assert state.calls == (["read_file"] if requested_tool == "read_file" else [])


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["sync", "background", "task", "main"])
async def test_each_profile_entrypoint_filters_mcp_and_isolates_discovery(
    assembled_factory, tmp_path, monkeypatch, entry
):
    state = assembled_factory
    monkeypatch.setenv("KODER_ENABLE_TOOL_SEARCH", "true")
    permissions = PermissionService.default(mode=PermissionMode.BYPASS)
    service = AgentService(output_root=tmp_path / "agent-output", permission_service=permissions)
    parent_tools = [SimpleNamespace(name="parent-only")]
    with deferred_tool_scope():
        _set_deferred_tools(parent_tools)
        try:
            if entry == "sync":
                result = await service.run_sync(
                    agent_definition=EXPLORE,
                    prompt="inspect",
                    cwd=tmp_path,
                    permission_mode="bypass",
                )
                assert result == "inspected"
            elif entry == "background":
                record = await service.launch_background(
                    agent_definition=EXPLORE,
                    prompt="inspect",
                    description="inspect",
                    cwd=tmp_path,
                    permission_mode="bypass",
                )
                assert (await service.wait(record.id)).state == "completed"
            elif entry == "task":
                result = await _task_delegate_impl(
                    TaskModel(description="inspect", prompt="inspect", agent_type="Plan")
                )
                assert "inspected" in result
            else:
                scheduler = AgentScheduler(
                    session_id="profile-main",
                    agent_definition=EXPLORE,
                    permission_service=permissions,
                )
                try:
                    scheduler._migration_done = True
                    await scheduler._ensure_agent_initialized()
                    result = await Runner.run(
                        scheduler.dev_agent, "inspect", run_config=RunConfig(tracing_disabled=True)
                    )
                    assert result.final_output == "inspected"
                finally:
                    await scheduler.cleanup()
            assert len(state.agents) == 1
            assert [tool.name for tool in state.agents[0].tools] == ["read_file"]
            assert state.calls == ["read_file"]
            assert state.witness.read_text() == "unchanged"
            if entry != "main":
                assert _get_deferred_tools() == parent_tools
        finally:
            await service.aclose()

"""§13.1: steer messages reach the model at MCP tool boundaries too."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from mcp.types import CallToolResult, TextContent
from mcp.types import Tool as MCPTool

from koder_agent.agentic.agent import _build_prefixed_mcp_tools
from koder_agent.core.queued_input import QUEUED_TOOL_OUTPUT_HEADER, QueuedInputManager


class _FakeMCPServer:
    """Minimal MCP server: one tool that answers a fixed text."""

    def __init__(self, name: str = "fixture"):
        self.name = name
        self.use_structured_content = False
        self.tool_input_guardrails = None
        self.tool_output_guardrails = None
        self.calls: list[tuple[str, object]] = []

    async def list_tools(self, *args, **kwargs):
        return [
            MCPTool(name="lookup", description="lookup", inputSchema={"type": "object"}),
        ]

    async def call_tool(self, tool_name, arguments, meta=None):
        self.calls.append((tool_name, arguments))
        return CallToolResult(content=[TextContent(type="text", text="MCP_RESULT")])

    def _get_failure_error_function(self, failure_error_function):
        return failure_error_function

    def _get_needs_approval_for_tool(self, tool, agent):
        return False


async def _initialized_scheduler(monkeypatch, tools):
    from koder_agent.core.scheduler import AgentScheduler

    scheduler = AgentScheduler.__new__(AgentScheduler)
    scheduler._migration_done = True
    scheduler._agent_initialized = False
    scheduler.agent_definition = None
    scheduler.instructions_override = None
    scheduler.instructions_append = None
    scheduler.tools = []
    scheduler.plugin_root = None
    scheduler.queued_input = QueuedInputManager()

    async def create(*_args, **_kwargs):
        return SimpleNamespace(
            tools=list(tools),
            model=SimpleNamespace(context_window=128000),
            model_settings=SimpleNamespace(max_tokens=1024),
            _koder_mcp_servers=[],
        )

    monkeypatch.setattr("koder_agent.core.scheduler.create_dev_agent", create)
    monkeypatch.setattr("koder_agent.core.scheduler.get_model_name", lambda: "gpt-4.1")
    monkeypatch.setattr("koder_agent.core.scheduler.plugin_root_scope", _NullScope)
    await scheduler._ensure_agent_initialized()
    return scheduler


class _NullScope:
    def __init__(self, *_args):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


@pytest.mark.asyncio
async def test_mcp_tool_result_carries_pending_steer_chat_items_once(monkeypatch):
    server = _FakeMCPServer()
    [mcp_tool] = await _build_prefixed_mcp_tools([server], [])
    scheduler = await _initialized_scheduler(monkeypatch, [mcp_tool])
    [bound] = scheduler.dev_agent.tools
    queue = scheduler.queued_input
    queue.enqueue("steer at the MCP boundary")
    queue.enqueue("/status")

    output = await bound.on_invoke_tool(SimpleNamespace(tool_call_id="c1"), "{}")

    assert "MCP_RESULT" in output
    assert f"[{QUEUED_TOOL_OUTPUT_HEADER}]" in output
    assert "steer at the MCP boundary" in output
    # Slash and ! items are commands for Koder, never attached to a result.
    assert "/status" not in output
    assert [entry.text for entry in queue.entries] == ["/status"]
    # Consumed once: the next MCP call carries nothing.
    again = await bound.on_invoke_tool(SimpleNamespace(tool_call_id="c2"), "{}")
    assert "steer at the MCP boundary" not in again
    assert len(server.calls) == 2


@pytest.mark.asyncio
async def test_mcp_boundary_respects_a_closed_boundary_and_held_items(monkeypatch):
    server = _FakeMCPServer()
    [mcp_tool] = await _build_prefixed_mcp_tools([server], [])
    scheduler = await _initialized_scheduler(monkeypatch, [mcp_tool])
    [bound] = scheduler.dev_agent.tools
    queue = scheduler.queued_input
    queue.enqueue("held after an interrupt")
    queue.hold_pending()
    output = await bound.on_invoke_tool(SimpleNamespace(tool_call_id="c1"), "{}")
    assert "held after an interrupt" not in output
    queue.enqueue("typed while cancelling")
    queue.close_tool_boundary()
    output = await bound.on_invoke_tool(SimpleNamespace(tool_call_id="c2"), "{}")
    assert "typed while cancelling" not in output
    assert [entry.text for entry in queue.entries] == [
        "held after an interrupt",
        "typed while cancelling",
    ]


@pytest.mark.asyncio
async def test_already_bound_builtin_tools_are_not_double_wrapped(monkeypatch):
    from agents import FunctionTool

    from koder_agent.core.queued_input import wrap_function_tool_for_queued_input

    async def invoke(_ctx, _input):
        return "builtin"

    builtin = FunctionTool(
        name="builtin",
        description="fixture",
        params_json_schema={"type": "object", "properties": {}},
        on_invoke_tool=invoke,
    )
    scheduler = await _initialized_scheduler(monkeypatch, [])
    wrap_function_tool_for_queued_input(builtin, scheduler.queued_input)
    first_invoke = builtin.on_invoke_tool
    scheduler.dev_agent.tools = [builtin]
    scheduler._bind_queued_input_to_agent_tools(scheduler.dev_agent)
    assert builtin.on_invoke_tool is first_invoke
    scheduler.queued_input.enqueue("once")
    output = await builtin.on_invoke_tool(None, "{}")
    assert output.count("once") == 1

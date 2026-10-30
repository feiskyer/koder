"""C06 (design 7.3): the same discovered tools always send the same tools prefix."""

from __future__ import annotations

import asyncio
import json

from agents import FunctionTool
from mcp.types import Tool as MCPTool

from koder_agent.agentic import agent as agent_module
from koder_agent.agentic.agent import create_dev_agent
from koder_agent.agentic.prefix_diagnostics import fingerprint_request
from koder_agent.tools.fork_agent import _sent_tools_json


class _FakeMCPServer:
    """An MCP server whose list_tools returns the given tools in the given order."""

    def __init__(self, name: str, tools: list[MCPTool]):
        self.name = name
        self._tools = tools
        self.use_structured_content = False
        self.tool_input_guardrails = None
        self.tool_output_guardrails = None

    async def list_tools(self, *args, **kwargs):
        return list(self._tools)

    def _get_failure_error_function(self, failure_error_function):
        return failure_error_function

    def _get_needs_approval_for_tool(self, tool, agent):
        return False

    async def cleanup(self):
        return None


def _mcp_tool(name: str, properties: dict | None = None) -> MCPTool:
    return MCPTool(
        name=name,
        description=f"{name} tool",
        inputSchema={"type": "object", "properties": properties or {}},
    )


def _builtin(name: str) -> FunctionTool:
    async def invoke(_ctx, _args):
        return name

    return FunctionTool(
        name=name,
        description=f"{name} builtin",
        params_json_schema={"type": "object", "properties": {}},
        on_invoke_tool=invoke,
    )


def _tools_prefix(monkeypatch, servers, builtins):
    monkeypatch.delenv("KODER_SIMPLE", raising=False)
    monkeypatch.setattr(
        agent_module,
        "get_model_client_snapshot",
        lambda _override=None: {
            "model_name": "gpt-4o",
            "native_openai": True,
            "litellm_kwargs": {},
        },
    )

    async def load():
        return list(servers)

    monkeypatch.setattr(agent_module, "load_mcp_servers", load)
    agent = asyncio.run(create_dev_agent(builtins))
    tools_json = _sent_tools_json(agent.model, agent.tools, agent.model_settings)
    assert tools_json is not None
    digest = fingerprint_request(tools=json.loads(tools_json)).tools_digest
    return [tool.name for tool in agent.tools], tools_json, digest


def test_c06_permuted_mcp_discovery_sends_identical_tools(monkeypatch):
    listed = [
        _mcp_tool("zeta", {"q": {"type": "string"}}),
        _mcp_tool("alpha"),
        _mcp_tool("mid", {"n": {"type": "integer"}}),
    ]
    builtins = [_builtin("write_file"), _builtin("read_file")]

    names, first_json, first_digest = _tools_prefix(
        monkeypatch, [_FakeMCPServer("srv", listed)], builtins
    )
    _, second_json, second_digest = _tools_prefix(
        monkeypatch, [_FakeMCPServer("srv", [listed[2], listed[0], listed[1]])], builtins
    )

    assert second_json == first_json
    assert second_digest == first_digest
    # Built-ins keep their fixed order; MCP tools follow, ordered by public name.
    assert names == [
        "write_file",
        "read_file",
        "mcp__srv__alpha",
        "mcp__srv__mid",
        "mcp__srv__zeta",
    ]

    changed = [_mcp_tool("zeta", {"q": {"type": "integer"}}), listed[1], listed[2]]
    _, changed_json, changed_digest = _tools_prefix(
        monkeypatch, [_FakeMCPServer("srv", changed)], builtins
    )
    assert changed_json != first_json
    assert changed_digest != first_digest

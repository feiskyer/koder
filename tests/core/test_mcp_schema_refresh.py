"""A retained Agent sends the current MCP schema after workspace refresh."""

from __future__ import annotations

import json
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from agents import RunConfig, Runner, SQLiteSession, function_tool
from agents.testing import ScriptedModel, assistant_message, function_call
from mcp.types import Tool as MCPTool

from koder_agent.agentic.agent import create_dev_agent
from koder_agent.core.queued_input import QueuedInputManager
from koder_agent.core.scheduler import AgentScheduler
from koder_agent.core.session import EnhancedSQLiteSession
from koder_agent.mcp import MCPServerSet
from koder_agent.tools.skill import Skill
from koder_agent.tools.skill_context import skill_invocation_scope
from koder_agent.tools.tool_search import _set_deferred_tools, deferred_tool_scope, tool_search
from tests.core.test_scheduler_mcp_steer import _FakeMCPServer


class ChangingServer(_FakeMCPServer):
    version = 1
    broken = False

    async def list_tools(self, *args, **kwargs):
        if self.broken:
            raise RuntimeError("schema unavailable")
        return [
            MCPTool(
                name=name,
                description=f"version {self.version}",
                inputSchema={
                    "type": "object",
                    "properties": {f"v{self.version}": {"type": "string"}},
                    "required": [f"v{self.version}"],
                },
            )
            for name in ("lookup", f"only_v{self.version}")
        ]

    async def cleanup(self):
        pass


@pytest.fixture
def model_snapshot(monkeypatch):
    monkeypatch.setattr(
        "koder_agent.agentic.agent.get_model_client_snapshot",
        lambda _: {
            "model_name": "litellm/openai/test",
            "native_openai": False,
            "litellm_kwargs": {"model": "openai/test", "api_key": "fixture", "base_url": None},
        },
    )


def scheduler_for(agent, history):
    scheduler = AgentScheduler.__new__(AgentScheduler)
    scheduler.dev_agent = agent
    scheduler.composition = None
    scheduler.session = history
    scheduler.queued_input = QueuedInputManager()
    scheduler._mcp_servers = agent._koder_mcp_servers
    scheduler._bind_queued_input_to_agent_tools(agent)
    return scheduler


def workspace_for(owner):
    sandbox = SimpleNamespace(
        control=SimpleNamespace(capture=Mock(return_value=1), recheck=Mock(), revoke_access=Mock()),
        mcp_ready=AsyncMock(),
    )
    owner.bind_sandbox(sandbox)
    return sandbox


@pytest.mark.asyncio
async def test_same_agent_runner_schema_search_and_invocation_refresh(model_snapshot, tmp_path):
    server = ChangingServer()
    owner = MCPServerSet(
        [server],
        reconnection_managers={
            "fixture": SimpleNamespace(reconnect_if_needed=AsyncMock(return_value=True))
        },
    )
    workspace = workspace_for(owner)
    artifact = tmp_path / "unchanged"
    artifact.write_text("keep workspace content")
    history = SQLiteSession("same-session")

    @function_tool
    def builtin() -> str:
        return "builtin"

    with deferred_tool_scope():
        agent = await create_dev_agent([builtin], _mcp_servers=owner)
        model = ScriptedModel(
            [
                [assistant_message("v1 observed")],
                [function_call("mcp__fixture__lookup", {"v2": "current"}, call_id="current")],
                [assistant_message("v2 called")],
                [function_call("mcp__fixture__lookup", {"v2": "blocked"}, call_id="blocked")],
                [assistant_message("restriction observed")],
            ]
        )
        agent.model = model
        scheduler = scheduler_for(agent, history)
        builtin_before = agent.tools[0]
        try:
            await Runner.run(
                agent, "first", session=history, run_config=RunConfig(tracing_disabled=True)
            )
            assert (
                "v1"
                in next(
                    t for t in model.last_call.tools if t.name.endswith("__lookup")
                ).params_json_schema["properties"]
            )
            original_history = await history.get_items()
            server.version = 2
            await owner.reinitialize(workspace)
            scheduler.queued_input.enqueue("steer survives schema refresh")

            assert await scheduler.refresh_mcp_tools()
            assert scheduler.dev_agent is agent
            assert agent.tools[0] is builtin_before
            assert await history.get_items() == original_history
            assert artifact.read_text() == "keep workspace content"
            assert json.loads(tool_search("select:mcp__fixture__only_v1,mcp__fixture__only_v2"))[
                "matches"
            ] == ["mcp__fixture__only_v2"]
            assert (
                await Runner.run(
                    agent, "second", session=history, run_config=RunConfig(tracing_disabled=True)
                )
            ).final_output == "v2 called"
            schemas = {tool.name: tool.params_json_schema for tool in model.last_call.tools}
            assert "mcp__fixture__only_v1" not in schemas
            assert schemas["mcp__fixture__lookup"]["required"] == ["v2"]
            assert server.calls == [("lookup", {"v2": "current"})]
            assert "steer survives schema refresh" in str(model.last_call.input)
            assert not await scheduler.refresh_mcp_tools()
            with skill_invocation_scope(
                Skill(
                    name="builtin-only",
                    description="fixture",
                    content="only builtin",
                    allowed_tools=["builtin"],
                )
            ):
                await Runner.run(
                    agent,
                    "restricted third turn",
                    session=history,
                    run_config=RunConfig(tracing_disabled=True),
                )
            assert server.calls == [("lookup", {"v2": "current"})]
            assert "not permitted" in str(model.last_call.input)
        finally:
            await owner.aclose()
            history.close()


@pytest.mark.asyncio
async def test_reinitialize_publishes_revision_only_after_all_servers_ready():
    first, second = ChangingServer("first"), ChangingServer("second")
    owner = MCPServerSet(
        [first, second],
        reconnection_managers={
            name: SimpleNamespace(reconnect_if_needed=AsyncMock(return_value=True))
            for name in ("first", "second")
        },
    )
    workspace = workspace_for(owner)
    workspace.mcp_ready.side_effect = [None, RuntimeError("second not ready")]
    try:
        with pytest.raises(RuntimeError, match="second not ready"):
            await owner.reinitialize(workspace)
        assert owner.schema_revision == 0
        workspace.control.revoke_access.assert_called_once_with("mcp_reinitialization_failed")
        workspace.mcp_ready.side_effect = None
        await owner.reinitialize(workspace)
        assert owner.schema_revision == 1
    finally:
        await owner.aclose()


@pytest.mark.asyncio
async def test_refresh_failure_keeps_entire_previous_registry(model_snapshot):
    server = ChangingServer()
    owner = MCPServerSet([server])
    with deferred_tool_scope():
        agent = await create_dev_agent([], _mcp_servers=owner)
        scheduler = scheduler_for(agent, SimpleNamespace(session_id="failed-refresh"))
        previous = list(agent.tools)
        owner.schema_revision += 1
        server.broken = True
        try:
            with pytest.raises(RuntimeError, match="schema unavailable"):
                await scheduler.refresh_mcp_tools()
            assert agent.tools == previous
            assert json.loads(tool_search("select:mcp__fixture__only_v1"))["matches"] == [
                "mcp__fixture__only_v1"
            ]
        finally:
            await owner.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("search_enabled", [True, False])
async def test_refresh_reapplies_full_filter_and_respects_tool_search(
    model_snapshot, monkeypatch, search_enabled
):
    monkeypatch.setenv("KODER_ENABLE_TOOL_SEARCH", str(search_enabled).lower())
    server = ChangingServer()
    owner = MCPServerSet([server])
    seen = []

    @function_tool
    def builtin() -> str:
        return "builtin"

    @function_tool
    def native_edge() -> str:
        return "native edge"

    def filter_tools(tools):
        seen.append([tool.name for tool in tools])
        return [tool for tool in tools if tool.name in {"builtin", "mcp__fixture__lookup"}]

    with deferred_tool_scope():
        agent = await create_dev_agent([builtin], _mcp_servers=owner, tool_filter=filter_tools)
        agent.tools.append(native_edge)
        scheduler = scheduler_for(agent, SimpleNamespace(session_id="filtered-refresh"))
        server.version = 2
        owner.schema_revision += 1
        try:
            assert await scheduler.refresh_mcp_tools()
            assert seen[-1] == [
                "builtin",
                "native_edge",
                "mcp__fixture__lookup",
                "mcp__fixture__only_v2",
            ]
            assert agent.tools == [builtin, native_edge, agent.tools[-1]]
            assert agent.tools[-1].name == "mcp__fixture__lookup"
            matches = json.loads(tool_search("select:mcp__fixture__lookup"))["matches"]
            assert matches == (["mcp__fixture__lookup"] if search_enabled else [])
        finally:
            await owner.aclose()


@pytest.mark.asyncio
async def test_refresh_retains_native_handoff_and_as_tool_targets(model_snapshot, tmp_path):
    from koder_agent.harness.sandbox.composition import (
        NativeAgentGraph,
        NativeAgentNode,
        NativeAgentSpec,
    )

    history = EnhancedSQLiteSession("native-refresh", db_path=":memory:")
    models, owners, servers, workspaces, entered = {}, {}, {}, {}, []
    steps = {
        "intake": [
            [assistant_message("before refresh")],
            [function_call("ask_worker", {"input": "v2 task"}, call_id="worker")],
            [function_call("transfer_to_reviewer", {}, call_id="review")],
        ],
        "worker": [
            [function_call("mcp__fixture__lookup", {"v2": "worker"}, call_id="worker-v2")],
            [assistant_message("worker done")],
        ],
        "reviewer": [
            [function_call("mcp__fixture__lookup", {"v2": "reviewer"}, call_id="reviewer-v2")],
            [assistant_message("review done")],
        ],
    }

    async def factory(profile, key, _history):
        server = ChangingServer()
        owner = MCPServerSet(
            [server],
            reconnection_managers={
                "fixture": SimpleNamespace(reconnect_if_needed=AsyncMock(return_value=True))
            },
        )
        servers[key], owners[key], workspaces[key] = server, owner, workspace_for(owner)
        with deferred_tool_scope():
            agent = await create_dev_agent(
                [],
                _mcp_servers=owner,
                tool_filter=lambda tools: [t for t in tools if t.name.startswith("mcp__")],
            )
        model = models[key] = ScriptedModel(steps[profile])
        agent.model = model

        @contextmanager
        def scope():
            entered.append(key)
            with deferred_tool_scope():
                _set_deferred_tools(agent.tools)
                yield

        return NativeAgentNode(agent, scope=scope, close=owner.aclose)

    with deferred_tool_scope():
        graph = await NativeAgentGraph.create(
            root="intake",
            specs={
                "intake": NativeAgentSpec(
                    handoffs=("reviewer",), agent_tools={"ask_worker": "worker"}
                ),
                "worker": NativeAgentSpec(),
                "reviewer": NativeAgentSpec(),
            },
            history=history,
            data_root=tmp_path,
            factory=factory,
            configuration_digest="fixture",
        )
        scheduler = scheduler_for(graph.active_agent, history)
        for group in graph.groups.values():
            group.config.tracing_disabled = True
        scheduler.composition = graph
        before = {
            key: (
                node.agent,
                list(node.agent.handoffs),
                [t for t in node.agent.tools if not t.name.startswith("mcp__")],
            )
            for key, node in graph.nodes.items()
        }
        try:
            assert (await graph.run("first")).final_output == "before refresh"
            for key, owner in owners.items():
                servers[key].version = 2
                await owner.reinitialize(workspaces[key])
            assert await scheduler.refresh_mcp_tools()
            for key, node in graph.nodes.items():
                original, handoffs, edges = before[key]
                assert node.agent is original
                assert node.agent.handoffs == handoffs
                assert all(any(t is edge for t in node.agent.tools) for edge in edges)
                assert all("only_v1" not in t.name for t in node.agent.tools)
            assert (await graph.run("second")).final_output == "review done"
            assert servers["root/intake/ask_worker/worker"].calls == [("lookup", {"v2": "worker"})]
            assert servers["root/reviewer"].calls == [("lookup", {"v2": "reviewer"})]
            assert "root/intake/ask_worker/worker" in entered and "root/reviewer" in entered
        finally:
            await graph.aclose()
            history.close()

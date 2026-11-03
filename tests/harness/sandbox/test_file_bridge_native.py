"""Native leaf operator calls using real host stdio MCP and Unix SDK files.

The explicit WorkspaceControl adapter tests native ownership, not OS isolation.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import uuid
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest
from agents import RunHooks

from koder_agent.agentic.agent import _build_prefixed_mcp_tools
from koder_agent.harness.agents.runtime_context import (
    agent_session_scope,
    get_runtime_agent_session,
)
from koder_agent.harness.commands.interactive import HarnessInteractiveCommandHandler
from koder_agent.harness.commands.sandbox_control import bridge_command
from koder_agent.harness.sandbox.audit import EventLog
from koder_agent.harness.sandbox.composition import NativeAgentSpec
from koder_agent.harness.sandbox.config import SandboxConfigV1
from koder_agent.harness.sandbox.control import (
    ExecutionPlan,
    StopResult,
    WorkspaceControl,
    WorkspaceIdentity,
    current_workspace_owner,
    workspace_authority_scope,
)
from koder_agent.harness.sandbox.profile import write_json
from koder_agent.mcp import MCPServerSet
from koder_agent.mcp.reconnection import ReconnectionConfig
from koder_agent.mcp.server_config import MCPServerConfig, MCPServerType
from koder_agent.mcp.server_factory import MCPServerFactory
from koder_agent.tools.permission_context import get_tool_permission_context
from tests.harness.sandbox.test_composition import build_graph, manifest
from tests.harness.sandbox.test_sdk_binding import binding as binding

PEER = Path(__file__).resolve().parents[2] / "fixtures/mcp_file_bridge_server.py"
CSV = b"name,value\nalpha,1\n"
LEAF = "root/intake/ask_worker/worker/ask_leaf/leaf"
SIBLING = "root/intake/ask_worker/worker/ask_sibling/leaf"


@pytest.mark.asyncio
async def test_nested_native_leaf_bridge_owns_history_scope_and_returned_bytes(
    binding, monkeypatch, tmp_path
):
    specs = {
        "intake": NativeAgentSpec(agent_tools={"ask_worker": "worker"}),
        "worker": NativeAgentSpec(agent_tools={"ask_leaf": "leaf", "ask_sibling": "leaf"}),
        "leaf": NativeAgentSpec(),
    }
    graph, _ = await build_graph(
        binding, specs, {}, {"leaf": manifest("data.csv", CSV.decode())}, directory="native-bridge"
    )
    node, sibling = graph.nodes[LEAF], graph.nodes[SIBLING]
    runtime = node.sandbox
    servers = MCPServerSet()
    audit = EventLog(tmp_path / "native-bridge-audit.sqlite")
    owners = []
    bridge = None
    trace = tmp_path / "native-bridge-mcp.jsonl"
    observations, hook_events = [], []

    @contextmanager
    def scope():
        with agent_session_scope(runtime.history), workspace_authority_scope(runtime):
            yield

    class Hooks(RunHooks):
        async def on_tool_start(self, context, agent, tool):
            hook_events.append(
                ("start", get_runtime_agent_session(), current_workspace_owner(), agent, tool.name)
            )

        async def on_tool_end(self, context, agent, tool, result):
            hook_events.append(
                ("end", get_runtime_agent_session(), current_workspace_owner(), agent, tool.name)
            )

    async def done():
        pass

    async def stop():
        return StopResult("confirmed-deleted", "fixture-control-only")

    async def attach_control(selected, key):
        async def persist_control(record):
            write_json(selected.data_root / "fixture-control.json", record)

        owner = WorkspaceControl(
            WorkspaceIdentity("native-bridge", selected.history.session_id, key, uuid.uuid4().hex),
            ExecutionPlan("unix-local", "native-bridge-policy", SandboxConfigV1(), "HostToolsOnly"),
            audit=audit,
            persist=persist_control,
            terminate=stop,
        )
        owners.append(owner)
        await owner.begin_start()
        await owner.enter_setup()
        await owner.seal_setup(cleanup_processes=done, apply_run_policy=done)
        monkeypatch.setattr(selected, "control", owner)
        monkeypatch.setattr(selected, "execution_plan", owner.plan)
        monkeypatch.setattr(selected, "backend_control", SimpleNamespace(aclose=done))
        return owner

    try:
        await runtime.prepare()
        await sibling.sandbox.prepare()
        assert runtime.history is not binding.history
        assert runtime.history.session is graph.groups[LEAF.rsplit("/", 1)[0]].history
        assert runtime.history.session is not sibling.sandbox.history.session
        assert runtime.data_root != sibling.sandbox.data_root
        owner = await attach_control(runtime, LEAF)
        sibling_owner = await attach_control(sibling.sandbox, SIBLING)
        assert sibling_owner.identity.session_id == sibling.sandbox.history.session_id
        assert sibling_owner.identity.session_id != owner.identity.session_id
        node.scope = scope
        node.hooks = Hooks()
        bridge = runtime.file_bridge()
        copy_root = await bridge.initialize()
        config = MCPServerConfig(
            name="nativefiles",
            transport_type=MCPServerType.STDIO,
            command=sys.executable,
            args=[str(PEER), "--root", "@koder:bridge-root", "--trace", str(trace)],
            execution={"location": "host", "file_adapters": ["filesystem.write_file.utf8"]},
        )
        monkeypatch.setattr(runtime, "_mcp_configurations", (config,))
        monkeypatch.setattr(runtime, "_mcp_server_names", frozenset({config.name}))
        monkeypatch.setattr(
            runtime,
            "_mcp_configs",
            (hashlib.sha256(config.model_dump_json().encode()).hexdigest(),),
        )
        materialize = runtime.materialize_mcp_result

        async def observe_materialize(*args, **kwargs):
            observations.append(
                (get_runtime_agent_session(), current_workspace_owner(), kwargs["call_id"])
            )
            return await materialize(*args, **kwargs)

        monkeypatch.setattr(runtime, "materialize_mcp_result", observe_materialize)
        server, manager = await MCPServerFactory.create_and_connect_with_retry(
            config, sandbox=runtime, reconnection_config=ReconnectionConfig(max_attempts=1)
        )
        servers.adopt_server(server, server_name=config.name, reconnection_manager=manager)
        servers.bind_sandbox(runtime)
        tools = await _build_prefixed_mcp_tools(servers, [], strict=True)
        graph.scope_mcp_tools(node, tools)
        node.agent.tools.extend(tools)
        node.agent._koder_mcp_bindings = {tool.name: tool._koder_mcp_binding for tool in tools}

        for key, group in graph.groups.items():
            await group.history.add_items([{"role": "user", "content": "history for " + key}])
            group.constraints = {"denied_tools": {"held_tool": "existing SDK state"}}
        held_hooks = graph.runner_hooks(Hooks())
        held_hooks.calls = [("held_tool", "held_call")]
        before = {
            key: (
                group.hooks,
                group.constraints,
                deepcopy(group.constraints),
                group.pending_call,
                await group.history.get_items(),
            )
            for key, group in graph.groups.items()
        }
        pending, turn = graph.pending_run, graph._turn
        session = await runtime.workspace.start()
        await session.write(Path("repo/data.csv"), io.BytesIO(CSV))
        (binding.origin / "data.csv").write_bytes(CSV)
        handler = HarnessInteractiveCommandHandler.__new__(HarnessInteractiveCommandHandler)
        handler.interactive_prompt = SimpleNamespace()
        scheduler = SimpleNamespace(
            sandbox=None,
            composition=graph,
            dev_agent=graph.nodes["root/intake"].agent,
            hooks=None,
            permission_service=binding.permissions,
            approver=get_tool_permission_context().approver,
        )
        response = await handler._execute_sandbox(
            scheduler,
            [
                "node",
                LEAF,
                "bridge",
                "call",
                "mcp__nativefiles__write_file",
                "filesystem.write_file.utf8",
                json.dumps({"file": {"path": "data.csv"}}),
                "{}",
            ],
        )
        assert "call: success; return_transfer: complete; copy_cleanup: complete" in response
        (record,) = runtime.files.content.bridge_calls
        assert record["identity"] == asdict(owner.identity)
        assert record["identity"]["session_id"] == runtime.history.session_id
        assert record["identity"]["node_id"] == LEAF
        (artifact,) = runtime.files.content.artifacts
        assert artifact["id"] in record["returned_artifacts"]
        assert await session.read_bounded(Path(artifact["path"]), max_bytes=100) == CSV
        assert artifact["sha256"] == hashlib.sha256(CSV).hexdigest()
        assert sibling.sandbox.files.content.artifacts == []
        assert sibling.sandbox.files.content.bridge_calls == []
        assert await sibling.sandbox.files._read_bytes(artifact["path"]) is None
        assert (binding.origin / "data.csv").read_bytes() == CSV
        assert not (binding.origin / artifact["path"]).exists()
        assert observations == [(runtime.history, runtime, record["id"])]
        assert hook_events == [
            (event, runtime.history, runtime, node.agent, "mcp__nativefiles__write_file")
            for event in ("start", "end")
        ]
        assert get_runtime_agent_session() is None
        assert current_workspace_owner() is None
        for key, (hooks, constraints, values, pending_call, history) in before.items():
            group = graph.groups[key]
            assert group.hooks is hooks and group.constraints is constraints
            assert group.constraints == values and group.pending_call == pending_call
            assert await group.history.get_items() == history
        assert held_hooks.calls == [("held_tool", "held_call")]
        assert graph.pending_run is pending and graph._turn == turn
        events = [json.loads(line) for line in trace.read_text().splitlines()]
        (call,) = [event for event in events if event["event"] == "call"]
        assert call["tool"] == "write_file"
        assert call["arguments"]["content"] == CSV.decode()
        assert Path(call["arguments"]["path"]).is_relative_to(copy_root)
        assert not list(copy_root.iterdir())

        sibling_budget = sibling.sandbox.prepared.input_budget.summary()
        sibling_history = await sibling.sandbox.history.get_items()
        sibling_content = deepcopy(sibling.sandbox.files.content.state())
        with (
            agent_session_scope(sibling.sandbox.history),
            workspace_authority_scope(sibling.sandbox),
        ):
            rejected = await bridge_command(
                sibling.sandbox, ["receive", record["id"]], agent=sibling.agent
            )
        assert "MCP file bridge not started:" in rejected
        assert "unknown MCP bridge call" in rejected
        assert sibling.sandbox.prepared.input_budget.summary() == sibling_budget
        assert await sibling.sandbox.history.get_items() == sibling_history
        assert sibling.sandbox.files.content.state() == sibling_content
        assert await sibling.sandbox.files._read_bytes(artifact["path"]) is None
        assert [json.loads(line) for line in trace.read_text().splitlines()] == events
    finally:
        await servers.aclose()
        if bridge is not None:
            await bridge.aclose()
            assert not list(bridge.copy_root.iterdir())
        for owner in owners:
            await owner.emergency_stop()
            await owner.aclose()
        await graph.aclose()
        await audit.aclose()
        if trace.exists():
            for event in map(json.loads, trace.read_text().splitlines()):
                if event["event"] == "start":
                    with pytest.raises(ProcessLookupError):
                        os.kill(event["pid"], 0)

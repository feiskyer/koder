"""Explicit bridge CLI calls through real host stdio MCP and Unix SDK files."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import shlex
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from agents import Agent

from koder_agent.agentic.agent import _build_prefixed_mcp_tools
from koder_agent.agentic.approval_hooks import ApprovalHooks
from koder_agent.agentic.hook_guardrail import hook_pretool_input_guardrail
from koder_agent.agentic.plan_guardrail import plan_mode_restriction_guardrail
from koder_agent.agentic.skill_guardrail import skill_restriction_guardrail
from koder_agent.harness.commands.sandbox_control import bridge_command
from koder_agent.harness.hooks.project_approval import approve_project_hooks
from koder_agent.harness.permissions.modes import PermissionMode
from koder_agent.mcp import MCPServerSet, file_adapters
from koder_agent.mcp.file_adapters import FileAdapter, InputField, OutputField
from koder_agent.mcp.reconnection import ReconnectionConfig
from koder_agent.mcp.server_config import MCPServerConfig, MCPServerType
from koder_agent.mcp.server_factory import MCPServerFactory
from koder_agent.tools.permission_context import (
    get_tool_permission_context,
    reset_tool_permission_context,
    set_tool_permission_context,
)
from tests.harness.sandbox.test_input_refresh import refresh as refresh
from tests.harness.sandbox.test_sdk_binding import binding as binding

PEER = Path(__file__).resolve().parents[1] / "fixtures/mcp_file_bridge_server.py"
CSV = b"name,value\nalpha,1\n"
BINARY = b"\x00\xff\x80binary\r\n"
BINARY_ADAPTER = FileAdapter(
    "fixture.echo_base64",
    "echo_base64",
    (InputField("file", ("data",), "base64"),),
    (
        OutputField(
            "result", result_field=("blob",), encoding="base64", mime="application/octet-stream"
        ),
    ),
)


def json_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


@pytest_asyncio.fixture
async def connected_bridge(refresh, monkeypatch, tmp_path, request):
    env = refresh
    runtime = env.binding.runtime
    trace = tmp_path / "mcp-file-bridge.jsonl"
    hook_trace = tmp_path / "target-hooks.jsonl"
    state = {"receive": True}
    approvals, materializations = [], []
    mode = getattr(request, "param", "normal")
    with monkeypatch.context() as patch:
        patch.setattr(
            file_adapters,
            "FILE_ADAPTERS",
            file_adapters.FileAdapterRegistry(file_adapters.FILESYSTEM_ADAPTERS),
        )
        file_adapters.register_file_adapter(BINARY_ADAPTER)
        if mode == "timeout":
            patch.setenv("MCP_TIMEOUT", "1000")
        patch.setattr(runtime, "control", env.owner)
        patch.setattr(runtime, "execution_plan", env.owner.plan)
        patch.setattr(runtime, "backend_control", SimpleNamespace())
        bridge = runtime.file_bridge()
        copy_root = await bridge.initialize()
        config = MCPServerConfig(
            name="files",
            transport_type=MCPServerType.STDIO,
            command=sys.executable,
            args=[str(PEER), "--root", "@koder:bridge-root", "--trace", str(trace), "--mode", mode],
            execution={
                "location": "host",
                "file_adapters": [
                    "filesystem.write_file.utf8",
                    "filesystem.edit_file",
                    "filesystem.move_file",
                    BINARY_ADAPTER.id,
                ],
            },
        )
        patch.setattr(runtime, "_mcp_configurations", (config,))
        patch.setattr(runtime, "_mcp_server_names", frozenset({config.name}))
        patch.setattr(
            runtime,
            "_mcp_configs",
            (hashlib.sha256(config.model_dump_json().encode()).hexdigest(),),
        )
        hook_command = shlex.join(
            [
                sys.executable,
                "-c",
                "import json,sys; from pathlib import Path; value=json.load(sys.stdin)\n"
                "with Path(sys.argv[1]).open('a') as output: output.write(json.dumps(value)+'\\n')",
                str(hook_trace),
            ]
        )
        settings = env.binding.origin / ".koder/settings.json"
        settings.write_text(
            json.dumps(
                {
                    "hooks": {
                        event: [
                            {
                                "matcher": "mcp__files__.*",
                                "hooks": [{"type": "command", "command": hook_command}],
                            }
                        ]
                        for event in ("PreToolUse", "PostToolUse")
                    }
                }
            )
        )
        approve_project_hooks(env.binding.origin)
        materialize = runtime.materialize_mcp_result

        async def observe_materialize(*args, **kwargs):
            materializations.append(kwargs["call_id"])
            return await materialize(*args, **kwargs)

        patch.setattr(runtime, "materialize_mcp_result", observe_materialize)
        servers = MCPServerSet()
        try:
            server, manager = await MCPServerFactory.create_and_connect_with_retry(
                config, sandbox=runtime, reconnection_config=ReconnectionConfig(max_attempts=1)
            )
            servers.adopt_server(server, server_name=config.name, reconnection_manager=manager)
            servers.bind_sandbox(runtime)
            tools = await _build_prefixed_mcp_tools(
                servers,
                [
                    plan_mode_restriction_guardrail,
                    skill_restriction_guardrail,
                    hook_pretool_input_guardrail,
                ],
                strict=True,
            )
            agent = Agent(name="file-bridge-fixture", tools=tools)
            agent._koder_mcp_bindings = {tool.name: tool._koder_mcp_binding for tool in tools}
            env.binding.permissions.mode = PermissionMode.DEFAULT
            display = SimpleNamespace(on_tool_start=AsyncMock(), on_tool_end=AsyncMock())
            journal = env.binding.history.record_tool_call_started
            hooks = ApprovalHooks(display, env.binding.permissions, journal)

            async def approve(tool, arguments, decision):
                approvals.append((tool, arguments))
                return state["receive"] if tool == "mcp_artifact_transfer" else True

            session = await runtime.workspace.start()
            (env.binding.origin / "data.csv").write_bytes(CSV)
            await session.write(Path("repo/data.csv"), io.BytesIO(CSV))
            token = set_tool_permission_context(env.binding.permissions, approver=approve)
            try:
                yield SimpleNamespace(
                    runtime=runtime,
                    agent=agent,
                    server=server,
                    servers=servers,
                    session=session,
                    trace=trace,
                    copy_root=copy_root,
                    env=env,
                    hook_trace=hook_trace,
                    hooks=hooks,
                    journal=journal,
                    display=display,
                    state=state,
                    approvals=approvals,
                    materializations=materializations,
                )
            finally:
                reset_tool_permission_context(token)
        finally:
            await servers.aclose()
            await bridge.aclose()
            assert not list(copy_root.iterdir())
            if trace.exists():
                events = [json.loads(line) for line in trace.read_text().splitlines()]
                for event in events:
                    if event["event"] == "start":
                        with pytest.raises(ProcessLookupError):
                            os.kill(event["pid"], 0)


async def call(env, tool, adapter, source, arguments=None):
    return await bridge_command(
        env.runtime,
        [
            "call",
            "mcp__files__" + tool,
            adapter,
            json.dumps({"file": source}),
            json.dumps(arguments or {}),
        ],
        agent=env.agent,
        hooks=env.hooks,
    )


async def returned(env, record):
    artifacts = [
        item
        for item in env.runtime.files.content.artifacts
        if item["id"].startswith(record["id"] + ":")
    ]
    assert len(artifacts) == 1
    artifact = artifacts[0]
    data = await env.session.read_bounded(Path(artifact["path"]), max_bytes=artifact["size"] + 1)
    return artifact, data


@pytest.mark.asyncio
async def test_csv_utf8_send_then_edit_real_private_copy_keeps_host_original(connected_bridge):
    env = connected_bridge
    response = await call(env, "write_file", "filesystem.write_file.utf8", {"path": "data.csv"})
    assert "call: success; return_transfer: complete; copy_cleanup: complete" in response
    first = env.runtime.files.content.bridge_calls[-1]
    artifact, data = await returned(env, first)
    assert data == CSV
    response = await call(
        env,
        "edit_file",
        "filesystem.edit_file",
        {"path": str(Path(env.session.state.manifest.root) / artifact["path"])},
        {"edits": [{"oldText": "alpha,1", "newText": "alpha,2"}], "dryRun": False},
    )
    assert "call: success; return_transfer: complete; copy_cleanup: complete" in response
    second = env.runtime.files.content.bridge_calls[-1]
    _, edited = await returned(env, second)
    assert edited == CSV.replace(b"alpha,1", b"alpha,2")
    assert (env.env.binding.origin / "data.csv").read_bytes() == CSV
    assert await env.session.read_bounded(Path("repo/data.csv"), max_bytes=100) == CSV
    events = [json.loads(line) for line in env.trace.read_text().splitlines()]
    calls = [event for event in events if event["event"] == "call"]
    assert [event["tool"] for event in calls] == ["write_file", "edit_file"]
    assert calls[0]["arguments"]["content"] == CSV.decode()
    assert all(Path(event["arguments"]["path"]).is_relative_to(env.copy_root) for event in calls)
    assert not list(env.copy_root.iterdir())
    hooks = json_lines(env.hook_trace)
    assert [(item["event"], item["tool_name"]) for item in hooks] == [
        (event, "mcp__files__" + tool)
        for tool in ("write_file", "edit_file")
        for event in ("PreToolUse", "PostToolUse")
    ]
    assert [item["tool_input"] for item in hooks] == [calls[0]["arguments"]] * 2 + [
        calls[1]["arguments"]
    ] * 2
    assert env.display.on_tool_start.await_count == env.display.on_tool_end.await_count == 2
    assert env.hooks._tool_call_journal is env.journal
    assert await env.env.binding.history.recover_interrupted_tool_calls() == []
    assert env.materializations == [first["id"], second["id"]]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "adapter,tool", [("filesystem.move_file", "move_file"), (BINARY_ADAPTER.id, "echo_base64")]
)
async def test_binary_path_and_base64_roundtrip_use_the_registered_contract(
    connected_bridge, adapter, tool
):
    env = connected_bridge
    (env.env.binding.origin / "binary.bin").write_bytes(BINARY)
    await env.session.write(Path("repo/binary.bin"), io.BytesIO(BINARY))
    response = await call(env, tool, adapter, {"path": "binary.bin"})
    assert "call: success; return_transfer: complete; copy_cleanup: complete" in response
    record = env.runtime.files.content.bridge_calls[-1]
    artifact, data = await returned(env, record)
    assert data == BINARY and artifact["sha256"] == hashlib.sha256(BINARY).hexdigest()
    assert (env.env.binding.origin / "binary.bin").read_bytes() == BINARY
    assert await env.session.read_bounded(Path("repo/binary.bin"), max_bytes=100) == BINARY
    assert len([event for event in json_lines(env.trace) if event["event"] == "call"]) == 1
    assert env.materializations == [record["id"]]


@pytest.mark.asyncio
async def test_receive_retries_only_the_frozen_return_without_another_rpc(connected_bridge):
    env = connected_bridge
    env.state["receive"] = False
    response = await call(env, "write_file", "filesystem.write_file.utf8", {"path": "data.csv"})
    assert "call: success; return_transfer: blocked; copy_cleanup: complete" in response
    record = env.runtime.files.content.bridge_calls[-1]
    assert not env.runtime.files.content.artifacts and not list(env.copy_root.iterdir())
    await env.session.write(Path("repo/data.csv"), io.BytesIO(b"later workspace edit"))
    env.state["receive"] = True
    response = await bridge_command(env.runtime, ["receive", record["id"]], agent=env.agent)
    assert "return_transfer: complete" in response
    _, data = await returned(env, record)
    assert data == CSV
    charged = env.runtime.prepared.input_budget.summary()
    await bridge_command(env.runtime, ["receive", record["id"]], agent=env.agent)
    assert env.runtime.prepared.input_budget.summary() == charged
    assert len([event for event in json_lines(env.trace) if event["event"] == "call"]) == 1
    assert env.materializations == [record["id"], record["id"]]


@pytest.mark.asyncio
@pytest.mark.parametrize("connected_bridge", ["disconnect", "timeout"], indirect=True)
async def test_rpc_effect_then_lost_reply_is_unknown_and_never_replayed(connected_bridge):
    env = connected_bridge
    response = await call(env, "write_file", "filesystem.write_file.utf8", {"path": "data.csv"})
    record = env.runtime.files.content.bridge_calls[-1]
    assert record["call_outcome"] == record["return_transfer_outcome"] == "unknown"
    assert record["id"] in response and "Do not repeat" in response
    assert record["cleanup_outcome"] == "complete" and not list(env.copy_root.iterdir())
    trace = json_lines(env.trace)
    effects = [event for event in trace if event["event"] == "effect"]
    assert len(effects) == 1 and effects[0]["sha256"] == hashlib.sha256(CSV).hexdigest()
    response = await bridge_command(env.runtime, ["receive", record["id"]], agent=env.agent)
    assert "call: unknown; return_transfer: unknown" in response
    assert "MCP file bridge failed:" in response
    assert len([event for event in json_lines(env.trace) if event["event"] == "call"]) == 1
    assert not env.materializations


@pytest.mark.asyncio
async def test_current_target_denial_prevents_rpc_and_target_hooks(connected_bridge):
    env = connected_bridge
    context = get_tool_permission_context()
    token = set_tool_permission_context(
        context.permission_service,
        approver=context.approver,
        denied_tools={"mcp__files__write_file": "current target denial"},
    )
    try:
        response = await call(env, "write_file", "filesystem.write_file.utf8", {"path": "data.csv"})
    finally:
        reset_tool_permission_context(token)
    assert "current target denial" in response
    assert env.runtime.files.content.bridge_calls[-1]["call_outcome"] == "not_started"
    assert not [event for event in json_lines(env.trace) if event["event"] == "call"]
    assert not json_lines(env.hook_trace)


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["deny", "plan", "skill"])
async def test_target_restriction_added_during_send_approval_prevents_exposure(
    connected_bridge, change
):
    from koder_agent.harness.plan.mode import PlanModeService
    from koder_agent.tools.plan_mode import plan_service_scope
    from koder_agent.tools.skill_context import skill_invocation_scope

    env = connected_bridge
    context = get_tool_permission_context()
    permissions = context.permission_service
    plan = PlanModeService()
    sends = 0
    with plan_service_scope(plan), skill_invocation_scope() as restrictions:

        async def approve(tool, arguments, decision):
            nonlocal sends
            if tool == "sandbox_bridge_send":
                sends += 1
                assert not list(env.copy_root.iterdir())
                if change == "deny":
                    get_tool_permission_context().denied_tools["mcp__files__write_file"] = (
                        "late target denial"
                    )
                elif change == "plan":
                    plan.enter_plan_mode()
                else:
                    restrictions.loaded_skills.append("late-read-only")
                    restrictions.allowed_tools.add("read_file")
            return await context.approver(tool, arguments, decision)

        token = set_tool_permission_context(permissions, approver=approve)
        try:
            response = await call(
                env, "write_file", "filesystem.write_file.utf8", {"path": "data.csv"}
            )
        finally:
            reset_tool_permission_context(token)
    assert sends == 1 and "call: not_started" in response
    assert not list(env.copy_root.iterdir())
    assert not [item for item in json_lines(env.trace) if item["event"] == "call"]
    pre = [item for item in json_lines(env.hook_trace) if item["event"] == "PreToolUse"]
    assert len(pre) == 1 and pre[0]["tool_name"] == "mcp__files__write_file"


@pytest.mark.asyncio
async def test_paused_sdk_run_must_finish_before_a_new_bridge_call(connected_bridge):
    env = connected_bridge
    env.runtime.pending_run = object()
    try:
        response = await call(env, "write_file", "filesystem.write_file.utf8", {"path": "data.csv"})
    finally:
        env.runtime.pending_run = None
    assert "finish the paused SDK run" in response
    assert not env.runtime.files.content.bridge_calls
    assert not [event for event in json_lines(env.trace) if event["event"] == "call"]


@pytest.mark.asyncio
@pytest.mark.parametrize("connected_bridge", ["timeout"], indirect=True)
@pytest.mark.parametrize("when", ["approval", "effect"])
async def test_cancellation_does_not_deliver_or_replay_a_bridge_call(connected_bridge, when):
    env = connected_bridge
    context = get_tool_permission_context()
    waiting = asyncio.Event()

    async def approve(tool, arguments, decision):
        if when == "approval" and tool == "sandbox_bridge_send":
            waiting.set()
            await asyncio.Event().wait()
        return await context.approver(tool, arguments, decision)

    token = set_tool_permission_context(context.permission_service, approver=approve)
    task = asyncio.create_task(
        call(env, "write_file", "filesystem.write_file.utf8", {"path": "data.csv"})
    )
    try:
        async with asyncio.timeout(5):
            if when == "approval":
                await waiting.wait()
            else:
                while not any(item["event"] == "effect" for item in json_lines(env.trace)):
                    await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        reset_tool_permission_context(token)
    record = env.runtime.files.content.bridge_calls[-1]
    assert record["call_outcome"] == ("not_started" if when == "approval" else "unknown")
    assert record["cleanup_outcome"] == "complete" and not list(env.copy_root.iterdir())
    assert len([item for item in json_lines(env.trace) if item["event"] == "call"]) == (
        when == "effect"
    )
    assert not env.materializations

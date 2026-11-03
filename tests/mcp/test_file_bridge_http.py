"""Content adapters through real HTTP/SSE MCP, TLS, EgressGate and SDK files."""

from __future__ import annotations

import base64
import hashlib
import io
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import pytest_asyncio
from agents import Agent

from koder_agent.agentic.agent import _build_prefixed_mcp_tools
from koder_agent.agentic.hook_guardrail import hook_pretool_input_guardrail
from koder_agent.agentic.plan_guardrail import plan_mode_restriction_guardrail
from koder_agent.agentic.skill_guardrail import skill_restriction_guardrail
from koder_agent.harness.commands.sandbox_control import bridge_command
from koder_agent.harness.permissions.modes import PermissionMode
from koder_agent.harness.sandbox.content import ContentLedger
from koder_agent.mcp import MCPServerSet, file_adapters
from koder_agent.mcp.file_adapters import FileAdapter, InputField, OutputField
from koder_agent.mcp.reconnection import ReconnectionConfig
from koder_agent.mcp.server_config import MCPServerConfig, MCPServerType
from koder_agent.mcp.server_factory import MCPServerFactory
from koder_agent.tools.permission_context import (
    reset_tool_permission_context,
    set_tool_permission_context,
)
from tests.harness.sandbox.test_input_refresh import refresh as refresh
from tests.harness.sandbox.test_sdk_binding import binding as binding
from tests.mcp import test_managed_http as managed_http
from tests.mcp.test_managed_http import fixture as fixture

CSV = b"name,value\nalpha,2\n"
CSV_RESULT = b"name,value\nalpha,3\n"
ADAPTERS = tuple(
    FileAdapter(
        "fixture.http." + encoding,
        "convert_" + encoding,
        (InputField("file", ("payload",), encoding),),
        (OutputField("result", result_field=("payload",), encoding=encoding, mime=mime),),
    )
    for encoding, mime in (("utf8", "text/csv"), ("base64", "application/octet-stream"))
)


@pytest_asyncio.fixture
async def http_bridge(refresh, fixture, monkeypatch, request):
    runtime, owner = refresh.binding.runtime, refresh.owner
    transport = getattr(request, "param", MCPServerType.HTTP)
    calls, materializations = [], []
    state = {"receive": True}
    original_reply = managed_http.reply

    def reply(message):
        method = message.get("method")
        if method == "tools/list":
            result = {
                "tools": [
                    {
                        "name": adapter.tool_name,
                        "description": "Fixed content adapter fixture",
                        "inputSchema": {
                            "type": "object",
                            "properties": {"payload": {"type": "string"}},
                            "required": ["payload"],
                            "additionalProperties": False,
                        },
                    }
                    for adapter in ADAPTERS
                ]
            }
        elif method == "tools/call":
            params = message["params"]
            calls.append(deepcopy(params))
            assert set(params["arguments"]) == {"payload"}
            value = params["arguments"]["payload"]
            if params["name"] == "convert_utf8":
                assert value == CSV.decode()
                converted = CSV_RESULT.decode()
            else:
                assert params["name"] == "convert_base64"
                converted = base64.b64encode(
                    b"returned:" + base64.b64decode(value, validate=True)
                ).decode()
            result = {
                "content": [{"type": "text", "text": "content converted"}],
                "structuredContent": {"payload": converted},
            }
        else:
            return original_reply(message)
        return {"jsonrpc": "2.0", "id": message["id"], "result": result}

    with monkeypatch.context() as patch:
        patch.setattr(managed_http, "reply", reply)
        patch.setattr(file_adapters, "FILE_ADAPTERS", file_adapters.FileAdapterRegistry(ADAPTERS))
        owner.plan = replace(
            owner.plan,
            config=replace(owner.plan.config, network=fixture.sandbox.control.plan.config.network),
        )
        patch.setattr(runtime, "control", owner)
        patch.setattr(runtime, "execution_plan", owner.plan)
        patch.setattr(runtime, "backend_control", SimpleNamespace())
        patch.setattr(runtime, "control_runtime", SimpleNamespace(egress=fixture.gate))
        config = MCPServerConfig(
            name="content",
            transport_type=transport,
            url=f"https://mcp.test:{fixture.port}/"
            + ("sse" if transport == MCPServerType.SSE else "mcp"),
            execution={"location": "host", "file_adapters": [adapter.id for adapter in ADAPTERS]},
        )
        patch.setattr(runtime, "_mcp_configurations", (config,))
        patch.setattr(runtime, "_mcp_server_names", frozenset({config.name}))
        patch.setattr(
            runtime,
            "_mcp_configs",
            (hashlib.sha256(config.model_dump_json().encode()).hexdigest(),),
        )
        materialize = runtime.materialize_mcp_result

        async def observe_materialize(*args, **kwargs):
            materializations.append(kwargs["call_id"])
            return await materialize(*args, **kwargs)

        patch.setattr(runtime, "materialize_mcp_result", observe_materialize)
        servers = MCPServerSet()
        bridge = runtime.file_bridge()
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
            agent = Agent(name="content-bridge-fixture", tools=tools)
            agent._koder_mcp_bindings = {tool.name: tool._koder_mcp_binding for tool in tools}
            refresh.binding.permissions.mode = PermissionMode.DEFAULT

            async def approve(tool, arguments, decision):
                return state["receive"] if tool == "mcp_artifact_transfer" else True

            token = set_tool_permission_context(refresh.binding.permissions, approver=approve)
            try:
                yield SimpleNamespace(
                    runtime=runtime,
                    agent=agent,
                    session=await runtime.workspace.start(),
                    calls=calls,
                    materializations=materializations,
                    state=state,
                    source=refresh.binding.origin,
                    requests=fixture.requests,
                    config=config,
                )
            finally:
                reset_tool_permission_context(token)
        finally:
            await servers.aclose()
            await bridge.aclose()
            assert not list(bridge.copy_root.glob("*"))


async def call(env, encoding, source):
    return await bridge_command(
        env.runtime,
        [
            "call",
            "mcp__content__convert_" + encoding,
            "fixture.http." + encoding,
            json.dumps({"file": {"path": source}}),
            "{}",
        ],
        agent=env.agent,
    )


async def returned(env, record):
    artifacts = [
        item
        for item in env.runtime.files.content.artifacts
        if item["id"] in record["returned_artifacts"]
    ]
    assert len(artifacts) == 1
    artifact = artifacts[0]
    assert (
        artifact["id"].startswith(record["id"] + ":") and artifact["identity"] == record["identity"]
    )
    return artifact, await env.session.read_bounded(
        Path(artifact["path"]), max_bytes=artifact["size"] + 1
    )


def wire_calls(env):
    return [
        (request.target, json.loads(body)["params"])
        for request, body in env.requests
        if body and json.loads(body).get("method") == "tools/call"
    ]


@pytest.mark.asyncio
async def test_http_utf8_content_roundtrip_is_bound_and_charged_once(http_bridge):
    env = http_bridge
    original = b"name,value\nalpha,1\n"
    (env.source / "data.csv").write_bytes(original)
    await env.session.write(Path("repo/data.csv"), io.BytesIO(CSV))
    before = env.runtime.prepared.input_budget.summary()
    response = await call(env, "utf8", "data.csv")
    assert "call: success; return_transfer: complete; copy_cleanup: complete" in response
    record = env.runtime.files.content.bridge_calls[-1]
    artifact, data = await returned(env, record)
    assert data == CSV_RESULT and artifact["sha256"] == hashlib.sha256(CSV_RESULT).hexdigest()
    assert (
        record["receiver"]["server"] == "content" and record["receiver"]["tool"] == "convert_utf8"
    )
    assert env.calls == [{"name": "convert_utf8", "arguments": {"payload": CSV.decode()}}]
    assert wire_calls(env) == [(b"/mcp", env.calls[0])]
    assert env.materializations == [record["id"]]
    after = env.runtime.prepared.input_budget.summary()
    assert after["bytes"] - before["bytes"] == len(CSV_RESULT)
    assert after["files"] - before["files"] == 1
    assert (env.source / "data.csv").read_bytes() == original
    assert await env.session.read_bounded(Path("repo/data.csv"), max_bytes=100) == CSV


@pytest.mark.asyncio
@pytest.mark.parametrize("http_bridge", [MCPServerType.SSE], indirect=True)
async def test_sse_base64_content_roundtrip_has_no_host_path_and_one_return_charge(http_bridge):
    env = http_bridge
    source = b"\x00\xff\x80workspace binary"
    expected = b"returned:" + source
    original = b"host binary stays separate"
    (env.source / "data.bin").write_bytes(original)
    await env.session.write(Path("repo/data.bin"), io.BytesIO(source))
    before = env.runtime.prepared.input_budget.summary()
    response = await call(env, "base64", "data.bin")
    assert "call: success; return_transfer: complete; copy_cleanup: complete" in response
    record = env.runtime.files.content.bridge_calls[-1]
    artifact, data = await returned(env, record)
    assert data == expected and artifact["sha256"] == hashlib.sha256(expected).hexdigest()
    assert record["receiver"]["tool"] == "convert_base64"
    assert env.calls == [
        {"name": "convert_base64", "arguments": {"payload": base64.b64encode(source).decode()}}
    ]
    assert wire_calls(env) == [(b"/messages?session_id=synthetic", env.calls[0])]
    assert any(
        request.method == b"GET" and request.target == b"/sse" for request, _ in env.requests
    )
    assert env.materializations == [record["id"]]
    after = env.runtime.prepared.input_budget.summary()
    assert after["bytes"] - before["bytes"] == len(expected)
    assert after["files"] - before["files"] == 1
    assert (env.source / "data.bin").read_bytes() == original
    assert await env.session.read_bounded(Path("repo/data.bin"), max_bytes=100) == source


@pytest.mark.asyncio
async def test_http_refused_return_receives_frozen_result_without_repeating_rpc(http_bridge):
    env = http_bridge
    await env.session.write(Path("repo/data.csv"), io.BytesIO(CSV))
    before = env.runtime.prepared.input_budget.summary()
    env.state["receive"] = False
    response = await call(env, "utf8", "data.csv")
    assert "call: success; return_transfer: blocked; copy_cleanup: complete" in response
    record = env.runtime.files.content.bridge_calls[-1]
    assert not env.runtime.files.content.artifacts
    assert env.runtime.prepared.input_budget.summary() == before
    saved = json.loads((env.runtime.data_root / "state.json").read_text())
    files = env.runtime.files
    files.content = ContentLedger(files.prepared, owner=files.content.owner, state=saved["content"])
    env.runtime.prepared.input_budget.restore(saved["input_summary"])
    env.runtime._file_bridge = None
    await env.session.write(Path("repo/data.csv"), io.BytesIO(b"later workspace source"))
    env.state["receive"] = True
    response = await bridge_command(env.runtime, ["receive", record["id"]], agent=env.agent)
    assert "return_transfer: complete" in response
    record = next(item for item in files.content.bridge_calls if item["id"] == record["id"])
    _, data = await returned(env, record)
    assert data == CSV_RESULT
    charged = env.runtime.prepared.input_budget.summary()
    assert charged["bytes"] - before["bytes"] == len(CSV_RESULT)
    await bridge_command(env.runtime, ["receive", record["id"]], agent=env.agent)
    assert env.runtime.prepared.input_budget.summary() == charged
    assert len(env.calls) == len(wire_calls(env)) == 1
    assert env.materializations == [record["id"], record["id"]]

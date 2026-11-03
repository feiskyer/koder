"""Actual MCP SDK HTTP/SSE negotiation over the production EgressGate and TLS."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import ssl
from dataclasses import replace
from types import SimpleNamespace

import h11
import pytest
import pytest_asyncio

from koder_agent.auth.vault import SecretStore
from koder_agent.harness.sandbox.audit import EventLog
from koder_agent.harness.sandbox.config import (
    NetworkConfig,
    NetworkRule,
    SandboxConfigV1,
    StageNetworkPolicy,
)
from koder_agent.harness.sandbox.control import (
    ControlDeniedError,
    ExecutionPlan,
    StopResult,
    WorkspaceControl,
    WorkspaceIdentity,
)
from koder_agent.harness.sandbox.egress import EgressGate
from koder_agent.harness.sandbox.proxy import _RuntimeCA
from koder_agent.mcp.server_config import MCPServerConfig, MCPServerType
from koder_agent.mcp.server_factory import MCPServerFactory


async def next_event(reader, protocol):
    while True:
        event = protocol.next_event()
        if event is not h11.NEED_DATA:
            return event
        protocol.receive_data(await reader.read(16384))


def reply(message):
    method = message.get("method")
    if "id" not in message:
        return None
    if method == "initialize":
        result = {
            "protocolVersion": "2025-11-25",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "tls-mcp-fixture", "version": "1"},
        }
    elif method == "tools/list":
        result = {
            "tools": [
                {
                    "name": "echo",
                    "description": "TLS fixture",
                    "inputSchema": {"type": "object", "properties": {}},
                }
            ]
        }
    elif method == "tools/call":
        result = {"content": [{"type": "text", "text": "HTTP_MCP_OK"}]}
    else:
        return {
            "jsonrpc": "2.0",
            "id": message["id"],
            "error": {"code": -32601, "message": "Method not found"},
        }
    return {"jsonrpc": "2.0", "id": message["id"], "result": result}


@pytest_asyncio.fixture
async def fixture(tmp_path):
    directory = tmp_path / "tls"
    directory.mkdir(mode=0o700)
    ca = _RuntimeCA(directory, maximum_hosts=2)
    requests = []
    routes = {}
    tasks = set()
    messages = asyncio.Queue()
    stopped = asyncio.Event()

    async def serve(reader, writer):
        protocol = h11.Connection(h11.SERVER)
        try:
            request = await next_event(reader, protocol)
            body = bytearray()
            while True:
                event = await next_event(reader, protocol)
                if isinstance(event, h11.EndOfMessage):
                    break
                body.extend(event.data)
            requests.append((request, bytes(body)))
            target = request.target.decode()
            if target in routes:
                response = await routes[target](request, bytes(body))
                if response is None:
                    return
                status, data, *extra = response
                payload = json.dumps(data).encode()
                writer.write(
                    protocol.send(
                        h11.Response(
                            status_code=status,
                            headers=[
                                (b"content-type", b"application/json"),
                                (b"content-length", str(len(payload)).encode()),
                                (b"connection", b"close"),
                                *(extra[0] if extra else ()),
                            ],
                        )
                    )
                )
                writer.write(protocol.send(h11.Data(data=payload)))
                writer.write(protocol.send(h11.EndOfMessage()))
                await writer.drain()
                return
            if request.method == b"GET" and target.startswith("/sse"):
                writer.write(
                    protocol.send(
                        h11.Response(
                            status_code=200,
                            headers=[
                                (b"content-type", b"text/event-stream"),
                                (b"transfer-encoding", b"chunked"),
                            ],
                        )
                    )
                )
                writer.write(
                    protocol.send(
                        h11.Data(data=b"event: endpoint\ndata: /messages?session_id=synthetic\n\n")
                    )
                )
                await writer.drain()
                while not stopped.is_set():
                    try:
                        message = await asyncio.wait_for(messages.get(), timeout=0.05)
                        chunk = b"event: message\ndata: " + json.dumps(message).encode() + b"\n\n"
                    except TimeoutError:
                        chunk = b": heartbeat\n\n"
                    writer.write(protocol.send(h11.Data(data=chunk)))
                    await writer.drain()
                writer.write(protocol.send(h11.EndOfMessage()))
                await writer.drain()
                return
            status, payload = 405, b""
            if request.method == b"POST":
                result = reply(json.loads(body))
                if target.startswith("/messages"):
                    if result is not None:
                        await messages.put(result)
                    status = 202
                else:
                    status = 200 if result is not None else 202
                    payload = json.dumps(result).encode() if result is not None else b""
            elif request.method == b"DELETE":
                status = 200
            writer.write(
                protocol.send(
                    h11.Response(
                        status_code=status,
                        headers=[
                            (b"content-type", b"application/json"),
                            (b"content-length", str(len(payload)).encode()),
                            (b"connection", b"close"),
                        ],
                    )
                )
            )
            writer.write(protocol.send(h11.Data(data=payload)))
            writer.write(protocol.send(h11.EndOfMessage()))
            await writer.drain()
        except (OSError, ConnectionError, h11.ProtocolError):
            pass
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except (OSError, ConnectionError):
                pass

    def accept(reader, writer):
        task = asyncio.create_task(serve(reader, writer))
        tasks.add(task)
        task.add_done_callback(tasks.discard)

    server = await asyncio.start_server(accept, "127.0.0.1", 0, ssl=ca.context("mcp.test"))
    port = server.sockets[0].getsockname()[1]
    rule = NetworkRule(
        "mcp",
        "mcp.test",
        port=port,
        methods=("GET", "POST", "DELETE"),
        allowed_networks=("127.0.0.1/32",),
        request_timeout_seconds=10,
        read_timeout_seconds=5,
    )
    config = SandboxConfigV1(
        network=NetworkConfig(
            run=StageNetworkPolicy(mode="restricted", allowed_hosts=("mcp.test",), rules=(rule,))
        )
    )
    audit = EventLog(tmp_path / "audit.sqlite")

    async def persist(_):
        pass

    async def terminate():
        return StopResult("confirmed-deleted", "fixture")

    owner = WorkspaceControl(
        WorkspaceIdentity("runtime", "session", "node", "generation"),
        ExecutionPlan("test", "policy", config, "HostToolsOnly"),
        audit=audit,
        persist=persist,
        terminate=terminate,
    )
    await owner.begin_start()
    await owner.enter_setup()

    async def done():
        pass

    await owner.seal_setup(cleanup_processes=done, apply_run_policy=done)

    async def resolve(host, _port):
        assert host == "mcp.test"
        return ("127.0.0.1",)

    gate = EgressGate(
        SecretStore(tmp_path / "unused-vault.enc"),
        ssl_context=ssl.create_default_context(cafile=str(ca.ca_certificate)),
        resolver=resolve,
    )
    sandbox = SimpleNamespace(
        control=owner, control_runtime=SimpleNamespace(egress=gate), history=object()
    )
    try:
        yield SimpleNamespace(
            sandbox=sandbox, requests=requests, port=port, audit=audit, routes=routes, gate=gate
        )
    finally:
        await gate.aclose()
        await owner.emergency_stop()
        await audit.aclose()
        if owner._timer is not None:
            await owner._timer
        stopped.set()
        server.close()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        await server.wait_closed()


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", [MCPServerType.HTTP, MCPServerType.SSE])
async def test_actual_sdk_managed_http_and_sse_are_policy_bound_and_incremental(fixture, transport):
    path = "/sse" if transport == MCPServerType.SSE else "/mcp"
    config = MCPServerConfig(
        name="remote",
        transport_type=transport,
        url=f"https://mcp.test:{fixture.port}{path}",
        headers={"Authorization": "Bearer synthetic-existing-oauth"},
        execution={"location": "host"},
    )
    server = await MCPServerFactory.create_server(config, sandbox=fixture.sandbox)
    try:
        async with asyncio.timeout(4):
            await server.connect()
            assert [tool.name for tool in await server.list_tools()] == ["echo"]
            result = await server.call_tool("echo", {})
            assert result.content[0].text == "HTTP_MCP_OK"
        fixture.sandbox.control.revoke_access("policy_changed")
        with pytest.raises(ControlDeniedError):
            await server.call_tool("echo", {})
    finally:
        await server.cleanup()
    assert fixture.requests
    assert all(
        dict(request.headers).get(b"authorization") == b"Bearer synthetic-existing-oauth"
        for request, _ in fixture.requests
    )
    assert all(
        dict(request.headers).get(b"accept-encoding") == b"identity"
        for request, _ in fixture.requests
    )
    with sqlite3.connect(fixture.audit.path) as database:
        events = [json.loads(row[0]) for row in database.execute("SELECT payload FROM events")]
    network = [event for event in events if event["kind"] == "network_request"]
    scopes = {event["scope"] for event in network}
    assert scopes and scopes <= {"host-tools", "host-tools-sse"}
    if transport == MCPServerType.SSE:
        assert "host-tools-sse" in scopes
    assert all(event["peer_ip"] == "127.0.0.1" for event in network)
    assert b"synthetic-existing-oauth" not in fixture.audit.path.read_bytes()


@pytest.mark.asyncio
async def test_owner_change_during_oauth_header_resolution_does_not_reauthorize(
    fixture, monkeypatch
):
    from koder_agent.mcp import sandbox as binding

    config = MCPServerConfig(
        name="remote",
        transport_type=MCPServerType.HTTP,
        url=f"https://mcp.test:{fixture.port}/mcp",
        oauth={"clientId": "synthetic"},
    )

    async def headers(*_args, **_kwargs):
        await fixture.sandbox.control.lock_network("policy_changed")
        await fixture.sandbox.control.clear_lock("policy_changed")
        return {"Authorization": "Bearer late-oauth-result"}

    monkeypatch.setattr(binding, "_build_effective_headers", headers)
    with pytest.raises(ControlDeniedError):
        await MCPServerFactory.create_server(config, sandbox=fixture.sandbox)
    assert not fixture.requests


@pytest.mark.asyncio
async def test_complete_coverage_rejects_host_stdio_before_spawn(fixture):
    owner = fixture.sandbox.control
    owner.plan = replace(
        owner.plan,
        config=replace(
            owner.plan.config, network=replace(owner.plan.config.network, tool_coverage="complete")
        ),
    )
    config = MCPServerConfig(
        name="host",
        transport_type=MCPServerType.STDIO,
        command="uninvoked-host-program",
        execution={"location": "host"},
    )
    with pytest.raises(ValueError, match="complete network coverage"):
        await MCPServerFactory.create_server(config, sandbox=fixture.sandbox)


@pytest.mark.asyncio
async def test_actual_function_tool_keeps_facade_but_uses_new_epoch_consumer(fixture):
    from agents import RunContextWrapper

    from koder_agent.agentic.agent import _build_prefixed_mcp_tools
    from koder_agent.mcp import MCPServerSet
    from koder_agent.mcp.reconnection import ReconnectionConfig

    sandbox = fixture.sandbox
    ready = []

    async def mcp_ready(name):
        ready.append(name)

    sandbox.mcp_ready = mcp_ready
    config = MCPServerConfig(
        name="remote",
        transport_type=MCPServerType.HTTP,
        url=f"https://mcp.test:{fixture.port}/mcp",
        execution={"location": "host", "required": True},
    )
    handle, manager = await MCPServerFactory.create_and_connect_with_retry(
        config, sandbox=sandbox, reconnection_config=ReconnectionConfig(max_attempts=1)
    )
    servers = MCPServerSet(reconnection_managers={"remote": manager})
    servers.adopt_server(handle, server_name="remote", reconnection_manager=manager)
    servers.bind_sandbox(sandbox)
    old = handle._current
    captured_session = old.session
    tool = (await _build_prefixed_mcp_tools(servers, []))[0]
    context = RunContextWrapper(context=None)
    try:
        assert "HTTP_MCP_OK" in str(await tool.on_invoke_tool(context, "{}"))
        await sandbox.control.lock_network("handoff_bounds")
        await sandbox.control.clear_lock("handoff_bounds")
        await servers.reinitialize(sandbox)
        assert servers[0] is handle and handle._current is not old
        assert ready == ["remote"]
        with pytest.raises(ControlDeniedError, match="retired"):
            await captured_session.list_tools()
        assert "HTTP_MCP_OK" in str(await tool.on_invoke_tool(context, "{}"))
    finally:
        await servers.aclose()


@pytest.mark.asyncio
async def test_compressed_mcp_body_cannot_bypass_gate_byte_limits(fixture):
    from contextlib import asynccontextmanager

    from koder_agent.mcp.managed_http import managed_http_client_factory

    consumed = []

    async def body():
        consumed.append(True)
        yield b"never decompress an unbounded response"

    @asynccontextmanager
    async def stream(*_args, **_kwargs):
        yield SimpleNamespace(status=200, headers=(("Content-Encoding", "gzip"),), body=body())

    owner = fixture.sandbox.control
    factory = managed_http_client_factory(
        SimpleNamespace(stream=stream, validate_trailers=EgressGate.validate_trailers),
        owner,
        owner.capture(),
    )
    async with factory() as client:
        with pytest.raises(ValueError, match="identity response encoding"):
            await client.get("https://mcp.test/fixture")
    assert consumed == []

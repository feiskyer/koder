"""Native ws:// keeps TLS proxy identity and an inspected plaintext origin."""

from __future__ import annotations

import asyncio
import ssl
from collections import deque
from contextlib import asynccontextmanager
from types import SimpleNamespace
from urllib.parse import quote, urlsplit

import pytest
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve
from websockets.client import ClientProtocol
from websockets.exceptions import (
    ConnectionClosed,
    InvalidHandshake,
    InvalidProxyStatus,
    InvalidStatus,
)
from websockets.frames import OP_CLOSE, OP_TEXT, Close, Frame
from websockets.http11 import Response
from websockets.uri import parse_uri

from koder_agent.harness.sandbox.egress import EgressGate
from koder_agent.harness.sandbox.gateway import GATEWAY_AUTH_HEADER, GatewayServer
from tests.harness.sandbox.test_egress import MemoryVault, binding, network, owner_for
from tests.harness.sandbox.test_egress import tls_contexts as tls_contexts
from tests.harness.sandbox.test_http2_proxy import audited, await_audit
from tests.harness.sandbox.test_websocket_gateway import gateway_client
from tests.harness.sandbox.test_websocket_proxy import request_events


@asynccontextmanager
async def origin_peer(tls=None):
    requests, closed = [], asyncio.Queue()

    def observed(connection, request):
        requests.append(
            SimpleNamespace(
                connection=connection,
                request=request,
                tls=connection.transport.get_extra_info("ssl_object"),
                messages=[],
            )
        )

    async def echo(connection):
        entry = next(item for item in requests if item.connection is connection)
        try:
            async for message in connection:
                entry.messages.append(message)
                await connection.send(message)
        except ConnectionClosed:
            pass
        finally:
            await connection.wait_closed()
            closed.put_nowait(entry)

    async with serve(
        echo,
        "127.0.0.1",
        0,
        ssl=tls,
        process_request=observed,
        subprotocols=["chat"],
        compression=None,
        ping_interval=None,
        open_timeout=2,
        close_timeout=0.5,
    ) as server:
        yield SimpleNamespace(
            port=server.sockets[0].getsockname()[1], requests=requests, closed=closed
        )


@asynccontextmanager
async def runtime_for(tmp_path, port, tls, *, schemes=("http",), host_auth=False):
    policy = network(
        port,
        scheme=schemes[0],
        methods=["GET"],
        pathPrefixes=["/allowed"],
        queryKeys=["q"],
    )
    policy["rules"].extend(
        {**policy["rules"][0], "id": "api-" + scheme, "scheme": scheme} for scheme in schemes[1:]
    )
    resolutions = []

    async def resolve(host, target_port):
        assert (host, target_port) == ("api.test", port)
        resolutions.append((host, target_port))
        return ("127.0.0.1",)

    async with owner_for(
        tmp_path,
        network=policy,
        bindings=[binding(kind="host_auth")] if host_auth else (),
    ) as owner:
        gate = EgressGate(MemoryVault(), websocket_ssl_context=tls, resolver=resolve)
        gateway = GatewayServer(gate, forward_proxy=True)
        try:
            route = await gateway.bind_rule(owner, "api")
            yield SimpleNamespace(
                owner=owner,
                gate=gate,
                gateway=gateway,
                route=route,
                endpoint=await gateway.start(),
                port=port,
                access=await gate.prepare_phase_access(owner),
                resolutions=resolutions,
            )
        finally:
            await gateway.aclose()
            await gate.aclose()


def proxy_client(runtime, *, secure=False, path="/allowed?q=1"):
    endpoint = urlsplit(runtime.endpoint)
    proxy_tls = ssl.create_default_context(cafile=str(runtime.gateway.ca_certificate))
    proxy_tls.set_alpn_protocols(["http/1.1"])
    options = {}
    if secure:
        inner_tls = ssl.create_default_context(cafile=str(runtime.gateway.ca_certificate))
        inner_tls.set_alpn_protocols(["http/1.1"])
        options["ssl"] = inner_tls
    return connect(
        f"{'wss' if secure else 'ws'}://api.test:{runtime.port}{path}",
        proxy=(
            f"{endpoint.scheme}://{quote(runtime.access.username, safe='')}:"
            f"{quote(runtime.access.password, safe='')}@{endpoint.netloc}"
        ),
        proxy_ssl=proxy_tls,
        subprotocols=["chat"],
        compression=None,
        ping_interval=None,
        open_timeout=2,
        close_timeout=0.5,
        **options,  # ws:// deliberately has no ssl argument or inner TLS.
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("schemes", "secure"),
    [
        (("http",), False),
        (("http", "https"), False),
        (("http", "https"), True),
    ],
    ids=["http-only", "mixed-policy-plain", "mixed-policy-tls"],
)
async def test_native_connect_selects_actual_origin_scheme_without_tls_downgrade(
    tmp_path, tls_contexts, schemes, secure
):
    async with origin_peer(tls_contexts[0] if secure else None) as peer:
        async with runtime_for(tmp_path, peer.port, tls_contexts[1], schemes=schemes) as runtime:
            async with asyncio.timeout(5):
                async with proxy_client(runtime, secure=secure) as client:
                    assert client.response.status_code == 101 and client.subprotocol == "chat"
                    assert client.request.path == "/allowed?q=1"
                    # For ws:// this SSL object belongs to the HTTPS proxy;
                    # origin TLS is independently observed at the server below.
                    assert client.transport.get_extra_info("ssl_object") is not None
                    for value in ("plain text", b"\x00\xffplain"):
                        await client.send(value)
                        assert await client.recv() == value
                    await client.send(["fragment-", "text"])
                    assert await client.recv() == "fragment-text"
                    await (await client.ping(b"plain-probe"))
                    await client.close(1000, "plain complete")
                    assert client.close_code == 1000
                received = await peer.closed.get()
            assert len(peer.requests) == 1
            assert (received.tls is not None) == secure
            assert received.request.path == "/allowed?q=1"
            assert received.messages == ["plain text", b"\x00\xffplain", "fragment-text"]
            assert received.connection.close_code == 1000
            for name in ("Authorization", "Proxy-Authorization", GATEWAY_AUTH_HEADER):
                assert name not in received.request.headers
            await await_audit(runtime.owner, {audited("/allowed", "success")})


@pytest.mark.asyncio
async def test_plain_native_owner_lock_closes_both_peers_and_rejects_old_access(
    tmp_path, tls_contexts
):
    async with origin_peer() as peer:
        async with runtime_for(tmp_path, peer.port, tls_contexts[1]) as runtime:
            async with asyncio.timeout(5):
                async with proxy_client(runtime) as client:
                    await client.send("one effect")
                    assert await client.recv() == "one effect"
                    await runtime.owner.lock_network("plain_websocket_revoke")
                    with pytest.raises(ConnectionClosed):
                        await client.recv()
                    await client.wait_closed()
                    received = await peer.closed.get()
                    assert client.close_code != 1000 and received.connection.close_code != 1000
                with pytest.raises(InvalidProxyStatus) as failure:
                    async with proxy_client(runtime):
                        pytest.fail("Old proxy credentials opened another plaintext WebSocket")
                assert failure.value.response.status_code == 407
            assert len(peer.requests) == 1 and received.messages == ["one effect"]
            assert received.tls is None
            events = await await_audit(runtime.owner, {audited("/allowed", "unknown")})
            receipt = request_events(events, "/allowed")
            assert [event["result"] for event in reversed(receipt)] == ["begin", "unknown"]
            assert len({event["operation_id"] for event in receipt}) == 1


@pytest.mark.asyncio
async def test_https_only_rule_does_not_turn_native_plain_ws_into_tls(tmp_path, tls_contexts):
    async with origin_peer(tls_contexts[0]) as peer:
        async with runtime_for(tmp_path, peer.port, tls_contexts[1], schemes=("https",)) as runtime:
            async with asyncio.timeout(5):
                # Establish that this identity, host and TLS origin really work.
                async with proxy_client(runtime, secure=True) as client:
                    await client.send("secure baseline")
                    assert await client.recv() == "secure baseline"
                baseline = await peer.closed.get()
                assert baseline.tls is not None
                with pytest.raises(InvalidHandshake):
                    async with proxy_client(runtime):
                        pytest.fail("HTTPS-only policy accepted a plaintext WS request")
            assert len(peer.requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("frontend", ["proxy", "gateway"])
async def test_http_origin_never_receives_https_host_auth(tmp_path, tls_contexts, frontend):
    async with origin_peer() as peer:
        async with runtime_for(tmp_path, peer.port, tls_contexts[1], host_auth=True) as runtime:
            client = (
                proxy_client(runtime)
                if frontend == "proxy"
                else gateway_client(runtime, "allowed?q=1")
            )
            with pytest.raises(InvalidStatus) as failure:
                async with client:
                    pytest.fail("HTTP origin accepted a HTTPS-only host credential")
            assert failure.value.response.status_code == 403
            assert not peer.requests
            events = await runtime.owner.audit.recent(
                runtime.owner.identity.owner_id, runtime.owner.identity.generation
            )
            assert any(event["reason"] == "credential_requires_https" for event in events)


@pytest.mark.asyncio
async def test_tls_gateway_can_inspect_a_real_http_websocket_origin(tmp_path, tls_contexts):
    async with origin_peer() as peer:
        async with runtime_for(tmp_path, peer.port, tls_contexts[1]) as runtime:
            async with asyncio.timeout(5):
                async with gateway_client(runtime, "allowed?q=1") as client:
                    assert client.response.status_code == 101
                    assert client.transport.get_extra_info("ssl_object") is not None
                    await client.send("gateway to plain origin")
                    assert await client.recv() == "gateway to plain origin"
                    await client.close(1000, "gateway complete")
                received = await peer.closed.get()
            assert len(peer.requests) == 1 and received.tls is None
            assert received.request.path == "/allowed?q=1"
            assert received.messages == ["gateway to plain origin"]
            assert received.connection.close_code == 1000
            for name in ("Authorization", "Proxy-Authorization", GATEWAY_AUTH_HEADER):
                assert name not in received.request.headers


@pytest.mark.asyncio
async def test_http_only_connect_is_not_a_raw_http_tunnel(tmp_path, tls_contexts):
    async with origin_peer() as peer:
        async with runtime_for(tmp_path, peer.port, tls_contexts[1]) as runtime:
            endpoint = urlsplit(runtime.endpoint)
            trust = ssl.create_default_context(cafile=str(runtime.gateway.ca_certificate))
            trust.set_alpn_protocols(["http/1.1"])
            reader, writer = await asyncio.open_connection(
                endpoint.hostname, endpoint.port, ssl=trust, server_hostname=endpoint.hostname
            )
            try:
                async with asyncio.timeout(3):
                    authority = f"api.test:{peer.port}"
                    writer.write(
                        (
                            f"CONNECT {authority} HTTP/1.1\r\nHost: {authority}\r\n"
                            f"Proxy-Authorization: {runtime.access.proxy_authorization}\r\n\r\n"
                        ).encode()
                    )
                    await writer.drain()
                    assert (await reader.readuntil(b"\r\n\r\n")).split(b" ", 2)[1] == b"200"
                    writer.write(f"GET /allowed?q=1 HTTP/1.1\r\nHost: {authority}\r\n\r\n".encode())
                    await writer.drain()
                    response = await reader.readuntil(b"\r\n\r\n")
                    assert response.split(b" ", 2)[1] == b"501"
            finally:
                writer.close()
                await writer.wait_closed()
            assert not peer.requests


@pytest.mark.asyncio
async def test_absolute_form_upgrade_selects_http_with_same_port_https_rule(tmp_path, tls_contexts):
    async with origin_peer() as peer:
        async with runtime_for(
            tmp_path, peer.port, tls_contexts[1], schemes=("https", "http")
        ) as runtime:
            endpoint = urlsplit(runtime.endpoint)
            trust = ssl.create_default_context(cafile=str(runtime.gateway.ca_certificate))
            trust.set_alpn_protocols(["http/1.1"])
            async with asyncio.timeout(5):
                for scheme in ("http", "ws"):
                    reader, writer = await asyncio.open_connection(
                        endpoint.hostname,
                        endpoint.port,
                        ssl=trust,
                        server_hostname=endpoint.hostname,
                    )
                    codec = ClientProtocol(
                        parse_uri(f"ws://api.test:{peer.port}/allowed?q=1"),
                        subprotocols=["chat"],
                    )
                    pending = deque()

                    async def flush():
                        for data in codec.data_to_send():
                            if data:
                                writer.write(data)
                        await writer.drain()

                    async def event():
                        while not pending:
                            data = await reader.read(16384)
                            assert data, "absolute-form WebSocket closed before its response"
                            codec.receive_data(data)
                            assert codec.handshake_exc is None and codec.parser_exc is None
                            pending.extend(codec.events_received())
                            await flush()
                        return pending.popleft()

                    try:
                        request = codec.connect()
                        request.path = f"{scheme}://api.test:{peer.port}/allowed?q=1"
                        request.headers["Proxy-Authorization"] = runtime.access.proxy_authorization
                        codec.send_request(request)
                        await flush()
                        response = await event()
                        assert isinstance(response, Response) and response.status_code == 101
                        codec.send_text(b"absolute-form message")
                        await flush()
                        echoed = await event()
                        assert isinstance(echoed, Frame) and echoed.opcode == OP_TEXT
                        assert echoed.data == b"absolute-form message"
                        codec.send_close(1000, "absolute complete")
                        await flush()
                        close = await event()
                        assert isinstance(close, Frame) and close.opcode == OP_CLOSE
                        assert Close.parse(close.data).code == 1000
                        assert await reader.read(16384) == b""
                        codec.receive_eof()
                        assert codec.close_code == 1000
                    finally:
                        writer.close()
                        await writer.wait_closed()
                    received = await peer.closed.get()
                    assert received.tls is None
                    assert received.request.path == "/allowed?q=1"
                    assert received.messages == ["absolute-form message"]
                    assert received.connection.close_code == 1000
                    for name in ("Authorization", "Proxy-Authorization", GATEWAY_AUTH_HEADER):
                        assert name not in received.request.headers
            assert len(peer.requests) == 2
            events = await await_audit(runtime.owner, {audited("/allowed", "success")})
            receipt = request_events(events, "/allowed")
            assert all(event["rule_id"] == "api-http" for event in receipt)
            assert sum(event["result"] == "success" for event in receipt) == 2

"""Real WebSocket clients exercise bound gateway and HTTP/2 stream authority."""

from __future__ import annotations

import asyncio
import ssl
from contextlib import asynccontextmanager
from types import SimpleNamespace
from urllib.parse import urlsplit

import h2.events
import pytest
from h2.errors import ErrorCodes
from h2.settings import SettingCodes
from websockets.asyncio.client import connect
from websockets.client import ClientProtocol
from websockets.exceptions import ConnectionClosed, InvalidStatus
from websockets.frames import OP_BINARY, OP_CLOSE, OP_PONG, OP_TEXT, Close
from websockets.http11 import Response
from websockets.protocol import CLIENT, OPEN, Protocol
from websockets.uri import parse_uri

from koder_agent.harness.sandbox.egress import EgressGate
from koder_agent.harness.sandbox.gateway import GATEWAY_AUTH_HEADER, GatewayServer
from tests.harness.sandbox.test_egress import MemoryVault, binding, network, owner_for, upstream
from tests.harness.sandbox.test_egress import tls_contexts as tls_contexts
from tests.harness.sandbox.test_http2_connect import (
    BioClient,
    outer_client,
    trust_proxy,
)
from tests.harness.sandbox.test_http2_connect import (
    connect as outer_connect,
)
from tests.harness.sandbox.test_http2_gateway import completed, send_route
from tests.harness.sandbox.test_http2_proxy import InnerH2, audited, await_audit, inner_h2
from tests.harness.sandbox.test_websocket_proxy import (
    request_events,
    websocket_peer,
    websocket_proxy_for,
)


@asynccontextmanager
async def gateway_for(tmp_path, port, tls, *, rules=None, policy=None):
    resolutions = []

    async def resolve(host, target_port):
        resolutions.append((host, target_port))
        return ("127.0.0.1",)

    rule_values = {"methods": ["GET"], "pathPrefixes": ["/allowed"], "queryKeys": ["q"]}
    rule_values.update(rules or {})
    async with owner_for(
        tmp_path,
        network=policy or network(port, **rule_values),
        bindings=[binding(kind="host_auth")],
    ) as owner:
        gate = EgressGate(
            MemoryVault(),
            ssl_context=tls,
            websocket_ssl_context=ssl.create_default_context(cafile=str(tmp_path / "cert.pem")),
            resolver=resolve,
        )
        gateway = GatewayServer(gate, forward_proxy=True)
        try:
            route = await gateway.bind_rule(owner, "api")
            yield SimpleNamespace(
                owner=owner,
                gate=gate,
                gateway=gateway,
                route=route,
                port=port,
                endpoint=await gateway.start(),
                access=await gate.prepare_phase_access(owner),
                resolutions=resolutions,
            )
        finally:
            await gateway.aclose()
            await gate.aclose()


def gateway_client(runtime, path="allowed", *, route=None, headers=None):
    route = route or runtime.route
    trust = ssl.create_default_context(cafile=str(runtime.gateway.ca_certificate))
    trust.set_alpn_protocols(["http/1.1"])
    return connect(
        route.base_url.replace("https://", "wss://", 1) + path,
        additional_headers=route.headers if headers is None else headers,
        proxy=None,
        ssl=trust,
        subprotocols=["chat"],
        ping_interval=None,
        open_timeout=3,
        close_timeout=0.5,
    )


@pytest.mark.asyncio
async def test_native_gateway_websocket_preserves_messages_auth_and_l7_rules(
    tmp_path, tls_contexts
):
    async with websocket_peer(tls_contexts[0]) as peer:
        async with gateway_for(tmp_path, peer.port, tls_contexts[1]) as runtime:
            async with asyncio.timeout(5):
                async with gateway_client(runtime, "allowed?q=1") as client:
                    assert client.response.status_code == 101 and client.subprotocol == "chat"
                    tls = client.transport.get_extra_info("ssl_object")
                    assert tls.selected_alpn_protocol() == "http/1.1"
                    for message in ("gateway text", b"\x00\xffgateway"):
                        await client.send(message)
                        assert await client.recv() == message
                    await client.send(["fragment-", "message"])
                    assert await client.recv() == "fragment-message"
                    await (await client.ping(b"gateway-ping"))
                    await client.close(code=1000, reason="gateway complete")
                    assert client.close_code == 1000
                entry = await peer.closed.get()
                assert entry.connection.close_code == 1000
            assert len(peer.requests) == 1 and entry.alpn == "http/1.1"
            assert entry.request.path == "/allowed?q=1"
            assert entry.messages == ["gateway text", b"\x00\xffgateway", "fragment-message"]
            assert entry.request.headers["Authorization"] == "Bearer private-sentinel"
            assert GATEWAY_AUTH_HEADER not in entry.request.headers
            assert "Proxy-Authorization" not in entry.request.headers
            await await_audit(runtime.owner, {audited("/allowed", "success")})
            before = list(runtime.resolutions)
            for path in ("outside?q=1", "allowed?forbidden=1"):
                with pytest.raises(InvalidStatus) as error:
                    async with gateway_client(runtime, path):
                        pytest.fail("A denied gateway WebSocket was accepted")
                assert error.value.response.status_code == 403
            assert runtime.resolutions == before and len(peer.requests) == 1


@pytest.mark.asyncio
async def test_native_gateway_route_cannot_mix_owner_or_reuse_old_epoch(tmp_path, tls_contexts):
    async with websocket_peer(tls_contexts[0]) as peer:
        async with gateway_for(tmp_path, peer.port, tls_contexts[1]) as runtime:
            async with owner_for(tmp_path, network=network(peer.port), node="other") as other:
                other_route = await runtime.gateway.bind_rule(other, "api")
                for route, headers in (
                    (runtime.route, {}),
                    (runtime.route, other_route.headers),
                    (other_route, runtime.route.headers),
                ):
                    with pytest.raises(InvalidStatus) as error:
                        async with gateway_client(runtime, route=route, headers=headers):
                            pytest.fail("Gateway route credentials were interchangeable")
                    assert error.value.response.status_code in {401, 403}
                await runtime.owner.lock_network("user")
                await runtime.owner.clear_lock("user")
                fresh = await runtime.gateway.bind_rule(runtime.owner, "api")
                assert fresh.admission.epoch != runtime.route.admission.epoch
                for route, headers in (
                    (runtime.route, runtime.route.headers),
                    (runtime.route, fresh.headers),
                    (fresh, runtime.route.headers),
                ):
                    with pytest.raises(InvalidStatus) as error:
                        async with gateway_client(runtime, route=route, headers=headers):
                            pytest.fail("An old gateway epoch was accepted")
                    assert error.value.response.status_code in {401, 403}
                assert not peer.requests and not runtime.resolutions
                async with gateway_client(runtime, route=fresh) as client:
                    await client.send("fresh epoch")
                    assert await asyncio.wait_for(client.recv(), 2) == "fresh epoch"
                await asyncio.wait_for(peer.closed.get(), 2)
                assert len(peer.requests) == 1


@pytest.mark.asyncio
async def test_native_gateway_phase_revocation_closes_both_peers_without_replay(
    tmp_path, tls_contexts
):
    async with websocket_peer(tls_contexts[0]) as peer:
        async with gateway_for(tmp_path, peer.port, tls_contexts[1]) as runtime:
            async with asyncio.timeout(5):
                async with gateway_client(runtime, "allowed/mutation") as client:
                    await client.send("first mutation")
                    assert await client.recv() == "first mutation"
                    await runtime.owner.lock_network("user")
                    with pytest.raises(ConnectionClosed):
                        await client.recv()
                    await client.wait_closed()
                    entry = await peer.closed.get()
                    assert client.close_code != 1000 and entry.connection.close_code != 1000
            assert len(peer.requests) == 1 and entry.messages == ["first mutation"]
            events = await await_audit(runtime.owner, {audited("/allowed/mutation", "unknown")})
            receipt = request_events(events, "/allowed/mutation")
            assert [event["result"] for event in reversed(receipt)] == ["begin", "unknown"]
            assert len({event["operation_id"] for event in receipt}) == 1


@asynccontextmanager
async def extended_client(runtime, frontend="gateway"):
    context = outer_client(runtime) if frontend == "gateway" else inner_h2(runtime)
    async with context as client:
        await prepare_extended(client)
        yield client


async def prepare_extended(client):
    client.response_headers = {}
    receive = client.protocol.receive_data

    def observed(data):
        events = receive(data)
        for event in events:
            if isinstance(event, h2.events.ResponseReceived):
                client.response_headers[event.stream_id] = dict(event.headers)
        return events

    client.protocol.receive_data = observed
    await client.receive_until(
        lambda: client.protocol.remote_settings[SettingCodes.ENABLE_CONNECT_PROTOCOL] == 1
    )
    assert client.protocol.remote_settings[SettingCodes.ENABLE_CONNECT_PROTOCOL] == 1


async def extended_connect(
    client,
    identifier,
    runtime,
    path="allowed",
    *,
    route=None,
    frontend="gateway",
    headers=(),
    authority=None,
):
    client.responses[identifier] = {
        "body": bytearray(),
        "status": None,
        "ended": False,
        "reset": None,
    }
    if frontend == "gateway":
        route = route or runtime.route
        target = urlsplit(route.base_url).path + path
        authentication = tuple(route.headers.items())
    else:
        target, authentication = "/" + path, ()
    values = [
        (":method", "CONNECT"),
        (":protocol", "websocket"),
        (":scheme", "https"),
        (":authority", authority or client.authority),
        (":path", target),
        ("sec-websocket-version", "13"),
        ("sec-websocket-protocol", "chat"),
        *authentication,
        *headers,
    ]
    client.protocol.send_headers(identifier, values, end_stream=False)
    await client.flush()
    await client.receive_until(
        lambda: (
            client.responses[identifier]["status"] is not None
            or client.responses[identifier]["reset"] is not None
        )
    )
    return client.responses[identifier]["status"]


def frame_stream(identifier):
    return SimpleNamespace(identifier=identifier, protocol=Protocol(CLIENT, state=OPEN), offset=0)


async def flush_frames(client, stream):
    for data in stream.protocol.data_to_send():
        if data:
            assert data[1] & 0x80, "RFC 8441 client frames must remain masked"
            client.protocol.send_data(stream.identifier, data)
    await client.flush()


async def receive_frame(client, stream, opcode):
    response = client.responses[stream.identifier]
    async with asyncio.timeout(3):
        while True:
            await client.receive_until(
                lambda: (
                    len(response["body"]) > stream.offset
                    or response["ended"]
                    or response["reset"] is not None
                )
            )
            data = bytes(response["body"][stream.offset :])
            assert data, "WebSocket stream ended before the expected frame"
            stream.offset += len(data)
            stream.protocol.receive_data(data)
            frames = stream.protocol.events_received()
            assert stream.protocol.parser_exc is None
            await flush_frames(client, stream)
            for frame in frames:
                if frame.opcode == opcode:
                    return frame


async def close_frames(client, stream):
    stream.protocol.send_close(1000, "extended complete")
    await flush_frames(client, stream)
    close = await receive_frame(client, stream, OP_CLOSE)
    assert Close.parse(close.data).code == 1000
    client.protocol.end_stream(stream.identifier)
    await client.flush()
    result = await completed(client, stream.identifier)
    assert result["ended"] and result["reset"] is None and not client.closed


@pytest.mark.asyncio
@pytest.mark.parametrize("frontend", ["gateway", "inspected"])
async def test_extended_connect_preserves_masked_messages_subprotocol_and_close(
    tmp_path, tls_contexts, frontend
):
    async with websocket_peer(tls_contexts[0]) as peer:
        # A methods list must permit CONNECT; an omitted list remains unrestricted.
        rules = {"methods": ["CONNECT"]} if frontend == "gateway" else {}
        policy = network(peer.port, pathPrefixes=["/allowed"], **rules)
        context = (
            gateway_for(tmp_path, peer.port, tls_contexts[1], policy=policy)
            if frontend == "gateway"
            else websocket_proxy_for(tmp_path, peer.port, tls_contexts[1], policy=policy)
        )
        async with context as runtime:
            async with extended_client(runtime, frontend) as client:
                assert await extended_connect(client, 1, runtime, frontend=frontend) == 200
                headers = client.response_headers[1]
                assert headers["sec-websocket-protocol"] == "chat"
                assert "sec-websocket-accept" not in headers and "upgrade" not in headers
                stream = frame_stream(1)
                stream.protocol.send_text(b"extended text")
                await flush_frames(client, stream)
                assert (await receive_frame(client, stream, OP_TEXT)).data == b"extended text"
                stream.protocol.send_binary(b"\x00\xffextended")
                await flush_frames(client, stream)
                assert (await receive_frame(client, stream, OP_BINARY)).data == b"\x00\xffextended"
                stream.protocol.send_ping(b"extended-ping")
                await flush_frames(client, stream)
                assert (await receive_frame(client, stream, OP_PONG)).data == b"extended-ping"
                await close_frames(client, stream)
            entry = await asyncio.wait_for(peer.closed.get(), 2)
            assert len(peer.requests) == 1 and entry.connection.close_code == 1000
            assert entry.messages == ["extended text", b"\x00\xffextended"]
            assert GATEWAY_AUTH_HEADER not in entry.request.headers
            assert "Proxy-Authorization" not in entry.request.headers
            events = await await_audit(runtime.owner, {audited("/allowed", "success")})
            assert request_events(events, "/allowed")[0]["method"] == "CONNECT"


@pytest.mark.asyncio
@pytest.mark.parametrize("frontend", ["gateway", "inspected"])
async def test_get_permission_does_not_authorize_extended_connect(tmp_path, tls_contexts, frontend):
    async with websocket_peer(tls_contexts[0]) as peer:
        context = (
            gateway_for(tmp_path, peer.port, tls_contexts[1])
            if frontend == "gateway"
            else websocket_proxy_for(
                tmp_path, peer.port, tls_contexts[1], rules={"methods": ["GET"]}
            )
        )
        async with context as runtime:
            async with extended_client(runtime, frontend) as client:
                before = list(runtime.resolutions)
                assert await extended_connect(client, 1, runtime, frontend=frontend) == 403
                assert not peer.requests and runtime.resolutions == before


@pytest.mark.asyncio
async def test_extended_connect_reset_preserves_pending_http_and_new_websocket(
    tmp_path, tls_contexts
):
    release = asyncio.Event()
    async with websocket_peer(tls_contexts[0]) as peer:
        async with upstream(tls_contexts[0], response_body=b"sibling-http", wait=release) as (
            port,
            seen,
        ):
            policy = network(peer.port, methods=["CONNECT"], pathPrefixes=["/allowed"])
            policy["rules"].append({**network(port, methods=["GET"])["rules"][0], "id": "http"})
            async with gateway_for(tmp_path, peer.port, tls_contexts[1], policy=policy) as runtime:
                http_route = await runtime.gateway.bind_rule(runtime.owner, "http")
                async with extended_client(runtime) as client:
                    assert await extended_connect(client, 1, runtime, "allowed/cancel") == 200
                    first = frame_stream(1)
                    first.protocol.send_text(b"one mutation")
                    await flush_frames(client, first)
                    assert (await receive_frame(client, first, OP_TEXT)).data == b"one mutation"
                    await send_route(client, 3, http_route, "sibling")
                    async with asyncio.timeout(3):
                        while not seen:
                            await asyncio.sleep(0.001)
                    client.protocol.reset_stream(1, error_code=ErrorCodes.CANCEL)
                    await client.flush()
                    entry = await asyncio.wait_for(peer.closed.get(), 2)
                    assert entry.connection.close_code != 1000
                    await await_audit(runtime.owner, {audited("/allowed/cancel", "unknown")})
                    release.set()
                    sibling = await completed(client, 3)
                    assert sibling["status"] == 200 and sibling["body"] == b"sibling-http"
                    assert await extended_connect(client, 5, runtime, "allowed/new") == 200
                    replacement = frame_stream(5)
                    replacement.protocol.send_text(b"new stream")
                    await flush_frames(client, replacement)
                    assert (await receive_frame(client, replacement, OP_TEXT)).data == b"new stream"
                    await close_frames(client, replacement)
                await asyncio.wait_for(peer.closed.get(), 2)
                assert len(peer.requests) == 2 and len(seen) == 1
                assert [entry.messages for entry in peer.requests] == [
                    ["one mutation"],
                    ["new stream"],
                ]
                await await_audit(runtime.owner, {audited("/allowed/new", "success")})


@pytest.mark.asyncio
async def test_extended_gateway_identity_phase_and_path_are_pinned_without_replay(
    tmp_path, tls_contexts
):
    async with websocket_peer(tls_contexts[0]) as peer:
        policy = network(peer.port, methods=["CONNECT"], pathPrefixes=["/allowed"])
        async with gateway_for(tmp_path, peer.port, tls_contexts[1], policy=policy) as runtime:
            async with owner_for(tmp_path, network=policy, node="other") as other:
                other_route = await runtime.gateway.bind_rule(other, "api")
                async with extended_client(runtime) as client:
                    assert await extended_connect(client, 1, runtime, "allowed/first") == 200
                    first = frame_stream(1)
                    first.protocol.send_text(b"first mutation")
                    await flush_frames(client, first)
                    assert (await receive_frame(client, first, OP_TEXT)).data == b"first mutation"
                    before = list(runtime.resolutions)
                    assert await extended_connect(client, 3, runtime, route=other_route) in {
                        401,
                        403,
                    }
                    assert await extended_connect(client, 5, runtime, authority="other.test") == 400
                    assert await extended_connect(client, 7, runtime, "outside") == 403
                    assert len(peer.requests) == 1 and runtime.resolutions == before
                    await runtime.owner.lock_network("user")
                    await client.receive_until(lambda: client.closed)
                    assert client.closed
                    entry = await asyncio.wait_for(peer.closed.get(), 2)
                    assert entry.connection.close_code != 1000
                events = await await_audit(runtime.owner, {audited("/allowed/first", "unknown")})
                receipt = request_events(events, "/allowed/first")
                assert [event["result"] for event in reversed(receipt)] == ["begin", "unknown"]
                assert len({event["operation_id"] for event in receipt}) == 1
                await runtime.owner.clear_lock("user")
                fresh = await runtime.gateway.bind_rule(runtime.owner, "api")
                async with extended_client(runtime) as client:
                    assert await extended_connect(client, 1, runtime) == 401
                    assert (
                        await extended_connect(client, 3, runtime, "allowed/fresh", route=fresh)
                        == 200
                    )
                    fresh_stream = frame_stream(3)
                    fresh_stream.protocol.send_text(b"fresh epoch")
                    await flush_frames(client, fresh_stream)
                    assert (
                        await receive_frame(client, fresh_stream, OP_TEXT)
                    ).data == b"fresh epoch"
                    await close_frames(client, fresh_stream)
                await asyncio.wait_for(peer.closed.get(), 2)
                assert len(peer.requests) == 2
                await await_audit(runtime.owner, {audited("/allowed/fresh", "success")})


@pytest.mark.asyncio
async def test_outer_h2_connect_carries_inner_tls_h2_extended_websocket(tmp_path, tls_contexts):
    async with websocket_peer(tls_contexts[0]) as peer:
        policy = network(peer.port, methods=["CONNECT", "GET"], pathPrefixes=["/allowed"])
        async with gateway_for(tmp_path, peer.port, tls_contexts[1], policy=policy) as runtime:
            async with outer_client(runtime) as outer:
                assert await outer_connect(outer, 1, runtime) == 200
                tls = await BioClient(outer, 1, trust_proxy(runtime), "h2").handshake()
                assert tls.tls.selected_alpn_protocol() == "h2"
                # InnerH2 needs a reader and flush; the existing BIO peer owns
                # TLS encoding and the outer CONNECT DATA stream.
                reader = SimpleNamespace(read=lambda _size: tls.read())
                inner = InnerH2(reader, None, f"api.test:{peer.port}")

                async def flush_inner():
                    await tls.write(inner.protocol.data_to_send())

                inner.flush = flush_inner
                await inner.flush()
                await prepare_extended(inner)
                assert (
                    await extended_connect(
                        inner, 1, runtime, "allowed/nested", frontend="inspected"
                    )
                    == 200
                )
                headers = inner.response_headers[1]
                assert headers["sec-websocket-protocol"] == "chat"
                assert "sec-websocket-accept" not in headers and "upgrade" not in headers
                stream = frame_stream(1)
                stream.protocol.send_text(b"outer h2, inner h2, websocket")
                await flush_frames(inner, stream)
                assert (
                    await receive_frame(inner, stream, OP_TEXT)
                ).data == b"outer h2, inner h2, websocket"
                await close_frames(inner, stream)
                await tls.close()
                await outer.receive_until(lambda: outer.responses[1]["ended"])
                assert outer.responses[1]["reset"] is None and not outer.closed
            entry = await asyncio.wait_for(peer.closed.get(), 2)
            assert len(peer.requests) == 1 and entry.connection.close_code == 1000
            assert entry.alpn == "http/1.1" and entry.request.path == "/allowed/nested"
            assert entry.messages == ["outer h2, inner h2, websocket"]
            assert entry.request.headers["Authorization"] == "Bearer private-sentinel"
            assert "Proxy-Authorization" not in entry.request.headers
            events = await await_audit(runtime.owner, {audited("/allowed/nested", "success")})
            receipt = request_events(events, "/allowed/nested")
            assert receipt[0]["method"] == "CONNECT"
            assert len({event["operation_id"] for event in receipt}) == 1


@pytest.mark.asyncio
async def test_outer_h2_connect_carries_inner_tls_h1_websocket(tmp_path, tls_contexts):
    async with websocket_peer(tls_contexts[0]) as peer:
        async with gateway_for(tmp_path, peer.port, tls_contexts[1]) as runtime:
            async with outer_client(runtime) as outer:
                assert await outer_connect(outer, 1, runtime) == 200
                tls = await BioClient(outer, 1, trust_proxy(runtime), "http/1.1").handshake()
                codec = ClientProtocol(
                    parse_uri(f"wss://api.test:{peer.port}/allowed/nested-h1"),
                    subprotocols=["chat"],
                )
                pending = []

                async def flush():
                    for data in codec.data_to_send():
                        if data:
                            await tls.write(data)

                async def event():
                    while not pending:
                        data = await tls.read()
                        assert data
                        codec.receive_data(data)
                        assert codec.handshake_exc is None and codec.parser_exc is None
                        pending.extend(codec.events_received())
                        await flush()
                    return pending.pop(0)

                codec.send_request(codec.connect())
                await flush()
                response = await event()
                assert isinstance(response, Response) and response.status_code == 101
                assert codec.subprotocol == "chat"
                codec.send_text(b"outer h2, inner h1, websocket")
                await flush()
                echoed = await event()
                assert echoed.opcode == OP_TEXT and echoed.data == b"outer h2, inner h1, websocket"
                codec.send_close(1000, "nested complete")
                await flush()
                assert (await event()).opcode == OP_CLOSE
                assert codec.close_rcvd.code == 1000
                await tls.close()
                await outer.receive_until(lambda: outer.responses[1]["ended"])
                assert outer.responses[1]["reset"] is None and not outer.closed
            entry = await asyncio.wait_for(peer.closed.get(), 2)
            assert entry.connection.close_code == 1000 and len(peer.requests) == 1
            assert entry.messages == ["outer h2, inner h1, websocket"]
            assert entry.request.headers["Authorization"] == "Bearer private-sentinel"
            assert "Proxy-Authorization" not in entry.request.headers
            events = await await_audit(runtime.owner, {audited("/allowed/nested-h1", "success")})
            receipt = request_events(events, "/allowed/nested-h1")
            assert receipt[0]["method"] == "GET"
            assert len({value["operation_id"] for value in receipt}) == 1

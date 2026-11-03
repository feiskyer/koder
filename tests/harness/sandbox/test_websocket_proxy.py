"""Native WebSocket clients cross both inspected HTTPS proxy TLS layers."""

from __future__ import annotations

import asyncio
import json
import ssl
from contextlib import AsyncExitStack, asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock
from urllib.parse import quote, urlsplit

import pytest
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed, InvalidStatus

from koder_agent.harness.sandbox.egress import EgressDeniedError, EgressGate, RequestIntent
from tests.harness.sandbox.test_egress import MemoryVault, binding, network, owner_for
from tests.harness.sandbox.test_egress import tls_contexts as tls_contexts
from tests.harness.sandbox.test_http2_egress import h2_peer
from tests.harness.sandbox.test_http2_proxy import (
    audited,
    await_audit,
    httpx_client,
    proxy_for,
    proxy_trust,
)


@asynccontextmanager
async def websocket_peer(tls, *, invalid=None, welcome=False):
    requests, closed = [], asyncio.Queue()

    def request_received(connection, request):
        requests.append(
            SimpleNamespace(
                connection=connection,
                request=request,
                alpn=connection.transport.get_extra_info("ssl_object").selected_alpn_protocol(),
                messages=[],
                pong=False,
            )
        )

    def response_prepared(connection, request, response):
        response.headers["X-Upstream"] = "inspected"
        response.headers["Authorization"] = "private-response-auth"
        response.headers["Proxy-Authorization"] = "private-response-proxy"
        response.headers["Set-Cookie"] = "login=private-cookie; Path=/"
        if invalid == "accept":
            del response.headers["Sec-WebSocket-Accept"]
            response.headers["Sec-WebSocket-Accept"] = "invalid-accept"
        elif invalid == "subprotocol":
            del response.headers["Sec-WebSocket-Protocol"]
            response.headers["Sec-WebSocket-Protocol"] = "not-offered"
        return response

    async def handler(connection):
        entry = next(item for item in requests if item.connection is connection)
        try:
            if welcome:
                # A code point split across frames must survive both directions.
                await connection.send([b"\xe4", b"\xbd\xa0", b"\xe5\xa5", b"\xbd"], text=True)
                pong = await connection.ping(b"upstream-probe")
                await asyncio.wait_for(pong, 2)
                entry.pong = True
            async for message in connection:
                entry.messages.append(message)
                await connection.send(message)
        except ConnectionClosed:
            pass
        finally:
            await connection.wait_closed()
            closed.put_nowait(entry)

    async with serve(
        handler,
        "127.0.0.1",
        0,
        ssl=tls,
        compression=None,
        subprotocols=["chat"],
        process_request=request_received,
        process_response=response_prepared,
        ping_interval=None,
        open_timeout=3,
        close_timeout=0.5,
    ) as server:
        yield SimpleNamespace(
            port=server.sockets[0].getsockname()[1], requests=requests, closed=closed
        )


def websocket_client(runtime, path="/allowed"):
    endpoint = urlsplit(runtime.endpoint)
    username = quote(runtime.access.username, safe="")
    password = quote(runtime.access.password, safe="")
    inner_tls = proxy_trust(runtime)
    inner_tls.set_alpn_protocols(["http/1.1"])
    return connect(
        f"wss://api.test:{runtime.port}{path}",
        proxy=f"{endpoint.scheme}://{username}:{password}@{endpoint.netloc}",
        proxy_ssl=proxy_trust(runtime),
        ssl=inner_tls,
        subprotocols=["chat"],
        ping_interval=None,
        open_timeout=3,
        close_timeout=0.5,
    )


def websocket_proxy_for(tmp_path, port, tls, **options):
    return proxy_for(
        tmp_path,
        port,
        tls,
        websocket_ssl_context=ssl.create_default_context(cafile=str(tmp_path / "cert.pem")),
        **options,
    )


def request_events(events, path):
    digest, _ = audited(path, "")
    return [
        event
        for event in events
        if event["kind"] == "network_request" and event["path_digest"] == digest
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("upstream_alpn", ["http/1.1", None])
async def test_native_client_preserves_messages_control_frames_and_host_auth(
    tmp_path, tls_contexts, upstream_alpn
):
    tls_contexts[0].set_alpn_protocols([upstream_alpn] if upstream_alpn else [])
    async with websocket_peer(tls_contexts[0], welcome=True) as peer:
        async with websocket_proxy_for(
            tmp_path,
            peer.port,
            tls_contexts[1],
            bindings=[binding(kind="host_auth")],
            rules={"methods": ["GET"], "pathPrefixes": ["/allowed"], "queryKeys": ["q"]},
        ) as runtime:
            async with asyncio.timeout(5):
                async with websocket_client(runtime, "/allowed?q=1") as client:
                    tls = client.transport.get_extra_info("ssl_object")
                    assert tls.selected_alpn_protocol() == "http/1.1"
                    assert client.subprotocol == "chat"
                    assert client.response.status_code == 101
                    assert client.response.headers["X-Upstream"] == "inspected"
                    for header in ("Authorization", "Proxy-Authorization", "Set-Cookie"):
                        assert header not in client.response.headers
                    assert await client.recv() == "你好"
                    for message in ("text-message", b"\x00\xffbinary"):
                        await client.send(message)
                        assert await client.recv() == message
                    await client.send([b"\xe4", b"\xbd\xa0", b"\xe5\xa5", b"\xbd"], text=True)
                    assert await client.recv() == "你好"
                    pong = await client.ping(b"client-probe")
                    await pong
                    await client.close(code=1000, reason="finished")
                    assert client.close_code == 1000 and client.close_reason == "finished"
                entry = await peer.closed.get()
                assert entry.connection.close_code == 1000
                assert entry.connection.close_reason == "finished"
            assert len(peer.requests) == 1 and entry.alpn == upstream_alpn and entry.pong
            assert entry.request.path == "/allowed?q=1"
            assert entry.messages == ["text-message", b"\x00\xffbinary", "你好"]
            assert entry.request.headers["Authorization"] == "Bearer private-sentinel"
            assert "Proxy-Authorization" not in entry.request.headers
            assert runtime.access.password not in entry.request.serialize().decode()
            events = await await_audit(runtime.owner, {audited("/allowed", "success")})
            receipt = request_events(events, "/allowed")
            assert [event["result"] for event in reversed(receipt)] == ["begin", "success"]
            assert receipt[0]["request_bytes"] > len(entry.request.serialize())
            assert receipt[0]["response_bytes"] > len("你好".encode())
            assert "private-sentinel" not in json.dumps(events)
            assert "private-cookie" not in json.dumps(events)


@pytest.mark.asyncio
async def test_path_and_query_denials_never_send_an_upstream_handshake(tmp_path, tls_contexts):
    async with websocket_peer(tls_contexts[0]) as peer:
        async with websocket_proxy_for(
            tmp_path,
            peer.port,
            tls_contexts[1],
            rules={"methods": ["GET"], "pathPrefixes": ["/allowed"], "queryKeys": ["q"]},
        ) as runtime:
            for path in ("/outside?q=1", "/allowed?forbidden=1"):
                with pytest.raises(InvalidStatus) as error:
                    async with websocket_client(runtime, path):
                        pytest.fail("A denied WebSocket handshake was accepted")
                assert error.value.response.status_code == 403
            assert not peer.requests


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid", ["accept", "subprotocol"])
async def test_invalid_upstream_handshake_never_reaches_client(tmp_path, tls_contexts, invalid):
    async with websocket_peer(tls_contexts[0], invalid=invalid) as peer:
        async with websocket_proxy_for(tmp_path, peer.port, tls_contexts[1]) as runtime:
            with pytest.raises(InvalidStatus) as error:
                async with websocket_client(runtime):
                    pytest.fail("An invalid upstream handshake was accepted")
            assert error.value.response.status_code in {403, 502}
            entry = await asyncio.wait_for(peer.closed.get(), 3)
            assert len(peer.requests) == 1 and not entry.messages
            events = await await_audit(runtime.owner, {audited("/allowed", "unknown")})
            assert len(request_events(events, "/allowed")) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("revoke", ["owner", "ancestor"])
async def test_revocation_after_first_message_closes_both_peers_without_replay(
    tmp_path, tls_contexts, revoke
):
    async with websocket_peer(tls_contexts[0]) as peer:
        async with AsyncExitStack() as stack:
            parent = None
            if revoke == "ancestor":
                parent = await stack.enter_async_context(
                    owner_for(tmp_path, network=network(peer.port), node="parent")
                )
            runtime = await stack.enter_async_context(
                websocket_proxy_for(tmp_path, peer.port, tls_contexts[1], parent=parent)
            )
            async with asyncio.timeout(5):
                async with websocket_client(runtime, "/mutating") as client:
                    await client.send("first-mutation")
                    assert await client.recv() == "first-mutation"
                    (parent or runtime.owner).revoke_access("synthetic_websocket_revoke")
                    with pytest.raises(ConnectionClosed):
                        await client.recv()
                    await client.wait_closed()
                    assert client.close_code != 1000
                    entry = await peer.closed.get()
                    assert entry.connection.close_code != 1000
            assert len(peer.requests) == 1 and entry.messages == ["first-mutation"]
            events = await await_audit(runtime.owner, {audited("/mutating", "unknown")})
            receipt = request_events(events, "/mutating")
            assert [event["result"] for event in reversed(receipt)] == ["begin", "unknown"]
            assert len({event["operation_id"] for event in receipt}) == 1


@pytest.mark.asyncio
async def test_wire_limit_includes_handshake_and_releases_concurrent_request_slot(
    tmp_path, tls_contexts
):
    async with websocket_peer(tls_contexts[0]) as peer:
        async with websocket_proxy_for(
            tmp_path,
            peer.port,
            tls_contexts[1],
            rules={"maxRequestBytes": 1024, "maxConcurrentRequests": 1},
        ) as runtime:
            async with asyncio.timeout(5):
                async with websocket_client(runtime, "/too-large") as client:
                    assert len(peer.requests) == 1
                    assert len(peer.requests[0].request.serialize()) < 1024
                    with pytest.raises(InvalidStatus) as error:
                        async with websocket_client(runtime, "/busy"):
                            pytest.fail("A live WebSocket did not hold its request slot")
                    assert error.value.response.status_code == 403
                    assert len(peer.requests) == 1
                    # The payload alone fits; handshake and frame wire bytes do not.
                    await client.send(b"x" * 1000)
                    with pytest.raises(ConnectionClosed):
                        await client.recv()
                    await client.wait_closed()
                    entry = await peer.closed.get()
                    assert not entry.messages
                events = await await_audit(runtime.owner, {audited("/too-large", "unknown")})
                receipt = request_events(events, "/too-large")
                assert receipt[0]["reason"] == "websocket_request_too_large"
                async with websocket_client(runtime, "/released") as replacement:
                    await replacement.send("small")
                    assert await replacement.recv() == "small"
                    await replacement.close()
                replacement_entry = await peer.closed.get()
            assert len(peer.requests) == 2 and replacement_entry.messages == ["small"]
            await await_audit(runtime.owner, {audited("/released", "success")})


@pytest.mark.asyncio
async def test_separate_tls_contexts_select_h1_websocket_without_downgrading_http2(
    tmp_path, tls_contexts
):
    async with h2_peer(tls_contexts[0]) as http_peer:
        async with websocket_peer(tls_contexts[0]) as ws_peer:
            # Both real listeners offer H2 first; each client must select its own protocol.
            tls_contexts[0].set_alpn_protocols(["h2", "http/1.1"])
            policy = network(ws_peer.port)
            policy["rules"].append({**network(http_peer.port)["rules"][0], "id": "http"})
            async with websocket_proxy_for(
                tmp_path, ws_peer.port, tls_contexts[1], policy=policy
            ) as runtime:
                async with asyncio.timeout(5):
                    async with websocket_client(runtime) as client:
                        await client.send("separate TLS authority")
                        assert await client.recv() == "separate TLS authority"
                        assert ws_peer.requests[0].alpn == "http/1.1"
                        async with httpx_client(runtime) as http:
                            response = await http.get(f"https://api.test:{http_peer.port}/http2")
                            assert response.http_version == "HTTP/2"
                            assert response.status_code == 200 and response.content == b"ok"
                        assert len(http_peer.requests) == 1
                        assert http_peer.requests[0]["alpn"] == "h2"
                        await client.close()
                    await ws_peer.closed.get()
                await await_audit(
                    runtime.owner, {audited("/allowed", "success"), audited("/http2", "success")}
                )


@pytest.mark.asyncio
async def test_custom_tls_requires_explicit_wss_context_before_dns_or_credentials(
    tmp_path, tls_contexts
):
    async with websocket_peer(tls_contexts[0]) as peer:
        async with owner_for(
            tmp_path, network=network(peer.port), bindings=[binding(kind="host_auth")]
        ) as owner:
            resolver = AsyncMock(return_value=("127.0.0.1",))
            vault = MemoryVault()
            vault.get = AsyncMock(wraps=vault.get)
            gate = EgressGate(vault, ssl_context=tls_contexts[1], resolver=resolver)
            request = RequestIntent(
                "GET",
                f"https://api.test:{peer.port}/allowed",
                (
                    ("Host", f"api.test:{peer.port}"),
                    ("Connection", "Upgrade"),
                    ("Upgrade", "websocket"),
                    ("Sec-WebSocket-Version", "13"),
                    ("Sec-WebSocket-Key", "dGhlIHNhbXBsZSBub25jZQ=="),
                ),
            )
            try:
                with pytest.raises(EgressDeniedError, match="websocket_tls_context_required"):
                    async with gate.websocket(
                        owner,
                        request,
                        object(),
                        max_request_bytes=4096,
                        max_response_bytes=4096,
                    ):
                        pytest.fail("A custom HTTP context was reused for WSS")
                resolver.assert_not_awaited()
                vault.get.assert_not_awaited()
                assert not peer.requests
            finally:
                await gate.aclose()


def test_websocket_tls_context_cannot_alias_http_or_disable_verification(tls_contexts):
    with pytest.raises(ValueError, match="separate SSL context"):
        EgressGate(
            MemoryVault(), ssl_context=tls_contexts[1], websocket_ssl_context=tls_contexts[1]
        )
    insecure = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    insecure.check_hostname = False
    insecure.verify_mode = ssl.CERT_NONE
    with pytest.raises(ValueError, match="certificate and hostname verification"):
        EgressGate(MemoryVault(), ssl_context=tls_contexts[1], websocket_ssl_context=insecure)

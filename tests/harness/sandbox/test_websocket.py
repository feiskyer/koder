"""Real loopback WS peers exercise the Gate-owned Sans-I/O relay."""

from __future__ import annotations

import asyncio
import struct
from contextlib import asynccontextmanager
from types import SimpleNamespace

import h11
import pytest
from websockets.asyncio.client import connect
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

from koder_agent.harness.sandbox.websocket import WebSocketError, WebSocketRelay
from tests.harness.sandbox.test_egress import tls_contexts as tls_contexts


@asynccontextmanager
async def aiohttp_peer(state, tls, reply_close):
    from aiohttp import WSMsgType, web

    async def handle(request):
        websocket = web.WebSocketResponse(
            protocols=["chat"], autoping=False, autoclose=False, compress=False
        )
        await websocket.prepare(request)
        while True:
            message = await websocket.receive()
            if message.type == WSMsgType.TEXT:
                state.seen.append(message.data)
                await websocket.send_str(message.data)
                await websocket.ping(b"upstream-ping")
            elif message.type == WSMsgType.PONG:
                state.pongs.append(bytes(message.data))
            elif message.type == WSMsgType.PING:
                await websocket.pong(message.data)
            else:
                if message.type == WSMsgType.CLOSE:
                    state.peer_close_received = message.data
                    if reply_close:
                        await websocket.close(code=message.data)
                    else:
                        request.transport.abort()
                state.peer_close_code = websocket.close_code
                return websocket

    app = web.Application()
    app.router.add_get("/echo", handle)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0, ssl_context=tls).start()
    try:
        yield runner.addresses[0][1]
    finally:
        await runner.cleanup()


@asynccontextmanager
async def bridge(
    *,
    request_limit=16384,
    response_limit=16384,
    idle=1,
    timeout=3,
    aiohttp_tls=None,
    check_pause=0,
    reply_close=True,
    redactor=None,
):
    state = SimpleNamespace(
        seen=[], pongs=[], results=[], tasks=set(), done=asyncio.Event(), writes=0
    )

    async def upstream(connection):
        try:
            async for value in connection:
                state.seen.append(value)
                if isinstance(value, str) and value.startswith("close:"):
                    await connection.close(1000, value.removeprefix("close:"))
                    return
                await connection.send(value)
        except ConnectionClosed:
            pass

    async def check():
        if check_pause:
            await asyncio.sleep(check_pause)

    def writing():
        state.writes += 1

    peer_context = (
        aiohttp_peer(state, aiohttp_tls[0], reply_close)
        if aiohttp_tls
        else serve(upstream, "127.0.0.1", 0, subprotocols=["chat"], compression=None)
    )
    async with peer_context as peer:
        port = peer if aiohttp_tls else peer.sockets[0].getsockname()[1]

        async def downstream(reader, writer):
            task = asyncio.current_task()
            state.tasks.add(task)
            upstream_writer = None
            relay = None
            error = None
            try:
                opening = await reader.readuntil(b"\r\n\r\n")
                protocol = h11.Connection(h11.SERVER)
                protocol.receive_data(opening)
                request = protocol.next_event()
                assert isinstance(request, h11.Request)
                relay = WebSocketRelay(
                    request.method.decode(),
                    f"https://api.test:{port}/echo"
                    if aiohttp_tls
                    else f"http://127.0.0.1:{port}/echo",
                    tuple((k.decode(), v.decode()) for k, v in request.headers),
                )
                state.relay = relay
                relay.redactor = redactor
                relay.prepare_request((("x-prepared", "yes"),))
                upstream_reader, upstream_writer = await asyncio.open_connection(
                    "127.0.0.1",
                    port,
                    **(
                        {"ssl": aiohttp_tls[1], "server_hostname": "api.test"}
                        if aiohttp_tls
                        else {}
                    ),
                )
                await relay.open(
                    upstream_reader,
                    upstream_writer,
                    deadline=asyncio.get_running_loop().time() + timeout,
                    read_timeout=idle,
                    check=check,
                    on_write=writing,
                    max_request_bytes=request_limit,
                    max_response_bytes=response_limit,
                    max_header_bytes=8192,
                )
                # The Gate removes these before handing application headers back.
                relay.headers = tuple(
                    (k, v)
                    for k, v in relay.headers
                    if k.lower() not in {"connection", "upgrade"}
                    and not k.lower().startswith("sec-websocket-")
                )
                await relay.relay(reader, writer)
            except BaseException as exc:
                error = exc
            finally:
                for stream in (writer, upstream_writer):
                    if stream is not None:
                        stream.close()
                await asyncio.gather(
                    *(
                        stream.wait_closed()
                        for stream in (writer, upstream_writer)
                        if stream is not None
                    ),
                    return_exceptions=True,
                )
                state.results.append((relay, error))
                state.tasks.discard(task)
                state.done.set()

        listener = await asyncio.start_server(downstream, "127.0.0.1", 0)
        state.uri = f"ws://127.0.0.1:{listener.sockets[0].getsockname()[1]}/echo"
        try:
            yield state
        finally:
            listener.close()
            await listener.wait_closed()
            for task in tuple(state.tasks):
                task.cancel()
            await asyncio.gather(*state.tasks, return_exceptions=True)
    assert not [
        task for task in asyncio.all_tasks() if task.get_name().startswith("sandbox-websocket-")
    ]


def opening():
    return (
        ("Host", "api.test"),
        ("Connection", "Upgrade, X-Private-Hop"),
        ("Upgrade", "websocket"),
        ("Sec-WebSocket-Key", "dGhlIHNhbXBsZSBub25jZQ=="),
        ("Sec-WebSocket-Version", "13"),
        ("X-Private-Hop", "discard-me"),
        ("Proxy-Authorization", "synthetic-proxy"),
        ("Sec-WebSocket-Protocol", "chat"),
    )


def test_preparation_keeps_gate_owned_hop_context_and_uses_an_independent_key():
    relay = WebSocketRelay("GET", "https://api.test/echo", opening())
    assert ("Connection", "Upgrade, X-Private-Hop") in relay.application_headers
    assert ("X-Private-Hop", "discard-me") in relay.application_headers
    assert ("Proxy-Authorization", "synthetic-proxy") in relay.application_headers
    assert not any(
        k.lower().startswith("sec-websocket-") or k.lower() == "upgrade"
        for k, _ in relay.application_headers
    )
    headers = dict(relay.prepare_request((("Authorization", "Bearer host-only"),)))
    assert headers["Authorization"] == "Bearer host-only"
    assert headers["Sec-WebSocket-Key"] != "dGhlIHNhbXBsZSBub25jZQ=="
    assert headers["Sec-WebSocket-Protocol"] == "chat"
    assert "Proxy-Authorization" not in headers and "X-Private-Hop" not in headers
    with pytest.raises(WebSocketError, match="invalid_websocket_handshake"):
        WebSocketRelay("POST", "https://api.test/echo", opening())


@pytest.mark.asyncio
async def test_fragmented_utf8_binary_ping_and_bilateral_normal_close():
    async with bridge() as state:
        async with connect(
            state.uri, subprotocols=["chat"], compression=None, proxy=None
        ) as client:
            assert client.subprotocol == "chat"
            await client.send([b"\xe4", b"\xbd\xa0"], text=True)
            assert await client.recv() == "你"
            await client.send(b"binary")
            assert await client.recv() == b"binary"
            await (await client.ping(b"alive"))
            await client.close(1000, "finished")
        await asyncio.wait_for(state.done.wait(), 1)
        relay, error = state.results[0]
        assert error is None and relay.complete and state.writes == 1
        assert state.seen == ["你", b"binary"]
        assert relay.request_bytes > len("你".encode()) + 6 and relay.received_bytes > 6


@pytest.mark.asyncio
async def test_invalid_utf8_never_reaches_application_and_has_fixed_failure_reason():
    async with bridge() as state:
        async with connect(
            state.uri, subprotocols=["chat"], compression=None, proxy=None
        ) as client:
            await client.send(b"\xff", text=True)
            with pytest.raises(ConnectionClosed) as exc:
                await client.recv()
            assert exc.value.rcvd.code == 1007
        await asyncio.wait_for(state.done.wait(), 1)
        relay, error = state.results[0]
        assert isinstance(error, WebSocketError) and error.reason == "websocket_invalid_utf8"
        assert not relay.complete and not state.seen


@pytest.mark.asyncio
async def test_local_control_activity_keeps_idle_upstream_session_alive():
    async with bridge(idle=0.2) as state:
        async with connect(
            state.uri, subprotocols=["chat"], compression=None, proxy=None
        ) as client:
            for _ in range(4):
                await asyncio.sleep(0.1)
                await (await client.ping(b"local"))
            await client.send("still-open")
            assert await client.recv() == "still-open"
        await asyncio.wait_for(state.done.wait(), 1)
        assert state.results[0][1] is None and state.relay.complete


@pytest.mark.asyncio
async def test_total_deadline_is_not_extended_by_control_activity():
    async with bridge(idle=1, timeout=0.25) as state:
        async with connect(
            state.uri, subprotocols=["chat"], compression=None, proxy=None
        ) as client:
            await (await client.ping(b"first"))
            await asyncio.sleep(0.1)
            await (await client.ping(b"second"))
            await asyncio.wait_for(client.wait_closed(), 1)
        await asyncio.wait_for(state.done.wait(), 1)
        assert state.results[0][1].reason == "websocket_deadline_exceeded"
        assert not state.relay.complete


@pytest.mark.asyncio
async def test_request_wire_limit_includes_handshake_without_forwarding_oversized_message():
    async with bridge(request_limit=400) as state:
        async with connect(
            state.uri, subprotocols=["chat"], compression=None, proxy=None
        ) as client:
            await client.send(b"x" * 300)
            with pytest.raises(ConnectionClosed):
                await client.recv()
        await asyncio.wait_for(state.done.wait(), 1)
        assert state.results[0][1].reason == "websocket_request_too_large"
        assert state.relay.request_bytes > 400 and not state.seen and not state.relay.complete


@pytest.mark.asyncio
async def test_policy_close_is_not_a_successful_session():
    async with bridge() as state:
        async with connect(
            state.uri, subprotocols=["chat"], compression=None, proxy=None
        ) as client:
            await client.close(1008, "private-peer-reason")
        await asyncio.wait_for(state.done.wait(), 1)
        assert state.results[0][1].reason == "websocket_abnormal_close"
        assert "private-peer-reason" not in str(state.results[0][1])
        assert not state.relay.complete


@pytest.mark.asyncio
async def test_declared_oversized_frame_is_rejected_before_payload_is_received():
    async with bridge(request_limit=1024) as state:
        async with connect(
            state.uri, subprotocols=["chat"], compression=None, proxy=None
        ) as client:
            client.transport.write(b"\x82\xfe" + struct.pack("!H", 2048) + b"\0" * 4)
            with pytest.raises(ConnectionClosed) as exc:
                await client.recv()
            assert exc.value.rcvd.code == 1009
        await asyncio.wait_for(state.done.wait(), 1)
        assert state.results[0][1].reason == "websocket_frame_or_message_too_large"
        assert state.relay.request_bytes < 1024 and not state.seen and not state.relay.complete


@pytest.mark.asyncio
async def test_aiohttp_tls_fast_close_completes_after_both_normal_closes(tls_contexts):
    async with bridge(aiohttp_tls=tls_contexts, check_pause=0.002) as state:
        async with connect(
            state.uri, subprotocols=["chat"], compression=None, proxy=None
        ) as client:
            await client.send("normal")
            assert await client.recv() == "normal"
            await (await client.ping(b"downstream-ping"))
            await client.close(1000, "finished")
            assert client.close_code == 1000
        await asyncio.wait_for(state.done.wait(), 2)
        relay, error = state.results[0]
        assert state.peer_close_received == state.peer_close_code == 1000
        assert state.pongs == [b"upstream-ping"]
        assert error is None and relay.complete


@pytest.mark.asyncio
async def test_aiohttp_tls_disconnect_without_close_reply_remains_unknown(tls_contexts):
    async with bridge(aiohttp_tls=tls_contexts, check_pause=0.002, reply_close=False) as state:
        async with connect(
            state.uri, subprotocols=["chat"], compression=None, proxy=None
        ) as client:
            await client.send("normal")
            assert await client.recv() == "normal"
            await client.close(1000, "finished")
            assert client.close_code == 1000
        await asyncio.wait_for(state.done.wait(), 2)
        relay, error = state.results[0]
        assert state.peer_close_received == 1000
        assert isinstance(error, WebSocketError) and not relay.complete
        assert relay._upstream.close_rcvd is None

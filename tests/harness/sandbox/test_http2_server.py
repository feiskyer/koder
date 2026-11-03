"""Native h2 peers exercise inbound stream scheduling and lifetime ownership."""

from __future__ import annotations

import asyncio
import ssl
from collections import Counter, defaultdict
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from h2.config import H2Configuration
from h2.connection import H2Connection
from h2.events import (
    ConnectionTerminated,
    DataReceived,
    InformationalResponseReceived,
    ResponseReceived,
    StreamEnded,
    StreamReset,
)
from h2.settings import SettingCodes, Settings

from koder_agent.harness.sandbox.http2_server import (
    Http2StreamError,
    Http2TunnelHandler,
    serve_http2,
)
from tests.harness.sandbox.test_egress import tls_contexts as tls_contexts


class Peer:
    def __init__(self, reader, writer, window):
        self.reader, self.writer = reader, writer
        self.protocol = H2Connection(config=H2Configuration(client_side=True, header_encoding=None))
        self.protocol.local_settings = Settings(
            client=True, initial_values={SettingCodes.INITIAL_WINDOW_SIZE: window}
        )
        self.status, self.body, self.ended, self.reset = {}, defaultdict(bytearray), set(), set()
        self.interim, self.goaway = [], None
        self.auto_ack = False
        self.headers = {}

    def request(self, identifier, *, end=True, headers=()):
        self.protocol.send_headers(
            identifier,
            [
                (b":method", b"POST"),
                (b":scheme", b"https"),
                (b":authority", b"api.test"),
                (b":path", b"/"),
                *headers,
            ],
            end_stream=end,
        )

    async def flush(self):
        self.writer.write(self.protocol.data_to_send())
        await self.writer.drain()

    async def until(self, condition):
        async with asyncio.timeout(2):
            while not condition():
                payload = await self.reader.read(16384)
                assert payload, "HTTP/2 connection ended before expected event"
                for event in self.protocol.receive_data(payload):
                    if isinstance(event, ResponseReceived):
                        self.headers[event.stream_id] = dict(event.headers)
                        self.status[event.stream_id] = int(dict(event.headers)[b":status"])
                    elif isinstance(event, InformationalResponseReceived):
                        self.interim.append((event.stream_id, int(dict(event.headers)[b":status"])))
                    elif isinstance(event, DataReceived):
                        self.body[event.stream_id].extend(event.data)
                        if self.auto_ack:
                            self.protocol.acknowledge_received_data(
                                event.flow_controlled_length, event.stream_id
                            )
                    elif isinstance(event, StreamEnded):
                        self.ended.add(event.stream_id)
                    elif isinstance(event, StreamReset):
                        self.reset.add(event.stream_id)
                    elif isinstance(event, ConnectionTerminated):
                        self.goaway = event
                await self.flush()


@asynccontextmanager
async def server(tls, on_headers, *, check=lambda: None, window=65535, **limits):
    state = SimpleNamespace(task=None, errors=[], accepted=asyncio.Event(), writer=None)

    async def handle(reader, writer):
        state.task, state.writer = asyncio.current_task(), writer
        state.accepted.set()
        try:
            await serve_http2(
                reader,
                writer,
                on_headers=on_headers,
                check=check,
                **{
                    "max_streams": 8,
                    "header_bytes": 16384,
                    "header_count": 100,
                    "body_bytes": 65536,
                    "body_timeout": 1,
                    **limits,
                },
            )
        except (asyncio.CancelledError, PermissionError) as exc:
            state.errors.append(exc)
        finally:
            writer.close()
            try:
                async with asyncio.timeout(1):
                    await writer.wait_closed()
            except (TimeoutError, ConnectionError, ssl.SSLError):
                pass

    tls[0].set_alpn_protocols(["h2"])
    tls[1].set_alpn_protocols(["h2"])
    listener = await asyncio.start_server(handle, "127.0.0.1", 0, ssl=tls[0])
    reader, writer = await asyncio.open_connection(
        "127.0.0.1", listener.sockets[0].getsockname()[1], ssl=tls[1], server_hostname="api.test"
    )
    peer = Peer(reader, writer, window)
    peer.protocol.initiate_connection()
    await peer.flush()
    await state.accepted.wait()
    try:
        yield peer, state
    finally:
        writer.close()
        try:
            async with asyncio.timeout(1):
                await writer.wait_closed()
        except (TimeoutError, ConnectionError, ssl.SSLError):
            pass
        listener.close()
        await listener.wait_closed()
        try:
            async with asyncio.timeout(1):
                await asyncio.shield(state.task)
        except TimeoutError:
            state.task.cancel()
            await asyncio.gather(state.task, return_exceptions=True)
            raise AssertionError("server did not finish after peer EOF") from None
    assert not [
        task
        for task in asyncio.all_tasks()
        if task.get_name().startswith(
            ("sandbox-http2-stream-", "sandbox-http2-server-read", "sandbox-http2-tunnel-close-")
        )
    ]


async def respond(responder, body=b"ok", *, timeout=2):
    deadline = asyncio.get_running_loop().time() + timeout
    await responder.send_headers(200, (("content-length", str(len(body))),), deadline=deadline)
    await responder.send_data(body, deadline=deadline)
    await responder.end_stream(deadline=deadline)


@pytest.mark.asyncio
async def test_parallel_streams_admit_at_headers_and_do_not_wait_for_slow_handler(tls_contexts):
    released, started = [], []
    hold = asyncio.Event()

    def admit(identifier, headers):
        assert dict(headers)[":authority"] == "api.test"

        async def handler(body, trailers, responder):
            started.append(identifier)
            if identifier == 1:
                await hold.wait()
            await respond(responder, b"reply" + str(identifier).encode() + body)

        return handler, lambda: released.append(identifier)

    async with server(tls_contexts, admit) as (peer, state):
        peer.request(1)
        peer.request(3)
        await peer.flush()
        await peer.until(lambda: 3 in peer.ended)
        assert set(started) == {1, 3} and 1 not in released
        hold.set()
        await peer.until(lambda: 1 in peer.ended)
    assert Counter(released) == {1: 1, 3: 1} and not state.errors


@pytest.mark.asyncio
async def test_rst_cancels_only_its_stream_and_releases_after_handler_unwinds(tls_contexts):
    events = []
    running = asyncio.Event()

    def admit(identifier, headers):
        async def handler(body, trailers, responder):
            events.append((identifier, "started"))
            if identifier == 3:
                running.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    await asyncio.sleep(0)
                    events.append((identifier, "unwound"))
            else:
                await respond(responder)

        return handler, lambda: events.append((identifier, "released"))

    async with server(tls_contexts, admit) as (peer, state):
        peer.request(1, end=False)
        peer.protocol.reset_stream(1)
        peer.request(3)
        await peer.flush()
        await asyncio.wait_for(running.wait(), 1)
        peer.protocol.reset_stream(3)
        peer.request(5)
        await peer.flush()
        await peer.until(lambda: 5 in peer.ended)
    assert (1, "started") not in events
    assert events.index((3, "unwound")) < events.index((3, "released"))
    assert Counter(identifier for identifier, kind in events if kind == "released") == {
        1: 1,
        3: 1,
        5: 1,
    }
    assert not state.errors


@pytest.mark.asyncio
async def test_expired_trailer_deadline_never_emits_successful_end(tls_contexts):
    released = []

    def admit(identifier, headers):
        async def handler(body, trailers, responder):
            if identifier == 1:
                deadline = asyncio.get_running_loop().time() + 1
                await responder.send_headers(200, (), deadline=deadline)
                await responder.send_data(b"first", deadline=deadline)
                await responder.end_stream(
                    deadline=asyncio.get_running_loop().time() - 1,
                    trailers=(("content-digest", "sha-256=:eA==:"),),
                )
            else:
                await respond(responder)

        return handler, lambda: released.append(identifier)

    async with server(tls_contexts, admit) as (peer, state):
        peer.request(1)
        peer.request(3)
        await peer.flush()
        await peer.until(lambda: (1 in peer.reset or 1 in peer.ended) and 3 in peer.ended)
        assert 1 not in peer.ended
        assert bytes(peer.body[1]) == b"first"
        assert bytes(peer.body[3]) == b"ok"
    assert Counter(released) == {1: 1, 3: 1} and not state.errors


@pytest.mark.asyncio
@pytest.mark.parametrize("resume", [True, False], ids=["window-update", "deadline"])
async def test_stream_window_stall_keeps_sibling_and_connection_usable(tls_contexts, resume):
    released = []

    def admit(identifier, headers):
        async def handler(body, trailers, responder):
            await respond(
                responder,
                b"x" * 64 if identifier == 1 else b"ok",
                timeout=0.2 if identifier == 1 and not resume else 2,
            )

        return handler, lambda: released.append(identifier)

    async with server(tls_contexts, admit, window=16) as (peer, state):
        peer.request(1)
        peer.request(3)
        await peer.flush()
        await peer.until(lambda: 3 in peer.ended)
        assert len(peer.body[1]) == 16 and 1 not in peer.ended
        assert bytes(peer.body[3]) == b"ok"
        if resume:
            peer.protocol.increment_flow_control_window(64, stream_id=1)
            await peer.flush()
            await peer.until(lambda: 1 in peer.ended)
            assert bytes(peer.body[1]) == b"x" * 64
        else:
            await peer.until(lambda: 1 in peer.reset)
            assert peer.reset == {1} and peer.ended == {3}
            assert len(peer.body[1]) == 16
            peer.request(5)
            await peer.flush()
            await peer.until(lambda: 5 in peer.ended)
            assert peer.status[5] == 200 and bytes(peer.body[5]) == b"ok"
    assert Counter(released) == ({1: 1, 3: 1} if resume else {1: 1, 3: 1, 5: 1})
    assert not state.errors


@pytest.mark.asyncio
async def test_limits_continue_and_body_timeout_do_not_shorten_handler_deadline(tls_contexts):
    admitted, handled, released = [], [], []

    def admit(identifier, headers):
        admitted.append(identifier)

        async def handler(body, trailers, responder):
            handled.append(identifier)
            await asyncio.sleep(0.15)
            await respond(responder)

        return handler, lambda: released.append(identifier)

    async with server(
        tls_contexts, admit, header_bytes=256, header_count=5, body_bytes=4, body_timeout=0.1
    ) as (peer, state):
        peer.request(1, headers=((b"x-wide", b"x" * 100),))
        peer.request(3, headers=((b"a", b"1"), (b"b", b"2")))
        peer.request(5, end=False, headers=((b"expect", b"100-continue"),))
        peer.request(7, end=False)
        peer.request(9)
        await peer.flush()
        await peer.until(lambda: (5, 100) in peer.interim)
        peer.protocol.send_data(5, b"large", end_stream=True)
        await peer.flush()
        await peer.until(lambda: {1, 3, 5, 7, 9} <= peer.ended)
        assert peer.status == {1: 431, 3: 431, 5: 413, 7: 408, 9: 200}
    assert admitted == [5, 7, 9] and handled == [9]
    assert Counter(released) == {5: 1, 7: 1, 9: 1} and not state.errors


@pytest.mark.asyncio
async def test_advertised_stream_cap_refuses_excess_and_releases_existing_body(tls_contexts):
    admitted, released = [], []

    def admit(identifier, headers):
        admitted.append(identifier)

        async def handler(body, trailers, responder):
            pytest.fail("body was never completed")

        return handler, lambda: released.append(identifier)

    async with server(tls_contexts, admit, max_streams=1) as (peer, state):
        peer.request(1, end=False)
        await peer.flush()
        while not admitted:
            await asyncio.sleep(0)
        # Model a peer ignoring the advertised cap through the public Settings API.
        peer.protocol.remote_settings = Settings(
            client=False, initial_values={SettingCodes.MAX_CONCURRENT_STREAMS: 2}
        )
        peer.request(3, end=False)
        await peer.flush()
        await peer.until(lambda: peer.goaway is not None)
    assert admitted == [1] and released == [1] and not state.errors


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["eof", "goaway", "revoke"])
async def test_connection_end_joins_body_wait_and_active_handler_before_release(
    tls_contexts, ending
):
    running, revoked = asyncio.Event(), False
    events = []

    def checked():
        if revoked:
            raise PermissionError("synthetic owner revoked")

    def admit(identifier, headers):
        async def handler(body, trailers, responder):
            running.set()
            try:
                await asyncio.Event().wait()
            finally:
                await asyncio.sleep(0)
                events.append((identifier, "unwound"))

        return handler, lambda: events.append((identifier, "released"))

    async with server(tls_contexts, admit, check=checked) as (peer, state):
        peer.request(1, end=False)
        peer.request(3)
        await peer.flush()
        await asyncio.wait_for(running.wait(), 1)
        if ending == "eof":
            peer.writer.close()
        elif ending == "goaway":
            peer.protocol.close_connection()
            await peer.flush()
        else:
            revoked = True
            peer.protocol.ping(b"revoked!")
            await peer.flush()
        await asyncio.wait_for(asyncio.shield(state.task), 2)
    assert events.index((3, "unwound")) < events.index((3, "released"))
    assert Counter(identifier for identifier, kind in events if kind == "released") == {1: 1, 3: 1}
    assert len(state.errors) == (1 if ending == "revoke" else 0)


def connect(peer, identifier):
    peer.protocol.send_headers(
        identifier,
        [(b":method", b"CONNECT"), (b":authority", b"api.test:443")],
        end_stream=False,
    )


@pytest.mark.asyncio
async def test_tunnel_starts_at_headers_and_echoes_across_both_flow_windows(tls_contexts):
    released, chunks = [], []

    def admit(identifier, headers):
        async def tunnel(channel, responder):
            assert dict(headers)[":method"] == "CONNECT"
            await responder.send_headers(200, (), deadline=None)
            while data := await channel.read(4096):
                chunks.append(data)
                channel.write(data)
                await channel.drain()
            channel.close()
            await channel.wait_closed()

        return Http2TunnelHandler(tunnel, 65535), lambda: released.append(identifier)

    async with server(tls_contexts, admit, window=4096, body_bytes=8) as (peer, state):
        peer.auto_ack = True
        connect(peer, 1)
        await peer.flush()
        await peer.until(lambda: peer.status.get(1) == 200)
        payload = b"duplex-wire-" * 12000
        offset = 0
        while offset < len(payload):
            available = min(
                peer.protocol.local_flow_control_window(1),
                peer.protocol.max_outbound_frame_size,
                len(payload) - offset,
            )
            if available:
                peer.protocol.send_data(1, payload[offset : offset + available])
                offset += available
                await peer.flush()
            else:
                await peer.until(lambda: peer.protocol.local_flow_control_window(1) > 0)
        peer.protocol.end_stream(1)
        await peer.flush()
        await peer.until(lambda: 1 in peer.ended)
        assert bytes(peer.body[1]) == payload and b"".join(chunks) == payload
    assert released == [1] and not state.errors


@pytest.mark.asyncio
async def test_tunnel_close_flushes_bounded_output_after_peer_half_close(tls_contexts):
    released, closed = [], asyncio.Event()

    def admit(identifier, headers):
        if identifier == 3:

            async def handler(body, trailers, responder):
                await respond(responder)

            return handler, lambda: released.append(identifier)

        async def tunnel(channel, responder):
            await responder.send_headers(200, (), deadline=None)
            assert await channel.readexactly(4) == b"ping"
            assert await channel.read(1) == b""
            channel.write(b"x" * 32)
            with pytest.raises(BufferError):
                channel.write(b"overflow")
            channel.close()
            assert channel.is_closing()
            await channel.wait_closed()
            closed.set()

        return Http2TunnelHandler(tunnel, 32), lambda: released.append(identifier)

    async with server(tls_contexts, admit, window=16) as (peer, state):
        connect(peer, 1)
        await peer.flush()
        await peer.until(lambda: peer.status.get(1) == 200)
        peer.protocol.send_data(1, b"ping", end_stream=True)
        peer.request(3)
        await peer.flush()
        await peer.until(lambda: 3 in peer.ended and len(peer.body[1]) == 16)
        assert bytes(peer.body[3]) == b"ok" and bytes(peer.body[1]) == b"x" * 16
        assert not closed.is_set() and 1 not in released
        peer.protocol.increment_flow_control_window(16, stream_id=1)
        await peer.flush()
        await peer.until(lambda: 1 in peer.ended)
        assert bytes(peer.body[1]) == b"x" * 32
    assert Counter(released) == {1: 1, 3: 1} and not state.errors


@pytest.mark.asyncio
async def test_tunnel_rst_refunds_unread_connection_credit_before_sibling_upload(tls_contexts):
    events = []

    def admit(identifier, headers):
        if identifier == 3:

            async def handler(body, trailers, responder):
                await respond(responder, body)

            return handler, lambda: events.append((identifier, "released"))

        async def tunnel(channel, responder):
            await responder.send_headers(200, (), deadline=None)
            child = asyncio.create_task(asyncio.Event().wait())
            try:
                await child
            finally:
                child.cancel()
                await asyncio.gather(child, return_exceptions=True)
                events.append((identifier, "unwound"))

        return Http2TunnelHandler(tunnel, 65535), lambda: events.append((identifier, "released"))

    async with server(tls_contexts, admit) as (peer, state):
        connect(peer, 1)
        await peer.flush()
        await peer.until(lambda: peer.status.get(1) == 200)
        remaining = 65535
        while remaining:
            size = min(remaining, peer.protocol.max_outbound_frame_size)
            peer.protocol.send_data(1, b"x" * size)
            remaining -= size
        assert peer.protocol.local_flow_control_window(1) == 0
        peer.protocol.reset_stream(1)
        peer.request(3, end=False)
        await peer.flush()
        await peer.until(lambda: peer.protocol.local_flow_control_window(3) > 0)
        peer.protocol.send_data(3, b"sibling", end_stream=True)
        await peer.flush()
        await peer.until(lambda: 3 in peer.ended)
        assert bytes(peer.body[3]) == b"sibling"
    assert events.index((1, "unwound")) < events.index((1, "released"))
    assert Counter(identifier for identifier, kind in events if kind == "released") == {1: 1, 3: 1}
    assert not state.errors


@pytest.mark.asyncio
async def test_tunnel_receive_overflow_resets_only_its_stream(tls_contexts):
    released = []

    def admit(identifier, headers):
        if identifier == 3:

            async def handler(body, trailers, responder):
                await respond(responder)

            return handler, lambda: released.append(identifier)

        async def tunnel(channel, responder):
            await responder.send_headers(200, (), deadline=None)
            await asyncio.Event().wait()

        return Http2TunnelHandler(tunnel, 8), lambda: released.append(identifier)

    async with server(tls_contexts, admit) as (peer, state):
        connect(peer, 1)
        await peer.flush()
        await peer.until(lambda: peer.status.get(1) == 200)
        peer.protocol.send_data(1, b"too-large")
        peer.request(3)
        await peer.flush()
        await peer.until(lambda: 1 in peer.reset and 3 in peer.ended)
        assert peer.reset == {1} and peer.status[3] == 200
    assert Counter(released) == {1: 1, 3: 1} and not state.errors


@pytest.mark.asyncio
async def test_header_rejection_preserves_authentication_challenge(tls_contexts):
    def admit(identifier, headers):
        raise Http2StreamError(
            407,
            "proxy authentication required",
            headers=(("Proxy-Authenticate", 'Basic realm="Koder sandbox"'),),
        )

    async with server(tls_contexts, admit) as (peer, state):
        connect(peer, 1)
        await peer.flush()
        await peer.until(lambda: 1 in peer.ended)
        assert peer.status[1] == 407
        assert peer.headers[1][b"proxy-authenticate"] == b'Basic realm="Koder sandbox"'
    assert not state.errors


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [False, True])
async def test_extended_connect_requires_the_advertised_server_capability(tls_contexts, enabled):
    accepted = []

    def admit(identifier, headers):
        accepted.append(identifier)

        async def echo(channel, response):
            await response.send_headers(200, (), deadline=asyncio.get_running_loop().time() + 1)
            channel.write(await channel.readexactly(1))
            await channel.drain()

        return Http2TunnelHandler(echo, 65536), lambda: None

    async with server(tls_contexts, admit, enable_connect_protocol=enabled) as (peer, state):
        # Receive the advertised value before sending a protocol-bearing request.
        payload = await peer.reader.read(16384)
        peer.protocol.receive_data(payload)
        assert peer.protocol.remote_settings.enable_connect_protocol == int(enabled)
        peer.protocol.send_headers(
            1,
            [
                (":method", "CONNECT"),
                (":scheme", "https"),
                (":authority", "api.test"),
                (":path", "/socket"),
                (":protocol", "websocket"),
            ],
            end_stream=False,
        )
        peer.protocol.send_data(1, b"x")
        await peer.flush()
        await peer.until(lambda: 1 in peer.ended)
        assert peer.status[1] == (200 if enabled else 400)
        assert accepted == ([1] if enabled else [])
        assert bytes(peer.body[1]) == (b"x" if enabled else b"")
    assert not state.errors

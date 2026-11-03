"""RFC 8441 relay/Gate contracts; the H2 entrypoint has separate wire tests."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace

import httpx
import pytest
from websockets.asyncio.server import serve
from websockets.frames import OP_CLOSE, OP_TEXT, Frame
from websockets.protocol import CLIENT, OPEN, Protocol

from koder_agent.harness.sandbox.egress import EgressDeniedError, EgressGate, RequestIntent
from koder_agent.harness.sandbox.websocket import WebSocketError, WebSocketRelay
from tests.harness.sandbox.test_egress import MemoryVault, binding, loopback, network, owner_for
from tests.harness.sandbox.test_egress import tls_contexts as tls_contexts


class SnapshotGuard:
    credential_id = "guard/websocket-extended"

    def __init__(self, port):
        jar = httpx.Cookies()
        jar.set("session", "guard-cookie", domain="api.test", path="/")
        self.cookie_jars = {("https", "api.test", port): jar}
        self.snapshot = None
        self.methods = []
        self.sent = False
        self.connections = set()

    async def check(self, owner, admission, *, method, url, headers, body, trailers=()):
        self.methods.append(method)
        assert method == "GET"
        current = (url, headers, body, trailers)
        if self.snapshot is None:
            self.snapshot = current
        else:
            assert self.snapshot == current

    def bind_connection(self, close):
        self.connections.add(close)
        return lambda: self.connections.discard(close)

    def mark_sent(self):
        self.sent = True


@asynccontextmanager
async def channel_session(tmp_path, tls, *, methods=None):
    state = SimpleNamespace(
        requests=[],
        task=None,
        ready=asyncio.Event(),
        done=asyncio.Event(),
        error=None,
        response=None,
    )

    async def upstream(connection):
        state.requests.append(dict(connection.request.headers))
        async for value in connection:
            await connection.send(value)

    async with serve(
        upstream, "127.0.0.1", 0, ssl=tls[0], subprotocols=["chat"], compression=None
    ) as peer:
        port = peer.sockets[0].getsockname()[1]
        policy = network(port, **({"methods": methods} if methods is not None else {}))
        async with owner_for(
            tmp_path, network=policy, bindings=[binding(kind="host_auth")]
        ) as owner:
            gate = EgressGate(MemoryVault(), websocket_ssl_context=tls[1], resolver=loopback)
            state.owner, state.gate, state.port = owner, gate, port
            state.guard = SnapshotGuard(port)

            async def receive_channel(reader, writer):
                state.task = asyncio.current_task()
                try:
                    request = RequestIntent(
                        "CONNECT",
                        f"https://api.test:{port}/echo",
                        (
                            ("Sec-WebSocket-Version", "13"),
                            ("Sec-WebSocket-Protocol", "chat"),
                            ("Sec-WebSocket-Key", "ignored-client-key"),
                            ("Sec-WebSocket-Accept", "ignored-client-accept"),
                        ),
                        guard=state.guard,
                    )
                    async with gate.websocket(
                        owner,
                        request,
                        writer,
                        extended_connect=True,
                        max_request_bytes=16384,
                        max_response_bytes=16384,
                    ) as relay:
                        state.relay = relay

                        async def send_headers(status, headers, *, deadline):
                            state.response = (status, headers, deadline)
                            state.ready.set()

                        await relay.relay(reader, writer, send_headers=send_headers)
                except BaseException as exc:
                    state.error = exc
                finally:
                    if not writer.is_closing():
                        writer.close()
                    await asyncio.gather(writer.wait_closed(), return_exceptions=True)
                    state.ready.set()
                    state.done.set()

            listener = await asyncio.start_server(receive_channel, "127.0.0.1", 0)
            reader, writer = await asyncio.open_connection(
                "127.0.0.1", listener.sockets[0].getsockname()[1]
            )
            state.reader, state.writer = reader, writer
            state.protocol = Protocol(CLIENT, state=OPEN)
            try:
                await asyncio.wait_for(state.ready.wait(), 2)
                yield state
            finally:
                if not writer.is_closing():
                    writer.close()
                await asyncio.gather(writer.wait_closed(), return_exceptions=True)
                if state.task is not None:
                    if not state.task.done():
                        state.task.cancel()
                    await asyncio.gather(state.task, return_exceptions=True)
                listener.close()
                await listener.wait_closed()
                await gate.aclose()


async def flush(state):
    for data in state.protocol.data_to_send():
        if data:
            state.writer.write(data)
    await state.writer.drain()


async def frame(state):
    async with asyncio.timeout(2):
        while True:
            data = await state.reader.read(16384)
            assert data, "channel ended without a WebSocket frame"
            state.protocol.receive_data(data)
            events = state.protocol.events_received()
            await flush(state)
            if events:
                return events[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("methods", [None, ["CONNECT"]], ids=["unrestricted", "connect-rule"])
async def test_extended_gate_audits_connect_but_freezes_actual_get_handshake(
    tmp_path, tls_contexts, methods
):
    async with channel_session(tmp_path, tls_contexts, methods=methods) as state:
        assert state.error is None
        status, headers, deadline = state.response
        assert status == 200 and deadline == state.relay.deadline
        normalized = dict((name.lower(), value) for name, value in headers)
        assert normalized["sec-websocket-protocol"] == "chat"
        assert (
            not {"sec-websocket-key", "sec-websocket-accept", "connection", "upgrade"}
            & normalized.keys()
        )
        state.protocol.send_text("你".encode())
        await flush(state)
        echoed = await frame(state)
        assert echoed.opcode == OP_TEXT and echoed.data == "你".encode()
        state.protocol.send_close(1000, "done")
        await flush(state)
        assert (await frame(state)).opcode == OP_CLOSE
        await asyncio.wait_for(state.done.wait(), 2)
        assert state.error is None and state.relay.complete and state.guard.sent
        assert len(state.requests) == 1
        received = state.requests[0]
        assert received["authorization"] == "Bearer private-sentinel"
        assert received["cookie"] == "session=guard-cookie"
        assert received["sec-websocket-key"] != "ignored-client-key"
        assert "sec-websocket-accept" not in received
        guarded = dict((name.lower(), value) for name, value in state.guard.snapshot[1])
        assert received["sec-websocket-key"] == guarded["sec-websocket-key"]
        assert state.guard.methods and set(state.guard.methods) == {"GET"}
        events = await state.owner.audit.recent(
            state.owner.identity.owner_id, state.owner.identity.generation
        )
        requests = [event for event in events if event["kind"] == "network_request"]
        assert requests and all(event["method"] == "CONNECT" for event in requests)
        assert any(event["result"] == "success" for event in requests)


@pytest.mark.asyncio
async def test_get_rule_cannot_authorize_extended_connect_and_plain_connect_stays_rejected(
    tmp_path, tls_contexts
):
    async with channel_session(tmp_path, tls_contexts, methods=["GET"]) as state:
        assert isinstance(state.error, EgressDeniedError)
        assert state.error.reason == "rule_mismatch"
        assert state.response is None and not state.requests and not state.guard.sent
        with pytest.raises(EgressDeniedError, match="unsupported_http_method"):
            await state.gate.send(
                state.owner, RequestIntent("CONNECT", f"https://api.test:{state.port}/echo")
            )


@pytest.mark.parametrize(
    "headers",
    [
        (),
        (("Sec-WebSocket-Version", "12"),),
        (("Sec-WebSocket-Version", "13"), ("Connection", "Upgrade")),
        (("Sec-WebSocket-Version", "13"), ("Upgrade", "websocket")),
    ],
)
def test_extended_handshake_requires_version_and_forbids_http1_upgrade_fields(headers):
    with pytest.raises(WebSocketError, match="invalid_websocket_handshake"):
        WebSocketRelay("CONNECT", "https://api.test/echo", headers, extended_connect=True)


@pytest.mark.asyncio
async def test_extended_server_protocol_still_requires_masked_client_frames(tmp_path, tls_contexts):
    async with channel_session(tmp_path, tls_contexts, methods=["CONNECT"]) as state:
        assert state.error is None and state.response[0] == 200
        state.writer.write(Frame(OP_TEXT, b"unmasked").serialize(mask=False))
        await state.writer.drain()
        assert (await frame(state)).opcode == OP_CLOSE
        await asyncio.wait_for(state.done.wait(), 2)
        assert not state.relay.complete
        assert isinstance(state.error, EgressDeniedError)
        assert state.error.reason == "websocket_protocol_error"

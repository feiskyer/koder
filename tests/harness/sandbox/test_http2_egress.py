"""Actual TLS h2-only peers exercise the shared EgressGate policy boundary."""

from __future__ import annotations

import asyncio
import ssl
from contextlib import asynccontextmanager
from types import SimpleNamespace

import h2.config
import h2.connection
import h2.events
import pytest
from h2.errors import ErrorCodes

from koder_agent.harness.sandbox.control import ControlDeniedError
from koder_agent.harness.sandbox.egress import (
    EgressDeniedError,
    EgressGate,
    EgressRequestError,
    RequestIntent,
)
from tests.harness.sandbox.test_egress import MemoryVault, binding, loopback, network, owner_for
from tests.harness.sandbox.test_egress import tls_contexts as tls_contexts


@asynccontextmanager
async def h2_peer(
    context, *, parts=(b"ok",), headers=(), release=None, fault=None, response_trailers=()
):
    """One h2 server loop handles receive and response flow-control independently."""
    context.set_alpn_protocols(["h2"])
    connections, requests, frames, errors, tasks = [], [], [], [], set()
    closed = asyncio.Event()

    async def connection(reader, writer):
        task = asyncio.current_task()
        tasks.add(task)
        responses = []
        goaway_sent = False
        protocol = h2.connection.H2Connection(
            config=h2.config.H2Configuration(client_side=False, header_encoding="utf-8")
        )
        streams = {}
        window = asyncio.Event()
        alpn = writer.get_extra_info("ssl_object").selected_alpn_protocol()
        connections.append(alpn)

        async def respond(stream_id):
            nonlocal goaway_sent
            if fault == "reset":
                protocol.reset_stream(stream_id, error_code=ErrorCodes.CANCEL)
            elif fault == "goaway":
                protocol.close_connection(
                    error_code=ErrorCodes.INTERNAL_ERROR, last_stream_id=stream_id
                )
                goaway_sent = True
            else:
                protocol.send_headers(stream_id, [(":status", "200"), *headers])
            writer.write(protocol.data_to_send())
            await writer.drain()
            if fault:
                return
            for index, part in enumerate(parts):
                if release is not None and index == len(parts) - 1:
                    await release.wait()
                offset = 0
                while offset < len(part):
                    available = min(
                        protocol.local_flow_control_window(stream_id),
                        protocol.max_outbound_frame_size,
                        len(part) - offset,
                    )
                    if not available:
                        window.clear()
                        await window.wait()
                        continue
                    chunk = part[offset : offset + available]
                    offset += len(chunk)
                    protocol.send_data(
                        stream_id,
                        chunk,
                        end_stream=(
                            not response_trailers
                            and index == len(parts) - 1
                            and offset == len(part)
                        ),
                    )
                    frames.append((stream_id, len(chunk)))
                    writer.write(protocol.data_to_send())
                    await writer.drain()
            if response_trailers:
                protocol.send_headers(stream_id, response_trailers, end_stream=True)
                writer.write(protocol.data_to_send())
                await writer.drain()

        try:
            assert alpn == "h2"
            protocol.initiate_connection()
            writer.write(protocol.data_to_send())
            await writer.drain()
            while data := await reader.read(65536):
                if goaway_sent:
                    break
                for event in protocol.receive_data(data):
                    if isinstance(event, h2.events.RequestReceived):
                        streams[event.stream_id] = [dict(event.headers), bytearray(), ()]
                    elif isinstance(event, h2.events.DataReceived):
                        streams[event.stream_id][1].extend(event.data)
                        protocol.acknowledge_received_data(
                            event.flow_controlled_length, event.stream_id
                        )
                    elif isinstance(event, h2.events.TrailersReceived):
                        streams[event.stream_id][2] = tuple(event.headers)
                    elif isinstance(event, h2.events.StreamEnded):
                        request_headers, body, trailers = streams[event.stream_id]
                        requests.append(
                            {
                                "alpn": alpn,
                                "stream_id": event.stream_id,
                                "headers": request_headers,
                                "body": bytes(body),
                                "trailers": trailers,
                            }
                        )
                        responses.append(asyncio.create_task(respond(event.stream_id)))
                    elif isinstance(event, h2.events.WindowUpdated):
                        window.set()
                writer.write(protocol.data_to_send())
                await writer.drain()
        except (ConnectionError, ssl.SSLError, asyncio.CancelledError):
            pass
        except Exception as exc:
            errors.append(exc)
        finally:
            for response in responses:
                response.cancel()
            results = await asyncio.gather(*responses, return_exceptions=True)
            errors.extend(
                result
                for result in results
                if isinstance(result, Exception) and not isinstance(result, ConnectionError)
            )
            writer.close()
            try:
                await writer.wait_closed()
            except (ConnectionError, ssl.SSLError):
                pass
            tasks.discard(task)
            closed.set()

    server = await asyncio.start_server(connection, "127.0.0.1", 0, ssl=context)
    try:
        yield SimpleNamespace(
            port=server.sockets[0].getsockname()[1],
            connections=connections,
            requests=requests,
            frames=frames,
            closed=closed,
        )
    finally:
        server.close()
        await server.wait_closed()
        for task in tuple(tasks):
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    assert not errors


@asynccontextmanager
async def gate_for(tmp_path, peer, tls, *, rules=None, bindings=()):
    async with owner_for(
        tmp_path, network=network(peer.port, **(rules or {})), bindings=bindings
    ) as owner:
        gate = EgressGate(MemoryVault(), ssl_context=tls, resolver=loopback)
        try:
            yield owner, gate
        finally:
            await gate.aclose()


async def request_events(owner):
    events = await owner.audit.recent(owner.identity.owner_id, owner.identity.generation)
    return [event for event in events if event["kind"] == "network_request"]


@pytest.mark.asyncio
async def test_h2_post_and_response_cross_both_initial_flow_control_windows(tmp_path, tls_contexts):
    uploaded, downloaded = b"upload-" * 14000, b"response-" * 14000
    async with h2_peer(tls_contexts[0], parts=(downloaded,)) as peer:
        async with gate_for(tmp_path, peer, tls_contexts[1]) as (owner, gate):
            async with asyncio.timeout(3):
                response = await gate.send(
                    owner,
                    RequestIntent("POST", f"https://api.test:{peer.port}/large", body=uploaded),
                )
            assert response.status == 200 and response.body == downloaded
            assert peer.connections == ["h2"] and len(peer.requests) == 1
            request = peer.requests[0]
            assert request["alpn"] == "h2" and request["stream_id"] % 2 == 1
            assert request["headers"][":method"] == "POST" and request["body"] == uploaded
            assert sum(size for _, size in peer.frames) == len(downloaded)
            events = await request_events(owner)
            assert any(
                event["result"] == "success"
                and event["response_bytes"] == len(downloaded)
                and event["scope"] == "host-tools-upstream-h2"
                for event in events
            )


@pytest.mark.asyncio
async def test_h2_fixed_auth_and_cookie_stay_in_shared_host_gate(tmp_path, tls_contexts):
    async with h2_peer(
        tls_contexts[0],
        headers=(("set-cookie", "login=private-cookie; Path=/"), ("authorization", "private")),
    ) as peer:
        async with gate_for(
            tmp_path, peer, tls_contexts[1], bindings=[binding(kind="host_auth")]
        ) as (owner, gate):
            for _ in range(2):
                response = await gate.send(
                    owner, RequestIntent("GET", f"https://api.test:{peer.port}/items")
                )
                assert response.body == b"ok"
                assert not {"set-cookie", "authorization", "content-length"} & {
                    name.lower() for name, _ in response.headers
                }
            assert len(peer.requests) == 2 and all(alpn == "h2" for alpn in peer.connections)
            for request in peer.requests:
                assert request["headers"]["authorization"] == "Bearer private-sentinel"
                assert "proxy-authorization" not in request["headers"]
            assert "cookie" not in peer.requests[0]["headers"]
            assert peer.requests[1]["headers"]["cookie"] == "login=private-cookie"


@pytest.mark.asyncio
async def test_h2_method_path_and_query_denials_never_reach_upstream(tmp_path, tls_contexts):
    async with h2_peer(tls_contexts[0]) as peer:
        async with gate_for(
            tmp_path,
            peer,
            tls_contexts[1],
            rules={"methods": ["GET"], "pathPrefixes": ["/items"], "queryKeys": ["page"]},
        ) as (owner, gate):
            for method, path in (
                ("POST", "/items"),
                ("GET", "/items-secret"),
                ("GET", "/items?secret=private"),
            ):
                with pytest.raises(EgressDeniedError, match="rule_mismatch"):
                    await gate.send(
                        owner, RequestIntent(method, f"https://api.test:{peer.port}{path}")
                    )
            assert not peer.connections and not peer.requests
            response = await gate.send(
                owner, RequestIntent("GET", f"https://api.test:{peer.port}/items/sub?page=1")
            )
            assert response.status == 200 and len(peer.requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("revoke_by", ["owner", "guard"])
async def test_h2_sse_spans_data_frames_incrementally_and_revokes(
    tmp_path, tls_contexts, revoke_by
):
    from tests.harness.sandbox.test_request_guard import Guard, request

    release = asyncio.Event()
    async with h2_peer(
        tls_contexts[0],
        parts=(b"data: ", b"first\n\n", b"data: second\n\n"),
        headers=(("content-type", "text/event-stream"),),
        release=release,
    ) as peer:
        async with gate_for(tmp_path, peer, tls_contexts[1]) as (owner, gate):
            guard = Guard(owner) if revoke_by == "guard" else None
            intent = (
                request(peer.port, guard)
                if guard
                else RequestIntent("GET", f"https://api.test:{peer.port}/events")
            )
            with pytest.raises((ControlDeniedError, EgressDeniedError, EgressRequestError)):
                async with gate.stream(owner, intent) as response:
                    assert response.status == 200 and response.is_sse and not response.complete
                    assert response.http_version == "HTTP/2"
                    received = bytearray()
                    async with asyncio.timeout(2):
                        while not received.endswith(b"\n\n"):
                            received.extend(await anext(response.body))
                    assert received == b"data: first\n\n" and not release.is_set()
                    assert len(peer.frames) == 2
                    if guard:
                        assert guard.sent and guard.connections
                        guard.revoke()
                    else:
                        owner.revoke_access("synthetic_h2_revoke")
                    await anext(response.body)
            async with asyncio.timeout(2):
                await peer.closed.wait()
            assert len(peer.requests) == 1
            if guard:
                assert not guard.connections
                assert all(
                    event["credential_id"] == guard.credential_id
                    for event in await request_events(owner)
                )
            events = await request_events(owner)
            assert any(
                event["result"] == "unknown" and event["scope"] == "host-tools-upstream-h2-sse"
                for event in events
            )


@pytest.mark.asyncio
@pytest.mark.parametrize("fault", ["reset", "goaway"])
async def test_h2_reset_and_goaway_after_post_are_unknown_without_replay(
    tmp_path, tls_contexts, fault
):
    async with h2_peer(tls_contexts[0], fault=fault) as peer:
        async with gate_for(tmp_path, peer, tls_contexts[1]) as (owner, gate):
            with pytest.raises(EgressRequestError):
                async with asyncio.timeout(3):
                    await gate.send(
                        owner,
                        RequestIntent(
                            "POST", f"https://api.test:{peer.port}/mutate", body=b"mutation"
                        ),
                    )
            assert len(peer.requests) == 1 and peer.requests[0]["body"] == b"mutation"
            assert peer.connections == ["h2"]
            events = await request_events(owner)
            assert any(event["result"] == "unknown" for event in events)
            assert not any(event["result"] == "success" for event in events)


@pytest.mark.asyncio
async def test_h2_upstream_certificate_must_be_independently_trusted(tmp_path, tls_contexts):
    async with h2_peer(tls_contexts[0]) as peer:
        untrusted = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        async with gate_for(tmp_path, peer, untrusted) as (owner, gate):
            with pytest.raises(EgressRequestError):
                await gate.send(owner, RequestIntent("GET", f"https://api.test:{peer.port}/"))
            assert not peer.requests
            events = await request_events(owner)
            assert any(event["result"] == "failure" for event in events)
            assert not any(event["result"] == "success" for event in events)

"""SSE bytes cross real loopback sockets, verified TLS, Gate and both frontends."""

from __future__ import annotations

import asyncio
import json
import socket
import ssl
import time
from contextlib import asynccontextmanager
from dataclasses import replace
from types import SimpleNamespace
from urllib.parse import urlsplit

import h11
import httpx
import pytest

from koder_agent.harness.sandbox.audit import AuditUnavailableError
from koder_agent.harness.sandbox.egress import EgressGate, RequestIntent
from koder_agent.harness.sandbox.gateway import GATEWAY_AUTH_HEADER, GatewayServer
from koder_agent.harness.sandbox.proxy import ProxyServer
from tests.harness.sandbox.test_egress import MemoryVault, binding, loopback, network, owner_for
from tests.harness.sandbox.test_egress import tls_contexts as tls_contexts


@asynccontextmanager
async def source(context, *, headers=()):
    state = SimpleNamespace(
        queue=asyncio.Queue(), seen=[], arrived=asyncio.Event(), disconnected=asyncio.Event()
    )
    tasks = set()

    async def serve(reader, writer):
        read_task = queued = None
        try:
            protocol = h11.Connection(h11.SERVER)
            request, body = None, bytearray()
            while True:
                event = protocol.next_event()
                if event is h11.NEED_DATA:
                    data = await reader.read(65536)
                    if not data:
                        return
                    protocol.receive_data(data)
                elif isinstance(event, h11.Request):
                    request = event
                elif isinstance(event, h11.Data):
                    body.extend(event.data)
                elif isinstance(event, h11.EndOfMessage):
                    break
            state.seen.append((request, bytes(body)))
            state.arrived.set()
            writer.write(
                protocol.send(
                    h11.Response(
                        status_code=200,
                        headers=[
                            (b"Content-Type", b"text/event-stream; charset=utf-8"),
                            (b"Transfer-Encoding", b"chunked"),
                            *headers,
                        ],
                    )
                )
            )
            await writer.drain()
            read_task = asyncio.create_task(reader.read())
            while True:
                queued = asyncio.create_task(state.queue.get())
                done, _ = await asyncio.wait(
                    (read_task, queued), return_when=asyncio.FIRST_COMPLETED
                )
                if read_task in done:
                    break
                data = queued.result()
                if data is False:
                    break  # Unknown upstream result, with no HTTP end-of-message.
                if data is None:
                    writer.write(protocol.send(h11.EndOfMessage()))
                    await writer.drain()
                    break
                writer.write(protocol.send(h11.Data(data=data)))
                await writer.drain()
        except (ConnectionError, asyncio.CancelledError, ssl.SSLError):
            pass
        finally:
            pending = [task for task in (read_task, queued) if task is not None]
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            writer.close()
            try:
                await writer.wait_closed()
            except (ConnectionError, ssl.SSLError):
                pass
            state.disconnected.set()

    def accept(reader, writer):
        task = asyncio.create_task(serve(reader, writer))
        tasks.add(task)
        task.add_done_callback(tasks.discard)

    listener = await asyncio.start_server(accept, "127.0.0.1", 0, ssl=context)
    state.port = listener.sockets[0].getsockname()[1]
    try:
        yield state
    finally:
        listener.close()
        await listener.wait_closed()
        for task in tuple(tasks):
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        assert not listener.is_serving() and not tasks


@asynccontextmanager
async def endpoint(owner, tls_contexts, port, frontend, *, gate_options=None, **server_options):
    vault = MemoryVault()
    gate = EgressGate(vault, ssl_context=tls_contexts[1], resolver=loopback, **(gate_options or {}))
    server = (
        GatewayServer(gate, **server_options)
        if frontend == "gateway"
        else ProxyServer(gate, tls=frontend == "proxy", **server_options)
    )
    try:
        if frontend == "gateway":
            access = await server.bind_rule(owner, "api")
            url, headers = access.base_url + "allowed", access.headers
            http = httpx.AsyncClient(
                verify=ssl.create_default_context(cafile=str(server.ca_certificate)),
                trust_env=False,
            )
        else:
            proxy_url = await server.start()
            access = await gate.prepare_phase_access(owner)
            proxy_trust = ssl.create_default_context(cafile=str(server.ca_certificate))
            scheme = "http" if frontend == "http-proxy" else "https"
            url, headers = f"{scheme}://api.test:{port}/allowed", {}
            http = httpx.AsyncClient(
                verify=proxy_trust,
                proxy=httpx.Proxy(
                    proxy_url,
                    auth=(access.username, access.password),
                    ssl_context=proxy_trust if frontend == "proxy" else None,
                ),
                trust_env=False,
            )
        directory = server.ca_certificate.parent
        async with http:
            yield SimpleNamespace(
                http=http,
                url=url,
                headers={**headers, "Accept": "text/event-stream"},
                gate=gate,
                vault=vault,
                server=server,
            )
    finally:
        await server.aclose()
        await gate.aclose()
    assert not server._connections and not server._server.is_serving()
    assert not directory.exists() and not gate._states
    if gate._credential_watch is not None:
        assert gate._credential_watch.done()


async def network_events(owner):
    events = await owner.audit.recent(owner.identity.owner_id, owner.identity.generation)
    return [event for event in reversed(events) if event["kind"] == "network_request"]


async def ended(owner):
    async with asyncio.timeout(2):
        while True:
            events = await network_events(owner)
            if events and events[-1]["result"] != "begin":
                return events
            await asyncio.sleep(0.01)


@pytest.mark.asyncio
@pytest.mark.parametrize("frontend", ["gateway", "proxy", "http-proxy"])
async def test_first_event_arrives_before_eof_and_auth_stays_at_gate(
    tmp_path, tls_contexts, frontend
):
    tls = frontend != "http-proxy"
    async with source(tls_contexts[0] if tls else None) as upstream:
        async with owner_for(
            tmp_path,
            network=network(upstream.port, scheme="https" if tls else "http"),
            bindings=[binding(kind="host_auth")] if tls else [],
        ) as owner:
            async with endpoint(owner, tls_contexts, upstream.port, frontend) as access:
                first = b"id: one\nevent: update\ndata: private-event-payload\n\n"
                second = b": heartbeat\n\n"
                await upstream.queue.put(first)
                async with (
                    asyncio.timeout(2),
                    access.http.stream(
                        "POST", access.url, headers=access.headers, content=b"one effect"
                    ) as response,
                ):
                    assert response.status_code == 200
                    chunks = response.aiter_raw()
                    assert await anext(chunks) == first
                    assert not upstream.disconnected.is_set()
                    await upstream.queue.put(second)
                    await upstream.queue.put(None)
                    assert b"".join([chunk async for chunk in chunks]) == second
                request, body = upstream.seen[0]
                assert request.target == b"/allowed" and body == b"one effect"
                headers = dict(request.headers)
                assert GATEWAY_AUTH_HEADER.encode() not in headers
                assert b"proxy-authorization" not in headers
                if tls:
                    assert headers[b"authorization"] == b"Bearer private-sentinel"
                events = await ended(owner)
                assert events[-1]["result"] == "success"
                assert events[-1]["scope"] == "forced-proxy-sse"
                assert events[-1]["method"] == "POST" and events[-1]["path_digest"]
                assert events[-1]["response_bytes"] == len(first + second)
                encoded = json.dumps(events)
                assert "private-event-payload" not in encoded and "private-sentinel" not in encoded
                assert len(upstream.seen) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", [b"\n\n", b"\r\r", b"\r\n\r\n", b"\r\n\n", b"\n\r\n"])
async def test_fragmented_line_endings_preserve_bytes_and_deliver_without_eof(
    tmp_path, tls_contexts, ending
):
    async with source(tls_contexts[0]) as upstream:
        async with owner_for(tmp_path, network=network(upstream.port)) as owner:
            async with endpoint(owner, tls_contexts, upstream.port, "gateway") as access:
                frame = b"\xef\xbb\xbfdata: first" + ending
                for value in frame:
                    await upstream.queue.put(bytes([value]))
                async with (
                    asyncio.timeout(2),
                    access.http.stream("GET", access.url, headers=access.headers) as response,
                ):
                    chunks, actual = response.aiter_raw(), bytearray()
                    while len(actual) < len(frame):
                        actual.extend(await anext(chunks))
                    assert actual == frame and not upstream.disconnected.is_set()
                    await upstream.queue.put(None)
                    assert [chunk async for chunk in chunks] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("frontend", ["gateway", "proxy"])
@pytest.mark.parametrize("limit", ["frame", "rule-total", "frontend-total"])
async def test_frame_and_session_limits_close_without_forwarding_over_limit_data(
    tmp_path, tls_contexts, frontend, limit
):
    async with source(tls_contexts[0]) as upstream:
        async with owner_for(
            tmp_path,
            network=network(upstream.port, maxResponseBytes=12 if limit == "rule-total" else 100),
        ) as owner:
            async with endpoint(
                owner,
                tls_contexts,
                upstream.port,
                frontend,
                gate_options={"maximum_sse_frame_bytes": 12 if limit == "frame" else 100},
                response_bytes=12 if limit == "frontend-total" else 100,
            ) as access:
                first = b"data: 1\n\n"
                await upstream.queue.put(first)
                async with (
                    asyncio.timeout(2),
                    access.http.stream(
                        "POST", access.url, headers=access.headers, content=b"one effect"
                    ) as response,
                ):
                    chunks = response.aiter_raw()
                    assert await anext(chunks) == first
                    tail = b"data: too large\n\n" if limit == "frame" else b"data: 2\n\n"
                    await upstream.queue.put(tail[:6])
                    received_tail = []
                    if limit == "frame":
                        # The transport remains incremental; a valid prefix is
                        # not an independently completed SSE event.
                        received_tail.append(await asyncio.wait_for(anext(chunks), 1))
                        assert b"".join(received_tail) == tail[:6]
                    await upstream.queue.put(tail[6:])
                    with pytest.raises(httpx.HTTPError):
                        async for chunk in chunks:
                            received_tail.append(chunk)
                    if limit == "frame":
                        prefix = b"".join(received_tail)
                        assert len(prefix) <= 12 and tail.startswith(prefix)
                        assert not prefix.endswith(b"\n\n")
                    else:
                        assert received_tail == []
                    await upstream.disconnected.wait()
                events = await ended(owner)
                assert events[-1]["result"] == "unknown"
                assert events[-1]["scope"] == "forced-proxy-sse"
                assert events[-1]["response_bytes"] > len(first)
                assert (
                    events[-1]["reason"]
                    == {
                        "frame": "sse_frame_too_large",
                        "rule-total": "response_too_large",
                        "frontend-total": "upstream_failed",
                    }[limit]
                )
                assert len(upstream.seen) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("frontend", ["gateway", "proxy"])
@pytest.mark.parametrize("deadline", ["request", "read", "connection", "absolute", "command"])
async def test_idle_stream_obeys_request_connection_and_owner_deadlines(
    tmp_path, tls_contexts, frontend, deadline
):
    rule_options = {"requestTimeoutSeconds": 0.25} if deadline == "request" else {}
    if deadline == "read":
        rule_options["readTimeoutSeconds"] = 0.25
    server_options = {"connection_timeout": 0.25} if deadline == "connection" else {}
    async with source(tls_contexts[0]) as upstream:
        async with owner_for(tmp_path, network=network(upstream.port, **rule_options)) as owner:
            async with endpoint(
                owner, tls_contexts, upstream.port, frontend, **server_options
            ) as access:
                await upstream.queue.put(b"data: first\n\n")
                async with (
                    asyncio.timeout(2),
                    access.http.stream(
                        "POST", access.url, headers=access.headers, content=b"one effect"
                    ) as response,
                ):
                    chunks = response.aiter_raw()
                    assert await anext(chunks) == b"data: first\n\n"
                    if deadline == "absolute":
                        owner._absolute_deadline = time.monotonic() + 0.15
                        owner._changed.set()
                    elif deadline == "command":
                        await owner.begin_activity(command=True, timeout=0.15)
                    started = time.monotonic()
                    with pytest.raises(httpx.HTTPError):
                        await anext(chunks)
                    await upstream.disconnected.wait()
                    assert time.monotonic() - started < 1.5
                events = await ended(owner)
                assert events[-1]["result"] == "unknown"
                assert events[-1]["scope"] == "forced-proxy-sse"
                assert events[-1]["response_bytes"] == len(b"data: first\n\n")
                assert len(upstream.seen) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("frontend", ["gateway", "proxy"])
@pytest.mark.parametrize("revocation", ["owner", "vault", "independent-vault-write"])
async def test_revocation_closes_idle_stream_and_never_replays(
    tmp_path, tls_contexts, monkeypatch, frontend, revocation
):
    monkeypatch.setattr("koder_agent.harness.sandbox.egress._CREDENTIAL_CHECK_INTERVAL", 0.02)
    async with source(tls_contexts[0]) as upstream:
        async with owner_for(
            tmp_path, network=network(upstream.port), bindings=[binding(kind="host_auth")]
        ) as owner:
            async with endpoint(owner, tls_contexts, upstream.port, frontend) as access:
                await upstream.queue.put(b"data: first\n\n")
                async with (
                    asyncio.timeout(2),
                    access.http.stream(
                        "POST", access.url, headers=access.headers, content=b"one effect"
                    ) as response,
                ):
                    chunks = response.aiter_raw()
                    assert await anext(chunks) == b"data: first\n\n"
                    started = time.monotonic()
                    if revocation == "owner":
                        await owner.lock_network("manual")
                    elif revocation == "vault":
                        access.vault.revoke()
                    else:
                        access.vault.record = replace(access.vault.record, revision=2)
                    with pytest.raises(httpx.HTTPError):
                        await anext(chunks)
                    await upstream.disconnected.wait()
                    assert time.monotonic() - started < 1
                events = await ended(owner)
                assert events[-1]["result"] == "unknown"
                assert events[-1]["response_bytes"] == len(b"data: first\n\n")
                assert len(upstream.seen) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("frontend", ["gateway", "proxy"])
async def test_upstream_truncation_does_not_reconnect_or_repeat_last_event(
    tmp_path, tls_contexts, frontend
):
    async with source(tls_contexts[0]) as upstream:
        async with owner_for(tmp_path, network=network(upstream.port)) as owner:
            async with endpoint(owner, tls_contexts, upstream.port, frontend) as access:
                await upstream.queue.put(b"id: next\ndata: one\n\n")
                async with (
                    asyncio.timeout(2),
                    access.http.stream(
                        "POST",
                        access.url,
                        headers={**access.headers, "Last-Event-ID": "previous"},
                        content=b"one effect",
                    ) as response,
                ):
                    chunks = response.aiter_raw()
                    assert await anext(chunks) == b"id: next\ndata: one\n\n"
                    await upstream.queue.put(False)
                    with pytest.raises(httpx.HTTPError):
                        await anext(chunks)
                assert len(upstream.seen) == 1
                assert dict(upstream.seen[0][0].headers)[b"last-event-id"] == b"previous"
                assert (await ended(owner))[-1]["result"] == "unknown"


@pytest.mark.asyncio
async def test_host_tool_stream_uses_same_frame_limit_and_reports_actual_scope(
    tmp_path, tls_contexts
):
    async with source(tls_contexts[0]) as upstream:
        async with owner_for(tmp_path, network=network(upstream.port)) as owner:
            gate = EgressGate(MemoryVault(), ssl_context=tls_contexts[1], resolver=loopback)
            try:
                await upstream.queue.put(b"data: first\n\n")
                async with gate.stream(
                    owner, RequestIntent("GET", f"https://api.test:{upstream.port}/allowed")
                ) as response:
                    assert await anext(response.body) == b"data: first\n\n"
                events = await ended(owner)
                assert events[-1]["scope"] == "host-tools-sse"
                assert events[-1]["result"] == "unknown"
                assert events[-1]["reason"] == "stream_closed_early"
                assert events[-1]["response_bytes"] == len(b"data: first\n\n")
            finally:
                await gate.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("frontend", ["gateway", "proxy"])
async def test_compressed_sse_is_refused_before_uninspectable_frames_are_forwarded(
    tmp_path, tls_contexts, frontend
):
    async with source(tls_contexts[0], headers=[(b"Content-Encoding", b"gzip")]) as upstream:
        async with owner_for(tmp_path, network=network(upstream.port)) as owner:
            async with endpoint(owner, tls_contexts, upstream.port, frontend) as access:
                async with asyncio.timeout(2):
                    response = await access.http.get(access.url, headers=access.headers)
                assert response.status_code == 403
                events = await ended(owner)
                assert events[-1]["reason"] == "sse_content_encoding_unsupported"
                assert events[-1]["result"] == "unknown"
                assert len(upstream.seen) == 1


@pytest.mark.asyncio
async def test_request_deadline_interrupts_real_downstream_backpressure(tmp_path, tls_contexts):
    async with source(tls_contexts[0]) as upstream:
        async with owner_for(
            tmp_path,
            network=network(upstream.port, requestTimeoutSeconds=1, maxResponseBytes=16 * 1024**2),
        ) as owner:
            async with endpoint(
                owner, tls_contexts, upstream.port, "gateway", close_timeout=0.1
            ) as access:
                url = urlsplit(access.url)
                reader, writer = await asyncio.open_connection(
                    url.hostname,
                    url.port,
                    ssl=ssl.create_default_context(cafile=str(access.server.ca_certificate)),
                    server_hostname=url.hostname,
                )
                try:
                    writer.write(
                        (
                            f"GET {url.path} HTTP/1.1\r\nHost: {url.netloc}\r\n"
                            f"{GATEWAY_AUTH_HEADER}: {access.headers[GATEWAY_AUTH_HEADER]}\r\n\r\n"
                        ).encode()
                    )
                    await writer.drain()
                    assert (await reader.readuntil(b"\r\n\r\n")).startswith(b"HTTP/1.1 200")
                    reader._transport.pause_reading()
                    downstream, connection = next(iter(access.server._connections.items()))
                    downstream.get_extra_info("socket").setsockopt(
                        socket.SOL_SOCKET, socket.SO_SNDBUF, 1024
                    )
                    downstream.transport.set_write_buffer_limits(high=1024, low=512)
                    frame = b"data: " + b"x" * 65520 + b"\n\n"
                    for _ in range(64):
                        await upstream.queue.put(frame)
                    async with asyncio.timeout(0.8):
                        while downstream.transport.get_write_buffer_size() <= 1024:
                            await asyncio.sleep(0.005)
                    assert not connection.task.done()
                    events = await ended(owner)
                    assert events[-1]["result"] == "unknown"
                    assert events[-1]["scope"] == "forced-proxy-sse"
                    assert 0 < events[-1]["response_bytes"] < len(frame) * 64
                    await asyncio.wait_for(upstream.disconnected.wait(), 1)
                    assert len(upstream.seen) == 1
                finally:
                    reader._transport.resume_reading()
                    writer.close()
                    try:
                        await writer.wait_closed()
                    except (ConnectionError, ssl.SSLError):
                        pass  # The deadline can leave unread application data at TLS shutdown.


@pytest.mark.asyncio
@pytest.mark.parametrize("frontend", ["gateway", "proxy"])
async def test_terminal_audit_failure_cannot_deliver_successful_sse_eof(
    tmp_path, tls_contexts, monkeypatch, frontend
):
    async with source(tls_contexts[0]) as upstream:
        async with owner_for(tmp_path, network=network(upstream.port)) as owner:
            async with endpoint(owner, tls_contexts, upstream.port, frontend) as access:
                emit = owner.audit.emit
                attempted, release = asyncio.Event(), asyncio.Event()

                async def fail_terminal(event, **kwargs):
                    if event.kind == "network_request" and event.result == "success":
                        attempted.set()
                        await release.wait()
                        raise AuditUnavailableError("synthetic terminal audit failure")
                    return await emit(event, **kwargs)

                monkeypatch.setattr(owner.audit, "emit", fail_terminal)
                await upstream.queue.put(b"data: first\n\n")
                try:
                    async with (
                        asyncio.timeout(2),
                        access.http.stream("GET", access.url, headers=access.headers) as response,
                    ):
                        chunks = response.aiter_raw()
                        assert await anext(chunks) == b"data: first\n\n"
                        await upstream.queue.put(None)
                        await attempted.wait()
                        release.set()
                        with pytest.raises(httpx.HTTPError):
                            await anext(chunks)
                    assert "audit_unavailable" in owner.lock_reasons
                    assert not any(
                        event["result"] == "success" for event in await network_events(owner)
                    )
                finally:
                    release.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("frontend", ["gateway", "proxy"])
async def test_client_disconnect_releases_idle_sse_without_closing_endpoint(
    tmp_path, tls_contexts, frontend
):
    async with source(tls_contexts[0]) as upstream:
        async with owner_for(
            tmp_path,
            network=network(upstream.port, maxConcurrentRequests=1, readTimeoutSeconds=10),
        ) as owner:
            async with endpoint(owner, tls_contexts, upstream.port, frontend) as access:
                await upstream.queue.put(b"data: first\n\n")
                async with access.http.stream(
                    "GET", access.url, headers=access.headers
                ) as response:
                    assert await anext(response.aiter_raw()) == b"data: first\n\n"
                # The HTTP client closed; the endpoint and upstream source stay alive.
                await asyncio.wait_for(upstream.disconnected.wait(), 0.5)
                assert access.server._server.is_serving() and not access.server._closed
                first_events = await ended(owner)
                assert first_events[-1]["result"] == "unknown"
                assert first_events[-1]["scope"] == "forced-proxy-sse"
                assert first_events[-1]["response_bytes"] == len(b"data: first\n\n")
                assert owner.model_allowed
                await upstream.queue.put(b"data: second\n\n")
                await upstream.queue.put(None)
                second = await access.http.get(access.url, headers=access.headers)
                assert second.status_code == 200 and second.content == b"data: second\n\n"
                assert len(upstream.seen) == 2

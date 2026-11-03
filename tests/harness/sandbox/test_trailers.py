"""Separate trailers survive real h1/h2, managed MCP clients and grpc.aio."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import ssl
from contextlib import asynccontextmanager
from types import SimpleNamespace
from urllib.parse import urlsplit

import grpc
import h2.events
import h11
import pytest

from koder_agent.harness.sandbox.egress import EgressDeniedError, RequestIntent
from koder_agent.harness.sandbox.gateway import GATEWAY_AUTH_HEADER, GatewayServer
from koder_agent.mcp.managed_http import managed_http_client_factory
from tests.harness.sandbox.test_egress import binding
from tests.harness.sandbox.test_egress import tls_contexts as tls_contexts
from tests.harness.sandbox.test_http2_connect import outer_client
from tests.harness.sandbox.test_http2_egress import gate_for, h2_peer
from tests.harness.sandbox.test_http2_gateway import completed
from tests.harness.sandbox.test_proxy import next_event

REQUEST_TAIL = (("x-input-checksum", "request-ok"),)
RESPONSE_TAIL = (("x-receipt", "response-ok"),)


@asynccontextmanager
async def h1_peer(context, *, response_trailers=RESPONSE_TAIL):
    requests, tasks, errors = [], set(), []
    context.set_alpn_protocols(["http/1.1"])

    async def accept(reader, writer):
        task = asyncio.current_task()
        tasks.add(task)
        protocol = h11.Connection(h11.SERVER)
        body = bytearray()
        headers = {}
        try:
            while True:
                event = protocol.next_event()
                if event is h11.NEED_DATA:
                    data = await reader.read(65536)
                    if not data:
                        return
                    protocol.receive_data(data)
                elif isinstance(event, h11.Request):
                    headers = {k.decode(): v.decode() for k, v in event.headers}
                elif isinstance(event, h11.Data):
                    body.extend(event.data)
                elif isinstance(event, h11.EndOfMessage):
                    requests.append(
                        {
                            "headers": headers,
                            "body": bytes(body),
                            "trailers": tuple((k.decode(), v.decode()) for k, v in event.headers),
                        }
                    )
                    break
            writer.write(
                protocol.send(
                    h11.Response(status_code=200, headers=[(b"transfer-encoding", b"chunked")])
                )
            )
            writer.write(protocol.send(h11.Data(data=b"ok")))
            writer.write(
                protocol.send(
                    h11.EndOfMessage(
                        headers=[(k.encode(), v.encode()) for k, v in response_trailers]
                    )
                )
            )
            await writer.drain()
        except (ConnectionError, ssl.SSLError, asyncio.CancelledError):
            pass
        except Exception as exc:
            errors.append(exc)
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except (ConnectionError, ssl.SSLError):
                pass
            tasks.discard(task)

    listener = await asyncio.start_server(accept, "127.0.0.1", 0, ssl=context)
    try:
        yield SimpleNamespace(port=listener.sockets[0].getsockname()[1], requests=requests)
    finally:
        listener.close()
        await listener.wait_closed()
        for task in tuple(tasks):
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    assert not errors


def peer_for(protocol, context, trailers=RESPONSE_TAIL):
    return (
        h1_peer(context, response_trailers=trailers)
        if protocol == "h1"
        else h2_peer(context, response_trailers=trailers)
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["h1", "h2"])
async def test_trailers_remain_separate_through_gate_and_h2_gateway(
    tmp_path, tls_contexts, protocol
):
    async with peer_for(protocol, tls_contexts[0]) as peer:
        async with gate_for(tmp_path, peer, tls_contexts[1]) as (owner, gate):
            result = await gate.send(
                owner,
                RequestIntent(
                    "POST",
                    f"https://api.test:{peer.port}/direct",
                    (("te", "trailers"),),
                    b"input",
                    trailers=REQUEST_TAIL,
                ),
            )
            assert result.body == b"ok" and result.trailers == RESPONSE_TAIL
            assert "x-receipt" not in dict(result.headers)
            gateway = GatewayServer(gate)
            try:
                route = await gateway.bind_rule(owner, "api")
                runtime = SimpleNamespace(gateway=gateway, endpoint=await gateway.start())
                async with outer_client(runtime) as outer:
                    tails = {}
                    receive = outer.protocol.receive_data

                    def observe(data):
                        events = receive(data)
                        for event in events:
                            if isinstance(event, h2.events.TrailersReceived):
                                tails[event.stream_id] = tuple(event.headers)
                        return events

                    outer.protocol.receive_data = observe
                    endpoint = urlsplit(route.base_url)
                    outer.responses[1] = {
                        "body": bytearray(),
                        "status": None,
                        "ended": False,
                        "reset": None,
                    }
                    outer.protocol.send_headers(
                        1,
                        [
                            (":method", "POST"),
                            (":scheme", "https"),
                            (":authority", endpoint.netloc),
                            (":path", endpoint.path + "gateway"),
                            ("te", "trailers"),
                            *route.headers.items(),
                        ],
                    )
                    outer.protocol.send_data(1, b"input")
                    outer.protocol.send_headers(1, list(REQUEST_TAIL), end_stream=True)
                    await outer.flush()
                    response = await completed(outer, 1)
                    assert response["status"] == 200 and response["body"] == b"ok"
                    assert tails[1] == RESPONSE_TAIL
                    assert "x-receipt" not in outer.response_headers[1]
            finally:
                await gateway.aclose()
            assert len(peer.requests) == 2
            for request in peer.requests:
                assert request["body"] == b"input" and request["trailers"] == REQUEST_TAIL
                assert "x-input-checksum" not in request["headers"]
                if protocol == "h1":
                    assert request["headers"]["transfer-encoding"] == "chunked"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "field", ["authorization", "host", "content-type", "x-work-token", "marker"]
)
async def test_request_protected_trailers_never_reach_upstream(tmp_path, tls_contexts, field):
    fixed = {
        **binding(kind="host_auth"),
        "id": "fixed-header",
        "auth": {"type": "header", "header": "X-Work-Token"},
    }
    async with h2_peer(tls_contexts[0]) as peer:
        bindings = [binding()] if field == "marker" else [fixed]
        async with gate_for(tmp_path, peer, tls_contexts[1], bindings=bindings) as (
            owner,
            gate,
        ):
            access = await gate.prepare_phase_access(owner)
            tail = (
                (("x-note", access.env["API_KEY"]),)
                if field == "marker"
                else ((field, "forbidden-value"),)
            )
            with pytest.raises(EgressDeniedError):
                await gate.send(
                    owner,
                    RequestIntent(
                        "POST", f"https://api.test:{peer.port}/", body=b"never-sent", trailers=tail
                    ),
                )
            assert not peer.connections and not peer.requests


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["h1", "h2"])
async def test_invalid_response_trailers_cannot_complete_or_update_cookie(
    tmp_path, tls_contexts, protocol
):
    secret_tail = "session=private-trailer-cookie"
    async with peer_for(protocol, tls_contexts[0], (("set-cookie", secret_tail),)) as peer:
        async with gate_for(tmp_path, peer, tls_contexts[1]) as (owner, gate):
            managed = None
            with pytest.raises(EgressDeniedError, match="forbidden_trailer_field"):
                async with gate.stream(
                    owner, RequestIntent("GET", f"https://api.test:{peer.port}/")
                ) as managed:
                    assert "set-cookie" not in dict(managed.headers)
                    chunks = [part async for part in managed.body]
                    pytest.fail(f"invalid tail completed with {len(chunks)} chunks")
            assert managed is not None and not managed.complete and managed.trailers == ()
            assert not gate._states[owner].cookies
            events = await owner.audit.recent(owner.identity.owner_id, owner.identity.generation)
            assert any(event["result"] == "unknown" for event in events)
            assert secret_tail.encode() not in owner.audit.path.read_bytes()


@pytest.mark.asyncio
@pytest.mark.parametrize("http_module", ["httpx", "httpx2"])
async def test_mcp_http_extensions_publish_tail_only_after_real_body_completion(
    tmp_path, tls_contexts, http_module
):
    async with h2_peer(tls_contexts[0], response_trailers=RESPONSE_TAIL) as peer:
        async with gate_for(tmp_path, peer, tls_contexts[1]) as (owner, gate):
            factory = managed_http_client_factory(
                gate, owner, owner.capture(), http_module=http_module
            )
            async with factory() as client:
                async with client.stream(
                    "POST",
                    f"https://api.test:{peer.port}/mcp",
                    content=b"mcp",
                    extensions={"koder_trailers": REQUEST_TAIL},
                ) as response:
                    assert response.extensions["koder_trailers"] == ()
                    assert await response.aread() == b"ok"
                    assert response.extensions["koder_trailers"] == RESPONSE_TAIL
                    assert "x-receipt" not in response.headers
            assert len(peer.requests) == 1 and peer.requests[0]["trailers"] == REQUEST_TAIL
            assert "x-input-checksum" not in peer.requests[0]["headers"]


@asynccontextmanager
async def grpc_peer(tmp_path):
    observed = []

    async def unary(value, context):
        observed.append(("unary", value, dict(context.invocation_metadata())))
        context.set_trailing_metadata((("x-grpc-result", "accepted"),))
        return b"echo:" + value

    async def abort(value, context):
        observed.append(("abort", value, dict(context.invocation_metadata())))
        await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "synthetic invalid request")

    server = grpc.aio.server()
    server.add_generic_rpc_handlers(
        (
            grpc.method_handlers_generic_handler(
                "test.Echo",
                {
                    "Unary": grpc.unary_unary_rpc_method_handler(
                        unary, request_deserializer=lambda v: v, response_serializer=lambda v: v
                    ),
                    "Abort": grpc.unary_unary_rpc_method_handler(
                        abort, request_deserializer=lambda v: v, response_serializer=lambda v: v
                    ),
                },
            ),
        )
    )
    credentials = grpc.ssl_server_credentials(
        (((tmp_path / "key.pem").read_bytes(), (tmp_path / "cert.pem").read_bytes()),)
    )
    port = server.add_secure_port("127.0.0.1:0", credentials)
    await server.start()
    try:
        yield SimpleNamespace(port=port, requests=observed)
    finally:
        await server.stop(0)
        await server.wait_for_termination()


@pytest.mark.asyncio
async def test_real_grpc_unary_and_trailers_only_abort_through_gateway(tmp_path, tls_contexts):
    async with grpc_peer(tmp_path) as peer:
        async with gate_for(
            tmp_path, peer, tls_contexts[1], bindings=[binding(kind="host_auth")]
        ) as (owner, gate):
            wire_responses = []
            stream = gate.stream

            @asynccontextmanager
            async def observed(owner, request):
                async with stream(owner, request) as response:
                    wire_responses.append((request.url, response.headers_end_stream))
                    yield response

            gate.stream = observed
            gateway = GatewayServer(gate)
            try:
                route = await gateway.bind_rule(owner, "api")
                endpoint = urlsplit(route.base_url)
                credentials = grpc.ssl_channel_credentials(
                    root_certificates=gateway.ca_certificate.read_bytes()
                )
                async with grpc.aio.secure_channel(
                    endpoint.netloc, credentials, options=(("grpc.enable_http_proxy", 0),)
                ) as channel:
                    unary = channel.unary_unary(
                        endpoint.path + "test.Echo/Unary",
                        request_serializer=lambda v: v,
                        response_deserializer=lambda v: v,
                    )
                    call = unary(b"hello", metadata=tuple(route.headers.items()), timeout=3)
                    assert await call == b"echo:hello"
                    assert await call.code() == grpc.StatusCode.OK
                    assert dict(await call.trailing_metadata())["x-grpc-result"] == "accepted"
                    abort = channel.unary_unary(
                        endpoint.path + "test.Echo/Abort",
                        request_serializer=lambda v: v,
                        response_deserializer=lambda v: v,
                    )
                    with pytest.raises(grpc.aio.AioRpcError) as error:
                        await abort(b"bad", metadata=tuple(route.headers.items()), timeout=3)
                    assert error.value.code() == grpc.StatusCode.INVALID_ARGUMENT
                    assert error.value.details() == "synthetic invalid request"
                assert [(method, body) for method, body, _ in peer.requests] == [
                    ("unary", b"hello"),
                    ("abort", b"bad"),
                ]
                for _, _, metadata in peer.requests:
                    assert metadata["authorization"] == "Bearer private-sentinel"
                    assert GATEWAY_AUTH_HEADER not in metadata
                assert [(url.rsplit("/", 1)[1], ended) for url, ended in wire_responses] == [
                    ("Unary", False),
                    ("Abort", True),
                ]
            finally:
                await gateway.aclose()


@pytest.mark.asyncio
async def test_h1_chunked_forward_roundtrips_content_digest_with_h2_upstream(
    tmp_path, tls_contexts
):
    upload = b"input"
    request_digest = "sha-256=:" + base64.b64encode(hashlib.sha256(upload).digest()).decode() + ":"
    response_digest = "sha-256=:" + base64.b64encode(hashlib.sha256(b"ok").digest()).decode() + ":"
    response_tail = (("content-digest", response_digest),)
    async with h2_peer(tls_contexts[0], response_trailers=response_tail) as peer:
        async with gate_for(
            tmp_path, peer, tls_contexts[1], bindings=[binding(kind="host_auth")]
        ) as (owner, gate):
            gateway = GatewayServer(gate, forward_proxy=True)
            try:
                endpoint = urlsplit(await gateway.start())
                access = await gate.prepare_phase_access(owner)
                trust = ssl.create_default_context(cafile=str(gateway.ca_certificate))
                trust.set_alpn_protocols(["http/1.1"])
                reader, writer = await asyncio.open_connection(
                    endpoint.hostname, endpoint.port, ssl=trust, server_hostname=endpoint.hostname
                )
                try:
                    assert (
                        writer.get_extra_info("ssl_object").selected_alpn_protocol() == "http/1.1"
                    )
                    protocol = h11.Connection(h11.CLIENT)
                    authority = f"api.test:{peer.port}"
                    writer.write(
                        protocol.send(
                            h11.Request(
                                method="POST",
                                target=f"https://{authority}/digest",
                                headers=[
                                    ("Host", authority),
                                    ("Proxy-Authorization", access.proxy_authorization),
                                    ("Transfer-Encoding", "chunked"),
                                    ("TE", "trailers"),
                                    ("Trailer", "Content-Digest"),
                                ],
                            )
                        )
                    )
                    writer.write(protocol.send(h11.Data(data=upload)))
                    writer.write(
                        protocol.send(
                            h11.EndOfMessage(headers=[("Content-Digest", request_digest)])
                        )
                    )
                    await writer.drain()
                    response = await next_event(reader, protocol)
                    assert isinstance(response, h11.Response) and response.status_code == 200
                    headers = dict(response.headers)
                    assert headers[b"transfer-encoding"] == b"chunked"
                    assert b"content-digest" not in headers
                    body = bytearray()
                    while True:
                        event = await next_event(reader, protocol)
                        if isinstance(event, h11.EndOfMessage):
                            assert (
                                tuple((k.decode(), v.decode()) for k, v in event.headers)
                                == response_tail
                            )
                            break
                        assert isinstance(event, h11.Data)
                        body.extend(event.data)
                    assert body == b"ok"
                finally:
                    if not writer.is_closing():
                        writer.close()
                    async with asyncio.timeout(1):
                        await writer.wait_closed()
                assert len(peer.requests) == 1
                received = peer.requests[0]
                assert received["alpn"] == "h2" and received["body"] == upload
                assert received["trailers"] == (("content-digest", request_digest),)
                assert "content-digest" not in received["headers"]
                assert received["headers"]["te"] == "trailers"
                assert "proxy-authorization" not in received["headers"]
                assert received["headers"]["authorization"] == "Bearer private-sentinel"
            finally:
                await gateway.aclose()

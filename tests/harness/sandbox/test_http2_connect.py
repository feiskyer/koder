"""Native outer h2 CONNECT with independently verified MemoryBIO inner TLS."""

from __future__ import annotations

import asyncio
import ssl
from contextlib import AsyncExitStack, asynccontextmanager
from types import SimpleNamespace
from urllib.parse import urlsplit

import h2.connection
import h2.events
import h11
import pytest
from h2.errors import ErrorCodes

from koder_agent.harness.sandbox.egress import EgressGate
from koder_agent.harness.sandbox.gateway import GatewayServer
from tests.harness.sandbox.test_egress import MemoryVault, binding, network, owner_for
from tests.harness.sandbox.test_egress import tls_contexts as tls_contexts
from tests.harness.sandbox.test_http2_egress import h2_peer
from tests.harness.sandbox.test_http2_proxy import InnerH2, audited, await_audit, child_for


@asynccontextmanager
async def runtime_for(tmp_path, port, tls, *, selective=False, restricted=False, parent=None):
    resolutions = []

    async def resolve(host, target_port):
        resolutions.append((host, target_port))
        return ("127.0.0.1",)

    policy = network(
        port,
        **(
            {"methods": ["POST"], "pathPrefixes": ["/allowed"], "queryKeys": []}
            if restricted
            else {}
        ),
    )
    policy.update(transport="proxy", tlsInspection="selective" if selective else "all")
    context = (
        child_for(tmp_path, parent)
        if parent
        else owner_for(
            tmp_path, network=policy, bindings=[binding(kind="host_auth")] if restricted else []
        )
    )
    async with context as owner:
        gate = EgressGate(MemoryVault(), ssl_context=tls, resolver=resolve)
        gateway = GatewayServer(gate, forward_proxy=True)
        try:
            endpoint = await gateway.start()
            access = await gate.prepare_phase_access(owner)
            yield SimpleNamespace(
                owner=owner,
                gate=gate,
                gateway=gateway,
                endpoint=endpoint,
                access=access,
                port=port,
                resolutions=resolutions,
            )
        finally:
            await gateway.aclose()
            await gate.aclose()


def trust_proxy(runtime):
    return ssl.create_default_context(cafile=str(runtime.gateway.ca_certificate))


@asynccontextmanager
async def outer_client(runtime):
    endpoint = urlsplit(runtime.endpoint)
    context = trust_proxy(runtime)
    context.set_alpn_protocols(["h2"])
    reader, writer = await asyncio.open_connection(
        endpoint.hostname, endpoint.port, ssl=context, server_hostname=endpoint.hostname
    )
    try:
        assert writer.get_extra_info("ssl_object").selected_alpn_protocol() == "h2"
        peer = InnerH2(reader, writer, endpoint.netloc)
        peer.response_headers = {}
        receive = peer.protocol.receive_data

        def observed(data):
            events = receive(data)
            for event in events:
                if isinstance(event, h2.events.ResponseReceived):
                    peer.response_headers[event.stream_id] = dict(event.headers)
            return events

        peer.protocol.receive_data = observed
        await peer.flush()
        yield peer
    finally:
        writer.close()
        try:
            await writer.wait_closed()
        except (ConnectionError, ssl.SSLError):
            pass


async def connect(outer, identifier, runtime, *, auth=True, authority=None):
    outer.responses[identifier] = {
        "body": bytearray(),
        "status": None,
        "ended": False,
        "reset": None,
    }
    headers = [(":method", "CONNECT"), (":authority", authority or f"api.test:{runtime.port}")]
    if auth is not None:
        headers.append(
            ("proxy-authorization", runtime.access.proxy_authorization if auth is True else auth)
        )
    outer.protocol.send_headers(identifier, headers, end_stream=False)
    await outer.flush()
    await outer.receive_until(
        lambda: (
            outer.responses[identifier]["status"] is not None
            or outer.responses[identifier]["reset"] is not None
        )
    )
    return outer.responses[identifier]["status"]


class BioClient:
    """Small test-only TLS peer carried by one outer stream's DATA frames."""

    def __init__(self, outer, identifier, context, protocol, *, server_name="api.test"):
        self.outer, self.identifier, self.offset = outer, identifier, 0
        self.incoming, self.outgoing = ssl.MemoryBIO(), ssl.MemoryBIO()
        context.set_alpn_protocols([protocol])
        self.tls = context.wrap_bio(self.incoming, self.outgoing, server_hostname=server_name)
        self.protocol = protocol
        self.eof = False

    async def flush(self):
        data = self.outgoing.read()
        while data:
            available = min(
                self.outer.protocol.local_flow_control_window(self.identifier),
                self.outer.protocol.max_outbound_frame_size,
                len(data),
            )
            if not available:
                await self.outer.receive_until(
                    lambda: self.outer.protocol.local_flow_control_window(self.identifier) > 0
                )
                continue
            self.outer.protocol.send_data(self.identifier, data[:available])
            data = data[available:]
        await self.outer.flush()

    async def receive(self):
        response = self.outer.responses[self.identifier]
        await self.outer.receive_until(
            lambda: (
                len(response["body"]) > self.offset
                or response["ended"]
                or response["reset"] is not None
            )
        )
        data = bytes(response["body"][self.offset :])
        self.offset += len(data)
        if data:
            self.incoming.write(data)
        elif not self.eof:
            self.incoming.write_eof()
            self.eof = True
        else:
            raise ConnectionError("CONNECT stream closed")

    async def handshake(self):
        async with asyncio.timeout(3):
            while True:
                try:
                    self.tls.do_handshake()
                    await self.flush()
                    assert self.tls.selected_alpn_protocol() == self.protocol
                    return self
                except ssl.SSLWantReadError:
                    await self.flush()
                    await self.receive()

    async def write(self, data):
        self.tls.write(data)
        await self.flush()

    async def read(self):
        async with asyncio.timeout(3):
            while True:
                try:
                    return self.tls.read(16384)
                except ssl.SSLWantReadError:
                    await self.flush()
                    await self.receive()

    async def close(self):
        try:
            self.tls.unwrap()
        except (ssl.SSLWantReadError, ssl.SSLError):
            pass
        await self.flush()
        self.outer.protocol.end_stream(self.identifier)
        await self.outer.flush()


async def request(tls, port, *, method="POST", path="/allowed", body=b"mutation"):
    if tls.protocol == "h2":
        parser = h2.connection.H2Connection()
        parser.initiate_connection()
        parser.send_headers(
            1,
            [
                (":method", method),
                (":scheme", "https"),
                (":authority", f"api.test:{port}"),
                (":path", path),
            ],
            end_stream=not body,
        )
        if body:
            parser.send_data(1, body, end_stream=True)
        wire = parser.data_to_send()
    else:
        parser = h11.Connection(h11.CLIENT)
        wire = parser.send(
            h11.Request(
                method=method,
                target=path,
                headers=[("Host", f"api.test:{port}"), ("Content-Length", str(len(body)))],
            )
        )
        if body:
            wire += parser.send(h11.Data(data=body))
        wire += parser.send(h11.EndOfMessage())
    await tls.write(wire)
    return SimpleNamespace(parser=parser, status=None, body=bytearray(), complete=False)


async def response(tls, result, *, complete=True):
    while not result.complete:
        if tls.protocol == "h2":
            data = await tls.read()
            assert data, "inner TLS ended before response"
            events = result.parser.receive_data(data)
            for event in events:
                if isinstance(event, h2.events.ResponseReceived):
                    result.status = int(dict(event.headers)[b":status"])
                elif isinstance(event, h2.events.DataReceived):
                    result.body.extend(event.data)
                    result.parser.acknowledge_received_data(
                        event.flow_controlled_length, event.stream_id
                    )
                elif isinstance(event, h2.events.StreamEnded):
                    result.complete = True
            await tls.write(result.parser.data_to_send())
        else:
            event = result.parser.next_event()
            if event is h11.NEED_DATA:
                data = await tls.read()
                result.parser.receive_data(data)
                continue
            if isinstance(event, h11.Response):
                result.status = event.status_code
            elif isinstance(event, h11.Data):
                result.body.extend(event.data)
            elif isinstance(event, h11.EndOfMessage):
                result.complete = True
        if not complete and result.body:
            break
    return result


@pytest.mark.asyncio
@pytest.mark.parametrize("inner_protocol", ["http/1.1", "h2"])
async def test_outer_h2_connect_inspects_inner_protocol_and_keeps_secret_policy(
    tmp_path, tls_contexts, inner_protocol
):
    async with h2_peer(tls_contexts[0]) as peer:
        async with runtime_for(tmp_path, peer.port, tls_contexts[1], restricted=True) as runtime:
            async with outer_client(runtime) as outer:
                assert await connect(outer, 1, runtime) == 200
                tls = await BioClient(outer, 1, trust_proxy(runtime), inner_protocol).handshake()
                result = await response(tls, await request(tls, peer.port))
                assert result.status == 200 and result.body == b"ok"
                assert peer.requests[0]["headers"]["authorization"] == "Bearer private-sentinel"
                assert "proxy-authorization" not in peer.requests[0]["headers"]
                assert await connect(outer, 3, runtime) == 200
                denied_tls = await BioClient(
                    outer, 3, trust_proxy(runtime), inner_protocol
                ).handshake()
                denied = await response(
                    denied_tls, await request(denied_tls, peer.port, path="/denied")
                )
                assert denied.status == 403 and len(peer.requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("restricted", [False, True])
async def test_selective_outer_connect_preserves_end_to_end_trust_or_inspects_restricted_host(
    tmp_path, tls_contexts, restricted
):
    async with h2_peer(tls_contexts[0]) as peer:
        async with runtime_for(
            tmp_path, peer.port, tls_contexts[1], selective=True, restricted=restricted
        ) as runtime:
            async with outer_client(runtime) as outer:
                assert await connect(outer, 1, runtime) == 200
                if restricted:
                    with pytest.raises(ssl.SSLCertVerificationError):
                        await BioClient(outer, 1, tls_contexts[1], "h2").handshake()
                    outer.protocol.reset_stream(1, error_code=ErrorCodes.CANCEL)
                    await outer.flush()
                    assert await connect(outer, 3, runtime) == 200
                    tls = await BioClient(outer, 3, trust_proxy(runtime), "h2").handshake()
                else:
                    tls = await BioClient(outer, 1, tls_contexts[1], "h2").handshake()
                result = await response(tls, await request(tls, peer.port))
                assert result.status == 200 and len(peer.requests) == 1
                assert ("authorization" in peer.requests[0]["headers"]) == restricted


@pytest.mark.asyncio
async def test_rst_one_connect_cancels_only_its_inner_request_and_releases_quota(
    tmp_path, tls_contexts
):
    release = asyncio.Event()
    async with h2_peer(
        tls_contexts[0],
        parts=(b"data: first\n\n", b"data: last\n\n"),
        headers=(("content-type", "text/event-stream"),),
        release=release,
    ) as peer:
        async with runtime_for(tmp_path, peer.port, tls_contexts[1]) as runtime:
            async with outer_client(runtime) as outer:
                streams = []
                for identifier, path in ((1, "/cancel"), (3, "/complete")):
                    assert await connect(outer, identifier, runtime) == 200
                    tls = await BioClient(
                        outer, identifier, trust_proxy(runtime), "http/1.1"
                    ).handshake()
                    streams.append((tls, await request(tls, peer.port, path=path)))
                for tls, result in streams:
                    await response(tls, result, complete=False)
                assert len(peer.requests) == 2 and not release.is_set()
                outer.protocol.reset_stream(1, error_code=ErrorCodes.CANCEL)
                await outer.flush()
                await await_audit(runtime.owner, {audited("/cancel", "unknown")})
                release.set()
                tls, result = streams[1]
                assert (await response(tls, result)).body == b"data: first\n\ndata: last\n\n"
                await await_audit(runtime.owner, {audited("/complete", "success")})
                await tls.close()
                await outer.receive_until(lambda: outer.responses[3]["ended"])
                async with asyncio.timeout(3):
                    while runtime.gateway._h2_active_streams:
                        await asyncio.sleep(0.001)
                assert not outer.closed and len(peer.requests) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("revoker", ["owner", "ancestor"])
async def test_owner_or_ancestor_revocation_closes_all_connect_streams(
    tmp_path, tls_contexts, revoker
):
    release = asyncio.Event()
    async with h2_peer(
        tls_contexts[0],
        parts=(b"data: first\n\n", b"data: last\n\n"),
        headers=(("content-type", "text/event-stream"),),
        release=release,
    ) as peer:
        async with AsyncExitStack() as stack:
            parent = (
                await stack.enter_async_context(
                    owner_for(tmp_path, network=network(peer.port), node="parent")
                )
                if revoker == "ancestor"
                else None
            )
            runtime = await stack.enter_async_context(
                runtime_for(tmp_path, peer.port, tls_contexts[1], parent=parent)
            )
            outer = await stack.enter_async_context(outer_client(runtime))
            for identifier, path in ((1, "/one"), (3, "/two")):
                assert await connect(outer, identifier, runtime) == 200
                tls = await BioClient(
                    outer, identifier, trust_proxy(runtime), "http/1.1"
                ).handshake()
                await response(tls, await request(tls, peer.port, path=path), complete=False)
            (parent or runtime.owner).revoke_access("synthetic_outer_connect_revoke")
            await outer.receive_until(lambda: outer.closed)
            assert outer.closed and len(peer.requests) == 2
            await await_audit(
                runtime.owner, {audited("/one", "unknown"), audited("/two", "unknown")}
            )


@pytest.mark.asyncio
@pytest.mark.parametrize("auth", [None, "Basic invalid"])
async def test_connect_missing_or_invalid_auth_returns_407_challenge(tmp_path, tls_contexts, auth):
    async with h2_peer(tls_contexts[0]) as peer:
        async with runtime_for(tmp_path, peer.port, tls_contexts[1]) as runtime:
            async with outer_client(runtime) as outer:
                assert await connect(outer, 1, runtime, auth=auth) == 407
                assert (
                    outer.response_headers[1]["proxy-authenticate"] == 'Basic realm="Koder sandbox"'
                )
                assert not peer.requests and not runtime.resolutions


@pytest.mark.asyncio
async def test_outer_connect_cannot_switch_owner_or_destination(tmp_path, tls_contexts):
    async with h2_peer(tls_contexts[0]) as peer:
        async with runtime_for(tmp_path, peer.port, tls_contexts[1]) as runtime:
            async with owner_for(tmp_path, network=network(peer.port), node="other") as other:
                other_access = await runtime.gate.prepare_phase_access(other)
                async with outer_client(runtime) as outer:
                    assert await connect(outer, 1, runtime) == 200
                    tls = await BioClient(outer, 1, trust_proxy(runtime), "h2").handshake()
                    assert (await response(tls, await request(tls, peer.port))).status == 200
                    assert (
                        await connect(outer, 3, runtime, auth=other_access.proxy_authorization)
                        == 403
                    )
                    assert (
                        await connect(outer, 5, runtime, authority=f"other.test:{peer.port}") == 403
                    )
                    assert await connect(outer, 7, runtime) == 200
                    tls = await BioClient(outer, 7, trust_proxy(runtime), "h2").handshake()
                    assert (await response(tls, await request(tls, peer.port))).status == 200
                    assert len(peer.requests) == 2 and not outer.closed


@pytest.mark.asyncio
async def test_selective_connect_rejects_wrong_sni_before_dns(tmp_path, tls_contexts):
    async with h2_peer(tls_contexts[0]) as peer:
        async with runtime_for(tmp_path, peer.port, tls_contexts[1], selective=True) as runtime:
            async with outer_client(runtime) as outer:
                assert await connect(outer, 1, runtime) == 200
                with pytest.raises((ssl.SSLError, ConnectionError)):
                    await BioClient(
                        outer, 1, tls_contexts[1], "h2", server_name="other.test"
                    ).handshake()
                assert not runtime.resolutions and not peer.requests

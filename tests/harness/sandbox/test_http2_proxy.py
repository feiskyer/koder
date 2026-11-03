"""Real HTTPS CONNECT clients exercise inspected inner HTTP/2 streams."""

from __future__ import annotations

import asyncio
import hashlib
import ssl
from contextlib import AsyncExitStack, asynccontextmanager
from types import SimpleNamespace
from urllib.parse import urlsplit

import h2.config
import h2.connection
import h2.events
import httpx
import pytest
from h2.errors import ErrorCodes

from koder_agent.harness.sandbox.audit import EventLog
from koder_agent.harness.sandbox.control import (
    ExecutionPlan,
    StopResult,
    WorkspaceControl,
    WorkspaceIdentity,
)
from koder_agent.harness.sandbox.egress import EgressGate
from koder_agent.harness.sandbox.proxy import ProxyServer
from tests.harness.sandbox.test_egress import (
    MemoryVault,
    binding,
    network,
    noop,
    owner_for,
    upstream,
)
from tests.harness.sandbox.test_egress import tls_contexts as tls_contexts
from tests.harness.sandbox.test_http2_egress import h2_peer


@asynccontextmanager
async def child_for(tmp_path, parent):
    audit = EventLog(tmp_path / "child.sqlite")
    owner = WorkspaceControl(
        WorkspaceIdentity("runtime", "session", "child", "generation"),
        ExecutionPlan("child", "child-policy", parent.plan.config, "ForcedProxy"),
        audit=audit,
        persist=noop,
        terminate=lambda: asyncio.sleep(0, result=StopResult("confirmed-deleted", "test")),
        parent=parent,
    )
    await owner.begin_start()
    await owner.enter_setup()
    await owner.seal_setup(cleanup_processes=noop, apply_run_policy=noop)
    try:
        yield owner
    finally:
        await owner.emergency_stop()
        await audit.aclose()


@asynccontextmanager
async def proxy_for(
    tmp_path,
    port,
    tls,
    *,
    rules=None,
    bindings=(),
    parent=None,
    policy=None,
    maximum_connections=64,
    websocket_ssl_context=None,
):
    resolutions = []

    async def resolve(host, target_port):
        resolutions.append((host, target_port))
        return ("127.0.0.1",)

    context = (
        child_for(tmp_path, parent)
        if parent is not None
        else owner_for(
            tmp_path, network=policy or network(port, **(rules or {})), bindings=bindings
        )
    )
    async with context as owner:
        gate = EgressGate(
            MemoryVault(),
            ssl_context=tls,
            websocket_ssl_context=websocket_ssl_context,
            resolver=resolve,
        )
        proxy = ProxyServer(gate, tls=True, maximum_connections=maximum_connections)
        try:
            endpoint = await proxy.start()
            access = await gate.prepare_phase_access(owner)
            yield SimpleNamespace(
                owner=owner,
                gate=gate,
                proxy=proxy,
                endpoint=endpoint,
                access=access,
                port=port,
                resolutions=resolutions,
            )
        finally:
            await proxy.aclose()
            await gate.aclose()


def proxy_trust(runtime):
    return ssl.create_default_context(cafile=str(runtime.proxy.ca_certificate))


def httpx_client(runtime):
    return httpx.AsyncClient(
        proxy=httpx.Proxy(
            runtime.endpoint,
            auth=(runtime.access.username, runtime.access.password),
            ssl_context=proxy_trust(runtime),
        ),
        verify=proxy_trust(runtime),
        http2=True,
        trust_env=False,
        timeout=3,
    )


class InnerH2:
    def __init__(self, reader, writer, authority):
        self.reader, self.writer, self.authority = reader, writer, authority
        self.protocol = h2.connection.H2Connection(
            config=h2.config.H2Configuration(
                client_side=True,
                header_encoding="utf-8",
                validate_outbound_headers=False,
                normalize_outbound_headers=False,
            )
        )
        self.responses = {}
        self.closed = False
        self.protocol.initiate_connection()

    async def flush(self):
        self.writer.write(self.protocol.data_to_send())
        await self.writer.drain()

    async def send(
        self,
        stream_id,
        *,
        method="GET",
        path="/allowed",
        authority=None,
        headers=(),
        body=b"",
        end_stream=True,
    ):
        self.responses[stream_id] = {
            "body": bytearray(),
            "status": None,
            "ended": False,
            "reset": None,
        }
        self.protocol.send_headers(
            stream_id,
            [
                (":method", method),
                (":scheme", "https"),
                (":authority", authority or self.authority),
                (":path", path),
                *headers,
            ],
            end_stream=end_stream and not body,
        )
        if body:
            self.protocol.send_data(stream_id, body, end_stream=end_stream)
        await self.flush()

    async def receive_until(self, predicate):
        async with asyncio.timeout(3):
            while not predicate() and not self.closed:
                data = await self.reader.read(65536)
                if not data:
                    self.closed = True
                    break
                for event in self.protocol.receive_data(data):
                    if isinstance(event, h2.events.ResponseReceived):
                        self.responses[event.stream_id]["status"] = int(
                            dict(event.headers)[":status"]
                        )
                    elif isinstance(event, h2.events.DataReceived):
                        self.responses[event.stream_id]["body"].extend(event.data)
                        self.protocol.acknowledge_received_data(
                            event.flow_controlled_length, event.stream_id
                        )
                    elif isinstance(event, h2.events.StreamEnded):
                        self.responses[event.stream_id]["ended"] = True
                    elif isinstance(event, h2.events.StreamReset):
                        self.responses[event.stream_id]["reset"] = event.error_code
                    elif isinstance(event, h2.events.ConnectionTerminated):
                        self.closed = True
                if not self.closed:
                    await self.flush()


@asynccontextmanager
async def inner_h2(runtime):
    endpoint = urlsplit(runtime.endpoint)
    outer = proxy_trust(runtime)
    outer.set_alpn_protocols(["h2", "http/1.1"])
    reader, writer = await asyncio.open_connection(
        endpoint.hostname, endpoint.port, ssl=outer, server_hostname=endpoint.hostname
    )
    try:
        assert writer.get_extra_info("ssl_object").selected_alpn_protocol() == "http/1.1"
        authority = f"api.test:{runtime.port}"
        writer.write(
            (
                f"CONNECT {authority} HTTP/1.1\r\nHost: {authority}\r\n"
                f"Proxy-Authorization: {runtime.access.proxy_authorization}\r\n\r\n"
            ).encode()
        )
        await writer.drain()
        assert (await reader.readuntil(b"\r\n\r\n")).startswith(b"HTTP/1.1 200")
        inner = proxy_trust(runtime)
        inner.set_alpn_protocols(["h2"])
        await writer.start_tls(inner, server_hostname="api.test")
        assert writer.get_extra_info("ssl_object").selected_alpn_protocol() == "h2"
        client = InnerH2(reader, writer, authority)
        await client.flush()
        yield client
    finally:
        writer.close()
        try:
            await writer.wait_closed()
        except (ConnectionError, ssl.SSLError):
            pass


async def await_audit(owner, expected):
    async with asyncio.timeout(3):
        while True:
            events = await owner.audit.recent(owner.identity.owner_id, owner.identity.generation)
            found = {
                (event["path_digest"], event["result"])
                for event in events
                if event["kind"] == "network_request"
            }
            if expected <= found:
                return events
            await asyncio.sleep(0.001)


def audited(path, result):
    return hashlib.sha256(path.encode()).hexdigest(), result


@pytest.mark.asyncio
@pytest.mark.parametrize("upstream_protocol", ["h2", "http/1.1"])
async def test_httpx_inner_h2_preserves_post_auth_and_l7_rules(
    tmp_path, tls_contexts, upstream_protocol
):
    async with AsyncExitStack() as stack:
        if upstream_protocol == "h2":
            peer = await stack.enter_async_context(h2_peer(tls_contexts[0]))
            port, seen = peer.port, peer.requests
        else:
            port, seen = await stack.enter_async_context(upstream(tls_contexts[0]))
        runtime = await stack.enter_async_context(
            proxy_for(
                tmp_path,
                port,
                tls_contexts[1],
                bindings=[binding(kind="host_auth")],
                rules={"methods": ["POST"], "pathPrefixes": ["/allowed"], "queryKeys": ["q"]},
            )
        )
        async with httpx_client(runtime) as client:
            response = await client.post(
                f"https://api.test:{port}/allowed?q=1", content=b"mutation"
            )
            assert response.http_version == "HTTP/2" and response.status_code == 200
            denied = await client.post(f"https://api.test:{port}/outside?q=1", content=b"denied")
            assert denied.status_code == 403
        assert len(seen) == 1
        if upstream_protocol == "h2":
            assert seen[0]["body"] == b"mutation" and seen[0]["alpn"] == "h2"
            assert seen[0]["headers"]["authorization"] == "Bearer private-sentinel"
        else:
            assert seen[0][1] == b"mutation"
            assert dict(seen[0][0].headers)[b"authorization"] == b"Bearer private-sentinel"


@pytest.mark.asyncio
async def test_reset_one_mutating_stream_preserves_its_concurrent_sibling(tmp_path, tls_contexts):
    release = asyncio.Event()
    async with h2_peer(tls_contexts[0], parts=(b"first", b"last"), release=release) as peer:
        async with proxy_for(tmp_path, peer.port, tls_contexts[1]) as runtime:
            async with inner_h2(runtime) as client:
                await client.send(1, method="POST", path="/cancel", body=b"cancel-mutation")
                await client.send(3, method="POST", path="/complete", body=b"complete-mutation")
                await client.receive_until(lambda: all(client.responses[s]["body"] for s in (1, 3)))
                assert len(peer.requests) == 2 and not release.is_set()
                client.protocol.reset_stream(1, error_code=ErrorCodes.CANCEL)
                await client.flush()
                await await_audit(runtime.owner, {audited("/cancel", "unknown")})
                release.set()
                await client.receive_until(lambda: client.responses[3]["ended"])
                assert not client.closed and client.responses[3]["body"] == b"firstlast"
                await await_audit(runtime.owner, {audited("/complete", "success")})
                assert len(peer.requests) == 2
                assert {request["body"] for request in peer.requests} == {
                    b"cancel-mutation",
                    b"complete-mutation",
                }


@pytest.mark.asyncio
@pytest.mark.parametrize("revoke", ["owner", "ancestor"])
async def test_revocation_closes_all_inner_h2_streams(tmp_path, tls_contexts, revoke):
    release = asyncio.Event()
    async with h2_peer(tls_contexts[0], parts=(b"first", b"last"), release=release) as peer:
        async with AsyncExitStack() as stack:
            parent = None
            if revoke == "ancestor":
                parent = await stack.enter_async_context(
                    owner_for(tmp_path, network=network(peer.port), node="parent")
                )
            runtime = await stack.enter_async_context(
                proxy_for(tmp_path, peer.port, tls_contexts[1], parent=parent)
            )
            client = await stack.enter_async_context(inner_h2(runtime))
            await client.send(1, path="/one")
            await client.send(3, path="/two")
            await client.receive_until(lambda: all(client.responses[s]["body"] for s in (1, 3)))
            (parent or runtime.owner).revoke_access("synthetic_inner_h2_revoke")
            await client.receive_until(lambda: client.closed)
            assert client.closed and not any(client.responses[s]["ended"] for s in (1, 3))
            assert len(peer.requests) == 2
            await await_audit(
                runtime.owner, {audited("/one", "unknown"), audited("/two", "unknown")}
            )


@pytest.mark.asyncio
@pytest.mark.parametrize("replacement", ["authority", "host", "port", "proxy-auth", "connect"])
async def test_inner_stream_cannot_replace_connect_target_or_owner(
    tmp_path, tls_contexts, replacement
):
    async with h2_peer(tls_contexts[0]) as peer:
        policy = network(peer.port)
        policy["allowedHosts"].append("other.test")
        policy["rules"].append(
            {
                "id": "other",
                "host": "other.test",
                "port": peer.port,
                "allowedNetworks": ["127.0.0.1/32"],
            }
        )
        async with proxy_for(tmp_path, peer.port, tls_contexts[1], policy=policy) as runtime:
            async with owner_for(tmp_path, network=policy, node="other-owner") as other:
                other_access = await runtime.gate.prepare_phase_access(other)
                async with inner_h2(runtime) as client:
                    preflight = list(runtime.resolutions)
                    headers = ()
                    authority = None
                    method = "GET"
                    if replacement == "authority":
                        authority = f"other.test:{peer.port}"
                    elif replacement == "host":
                        headers = (("host", f"other.test:{peer.port}"),)
                    elif replacement == "port":
                        authority = f"api.test:{peer.port + 1}"
                    elif replacement == "proxy-auth":
                        headers = (("proxy-authorization", other_access.proxy_authorization),)
                    else:
                        method = "CONNECT"
                    await client.send(1, method=method, authority=authority, headers=headers)
                    await client.receive_until(
                        lambda: (
                            client.responses[1]["ended"] or client.responses[1]["reset"] is not None
                        )
                    )
                    response = client.responses[1]
                    expected_statuses = (
                        {407} if replacement == "proxy-auth" else {400, 403, 405, 421}
                    )
                    assert (
                        client.closed
                        or response["reset"] is not None
                        or response["status"] in expected_statuses
                    )
                    assert not peer.requests and runtime.resolutions == preflight


@pytest.mark.asyncio
async def test_trusting_both_proxy_tls_layers_does_not_trust_upstream(tmp_path, tls_contexts):
    async with h2_peer(tls_contexts[0]) as peer:
        untrusted = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        async with proxy_for(tmp_path, peer.port, untrusted) as runtime:
            async with httpx_client(runtime) as client:
                response = await client.get(f"https://api.test:{peer.port}/allowed")
                assert response.http_version == "HTTP/2" and response.status_code == 502
            assert not peer.requests


@pytest.mark.asyncio
async def test_h2_stream_slots_are_shared_across_connect_connections(tmp_path, tls_contexts):
    async with h2_peer(tls_contexts[0]) as peer:
        async with proxy_for(
            tmp_path, peer.port, tls_contexts[1], maximum_connections=2
        ) as runtime:
            async with AsyncExitStack() as stack:
                first = await stack.enter_async_context(inner_h2(runtime))
                second = await stack.enter_async_context(inner_h2(runtime))
                await first.send(1, method="POST", path="/pending-one", end_stream=False)
                await second.send(1, method="POST", path="/pending-two", end_stream=False)
                async with asyncio.timeout(3):
                    while runtime.proxy._h2_active_streams != 2:
                        await asyncio.sleep(0.001)
                assert not peer.requests
                await first.send(3, path="/over-capacity")
                await first.receive_until(lambda: first.responses[3]["ended"])
                assert first.responses[3]["status"] == 503 and not peer.requests
                assert runtime.proxy._h2_active_streams == 2
                first.protocol.reset_stream(1, error_code=ErrorCodes.CANCEL)
                await first.flush()
                async with asyncio.timeout(3):
                    while runtime.proxy._h2_active_streams != 1:
                        await asyncio.sleep(0.001)
                await first.send(5, path="/released-slot")
                await first.receive_until(lambda: first.responses[5]["ended"])
                assert first.responses[5]["status"] == 200
                assert len(peer.requests) == 1
                assert peer.requests[0]["headers"][":path"] == "/released-slot"
            async with asyncio.timeout(3):
                while runtime.proxy._h2_active_streams:
                    await asyncio.sleep(0.001)

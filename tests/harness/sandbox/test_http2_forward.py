"""Ordinary h2 forward requests share the existing gateway and CONNECT listener."""

from __future__ import annotations

from contextlib import AsyncExitStack, asynccontextmanager
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest

from koder_agent.harness.sandbox.egress import EgressGate
from koder_agent.harness.sandbox.gateway import GatewayServer
from tests.harness.sandbox.test_egress import MemoryVault, binding, network, owner_for, upstream
from tests.harness.sandbox.test_egress import tls_contexts as tls_contexts
from tests.harness.sandbox.test_http2_connect import (
    BioClient,
    connect,
    outer_client,
    request,
    response,
    trust_proxy,
)
from tests.harness.sandbox.test_http2_egress import h2_peer
from tests.harness.sandbox.test_http2_gateway import completed, send_route


@asynccontextmanager
async def runtime_for(tmp_path, port, tls, *, scheme="https", rules=None, enabled=True):
    resolutions = []

    async def resolve(host, target_port):
        resolutions.append((host, target_port))
        return ("127.0.0.1",)

    async with owner_for(
        tmp_path,
        network=network(port, scheme=scheme, **(rules or {})),
        bindings=[binding(kind="host_auth")] if scheme == "https" else [],
    ) as owner:
        gate = EgressGate(MemoryVault(), ssl_context=tls, resolver=resolve)
        gateway = GatewayServer(gate, forward_proxy=enabled)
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


async def forward(
    outer,
    identifier,
    runtime,
    *,
    scheme="https",
    path="/allowed",
    method="POST",
    body=b"mutation",
    auth=None,
    headers=(),
):
    outer.responses[identifier] = {
        "body": bytearray(),
        "status": None,
        "ended": False,
        "reset": None,
    }
    values = [
        (":method", method),
        (":scheme", scheme),
        (":authority", f"api.test:{runtime.port}"),
        (":path", path),
        ("proxy-authorization", auth or runtime.access.proxy_authorization),
        *headers,
    ]
    outer.protocol.send_headers(identifier, values, end_stream=not body)
    if body:
        outer.protocol.send_data(identifier, body, end_stream=True)
    await outer.flush()
    return await completed(outer, identifier)


@pytest.mark.asyncio
@pytest.mark.parametrize("scheme", ["http", "https"])
async def test_h2_forward_schemes_share_gate_authentication_and_l7_policy(
    tmp_path, tls_contexts, scheme
):
    async with AsyncExitStack() as stack:
        if scheme == "https":
            peer = await stack.enter_async_context(h2_peer(tls_contexts[0]))
            port, seen = peer.port, peer.requests
        else:
            port, seen = await stack.enter_async_context(upstream(None))
        runtime = await stack.enter_async_context(
            runtime_for(
                tmp_path,
                port,
                tls_contexts[1],
                scheme=scheme,
                rules={"methods": ["POST"], "pathPrefixes": ["/allowed"], "queryKeys": ["q"]},
            )
        )
        async with outer_client(runtime) as outer:
            result = await forward(outer, 1, runtime, scheme=scheme, path="/allowed?q=one")
            assert result["status"] == 200 and result["body"] == b"ok"
            for identifier, method, path in (
                (3, "GET", "/allowed"),
                (5, "POST", "/denied"),
                (7, "POST", "/allowed?secret=no"),
            ):
                assert (
                    await forward(
                        outer, identifier, runtime, scheme=scheme, method=method, path=path
                    )
                )["status"] == 403
            assert len(seen) == 1 and not outer.closed
            if scheme == "https":
                assert seen[0]["alpn"] == "h2" and seen[0]["body"] == b"mutation"
                headers = seen[0]["headers"]
                assert headers["authorization"] == "Bearer private-sentinel"
            else:
                assert seen[0][1] == b"mutation"
                headers = {name.decode(): value.decode() for name, value in seen[0][0].headers}
            assert (
                "proxy-authorization" not in headers
                and "x-koder-gateway-authorization" not in headers
            )


@pytest.mark.asyncio
async def test_h2_forward_rejects_other_owner_mixed_auth_and_host_without_rebinding(
    tmp_path, tls_contexts, record_property
):
    async with h2_peer(tls_contexts[0]) as peer:
        async with runtime_for(tmp_path, peer.port, tls_contexts[1]) as runtime:
            async with owner_for(tmp_path, network=network(peer.port), node="other") as other:
                foreign = await runtime.gate.prepare_phase_access(other)
                async with outer_client(runtime) as outer:
                    assert (await forward(outer, 1, runtime))["status"] == 200
                    assert (await forward(outer, 3, runtime, auth=foreign.proxy_authorization))[
                        "status"
                    ] == 403
                    assert (
                        await forward(
                            outer, 5, runtime, headers=tuple(runtime.route.headers.items())
                        )
                    )["status"] == 400
                    assert (await forward(outer, 7, runtime))["status"] == 200
                    assert len(peer.requests) == 2 and not outer.closed
                    rejected = await forward(
                        outer, 9, runtime, headers=(("host", "other.test:443"),)
                    )
                    record_property("host_mismatch_connection_closed", outer.closed)
                    record_property("host_mismatch_stream_reset", rejected["reset"])
                    record_property("host_mismatch_http_status", rejected["status"])
                    assert (
                        outer.closed or rejected["reset"] is not None or rejected["status"] == 400
                    )
                    assert len(peer.requests) == 2


@pytest.mark.asyncio
async def test_gateway_only_listener_does_not_enable_h2_forward(tmp_path, tls_contexts):
    async with h2_peer(tls_contexts[0]) as peer:
        async with runtime_for(tmp_path, peer.port, tls_contexts[1], enabled=False) as runtime:
            async with outer_client(runtime) as outer:
                assert (await forward(outer, 1, runtime))["status"] == 400
                assert not peer.requests and not runtime.resolutions
                await send_route(outer, 3, runtime.route, method="POST", body=b"gateway")
                assert (await completed(outer, 3))["status"] == 200
                assert len(peer.requests) == 1


@pytest.mark.asyncio
async def test_shared_h2_listener_serves_gateway_forward_and_connect_on_one_connection(
    tmp_path, tls_contexts
):
    async with h2_peer(tls_contexts[0]) as peer:
        async with runtime_for(tmp_path, peer.port, tls_contexts[1]) as runtime:
            async with outer_client(runtime) as outer:
                await send_route(outer, 1, runtime.route, "gateway", method="POST", body=b"gateway")
                assert (await completed(outer, 1))["status"] == 200
                assert (await forward(outer, 3, runtime, path="/forward", body=b"forward"))[
                    "status"
                ] == 200
                assert await connect(outer, 5, runtime) == 200
                tls = await BioClient(outer, 5, trust_proxy(runtime), "http/1.1").handshake()
                result = await response(
                    tls, await request(tls, peer.port, path="/connect", body=b"connect")
                )
                assert result.status == 200 and result.body == b"ok"
                assert [r["headers"][":path"] for r in peer.requests] == [
                    "/gateway",
                    "/forward",
                    "/connect",
                ]
                assert [r["body"] for r in peer.requests] == [b"gateway", b"forward", b"connect"]
                assert all(
                    r["headers"]["authorization"] == "Bearer private-sentinel"
                    for r in peer.requests
                )
                assert not outer.closed
                endpoint = urlsplit(runtime.route.base_url)
                outer.responses[7] = {
                    "body": bytearray(),
                    "status": None,
                    "ended": False,
                    "reset": None,
                }
                outer.protocol.send_headers(
                    7,
                    [
                        (":method", "GET"),
                        (":scheme", "http"),
                        (":authority", endpoint.netloc),
                        (":path", endpoint.path + "gateway"),
                        *runtime.route.headers.items(),
                    ],
                    end_stream=True,
                )
                await outer.flush()
                assert (await completed(outer, 7))["status"] == 400
                assert len(peer.requests) == 3

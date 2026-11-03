"""Actual gateway HTTP/2 clients retain one admission across concurrent streams."""

from __future__ import annotations

import asyncio
import ssl
from contextlib import AsyncExitStack, asynccontextmanager
from types import SimpleNamespace
from urllib.parse import urlsplit

import httpx
import pytest
from h2.errors import ErrorCodes

from koder_agent.harness.sandbox.egress import EgressGate
from koder_agent.harness.sandbox.gateway import GATEWAY_AUTH_HEADER, GatewayServer
from tests.harness.sandbox.test_egress import MemoryVault, binding, network, owner_for, upstream
from tests.harness.sandbox.test_egress import tls_contexts as tls_contexts
from tests.harness.sandbox.test_gateway import client as gateway_client
from tests.harness.sandbox.test_http2_egress import h2_peer
from tests.harness.sandbox.test_http2_proxy import InnerH2, audited, await_audit


@asynccontextmanager
async def gateway_for(tmp_path, port, tls, *, bindings=()):
    resolutions = []

    async def resolve(host, target_port):
        resolutions.append((host, target_port))
        return ("127.0.0.1",)

    async with owner_for(tmp_path, network=network(port), bindings=bindings) as owner:
        gate = EgressGate(MemoryVault(), ssl_context=tls, resolver=resolve)
        gateway = GatewayServer(gate, forward_proxy=True)
        try:
            route = await gateway.bind_rule(owner, "api")
            yield SimpleNamespace(
                owner=owner, gate=gate, gateway=gateway, route=route, resolutions=resolutions
            )
        finally:
            await gateway.aclose()
            await gate.aclose()


@asynccontextmanager
async def raw_gateway(runtime):
    endpoint = urlsplit(await runtime.gateway.start())
    trust = ssl.create_default_context(cafile=str(runtime.gateway.ca_certificate))
    trust.set_alpn_protocols(["h2"])
    reader, writer = await asyncio.open_connection(
        endpoint.hostname, endpoint.port, ssl=trust, server_hostname=endpoint.hostname
    )
    try:
        assert writer.get_extra_info("ssl_object").selected_alpn_protocol() == "h2"
        client = InnerH2(reader, writer, endpoint.netloc)
        await client.flush()
        yield client
    finally:
        writer.close()
        try:
            await writer.wait_closed()
        except (ConnectionError, ssl.SSLError):
            pass


async def send_route(client, stream_id, route, path="allowed", *, headers=(), **kwargs):
    await client.send(
        stream_id,
        path=urlsplit(route.base_url).path + path,
        headers=((*route.headers.items(), *headers)),
        **kwargs,
    )


async def completed(client, stream_id):
    await client.receive_until(
        lambda: (
            client.responses[stream_id]["ended"] or client.responses[stream_id]["reset"] is not None
        )
    )
    return client.responses[stream_id]


@pytest.mark.asyncio
@pytest.mark.parametrize("upstream_protocol", ["h2", "http/1.1"])
async def test_httpx_gateway_h2_get_post_keep_authentication_host_side(
    tmp_path, tls_contexts, upstream_protocol
):
    response_headers = (
        ("authorization", "private-response"),
        ("set-cookie", "login=private; Path=/"),
    )
    async with AsyncExitStack() as stack:
        if upstream_protocol == "h2":
            peer = await stack.enter_async_context(
                h2_peer(tls_contexts[0], headers=response_headers)
            )
            port, seen = peer.port, peer.requests
        else:
            port, seen = await stack.enter_async_context(
                upstream(
                    tls_contexts[0],
                    response_headers=[(k.encode(), v.encode()) for k, v in response_headers],
                )
            )
        runtime = await stack.enter_async_context(
            gateway_for(tmp_path, port, tls_contexts[1], bindings=[binding(kind="host_auth")])
        )
        async with gateway_client(runtime.gateway, http2=True, timeout=3) as http:
            responses = [
                await http.get(
                    runtime.route.base_url + "allowed?q=one", headers=runtime.route.headers
                ),
                await http.post(
                    runtime.route.base_url + "allowed?q=two",
                    headers=runtime.route.headers,
                    content=b"mutation",
                ),
            ]
            assert all(r.status_code == 200 and r.http_version == "HTTP/2" for r in responses)
            assert len({r.extensions["stream_id"] for r in responses}) == 2
            assert (
                responses[0].extensions["network_stream"]
                is responses[1].extensions["network_stream"]
            )
            assert all(
                "authorization" not in r.headers and "set-cookie" not in r.headers
                for r in responses
            )
        assert len(seen) == 2
        for index, request in enumerate(seen):
            headers = (
                request["headers"]
                if upstream_protocol == "h2"
                else {k.decode(): v.decode() for k, v in request[0].headers}
            )
            body = request["body"] if upstream_protocol == "h2" else request[1]
            assert headers["authorization"] == "Bearer private-sentinel"
            assert GATEWAY_AUTH_HEADER not in headers and "proxy-authorization" not in headers
            assert body == (b"" if index == 0 else b"mutation")


@pytest.mark.asyncio
async def test_gateway_h2_reset_cancels_only_one_concurrent_mutation(tmp_path, tls_contexts):
    release = asyncio.Event()
    async with h2_peer(tls_contexts[0], parts=(b"first", b"last"), release=release) as peer:
        async with gateway_for(tmp_path, peer.port, tls_contexts[1]) as runtime:
            async with raw_gateway(runtime) as client:
                await send_route(client, 1, runtime.route, "cancel", method="POST", body=b"one")
                await send_route(client, 3, runtime.route, "complete", method="POST", body=b"two")
                await client.receive_until(lambda: all(client.responses[s]["body"] for s in (1, 3)))
                assert len(peer.requests) == 2 and not release.is_set()
                client.protocol.reset_stream(1, error_code=ErrorCodes.CANCEL)
                await client.flush()
                await await_audit(runtime.owner, {audited("/cancel", "unknown")})
                release.set()
                assert (await completed(client, 3))["body"] == b"firstlast"
                assert not client.closed
                await await_audit(runtime.owner, {audited("/complete", "success")})
                assert len(peer.requests) == 2


@pytest.mark.asyncio
async def test_gateway_connection_does_not_rebind_to_other_owner_or_epoch(tmp_path, tls_contexts):
    async with h2_peer(tls_contexts[0]) as peer:
        async with gateway_for(tmp_path, peer.port, tls_contexts[1]) as runtime:
            async with owner_for(tmp_path, network=network(peer.port), node="other") as other:
                other_route = await runtime.gateway.bind_rule(other, "api")
                async with raw_gateway(runtime) as client:
                    await client.send(
                        1,
                        path="/" + "0" * 32 + "/unknown",
                        headers=tuple(other_route.headers.items()),
                    )
                    assert (await completed(client, 1))["status"] == 403
                    await send_route(client, 3, runtime.route, "first-a")
                    assert (await completed(client, 3))["status"] == 200
                    await send_route(client, 5, other_route, "rejected-b")
                    assert (await completed(client, 5))["status"] == 403
                    await other.lock_network("rotate-other")
                    await other.clear_lock("rotate-other")
                    fresh_other = await runtime.gateway.bind_rule(other, "api")
                    assert fresh_other.admission.epoch != other_route.admission.epoch
                    await send_route(client, 7, other_route, "stale-b")
                    assert (await completed(client, 7))["status"] == 401
                    await send_route(client, 9, fresh_other, "fresh-b")
                    assert (await completed(client, 9))["status"] == 403
                    await send_route(client, 11, runtime.route, "still-a")
                    assert (await completed(client, 11))["status"] == 200 and not client.closed
                    assert [r["headers"][":path"] for r in peer.requests] == [
                        "/first-a",
                        "/still-a",
                    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("cross_origin", [False, True])
async def test_h2_gateway_location_mapping_stays_within_bound_origin(
    tmp_path, tls_contexts, cross_origin
):
    location = "https://other.test/next" if cross_origin else "/next?q=one"
    async with upstream(
        tls_contexts[0], status=302, response_headers=[(b"location", location.encode())]
    ) as (port, seen):
        async with gateway_for(tmp_path, port, tls_contexts[1]) as runtime:
            async with gateway_client(
                runtime.gateway, http2=True, timeout=3, follow_redirects=False
            ) as http:
                response = await http.get(
                    runtime.route.base_url + "redirect", headers=runtime.route.headers
                )
                assert response.http_version == "HTTP/2"
                if cross_origin:
                    assert response.status_code == 502 and "location" not in response.headers
                else:
                    assert response.status_code == 302
                    assert response.headers["location"] == runtime.route.base_url + "next?q=one"
                assert len(seen) == 1


@pytest.mark.asyncio
async def test_gateway_h2_sse_frames_remain_incremental_and_revoke(tmp_path, tls_contexts):
    release = asyncio.Event()
    async with h2_peer(
        tls_contexts[0],
        parts=(b"data: ", b"first\n\n", b"data: last\n\n"),
        headers=(("content-type", "text/event-stream"),),
        release=release,
    ) as peer:
        async with gateway_for(tmp_path, peer.port, tls_contexts[1]) as runtime:
            async with gateway_client(runtime.gateway, http2=True, timeout=3) as http:
                async with http.stream(
                    "GET", runtime.route.base_url + "events", headers=runtime.route.headers
                ) as response:
                    assert response.status_code == 200 and response.http_version == "HTTP/2"
                    chunks = response.aiter_raw()
                    first = bytearray()
                    while not first.endswith(b"\n\n"):
                        first.extend(await anext(chunks))
                    assert first == b"data: first\n\n" and not release.is_set()
                    runtime.owner.revoke_access("synthetic_gateway_h2_revoke")
                    with pytest.raises(httpx.HTTPError):
                        await anext(chunks)
            assert len(peer.requests) == 1
            await await_audit(runtime.owner, {audited("/events", "unknown")})


@pytest.mark.asyncio
@pytest.mark.parametrize("replacement", ["authority", "host", "mixed-auth", "connect"])
async def test_gateway_h2_rejects_endpoint_and_frontend_identity_mixing(
    tmp_path, tls_contexts, replacement
):
    async with h2_peer(tls_contexts[0]) as peer:
        async with gateway_for(tmp_path, peer.port, tls_contexts[1]) as runtime:
            async with raw_gateway(runtime) as client:
                headers = ()
                authority = None
                method = "GET"
                if replacement == "authority":
                    authority = "other.test:443"
                elif replacement == "host":
                    headers = (("host", "other.test:443"),)
                elif replacement == "mixed-auth":
                    access = await runtime.gate.prepare_phase_access(runtime.owner)
                    headers = (("proxy-authorization", access.proxy_authorization),)
                else:
                    method = "CONNECT"
                await send_route(
                    client, 1, runtime.route, method=method, authority=authority, headers=headers
                )
                response = await completed(client, 1)
                assert (
                    client.closed
                    or response["reset"] is not None
                    or response["status"] in {400, 405, 421, 501}
                )
                assert not peer.requests and not runtime.resolutions

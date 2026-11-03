"""Actual HTTPS gateway clients use the existing egress policy and TLS sender."""

from __future__ import annotations

import asyncio
import json
import shutil
import ssl
import time
from urllib.parse import urlsplit

import httpx
import pytest

from koder_agent.harness.sandbox.egress import EgressGate
from koder_agent.harness.sandbox.gateway import GATEWAY_AUTH_HEADER, GatewayServer
from tests.harness.sandbox.test_egress import MemoryVault, binding, network, owner_for, upstream
from tests.harness.sandbox.test_egress import tls_contexts as tls_contexts


async def loopback(*_):
    return ("127.0.0.1",)


def client(gateway, **kwargs):
    return httpx.AsyncClient(
        verify=ssl.create_default_context(cafile=str(gateway.ca_certificate)),
        trust_env=False,
        **kwargs,
    )


def forward_client(gateway, endpoint, access):
    trust = ssl.create_default_context(cafile=str(gateway.ca_certificate))
    return httpx.AsyncClient(
        verify=trust,
        proxy=httpx.Proxy(endpoint, auth=(access.username, access.password), ssl_context=trust),
        trust_env=False,
    )


async def raw(gateway, data):
    url = urlsplit(await gateway.start())
    reader, writer = await asyncio.open_connection(
        url.hostname,
        url.port,
        ssl=ssl.create_default_context(cafile=str(gateway.ca_certificate)),
        server_hostname=url.hostname,
    )
    try:
        writer.write(data)
        await writer.drain()
        return await reader.read()
    finally:
        writer.close()
        await writer.wait_closed()


@pytest.mark.asyncio
async def test_real_httpx_uses_base_url_and_separate_header_without_proxy(tmp_path, tls_contexts):
    async with upstream(tls_contexts[0], response_body=b"real response") as (port, seen):
        async with owner_for(
            tmp_path,
            network=network(port, methods=["POST"], pathPrefixes=["/allowed"], queryKeys=["q"]),
            bindings=[binding(kind="host_auth")],
        ) as owner:
            gate = EgressGate(MemoryVault(), ssl_context=tls_contexts[1], resolver=loopback)
            gateway = GatewayServer(gate)
            try:
                access = await gateway.bind_rule(owner, "api")
                assert access.authorization not in repr(access)
                assert access.authorization not in access.base_url
                async with client(
                    gateway, base_url=access.base_url, headers=access.headers
                ) as http:
                    response = await http.post("allowed?q=ok", content=b"synthetic body")
                assert response.status_code == 200 and response.content == b"real response"
                request, body = seen[0]
                headers = dict(request.headers)
                assert request.target == b"/allowed?q=ok" and body == b"synthetic body"
                assert headers[b"authorization"] == b"Bearer private-sentinel"
                assert GATEWAY_AUTH_HEADER.encode() not in headers
                assert b"proxy-authorization" not in headers
                events = await owner.audit.recent(
                    owner.identity.owner_id, owner.identity.generation
                )
                encoded = json.dumps(events)
                assert "private-sentinel" not in encoded and access.authorization not in encoded
                assert any(event["result"] == "success" for event in events)
                directory = gateway.ca_certificate.parent
            finally:
                await gateway.aclose()
                await gate.aclose()
            assert not gateway._connections and not gateway._routes
            assert not directory.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("scheme", ["http", "https"])
async def test_shared_listener_serves_real_httpx_gateway_and_standard_proxy(
    tmp_path, tls_contexts, scheme
):
    async with upstream(tls_contexts[0] if scheme == "https" else None) as (port, seen):
        async with owner_for(
            tmp_path,
            network=network(port, scheme=scheme, pathPrefixes=["/allowed"]),
            bindings=[binding(kind="host_auth")] if scheme == "https" else [],
        ) as owner:
            gate = EgressGate(MemoryVault(), ssl_context=tls_contexts[1], resolver=loopback)
            gateway = GatewayServer(gate, forward_proxy=True)
            try:
                endpoint = await gateway.start()
                access = await gate.prepare_phase_access(owner)
                route = await gateway.bind_rule(owner, "api")
                assert route.authorization == access.proxy_authorization
                assert urlsplit(route.base_url).netloc == urlsplit(endpoint).netloc
                directory = gateway.ca_certificate.parent
                async with (
                    client(gateway, base_url=route.base_url, headers=route.headers) as direct,
                    forward_client(gateway, endpoint, access) as proxy,
                ):
                    responses = await asyncio.gather(
                        direct.post("allowed", content=b"gateway"),
                        proxy.post(f"{scheme}://api.test:{port}/allowed", content=b"proxy"),
                    )
                    assert all(response.status_code == 200 for response in responses)
                assert {body for _, body in seen} == {b"gateway", b"proxy"}
                for request, _ in seen:
                    headers = dict(request.headers)
                    assert request.target == b"/allowed"
                    assert GATEWAY_AUTH_HEADER.encode() not in headers
                    assert b"proxy-authorization" not in headers
                    if scheme == "https":
                        assert headers[b"authorization"] == b"Bearer private-sentinel"
            finally:
                await gateway.aclose()
                await gate.aclose()
            assert not gateway._server.is_serving()
            assert not gateway._connections and not gateway._routes and not gateway._owners
            assert not directory.exists() and not gate._states


@pytest.mark.asyncio
async def test_shared_listener_rejects_mixed_or_wrong_auth_without_fallback(tmp_path, tls_contexts):
    async with upstream(tls_contexts[0]) as (port, seen):
        async with owner_for(tmp_path, network=network(port)) as owner:
            gate = EgressGate(MemoryVault(), ssl_context=tls_contexts[1], resolver=loopback)
            gateway = GatewayServer(gate, forward_proxy=True)
            try:
                route = await gateway.bind_rule(owner, "api")
                access = await gate.prepare_phase_access(owner)
                endpoint = await gateway.start()
                url = urlsplit(route.base_url)
                gateway_auth = f"{GATEWAY_AUTH_HEADER}: {route.authorization}"
                proxy_auth = f"Proxy-Authorization: {access.proxy_authorization}"
                requests = [
                    ("GET", url.path + "allowed", url.netloc, [gateway_auth, proxy_auth], 400),
                    ("GET", url.path + "allowed", url.netloc, [proxy_auth], 400),
                    (
                        "GET",
                        url.path + "allowed",
                        url.netloc,
                        [f"{GATEWAY_AUTH_HEADER}: invalid"],
                        401,
                    ),
                ]
                for method, target in (
                    ("GET", f"https://api.test:{port}/allowed"),
                    ("CONNECT", f"api.test:{port}"),
                ):
                    for auth in ([gateway_auth], [gateway_auth, proxy_auth]):
                        requests.append((method, target, f"api.test:{port}", auth, 400))
                for method, target, host, headers, status in requests:
                    reply = await raw(
                        gateway,
                        (
                            f"{method} {target} HTTP/1.1\r\nHost: {host}\r\n"
                            + "\r\n".join(headers)
                            + "\r\n\r\n"
                        ).encode(),
                    )
                    assert reply.startswith(f"HTTP/1.1 {status}".encode())
                # HTTPX sends proxy auth on CONNECT and gateway auth inside the
                # inspected TLS tunnel; the inner header must also be rejected.
                async with forward_client(gateway, endpoint, access) as proxy:
                    response = await proxy.get(
                        f"https://api.test:{port}/allowed", headers=route.headers
                    )
                assert response.status_code == 400 and seen == []
            finally:
                await gateway.aclose()
                await gate.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["revoke", "close"])
async def test_shared_listener_bounds_and_closes_both_live_sse_frontends(
    tmp_path, tls_contexts, ending
):
    release = asyncio.Event()
    async with upstream(
        tls_contexts[0],
        wait=release,
        streaming=True,
        response_headers=[(b"Content-Type", b"text/event-stream")],
        response_body=b"data: first\n\n",
    ) as (port, seen):
        async with owner_for(tmp_path, network=network(port)) as owner:
            gate = EgressGate(MemoryVault(), ssl_context=tls_contexts[1], resolver=loopback)
            gateway = GatewayServer(gate, forward_proxy=True, maximum_connections=2)
            try:
                route = await gateway.bind_rule(owner, "api")
                endpoint = await gateway.start()
                access = await gate.prepare_phase_access(owner)
                directory = gateway.ca_certificate.parent
                async with (
                    client(gateway, headers=route.headers) as direct,
                    forward_client(gateway, endpoint, access) as proxy,
                    asyncio.timeout(5),
                ):
                    async with (
                        direct.stream("GET", route.base_url + "allowed") as gateway_response,
                        proxy.stream("GET", f"https://api.test:{port}/allowed") as proxy_response,
                    ):
                        streams = [gateway_response.aiter_raw(), proxy_response.aiter_raw()]
                        assert gateway_response.status_code == proxy_response.status_code == 200
                        assert await asyncio.gather(*(anext(stream) for stream in streams)) == [
                            b"data: first\n\n",
                            b"data: first\n\n",
                        ]
                        assert not release.is_set() and len(gateway._connections) == 2
                        with pytest.raises(httpx.HTTPError):
                            await direct.get(route.base_url + "allowed")
                        tasks = [connection.task for connection in gateway._connections.values()]
                        # Active clients keep reading while TLS close handshakes run.
                        results = await asyncio.gather(
                            owner.lock_network("manual")
                            if ending == "revoke"
                            else gateway.aclose(),
                            *(anext(stream) for stream in streams),
                            return_exceptions=True,
                        )
                        assert results[0] is None
                        assert all(isinstance(result, httpx.HTTPError) for result in results[1:])
                        await asyncio.gather(*tasks, return_exceptions=True)
                    assert not gateway._connections and not gateway._routes
                    if ending == "revoke":
                        assert (await direct.get(route.base_url + "allowed")).status_code == 401
                        with pytest.raises(httpx.ProxyError, match="407"):
                            await proxy.get(f"https://api.test:{port}/allowed")
                assert len(seen) == 2
            finally:
                release.set()
                await gateway.aclose()
                await gate.aclose()
            assert not gateway._server.is_serving() and not directory.exists()
            assert not gateway._owners and not gate._states


@pytest.mark.asyncio
async def test_real_curl_header_is_supplied_on_stdin_not_argv(tmp_path, tls_contexts):
    curl = shutil.which("curl")
    if curl is None:
        pytest.skip("curl executable is not installed; HTTPX path is independently tested")
    async with upstream(tls_contexts[0]) as (port, seen):
        async with owner_for(tmp_path, network=network(port)) as owner:
            gate = EgressGate(MemoryVault(), ssl_context=tls_contexts[1], resolver=loopback)
            gateway = GatewayServer(gate)
            process = None
            try:
                access = await gateway.bind_rule(owner, "api")
                process = await asyncio.create_subprocess_exec(
                    curl,
                    "-q",
                    "--config",
                    "-",
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                config = (
                    f'url = "{access.base_url}allowed"\n'
                    f'header = "{GATEWAY_AUTH_HEADER}: {access.authorization}"\n'
                    f'cacert = "{gateway.ca_certificate}"\n'
                    'noproxy = "*"\nsilent\nshow-error\nmax-time = 5\n'
                )
                stdout, stderr = await asyncio.wait_for(process.communicate(config.encode()), 8)
                assert process.returncode == 0, stderr.decode()
                assert stdout == b"ok" and len(seen) == 1
            finally:
                if process is not None and process.returncode is None:
                    process.kill()
                    await process.wait()
                await gateway.aclose()
                await gate.aclose()


@pytest.mark.asyncio
async def test_cross_owner_route_and_old_epoch_never_rebind(tmp_path, tls_contexts):
    async with upstream(tls_contexts[0]) as (port, seen):
        async with (
            owner_for(tmp_path, network=network(port), node="a") as a,
            owner_for(tmp_path, network=network(port), node="b") as b,
        ):
            gate = EgressGate(MemoryVault(), ssl_context=tls_contexts[1], resolver=loopback)
            gateway = GatewayServer(gate, forward_proxy=True)
            try:
                aa, bb = await gateway.bind_rule(a, "api"), await gateway.bind_rule(b, "api")
                async with client(gateway) as http:
                    assert (
                        await http.get(aa.base_url + "allowed", headers=bb.headers)
                    ).status_code == 403
                    assert (
                        await http.get(bb.base_url + "allowed", headers=aa.headers)
                    ).status_code == 403
                    assert seen == []
                    assert (
                        await http.get(aa.base_url + "allowed", headers=aa.headers)
                    ).status_code == 200
                    await a.lock_network("manual")
                    assert (
                        await http.get(aa.base_url + "allowed", headers=aa.headers)
                    ).status_code == 401
                    await a.clear_lock("manual")
                    new = await gateway.bind_rule(a, "api")
                    assert new.base_url != aa.base_url
                    assert (
                        await http.get(aa.base_url + "allowed", headers=new.headers)
                    ).status_code == 403
                    assert (
                        await http.get(new.base_url + "allowed", headers=new.headers)
                    ).status_code == 200
                assert len(seen) == 2
            finally:
                await gateway.aclose()
                await gate.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "suffix,method",
    [
        ("forbidden", "GET"),
        ("allowed?extra=x", "GET"),
        ("allowed", "DELETE"),
        ("%2e%2e/allowed", "GET"),
        ("/evil.test/allowed", "GET"),
    ],
)
async def test_fixed_rule_cannot_be_bypassed(tmp_path, tls_contexts, suffix, method):
    async with upstream(tls_contexts[0]) as (port, seen):
        async with owner_for(
            tmp_path,
            network=network(port, methods=["GET"], pathPrefixes=["/allowed"], queryKeys=["ok"]),
        ) as owner:
            gate = EgressGate(MemoryVault(), ssl_context=tls_contexts[1], resolver=loopback)
            gateway = GatewayServer(gate)
            try:
                access = await gateway.bind_rule(owner, "api")
                async with client(gateway) as http:
                    result = await http.request(
                        method, access.base_url + suffix, headers=access.headers
                    )
                assert result.status_code == 403
                assert seen == []
            finally:
                await gateway.aclose()
                await gate.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure", ["missing-auth", "duplicate-auth", "host", "absolute", "connect", "upgrade"]
)
async def test_protocol_errors_do_not_reach_upstream(tmp_path, tls_contexts, failure):
    async with upstream(tls_contexts[0]) as (port, seen):
        async with owner_for(tmp_path, network=network(port)) as owner:
            gate = EgressGate(MemoryVault(), ssl_context=tls_contexts[1], resolver=loopback)
            gateway = GatewayServer(gate)
            try:
                access = await gateway.bind_rule(owner, "api")
                url = urlsplit(access.base_url)
                target, method = url.path + "allowed", "GET"
                headers = [f"Host: {url.netloc}", f"{GATEWAY_AUTH_HEADER}: {access.authorization}"]
                if failure == "missing-auth":
                    headers.pop()
                if failure == "duplicate-auth":
                    headers.append(headers[-1])
                if failure == "host":
                    headers[0] = "Host: evil.test"
                if failure == "absolute":
                    target = "https://api.test/allowed"
                if failure == "connect":
                    method, target = "CONNECT", "api.test:443"
                if failure == "upgrade":
                    headers.append("Upgrade: websocket")
                reply = await raw(
                    gateway,
                    (
                        f"{method} {target} HTTP/1.1\r\n" + "\r\n".join(headers) + "\r\n\r\n"
                    ).encode(),
                )
                assert reply.startswith((b"HTTP/1.1 400", b"HTTP/1.1 401", b"HTTP/1.1 501"))
                assert seen == []
            finally:
                await gateway.aclose()
                await gate.aclose()


@pytest.mark.asyncio
async def test_owner_expiry_refuses_new_requests(tmp_path, tls_contexts):
    async with upstream(tls_contexts[0]) as (port, seen):
        async with owner_for(
            tmp_path, network=network(port), bindings=[binding(kind="host_auth")]
        ) as owner:
            vault = MemoryVault()
            gate = EgressGate(vault, ssl_context=tls_contexts[1], resolver=loopback)
            gateway = GatewayServer(gate)
            try:
                access = await gateway.bind_rule(owner, "api")
                owner._absolute_deadline = time.monotonic() - 1
                async with client(gateway) as http:
                    assert (
                        await http.get(access.base_url + "allowed", headers=access.headers)
                    ).status_code == 401
                assert seen == []
            finally:
                await gateway.aclose()
                await gate.aclose()


@pytest.mark.asyncio
async def test_revoke_closes_inflight_request_without_replay(tmp_path, tls_contexts):
    release = asyncio.Event()
    request = None
    async with upstream(tls_contexts[0], wait=release) as (port, seen):
        async with owner_for(
            tmp_path, network=network(port), bindings=[binding(kind="host_auth")]
        ) as owner:
            vault = MemoryVault()
            gate = EgressGate(vault, ssl_context=tls_contexts[1], resolver=loopback)
            gateway = GatewayServer(gate)
            try:
                access = await gateway.bind_rule(owner, "api")
                async with client(gateway) as http:
                    request = asyncio.create_task(
                        http.post(
                            access.base_url + "allowed",
                            headers=access.headers,
                            content=b"one effect",
                        )
                    )
                    async with asyncio.timeout(3):
                        while not seen:
                            await asyncio.sleep(0.01)
                    vault.revoke()
                    with pytest.raises(httpx.HTTPError):
                        await request
                assert len(seen) == 1 and not gateway._routes
            finally:
                release.set()
                if request is not None and not request.done():
                    request.cancel()
                    await asyncio.gather(request, return_exceptions=True)
                await gateway.aclose()
                await gate.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "location,status", [("/allowed?ok=redirect", 302), ("https://evil.test/target", 502)]
)
async def test_redirect_never_leaks_gateway_credentials_off_origin(
    tmp_path, tls_contexts, location, status
):
    async with upstream(
        tls_contexts[0], status=302, response_headers=[(b"Location", location.encode())]
    ) as (port, seen):
        async with owner_for(tmp_path, network=network(port)) as owner:
            gate = EgressGate(MemoryVault(), ssl_context=tls_contexts[1], resolver=loopback)
            gateway = GatewayServer(gate)
            try:
                access = await gateway.bind_rule(owner, "api")
                async with client(gateway) as http:
                    response = await http.get(access.base_url + "allowed", headers=access.headers)
                assert response.status_code == status
                if status == 302:
                    assert response.headers["location"] == access.base_url + "allowed?ok=redirect"
                assert len(seen) == 1
            finally:
                await gateway.aclose()
                await gate.aclose()


@pytest.mark.asyncio
async def test_binding_capacity_is_bounded_and_same_binding_reused(tmp_path, tls_contexts):
    async with upstream(tls_contexts[0]) as (port, _):
        async with (
            owner_for(tmp_path, network=network(port), node="a") as a,
            owner_for(tmp_path, network=network(port), node="b") as b,
        ):
            gate = EgressGate(MemoryVault(), ssl_context=tls_contexts[1], resolver=loopback)
            gateway = GatewayServer(gate, maximum_routes=1)
            try:
                one, two = await asyncio.gather(
                    gateway.bind_rule(a, "api"), gateway.bind_rule(a, "api")
                )
                assert one == two and len(gateway._routes) == 1
                with pytest.raises(ValueError, match="capacity"):
                    await gateway.bind_rule(b, "api")
                with pytest.raises(ValueError, match="declared"):
                    await gateway.bind_rule(a, "unknown")
            finally:
                await gateway.aclose()
                await gate.aclose()


def test_gateway_never_opens_cleartext_authentication():
    with pytest.raises(ValueError, match="requires TLS"):
        GatewayServer(None, tls=False)


@pytest.mark.asyncio
async def test_close_during_binding_does_not_publish_or_retain_a_route(
    tmp_path, tls_contexts, monkeypatch
):
    async with upstream(tls_contexts[0]) as (port, _):
        async with owner_for(tmp_path, network=network(port)) as owner:
            gate = EgressGate(MemoryVault(), ssl_context=tls_contexts[1], resolver=loopback)
            gateway = GatewayServer(gate)
            started, release = asyncio.Event(), asyncio.Event()
            original = gateway.start

            async def delayed_start():
                value = await original()
                started.set()
                await release.wait()
                return value

            monkeypatch.setattr(gateway, "start", delayed_start)
            binding_task = asyncio.create_task(gateway.bind_rule(owner, "api"))
            try:
                await started.wait()
                await gateway.aclose()
                release.set()
                with pytest.raises(RuntimeError, match="closed"):
                    await binding_task
                assert gateway._routes == {}
            finally:
                release.set()
                await asyncio.gather(binding_task, return_exceptions=True)
                await gateway.aclose()
                await gate.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("boundary", ["rule-request", "gateway-request", "gateway-response"])
async def test_rule_and_gateway_byte_limits_are_independent(tmp_path, tls_contexts, boundary):
    async with upstream(tls_contexts[0], response_body=b"four") as (port, seen):
        async with owner_for(
            tmp_path,
            network=network(port, maxRequestBytes=3 if boundary == "rule-request" else 100),
        ) as owner:
            gate = EgressGate(MemoryVault(), ssl_context=tls_contexts[1], resolver=loopback)
            gateway = GatewayServer(
                gate,
                body_bytes=3 if boundary == "gateway-request" else 100,
                response_bytes=3 if boundary == "gateway-response" else 100,
            )
            try:
                access = await gateway.bind_rule(owner, "api")
                async with client(gateway) as http:
                    response = await http.post(
                        access.base_url + "allowed", headers=access.headers, content=b"four"
                    )
                assert (
                    response.status_code
                    == {"rule-request": 403, "gateway-request": 413, "gateway-response": 502}[
                        boundary
                    ]
                )
                assert len(seen) == (1 if boundary == "gateway-response" else 0)
            finally:
                await gateway.aclose()
                await gate.aclose()


@pytest.mark.asyncio
async def test_upstream_deadline_does_not_replay_an_effect(tmp_path, tls_contexts):
    release = asyncio.Event()
    async with upstream(tls_contexts[0], wait=release) as (port, seen):
        async with owner_for(tmp_path, network=network(port, requestTimeoutSeconds=0.05)) as owner:
            gate = EgressGate(MemoryVault(), ssl_context=tls_contexts[1], resolver=loopback)
            gateway = GatewayServer(gate)
            try:
                access = await gateway.bind_rule(owner, "api")
                async with client(gateway) as http:
                    response = await http.post(
                        access.base_url + "allowed", headers=access.headers, content=b"one effect"
                    )
                assert response.status_code == 502 and len(seen) == 1
            finally:
                release.set()
                await gateway.aclose()
                await gate.aclose()


@pytest.mark.asyncio
async def test_untrusted_upstream_certificate_is_not_bypassed_by_gateway_tls(
    tmp_path, tls_contexts
):
    async with upstream(tls_contexts[0]) as (port, seen):
        async with owner_for(tmp_path, network=network(port)) as owner:
            gate = EgressGate(MemoryVault(), resolver=loopback)
            gateway = GatewayServer(gate)
            try:
                access = await gateway.bind_rule(owner, "api")
                async with client(gateway) as http:
                    response = await http.get(access.base_url + "allowed", headers=access.headers)
                assert response.status_code == 502 and seen == []
            finally:
                await gateway.aclose()
                await gate.aclose()


@pytest.mark.asyncio
async def test_unrequested_sse_response_streams_before_waiting_for_eof(tmp_path, tls_contexts):
    release = asyncio.Event()
    async with upstream(
        tls_contexts[0],
        wait=release,
        streaming=True,
        response_headers=[(b"Content-Type", b"text/event-stream")],
        response_body=b"data: first\n\n",
    ) as (port, seen):
        async with owner_for(tmp_path, network=network(port)) as owner:
            gate = EgressGate(MemoryVault(), ssl_context=tls_contexts[1], resolver=loopback)
            gateway = GatewayServer(gate)
            try:
                access = await gateway.bind_rule(owner, "api")
                async with client(gateway) as http, asyncio.timeout(1):
                    async with http.stream(
                        "GET", access.base_url + "allowed", headers=access.headers
                    ) as response:
                        assert response.status_code == 200 and len(seen) == 1
                        chunks = response.aiter_raw()
                        assert await anext(chunks) == b"data: first\n\n"
                        assert not release.is_set()
                        release.set()
                        assert [chunk async for chunk in chunks] == []
            finally:
                release.set()
                await gateway.aclose()
                await gate.aclose()

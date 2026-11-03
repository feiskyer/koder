"""Selective CONNECT with actual TLS clients, proxy and EgressGate."""

from __future__ import annotations

import asyncio
import ssl
from contextlib import asynccontextmanager
from types import SimpleNamespace
from urllib.parse import urlsplit

import httpx
import pytest

from koder_agent.harness.sandbox.egress import EgressGate
from koder_agent.harness.sandbox.gateway import GatewayServer
from tests.harness.sandbox.test_egress import (
    MemoryVault,
    binding,
    network,
    owner_for,
    upstream,
)
from tests.harness.sandbox.test_egress import tls_contexts as tls_contexts


@asynccontextmanager
async def selective(tmp_path, port, tls, *, rule=None, bindings=()):
    resolutions = []

    async def resolve(host, target_port):
        resolutions.append((host, target_port))
        return ("127.0.0.1",)

    async with owner_for(
        tmp_path,
        network={
            **network(port, **(rule or {})),
            "transport": "proxy",
            "tlsInspection": "selective",
        },
        bindings=bindings,
    ) as owner:
        gate = EgressGate(MemoryVault(), ssl_context=tls, resolver=resolve)
        proxy = GatewayServer(gate, forward_proxy=True)
        directory = None
        try:
            endpoint = await proxy.start()
            directory = proxy.ca_certificate.parent
            access = await gate.prepare_phase_access(owner)
            yield SimpleNamespace(
                owner=owner,
                gate=gate,
                proxy=proxy,
                endpoint=endpoint,
                access=access,
                resolutions=resolutions,
            )
        finally:
            await proxy.aclose()
            await gate.aclose()
        assert not proxy._connections and not gate._states
        assert directory is not None and not directory.exists()


def client(runtime, *, trust):
    return httpx.AsyncClient(
        proxy=httpx.Proxy(
            runtime.endpoint,
            auth=(runtime.access.username, runtime.access.password),
            ssl_context=ssl.create_default_context(cafile=str(runtime.proxy.ca_certificate)),
        ),
        verify=trust,
        trust_env=False,
        timeout=3,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("version", [ssl.TLSVersion.TLSv1_2, ssl.TLSVersion.TLSv1_3])
async def test_end_to_end_tls_uses_upstream_identity_and_one_pinned_resolution(
    tmp_path, tls_contexts, version
):
    tls_contexts[1].minimum_version = tls_contexts[1].maximum_version = version
    async with upstream(tls_contexts[0], response_body=b"end-to-end") as (port, seen):
        async with selective(tmp_path, port, tls_contexts[1]) as runtime:
            # Only trust the actual upstream for inner TLS, never the proxy CA.
            async with client(runtime, trust=tls_contexts[1]) as http:
                response = await http.post(f"https://api.test:{port}/opaque?q=1", content=b"input")
            assert response.status_code == 200 and response.content == b"end-to-end"
            assert runtime.resolutions == [("api.test", port)]
            request, body = seen[0]
            assert request.target == b"/opaque?q=1" and body == b"input"
            assert b"proxy-authorization" not in dict(request.headers)
            # Wait for natural EOF and its durable end event without cancelling it.
            async with asyncio.timeout(3):
                await asyncio.gather(*(item.task for item in runtime.proxy._connections.values()))
            events = await runtime.owner.audit.recent(
                runtime.owner.identity.owner_id, runtime.owner.identity.generation
            )
            tunnels = [event for event in events if event["scope"] == "host-tunnel"]
            assert tunnels and all(event["path_digest"] is None for event in tunnels)
            assert all(event["credential_id"] is None for event in tunnels)
            assert any(event["peer_ip"] == "127.0.0.1" for event in tunnels)
            assert any((event["request_bytes"] or 0) > len(body) for event in tunnels)
            terminal = [event for event in tunnels if event["result"] != "begin"]
            assert len(terminal) == 1
            # HTTPX may close/reset after the complete body before upstream EOF.
            assert (terminal[0]["result"], terminal[0]["reason"]) in {
                ("success", None),
                ("unknown", "client_closed_early"),
                ("unknown", "upstream_failed"),
            }


@pytest.mark.asyncio
@pytest.mark.parametrize("restricted", ["http", "credential"])
async def test_restricted_destination_still_uses_inspection(tmp_path, tls_contexts, restricted):
    async with upstream(tls_contexts[0]) as (port, seen):
        async with selective(
            tmp_path,
            port,
            tls_contexts[1],
            rule={"methods": ["GET"], "pathPrefixes": ["/allowed"], "queryKeys": []}
            if restricted == "http"
            else {},
            bindings=[binding(kind="host_auth")] if restricted == "credential" else [],
        ) as runtime:
            trust = ssl.create_default_context(cafile=str(runtime.proxy.ca_certificate))
            async with client(runtime, trust=trust) as http:
                response = await http.get(f"https://api.test:{port}/allowed")
                assert response.status_code == 200
                if restricted == "http":
                    denied = await http.post(f"https://api.test:{port}/denied?q=1")
                    assert denied.status_code == 403
            assert len(seen) == 1
            headers = dict(seen[0][0].headers)
            if restricted == "credential":
                assert headers[b"authorization"] == b"Bearer private-sentinel"
            events = await runtime.owner.audit.recent(
                runtime.owner.identity.owner_id, runtime.owner.identity.generation
            )
            assert not any(event["scope"] == "host-tunnel" for event in events)


@pytest.mark.asyncio
async def test_client_rejects_untrusted_upstream_without_tls_fallback(tmp_path, tls_contexts):
    async with upstream(tls_contexts[0]) as (port, seen):
        async with selective(tmp_path, port, tls_contexts[1]) as runtime:
            # Trusting the proxy for inner TLS must not make the upstream trusted.
            trust = ssl.create_default_context(cafile=str(runtime.proxy.ca_certificate))
            async with client(runtime, trust=trust) as http:
                with pytest.raises(httpx.ConnectError, match="CERTIFICATE_VERIFY_FAILED"):
                    await http.get(f"https://api.test:{port}/allowed")
            assert not seen
            assert runtime.resolutions == [("api.test", port)]


@pytest.mark.asyncio
@pytest.mark.parametrize("server_name,protocols", [("other.test", ["http/1.1"]), ("api.test", [])])
async def test_bad_client_hello_is_closed_before_upstream_dns(
    tmp_path, tls_contexts, server_name, protocols
):
    async with upstream(tls_contexts[0]) as (port, seen):
        async with selective(tmp_path, port, tls_contexts[1]) as runtime:
            url = urlsplit(runtime.endpoint)
            reader, writer = await asyncio.open_connection(
                url.hostname,
                url.port,
                ssl=ssl.create_default_context(cafile=str(runtime.proxy.ca_certificate)),
                server_hostname=url.hostname,
            )
            try:
                target = f"api.test:{port}"
                writer.write(
                    (
                        f"CONNECT {target} HTTP/1.1\r\nHost: {target}\r\n"
                        f"Proxy-Authorization: {runtime.access.proxy_authorization}\r\n\r\n"
                    ).encode()
                )
                await writer.drain()
                response = await reader.readuntil(b"\r\n\r\n")
                assert response.startswith(b"HTTP/1.1 200")
                context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
                context.set_alpn_protocols(protocols)
                incoming, outgoing = ssl.MemoryBIO(), ssl.MemoryBIO()
                connection = context.wrap_bio(incoming, outgoing, server_hostname=server_name)
                with pytest.raises(ssl.SSLWantReadError):
                    connection.do_handshake()
                writer.write(outgoing.read())
                await writer.drain()
                async with asyncio.timeout(3):
                    assert await reader.read() == b""
            finally:
                writer.close()
                await writer.wait_closed()
            assert not runtime.resolutions and not seen
            await runtime.proxy.aclose()
            events = await runtime.owner.audit.recent(
                runtime.owner.identity.owner_id, runtime.owner.identity.generation
            )
            reason = "sni_mismatch" if server_name != "api.test" else "invalid_client_hello"
            assert any(
                event["scope"] == "host-tunnel" and event["reason"] == reason for event in events
            )


@pytest.mark.asyncio
async def test_revocation_closes_actual_end_to_end_tls_stream_without_replay(
    tmp_path, tls_contexts
):
    release = asyncio.Event()
    async with upstream(tls_contexts[0], response_body=b"first", streaming=True, wait=release) as (
        port,
        seen,
    ):
        async with selective(tmp_path, port, tls_contexts[1]) as runtime:
            async with client(runtime, trust=tls_contexts[1]) as http:
                async with http.stream("GET", f"https://api.test:{port}/stream") as response:
                    chunks = response.aiter_bytes()
                    assert await anext(chunks) == b"first"
                    runtime.owner.revoke_access("synthetic_revoke")
                    with pytest.raises(httpx.TransportError):
                        async with asyncio.timeout(3):
                            await anext(chunks)
            await runtime.proxy.aclose()
            assert len(seen) == 1 and not runtime.proxy._connections
            events = await runtime.owner.audit.recent(
                runtime.owner.identity.owner_id, runtime.owner.identity.generation
            )
            assert any(
                event["scope"] == "host-tunnel" and event["result"] == "unknown" for event in events
            )

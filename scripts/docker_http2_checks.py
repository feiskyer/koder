"""Run the existing real Docker gateway acceptance against an h2-only TLS peer."""

from __future__ import annotations

import asyncio
import hashlib
import importlib.metadata
import json
import ssl
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import h2.config
import h2.connection
import h2.events
from docker_egress_acceptance import make_tls
from docker_gateway_checks import verify_gateway


@asynccontextmanager
async def http2_upstream(
    base, report, *, streaming_path=None, response_trailers=(), record_request_trailers=False
):
    from koder_agent.auth.vault import CredentialRecord, SecretRef, SecretStore, UnlockSource
    from koder_agent.harness.sandbox.control import SandboxControlRuntime
    from koder_agent.harness.sandbox.egress import EgressGate

    directory = base / "gateway-upstream"
    directory.mkdir()
    certificate, tls = make_tls(directory)
    tls.set_alpn_protocols(["h2"])
    vault = SecretStore(directory / "vault.enc")
    controls = SandboxControlRuntime(audit_path=directory / "audit.sqlite", vault=vault)
    peer = SimpleNamespace(
        secret="synthetic-gateway-host-auth-" + report["run_id"],
        requests=[],
        runtime=None,
        controls=controls,
    )
    servers, tasks, writers, failures = [], set(), set(), []

    async def handle(reader, writer):
        task = asyncio.current_task()
        tasks.add(task)
        writers.add(writer)
        protocol = h2.connection.H2Connection(
            config=h2.config.H2Configuration(client_side=False, header_encoding="utf-8")
        )
        streams = {}
        try:
            connection = writer.get_extra_info("ssl_object")
            assert connection.selected_alpn_protocol() == "h2"
            protocol.initiate_connection()
            writer.write(protocol.data_to_send())
            await writer.drain()
            while data := await reader.read(65536):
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
                        headers, body, trailers = streams.pop(event.stream_id)
                        authenticated = headers.get("authorization") == "Bearer " + peer.secret
                        peer.requests.append(
                            {
                                "method": headers[":method"],
                                "path": headers[":path"],
                                "body": body.decode(),
                                "authenticated": authenticated,
                                "gateway_auth_forwarded": "x-koder-gateway-authorization"
                                in headers,
                                "proxy_auth_forwarded": "proxy-authorization" in headers,
                                "tls_version": connection.version(),
                                "alpn": connection.selected_alpn_protocol(),
                                "stream_id": event.stream_id,
                                "phase": peer.runtime.control.phase.value,
                                "epoch": peer.runtime.control.epoch,
                                **(
                                    {
                                        "request_trailers": trailers,
                                        "content_digest_header": headers.get("content-digest"),
                                        "te": headers.get("te"),
                                    }
                                    if record_request_trailers
                                    else {}
                                ),
                            }
                        )
                        streaming = headers[":path"] == streaming_path
                        response = b"first" if streaming else b"gateway-accepted"
                        protocol.send_headers(
                            event.stream_id,
                            [
                                (":status", "200" if authenticated else "403"),
                                ("content-type", "text/plain"),
                                ("content-length", "100" if streaming else str(len(response))),
                            ],
                        )
                        protocol.send_data(
                            event.stream_id,
                            response,
                            end_stream=not streaming and not response_trailers,
                        )
                        if response_trailers and not streaming:
                            protocol.send_headers(
                                event.stream_id, response_trailers, end_stream=True
                            )
                    elif isinstance(event, h2.events.ConnectionTerminated):
                        return
                writer.write(protocol.data_to_send())
                await writer.drain()
        except (ConnectionError, ssl.SSLError, asyncio.CancelledError):
            pass
        except Exception as exc:
            failures.append(type(exc).__name__)
        finally:
            writer.close()
            try:
                async with asyncio.timeout(1):
                    await writer.wait_closed()
            except (ConnectionError, ssl.SSLError, TimeoutError):
                pass
            finally:
                writers.discard(writer)
                tasks.discard(task)

    try:
        servers.append(await asyncio.start_server(handle, "127.0.0.1", 0, ssl=tls))
        peer.port = servers[0].sockets[0].getsockname()[1]
        servers.append(await asyncio.start_server(handle, "127.0.0.1", 0, ssl=tls))
        peer.other_port = servers[1].sockets[0].getsockname()[1]
        await vault.unlock(UnlockSource.passphrase(b"synthetic-owned-gateway-vault"))
        await vault.put(CredentialRecord(SecretRef("fixture/gateway"), peer.secret))

        async def resolve(host, port):
            assert host == "api.test" and port == peer.port
            return ("127.0.0.1",)

        controls._egress = EgressGate(
            vault, ssl_context=ssl.create_default_context(cafile=certificate), resolver=resolve
        )
        yield peer
    finally:
        try:
            if peer.runtime is not None:
                await peer.runtime.aclose()
        finally:
            try:
                for server in servers:
                    server.close()
                await asyncio.gather(*(server.wait_closed() for server in servers))
                for writer in tuple(writers):
                    writer.close()
                for task in tuple(tasks):
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
            finally:
                try:
                    await controls.aclose()
                finally:
                    report["gateway_upstream_requests"] = peer.requests
                    report["gateway_listener_cleanup"] = {
                        "upstream_closed": all(not server.is_serving() for server in servers),
                        "upstream_tasks_closed": not tasks and not writers,
                        "gate_closed": controls._egress is None or controls._egress._closed,
                        "vault_locked": not vault.is_unlocked,
                    }
                    report["gateway_http2_peer_errors"] = failures
    assert not failures, failures


async def verify_http2(*, base, workspace, report, client, run_as=None, evidence_output=None):
    repository = Path(__file__).resolve().parents[1]
    sources = (
        "scripts/docker_http2_checks.py",
        "scripts/docker_gateway_checks.py",
        "scripts/docker_workspace_acceptance.py",
        "koder_agent/harness/sandbox/egress.py",
        "koder_agent/harness/sandbox/http2_client.py",
    )
    report["gateway_http2_runtime"] = {
        "versions": {
            name: importlib.metadata.version(name) for name in ("h2", "hpack", "hyperframe")
        },
        "source_sha256": {
            name: hashlib.sha256((repository / name).read_bytes()).hexdigest() for name in sources
        },
        "scope": (
            "Real Docker RUN curl through the existing gateway to an h2-only TLS upstream; "
            "host-side ALPN h2, credential injection, L7 policy, kernel DROP, stale owner "
            "denial, snapshot and owned-resource cleanup. No downstream h2 claim."
        ),
    }
    try:
        await verify_gateway(
            base=base,
            workspace=workspace,
            report=report,
            client=client,
            run_as=run_as,
            evidence_output=evidence_output,
            upstream_factory=http2_upstream,
        )
        requests = report["gateway_upstream_requests"]
        assert len(requests) == 2
        assert all(
            request["alpn"] == "h2" and request["stream_id"] == 1 and request["authenticated"]
            for request in requests
        )
        assert all(report["gateway_listener_cleanup"].values())
        report["checks"].append(
            "both actual gateway requests negotiated TLS ALPN h2 and stream 1 with host-held auth"
        )
    finally:
        if evidence_output is not None:
            evidence_output.write_text(json.dumps(report, indent=2) + "\n")

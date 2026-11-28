"""EVO-05 egress decisions: bounded, sanitized, and recorded by the real gate."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from urllib.parse import quote

import pytest

from koder_agent.harness.sandbox.egress_inspector import (
    CAPACITY,
    EgressEventRing,
    sanitize_host,
    sanitize_path,
)


def record(ring, **fields):
    return ring.record(phase="RUN", transport="proxy", decision="denied", **fields)


def test_ring_keeps_only_the_most_recent_500_decisions():
    ring = EgressEventRing()
    for index in range(4 * CAPACITY):
        record(ring, path=f"/item/{index}")
    assert len(ring) == CAPACITY
    items = ring.snapshot(limit=CAPACITY)
    assert items[0].sanitized_path == f"/item/{3 * CAPACITY}"
    assert items[-1].sanitized_path == f"/item/{4 * CAPACITY - 1}"
    assert len(ring.snapshot(limit=5)) == 5 and ring.snapshot(limit=0) == []


def test_hostile_values_are_normalized_and_secrets_never_kept():
    assert sanitize_host("EXAMPLE.com.") == "example.com"
    assert sanitize_host("bücher.de") == "xn--bcher-kva.de"
    assert sanitize_host("evil\x1b[2Jhost") == "<invalid-host>"
    assert sanitize_host("[::1]") == "[::1]"
    path = sanitize_path("/a b/\x1b[31m?token=hunter2#frag")
    assert path == "/a%20b/%1B%5B31m" and "hunter2" not in path
    placeholder = sanitize_path("/v1/koder-secret-v1.abcdef0123/x")
    assert placeholder == "/v1/koder-secret-v1.REDACTED/x"
    assert len(sanitize_path("/" + "a" * 5000)) == 256
    item = record(
        EgressEventRing(),
        method="GET\r\nX: y",
        reason="Leaked: secret",
        rule_id="r" * 500,
        port=70000,
        credential_injected=1,
    )
    assert item.method is None and item.reason is None and item.rule_id is None
    assert item.port is None and item.credential_injected is True


@pytest.mark.asyncio
async def test_watchers_are_bounded_and_never_block_recording():
    ring = EgressEventRing()
    queue = ring.watch(size=2)
    for index in range(5):
        record(ring, path=f"/{index}")
    assert [queue.get_nowait().sanitized_path for _ in range(2)] == ["/3", "/4"]
    ring.unwatch(queue)
    record(ring, path="/after")
    assert queue.empty()


@pytest.mark.asyncio
async def test_real_gate_records_allowed_and_refined_denials_without_query_values(tmp_path):
    from koder_agent.harness.sandbox.command_environment import build_forced_proxy_environment
    from koder_agent.harness.sandbox.conformance.tls_fixture import SyntheticUpstreamFixture
    from koder_agent.harness.sandbox.egress import EgressGate
    from koder_agent.harness.sandbox.proxy import ProxyServer
    from tests.harness.sandbox.conformance.targets import network_settings
    from tests.harness.sandbox.test_egress import MemoryVault, owner_for

    fetch = (
        "import sys,urllib.request,urllib.error\n"
        "r=urllib.request.Request(sys.argv[2],method=sys.argv[1])\n"
        "try:print(urllib.request.urlopen(r,timeout=30).status)\n"
        "except urllib.error.HTTPError as e:print(e.code)\n"
    )
    async with SyntheticUpstreamFixture(tmp_path / "upstream") as upstream:
        network = network_settings(upstream)
        network.pop("transport")
        async with owner_for(tmp_path, network=network) as owner:
            gate = EgressGate(MemoryVault(), upstream_ca_bundle=upstream.ca_bundle)
            proxy = ProxyServer(gate)
            try:
                port = int((await proxy.start()).rsplit(":", 1)[1])
                access = await gate.prepare_phase_access(owner)
                credentials = quote(access.username, safe="") + ":" + quote(access.password)
                environment = {
                    "PATH": os.environ.get("PATH", ""),
                    **build_forced_proxy_environment(
                        f"http://{credentials}@127.0.0.1:{port}", str(proxy.ca_certificate)
                    ),
                }
                statuses = []
                for method, path in (
                    ("GET", "/ok?token=hunter2-query-value"),
                    ("POST", "/ok"),
                    ("GET", "/elsewhere"),
                ):
                    child = await asyncio.create_subprocess_exec(
                        sys.executable,
                        "-I",
                        "-c",
                        fetch,
                        method,
                        upstream.url(path),
                        env=environment,
                        stdout=asyncio.subprocess.PIPE,
                    )
                    statuses.append((await child.communicate())[0].strip())
                assert statuses == [b"200", b"403", b"403"], statuses
            finally:
                await proxy.aclose()
                await gate.aclose()
    items = [item for item in owner.egress_events.snapshot() if item.method != "CONNECT"]
    by_path = {(item.method, item.sanitized_path): item for item in items}
    allowed = by_path[("GET", "/ok")]
    assert allowed.decision == "allowed" and allowed.http_status == 200
    assert allowed.host == "127.0.0.1" and allowed.port == upstream.port
    assert allowed.transport == "direct" and allowed.duration_ms is not None
    assert by_path[("POST", "/ok")].reason == "method_not_allowed"
    assert by_path[("GET", "/elsewhere")].reason == "path_not_allowed"
    assert "hunter2" not in json.dumps([item.to_dict() for item in owner.egress_events.snapshot()])


def test_network_events_command_lists_aligned_sanitized_rows():
    from types import SimpleNamespace

    from koder_agent.harness.commands.sandbox_control import NETWORK_EVENTS_USAGE, network_events

    ring = EgressEventRing()
    ring.record(
        phase="RUN",
        transport="proxy",
        decision="allowed",
        method="GET",
        scheme="https",
        host="pypi.org",
        port=443,
        path="/simple/?q=secret",
        http_status=200,
        credential_injected=True,
        credential_redacted=True,
    )
    record(
        ring,
        method="POST",
        scheme="https",
        host="evil.example",
        port=443,
        path="/x",
        reason="host_not_allowed",
    )
    sandbox = SimpleNamespace(control=SimpleNamespace(egress_events=ring))
    output = network_events(sandbox, [])
    assert output.splitlines()[0].split() == [
        "TIME",
        "PHASE",
        "DECISION",
        "METHOD",
        "DESTINATION",
        "PATH",
        "DETAIL",
        "RULE",
    ]
    assert "https://pypi.org:443" in output and "credential (echo masked)" in output
    assert "secret" not in output
    denied = network_events(sandbox, ["--denied", "--limit", "5"]).splitlines()
    assert len(denied) == 2 and "host_not_allowed" in denied[1]
    assert network_events(sandbox, ["--limit", "0"]) == NETWORK_EVENTS_USAGE
    assert network_events(SimpleNamespace(), []) == "No active version 1 workspace control."


async def raw_get(port, path, headers, method="GET"):
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    lines = [f"{method} {path} HTTP/1.1", *(f"{name}: {value}" for name, value in headers.items())]
    writer.write(("\r\n".join(lines) + "\r\n\r\n").encode())
    await writer.drain()
    response = await asyncio.wait_for(reader.read(), 5)
    writer.close()
    head, _, body = response.partition(b"\r\n\r\n")
    status = int(head.split()[1])
    fields = {
        line.split(b":", 1)[0].decode().lower(): line.split(b":", 1)[1].strip().decode()
        for line in head.split(b"\r\n")[1:]
    }
    return status, fields, body


@pytest.mark.asyncio
async def test_inspector_listens_only_when_started_and_enforces_browser_boundaries():
    from types import SimpleNamespace

    from koder_agent.harness.commands.sandbox_control import inspector_command

    ring = EgressEventRing()
    record(ring, method="GET", scheme="https", host="pypi.org", port=443, path="/simple/")
    sandbox = SimpleNamespace(control=SimpleNamespace(egress_events=ring), inspector=None)
    assert await inspector_command(sandbox, ["status"]) == "Sandbox inspector is off."
    started = await inspector_command(sandbox, ["start"])
    server = sandbox.inspector
    port, token = server.port, server.token
    assert started.endswith(f"http://127.0.0.1:{port}/") and len(token) >= 43
    host = {"Host": f"127.0.0.1:{port}"}
    status, fields, body = await raw_get(port, "/", {**host, "Sec-Fetch-Site": "none"})
    assert status == 200 and f'content="{token}"'.encode() in body
    assert fields["content-security-policy"].startswith("default-src 'none'; script-src 'self'")
    assert fields["x-frame-options"] == "DENY" and fields["cache-control"] == "no-store"
    assert fields["x-content-type-options"] == "nosniff"
    api = {**host, "X-Koder-Inspector-Token": token, "Sec-Fetch-Site": "same-origin"}
    status, fields, body = await raw_get(port, "/api/events?limit=10", api)
    assert status == 200 and json.loads(body)[0]["host"] == "pypi.org"
    for headers in (
        {**host},
        {**host, "X-Koder-Inspector-Token": "wrong"},
        {**api, "Origin": "http://evil.example"},
        {**api, "Sec-Fetch-Site": "cross-site"},
        {**api, "Host": f"evil.example:{port}"},
    ):
        assert (await raw_get(port, "/api/events", headers))[0] == 403, headers
    assert (await raw_get(port, "/", {"Host": f"rebind.example:{port}"}))[0] == 403
    assert (await raw_get(port, "/api/events", api, method="POST"))[0] == 405
    assert await inspector_command(sandbox, ["stop"]) == "Sandbox inspector stopped."
    with pytest.raises(OSError):
        await asyncio.open_connection("127.0.0.1", port)


async def raw_post(port, path, headers, body: bytes):
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    headers = {**headers, "Content-Length": str(len(body))}
    lines = [f"POST {path} HTTP/1.1", *(f"{name}: {value}" for name, value in headers.items())]
    writer.write(("\r\n".join(lines) + "\r\n\r\n").encode() + body)
    await writer.drain()
    response = await asyncio.wait_for(reader.read(), 5)
    writer.close()
    head, _, payload = response.partition(b"\r\n\r\n")
    return int(head.split()[1]), payload


@pytest.mark.asyncio
async def test_policy_edits_need_token_same_origin_json_and_known_fields():
    from koder_agent.harness.sandbox.egress_inspector import EgressInspectorServer

    calls = []

    async def allow(**fields):
        calls.append(fields)
        return "Allowed"

    server = EgressInspectorServer(EgressEventRing(), allow=allow)
    await server.start()
    try:
        port = server.port
        host = f"127.0.0.1:{port}"
        good = {
            "Host": host,
            "Origin": f"http://{host}",
            "Sec-Fetch-Site": "same-origin",
            "X-Koder-Inspector-Token": server.token,
            "Content-Type": "application/json",
        }
        body = json.dumps({"origin": "https://pypi.org", "methods": "GET", "phase": "run"}).encode()
        status, payload = await raw_post(port, "/api/allow", good, body)
        assert status == 200 and json.loads(payload)["message"] == "Allowed"
        assert calls == [
            {"origin": "https://pypi.org", "methods": "GET", "pathPrefix": "", "phase": "run"}
        ]
        without_origin = {key: value for key, value in good.items() if key != "Origin"}
        for headers in (
            without_origin,
            {**good, "Origin": "http://evil.example"},
            {**good, "Sec-Fetch-Site": "cross-site"},
            {**good, "X-Koder-Inspector-Token": "wrong"},
        ):
            assert (await raw_post(port, "/api/allow", headers, body))[0] == 403, headers
        assert (await raw_post(port, "/api/allow", {**good, "Content-Type": "text/plain"}, body))[
            0
        ] == 415
        extra = json.dumps({"origin": "https://x.test", "credential": "vault://x"}).encode()
        assert (await raw_post(port, "/api/allow", good, extra))[0] == 400
        assert len(calls) == 1
    finally:
        await server.aclose()

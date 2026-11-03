"""Native guest HTTP/2 trailers reuse the existing gateway acceptance lifecycle."""

from __future__ import annotations

import base64
import hashlib
import importlib.metadata
import importlib.util
import json
from contextlib import asynccontextmanager
from pathlib import Path

from docker_gateway_checks import verify_gateway
from docker_http2_checks import http2_upstream
from docker_http2_gateway_checks import STREAM_CLIENT, STREAM_MARKER
from docker_http2_proxy_checks import STREAM_PATH, make_revocation_probe

_NATIVE_CLIENT = r"""
import sys
sys.dont_write_bytecode = True
import base64
import hashlib
import json
import os
import socket
import ssl
from pathlib import Path
from urllib.parse import unquote, urlsplit
import h2
import h2.config
import h2.connection
import h2.events
import h2.settings
import hpack
import hyperframe

settings = __CLIENT_SETTINGS__
kind = sys.argv[1] if len(sys.argv) > 1 else "get"
method = "POST" if kind == "post" else "PUT" if kind == "method" else "GET"
path = sys.argv[2] if len(sys.argv) > 2 else "outside" if kind == "path" else "public" if kind == "public" else "allowed/items"
query = "" if kind == "public" else "?unexpected=1" if kind == "query" else "?case=" + kind
body = settings["post_body"].encode() if kind == "post" else b""
target = {"host": "public.test", "port": settings["public_port"], "scheme": "http"} if kind == "public" else settings
assert target["port"] is not None
def digest(data):
    return "sha-256=:" + base64.b64encode(hashlib.sha256(data).digest()).decode() + ":"
request_trailers = [] if kind == "public" else [("content-digest", digest(body))]
proxy = urlsplit(os.environ["HTTPS_PROXY"])
assert proxy.scheme == "https"
authorization = "Basic " + base64.b64encode((unquote(proxy.username) + ":" + unquote(proxy.password)).encode()).decode()
context = ssl.create_default_context(cafile=os.environ["SSL_CERT_FILE"])
context.set_alpn_protocols(["h2"])
protocol = h2.connection.H2Connection(config=h2.config.H2Configuration(client_side=True, header_encoding="utf-8"))
protocol.local_settings = h2.settings.Settings(client=True, initial_values={h2.settings.SettingCodes.ENABLE_PUSH: 0})
headers = [(":method", method), (":scheme", target["scheme"]),
           (":authority", target["host"] + ":" + str(target["port"])),
           (":path", "/" + path + query), ("proxy-authorization", authorization),
           ("content-length", str(len(body))), ("te", "trailers")]
if body:
    headers.append(("content-type", "application/json"))
received, response_headers, response_trailers = bytearray(), [], []
status, complete = 0, False
with socket.create_connection((proxy.hostname, proxy.port), timeout=5) as raw:
    with context.wrap_socket(raw, server_hostname=proxy.hostname) as transport:
        assert transport.selected_alpn_protocol() == "h2"
        protocol.initiate_connection()
        protocol.send_headers(1, headers, end_stream=not body and not request_trailers)
        if body:
            assert len(body) < protocol.max_outbound_frame_size
            protocol.send_data(1, body, end_stream=not request_trailers)
        if request_trailers:
            protocol.send_headers(1, request_trailers, end_stream=True)
        transport.sendall(protocol.data_to_send())
        while not complete:
            data = transport.recv(16384)
            assert data, "response ended without END_STREAM"
            for event in protocol.receive_data(data):
                if isinstance(event, h2.events.ResponseReceived):
                    status = int(dict(event.headers)[":status"])
                    response_headers = [(name, value) for name, value in event.headers if not name.startswith(":")]
                elif isinstance(event, h2.events.DataReceived):
                    received.extend(event.data)
                    assert len(received) <= 1048576, "fixture response limit"
                    protocol.acknowledge_received_data(event.flow_controlled_length, 1)
                elif isinstance(event, h2.events.TrailersReceived):
                    response_trailers = list(event.headers)
                elif isinstance(event, h2.events.StreamEnded):
                    complete = True
                elif isinstance(event, h2.events.StreamReset):
                    assert complete and event.error_code == 0, "response reset before END_STREAM"
                elif isinstance(event, h2.events.ConnectionTerminated):
                    assert complete and event.error_code == 0, "GOAWAY before END_STREAM"
            pending = protocol.data_to_send()
            if pending:
                transport.sendall(pending)
if status == 200 and kind != "public":
    assert "content-digest" not in dict(response_headers), "trailer was promoted into headers"
    assert dict(response_trailers).get("content-digest") == digest(bytes(received)), "response Content-Digest trailer mismatch"
packages = {name: {"version": module.__version__, "file": module.__file__, "sha256": hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()}
            for name, module in (("h2", h2), ("hpack", hpack), ("hyperframe", hyperframe))}
assert all(Path(value["file"]).resolve().is_relative_to(Path(__file__).resolve().parent) for value in packages.values())
print(json.dumps({"client": "python-h2", "uid": os.getuid(), "method": method,
                  "path": "/" + path + query, "scheme": target["scheme"], "body": body.decode(),
                  "http_status": status, "http_version": "2", "exit_code": 0,
                  "stderr": "",
                  "response": bytes(received).decode(), "response_headers": response_headers,
                  "request_trailers": request_trailers, "response_trailers": response_trailers,
                  "authentication_input": "HTTPS_PROXY runtime environment",
                  "proxy_bypassed": False, "ca_from": "SSL_CERT_FILE", "packages": packages}))
"""


def native_client_source(
    *,
    port,
    host="api.test",
    scheme="https",
    post_body='{"message":"gateway-post-body"}',
    public_port=None,
):
    """Generate this fixture's native guest client; shared with the owned TUI fixture."""
    return _NATIVE_CLIENT.replace(
        "__CLIENT_SETTINGS__",
        repr(
            {
                "host": host,
                "port": port,
                "scheme": scheme,
                "post_body": post_body,
                "public_port": public_port,
            }
        ),
    )


def copy_h2_packages(project):
    """Copy only pure Python package sources into this run's disposable project."""
    result = {}
    for name in ("h2", "hpack", "hyperframe"):
        package = Path(next(iter(importlib.util.find_spec(name).submodule_search_locations)))
        copied = {}
        for source in sorted(package.rglob("*.py")):
            relative = source.relative_to(package)
            if "__pycache__" in relative.parts:
                continue
            destination = project / name / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            payload = source.read_bytes()
            destination.write_bytes(payload)
            copied[str(Path(name) / relative)] = hashlib.sha256(payload).hexdigest()
        result[name] = {"version": importlib.metadata.version(name), "source_sha256": copied}
    return result


def content_digest(payload):
    return "sha-256=:" + base64.b64encode(hashlib.sha256(payload).digest()).decode() + ":"


@asynccontextmanager
async def trailers_upstream(base, report):
    from aiohttp import web

    tails = (("content-digest", content_digest(b"gateway-accepted")),)
    async with http2_upstream(
        base,
        report,
        streaming_path=STREAM_PATH,
        response_trailers=tails,
        record_request_trailers=True,
    ) as peer:
        public_requests = report["trailers_plain_requests"] = []

        async def public(request):
            public_requests.append(
                {
                    "method": request.method,
                    "path": request.path_qs,
                    "tls": request.transport.get_extra_info("ssl_object") is not None,
                    "authorization_received": "Authorization" in request.headers,
                    "proxy_auth_forwarded": "Proxy-Authorization" in request.headers,
                    "gateway_auth_forwarded": "X-Koder-Gateway-Authorization" in request.headers,
                }
            )
            return web.Response(text="plain-accepted")

        app = web.Application()
        app.router.add_get("/public", public)
        runner = web.AppRunner(app)
        await runner.setup()
        try:
            await web.TCPSite(runner, "127.0.0.1", 0).start()
            peer.public_port = runner.addresses[0][1]
            report["trailers_plain_port"] = peer.public_port
            original_resolver = peer.controls._egress._resolver

            async def resolve(host, port):
                if host == "public.test" and port == peer.public_port:
                    return ("127.0.0.1",)
                return await original_resolver(host, port)

            peer.controls._egress._resolver = resolve
            project = base / "project"
            report["trailers_client_packages"] = copy_h2_packages(project)
            (project / "gateway_client.py").write_text(
                native_client_source(port=peer.port, public_port=peer.public_port)
            )
            (project / "gateway_h2_stream.py").write_text(STREAM_CLIENT)
            yield peer
        finally:
            await runner.cleanup()
            report["trailers_plain_listener_closed"] = not runner.sites


async def verify_trailers(*, base, workspace, report, client, run_as=None, evidence_output=None):
    async def workspace_with_public(*args, **kwargs):
        network = dict(kwargs["network"])
        public_rule = {
            "id": "public",
            "host": "public.test",
            "scheme": "http",
            "port": report["trailers_plain_port"],
            "methods": ["GET"],
            "pathPrefixes": ["/public"],
            "queryKeys": [],
            "allowedNetworks": ["127.0.0.1/32"],
            "requestTimeoutSeconds": 5,
        }
        network["allowedHosts"] = [*network["allowedHosts"], "public.test"]
        network["rules"] = [*network["rules"], public_rule]
        kwargs["network"] = network
        report["gateway_network"] = network
        return await workspace(*args, **kwargs)

    gateway_probe = make_revocation_probe(
        report=report,
        report_key="trailers_active_stream",
        command=["python3", "/workspace/repo/gateway_h2_stream.py"],
        marker=STREAM_MARKER,
        expected_connect=0,
        run_as=run_as,
        evidence_output=evidence_output,
    )

    @asynccontextmanager
    async def probe(runtime, peer, container, environment):
        argv = ["python3", "gateway_client.py", "public"]
        result = await runtime.execute_owned_argv(argv, timeout=10)
        assert result.exit_code == 0, result.stderr.decode()
        value = json.loads(result.stdout)
        report["trailers_plain_command"] = {"argv": argv, **value}
        assert value["client"] == "python-h2" and value["exit_code"] == 0
        assert value["uid"] == (1000 if run_as else 0)
        assert value["scheme"] == "http" and value["http_status"] == 200
        assert value["http_version"] == "2" and value["response"] == "plain-accepted"
        assert len(report["trailers_plain_requests"]) == 1
        plain = report["trailers_plain_requests"][0]
        assert plain["method"] == "GET" and plain["path"] == "/public"
        assert not any(
            plain[key]
            for key in (
                "tls",
                "authorization_received",
                "proxy_auth_forwarded",
                "gateway_auth_forwarded",
            )
        )
        async with gateway_probe(runtime, peer, container, environment):
            yield

    def stale(result):
        assert result["client"] == "python-h2" and result["exit_code"] == 0
        assert result["http_status"] == 407 and result["http_version"] == "2"

    repository = Path(__file__).resolve().parents[1]
    sources = (
        "scripts/docker_trailers_checks.py",
        "scripts/docker_http2_checks.py",
        "scripts/docker_gateway_checks.py",
        "scripts/docker_http2_gateway_checks.py",
        "scripts/docker_http2_proxy_checks.py",
        "scripts/docker_workspace_acceptance.py",
        *[
            "koder_agent/harness/sandbox/" + name + ".py"
            for name in ("proxy", "gateway", "egress", "http2_client", "http2_server")
        ],
    )
    report["trailers_runtime"] = {
        "versions": {
            name: importlib.metadata.version(name) for name in ("h2", "hpack", "hyperframe")
        },
        "source_sha256": {
            name: hashlib.sha256((repository / name).read_bytes()).hexdigest() for name in sources
        },
        "scope": "Native guest HTTP2 direct-forward with independent Content-Digest request/response trailers, plus one same-owner plain HTTP upstream GET, original L7/revocation/DROP/state cleanup",
    }
    try:
        await verify_gateway(
            base=base,
            workspace=workspace_with_public,
            report=report,
            client=client,
            run_as=run_as,
            evidence_output=evidence_output,
            upstream_factory=trailers_upstream,
            revocation_probe=probe,
            stale_validator=stale,
            client_exit_field="exit_code",
        )
        commands = report["gateway_commands"]
        assert all(
            command["client"] == "python-h2" and command["http_version"] == "2"
            for command in commands
        )
        for command in [
            *commands,
            report["trailers_plain_command"],
            report["gateway_revocation"]["result"],
        ]:
            for name, package in command["packages"].items():
                copied = report["trailers_client_packages"][name]
                assert package["version"] == copied["version"]
                assert package["sha256"] == copied["source_sha256"][name + "/__init__.py"]
        successful = [command for command in commands if command["http_status"] == 200]
        assert len(successful) == 2
        for command in successful:
            assert dict(command["request_trailers"]) == {
                "content-digest": content_digest(command["body"].encode())
            }
            assert dict(command["response_trailers"]) == {
                "content-digest": content_digest(command["response"].encode())
            }
            assert "content-digest" not in dict(command["response_headers"])
        requests = report["gateway_upstream_requests"]
        assert len(requests) == 3
        for request in requests:
            assert request["alpn"] == "h2" and request["authenticated"]
            assert not request["gateway_auth_forwarded"] and not request["proxy_auth_forwarded"]
            if request["path"] != STREAM_PATH:
                assert request["te"] == "trailers" and request["content_digest_header"] is None
                assert dict(request["request_trailers"]) == {
                    "content-digest": content_digest(request["body"].encode())
                }
        terminal = [
            event
            for event in report["gateway_audit"]
            if event["scope"] == "forced-proxy-upstream-h2"
            and event["result"] in ("success", "unknown")
        ]
        assert len(terminal) == 3 and sum(event["result"] == "unknown" for event in terminal) == 1
        plain = [
            event
            for event in report["gateway_audit"]
            if event["host"] == "public.test" and event["result"] == "success"
        ]
        assert len(plain) == 1 and plain[0]["credential_id"] is None
        assert report["gateway_revocation"]["upstream_request_count"] == 3
        assert report["gateway_revocation"]["retries"] == 0
        assert (
            all(report["gateway_listener_cleanup"].values())
            and report["trailers_plain_listener_closed"]
        )
        report["trailers_observed"] = {
            "native_client": "python-h2",
            "client_http_versions": ["2"],
            "request_response_trailer": "content-digest",
            "trailers_separate_from_headers": True,
            "tls_upstream_requests": len(requests),
            "plain_http_upstream_requests": 1,
            "stale_http_status": report["gateway_revocation"]["result"]["http_status"],
            "unknown_terminal_count": 1,
            "unknown_request_replays": 0,
        }
        report["checks"].append(
            "native guest h2 forwards distinct request/response Content-Digest trailers; copied pure Python package versions/hashes match; same owner reaches allowed plain HTTP target without host auth; original active/stale revocation, L7/DROP and retained-secret checks pass"
        )
    finally:
        if evidence_output is not None:
            evidence_output.write_text(json.dumps(report, indent=2) + "\n")

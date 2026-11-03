"""Real HTTP/1.1 SSE through the existing Docker gateway acceptance lifecycle."""

from __future__ import annotations

import asyncio
import hashlib
import json
from contextlib import asynccontextmanager
from pathlib import Path

from docker_gateway_checks import CLIENT as GATEWAY_CLIENT
from docker_gateway_checks import gateway_upstream, verify_gateway
from docker_http2_proxy_checks import STREAM_PATH, make_revocation_probe

COMPLETE_EVENT = "data: gateway-accepted\n\n"
FIRST_EVENT = "data: first\n\n"
STREAM_MARKER = "/workspace/repo/sse-stream-ready"

STREAM_CLIENT = r"""
import json
import os
import subprocess
from pathlib import Path

route = json.loads(os.environ["KODER_GATEWAY_ROUTES"])["api"]
url = route["base_url"] + "allowed/stream?case=stream"
assert all(value not in url for value in route["headers"].values())
body = '{"message":"gateway-post-body"}'
config = ["url = " + json.dumps(url), 'request = "POST"',
          'header = "Content-Type: application/json"', "data = " + json.dumps(body)]
config += ["header = " + json.dumps(key + ": " + value)
           for key, value in route["headers"].items()]
argv = ["curl", "--http1.1", "--noproxy", "*", "--cacert", os.environ["SSL_CERT_FILE"],
        "--silent", "--show-error", "--max-time", "8", "--no-buffer", "--write-out",
        "\n%{http_code}|%{http_version}|%{http_connect}", "--config", "-"]
process = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
try:
    process.stdin.write(("\n".join(config) + "\n").encode())
    process.stdin.close()
    process.stdin = None
    first = process.stdout.read(len(b"data: first\n\n"))
    assert first == b"data: first\n\n", "first complete SSE event was not received"
    Path("/workspace/repo/sse-stream-ready").write_text("first")
    remainder, errors = process.communicate(timeout=10)
    payload, _, trailer = (first + remainder).decode().rpartition("\n")
    status, version, connected = trailer.split("|")
    print(json.dumps({"client": "curl", "uid": os.getuid(), "method": "POST",
                      "path": "/allowed/stream?case=stream", "body": body,
                      "http_status": int(status), "http_version": version,
                      "http_connect": int(connected), "curl_exit_code": process.returncode,
                      "response": payload, "stderr": errors.decode(), "first_received": True,
                      "first_event_complete": True,
                      "authentication_input": "stdin config from KODER_GATEWAY_ROUTES",
                      "proxy_bypassed": True, "ca_from": "SSL_CERT_FILE", "curl_argv": argv,
                      "curl_version": subprocess.check_output(["curl", "--version"], text=True).splitlines()[0]}))
finally:
    if process.poll() is None:
        process.kill()
        process.communicate()
"""


@asynccontextmanager
async def sse_upstream(base, report):
    from aiohttp import web

    def handler_factory(peer, default_handler):
        peer.release = asyncio.Event()
        peer.stream_transport = None

        async def handle(request):
            response = await default_handler(request)
            if response.status != 200:
                return response
            if request.path_qs != STREAM_PATH:
                return web.Response(text=COMPLETE_EVENT, content_type="text/event-stream")
            assert request.method == "POST"
            response = web.StreamResponse(
                headers={"Content-Type": "text/event-stream", "Content-Length": "100"}
            )
            await response.prepare(request)
            await response.write(FIRST_EVENT.encode())
            peer.stream_transport = request.transport
            await peer.release.wait()
            return response

        return handle

    async with gateway_upstream(base, report, handler_factory=handler_factory) as peer:
        try:
            # Keep ordinary requests, policy probes and stale identity probes on
            # the existing gateway client, with explicit HTTP/1.1 negotiation.
            source = GATEWAY_CLIENT.replace(
                '["curl", "--config", "-"]', '["curl", "--http1.1", "--config", "-"]'
            )
            (base / "project/gateway_client.py").write_text(source)
            (base / "project/sse_stream.py").write_text(STREAM_CLIENT)
            report["sse_client_sha256"] = {
                "gateway_client.py": hashlib.sha256(source.encode()).hexdigest(),
                "sse_stream.py": hashlib.sha256(STREAM_CLIENT.encode()).hexdigest(),
            }
            yield peer
        finally:
            peer.release.set()


async def verify_sse(*, base, workspace, report, client, evidence_output=None):
    repository = Path(__file__).resolve().parents[1]
    report["sse_runtime"] = {
        "scope": "root guest HTTP/1.1 SSE over HTTPS gateway route/header; existing gateway policy, host auth, DROP, stale access, snapshot exclusion and cleanup",
        "source_sha256": {
            name: hashlib.sha256((repository / name).read_bytes()).hexdigest()
            for name in (
                "scripts/docker_sse_checks.py",
                "scripts/docker_gateway_checks.py",
                "scripts/docker_http2_proxy_checks.py",
            )
        },
    }
    observe = make_revocation_probe(
        report=report,
        report_key="sse_stream",
        command=["python3", "/workspace/repo/sse_stream.py"],
        marker=STREAM_MARKER,
        expected_connect=0,
        expected_response=FIRST_EVENT,
        expected_http_version="1.1",
        evidence_output=evidence_output,
    )

    @asynccontextmanager
    async def probe(runtime, peer, container, environment):
        async with observe(runtime, peer, container, environment):
            yield
        async with asyncio.timeout(2):
            while not peer.stream_transport.is_closing():
                await asyncio.sleep(0.05)
        report["sse_stream"]["upstream_closed_on_lock"] = True

    try:
        await verify_gateway(
            base=base,
            workspace=workspace,
            report=report,
            client=client,
            evidence_output=evidence_output,
            upstream_factory=sse_upstream,
            revocation_probe=probe,
            expected_response=COMPLETE_EVENT,
        )
        commands = report["gateway_commands"]
        assert all(command["http_version"] == "1.1" for command in commands)
        streamed = report["sse_stream"]["result"]
        assert streamed["first_event_complete"] and streamed["method"] == "POST"
        requests = report["gateway_upstream_requests"]
        assert len(requests) == 3 and requests[-1]["method"] == "POST"
        assert all(
            request["authenticated"]
            and request["tls_version"]
            and not request["gateway_auth_forwarded"]
            and not request["proxy_auth_forwarded"]
            for request in requests
        )
        terminal = [
            event
            for event in report["gateway_audit"]
            if event["scope"] == "forced-proxy-sse" and event["result"] in ("success", "unknown")
        ]
        unknown = [event for event in terminal if event["result"] == "unknown"]
        assert len(terminal) == 3 and len(unknown) == 1
        assert unknown[0]["method"] == "POST"
        assert unknown[0]["path_digest"] == hashlib.sha256(b"/allowed/stream").hexdigest()
        assert all(report["gateway_listener_cleanup"].values())
        report["sse_observed"] = {
            "client_http_version": "1.1",
            "ordinary_upstream_requests": 2,
            "streaming_upstream_requests": 1,
            "first_complete_event": FIRST_EVENT,
            "stale_gateway_status": report["gateway_revocation"]["result"]["http_status"],
            "unknown_terminal_count": len(unknown),
            "unknown_terminal_reason": unknown[0]["reason"],
            "unknown_request_replays": 0,
        }
        report["checks"].append(
            "HTTP/1.1 gateway GET/POST receive complete text/event-stream events; a POST stream delivers its first complete SSE event before owner lock closes both transports, with one unknown terminal and no replay; existing stale-token, host auth, DROP, snapshot and cleanup checks pass"
        )
    finally:
        if evidence_output is not None:
            evidence_output.write_text(json.dumps(report, indent=2) + "\n")

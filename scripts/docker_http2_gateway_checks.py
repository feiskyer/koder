"""Real gateway h2 clients reuse the gateway policy, revocation and cleanup flow."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
from contextlib import asynccontextmanager
from pathlib import Path

from docker_gateway_checks import verify_gateway
from docker_http2_checks import http2_upstream
from docker_http2_proxy_checks import STREAM_PATH, make_revocation_probe

STREAM_MARKER = "/workspace/repo/gateway-h2-stream-ready"

STREAM_CLIENT = r"""
import json
import os
import subprocess
from pathlib import Path

route = json.loads(os.environ["KODER_GATEWAY_ROUTES"])["api"]
url = route["base_url"] + "allowed/stream?case=stream"
assert all(value not in url for value in route["headers"].values())
config = ["url = " + json.dumps(url)]
config += ["header = " + json.dumps(key + ": " + value)
           for key, value in route["headers"].items()]
argv = ["curl", "--http2", "--noproxy", "*", "--cacert", os.environ["SSL_CERT_FILE"],
        "--silent", "--show-error", "--max-time", "8", "--no-buffer", "--write-out",
        "\n%{http_code}|%{http_version}|%{http_connect}", "--config", "-"]
process = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
try:
    process.stdin.write(("\n".join(config) + "\n").encode())
    process.stdin.close()
    process.stdin = None
    first = process.stdout.read(5)
    assert first == b"first", first
    Path("/workspace/repo/gateway-h2-stream-ready").write_text("first")
    remainder, errors = process.communicate(timeout=10)
    payload, _, trailer = (first + remainder).decode().rpartition("\n")
    status, version, connected = trailer.split("|")
    print(json.dumps({"client": "curl", "uid": os.getuid(), "method": "GET",
                      "path": "/allowed/stream?case=stream", "body": "",
                      "http_status": int(status), "http_version": version,
                      "http_connect": int(connected), "curl_exit_code": process.returncode,
                      "response": payload, "stderr": errors.decode(), "first_received": True,
                      "authentication_input": "stdin config from KODER_GATEWAY_ROUTES",
                      "proxy_bypassed": True, "ca_from": "SSL_CERT_FILE", "curl_argv": argv,
                      "curl_version": subprocess.check_output(["curl", "--version"], text=True).splitlines()[0]}))
finally:
    if process.poll() is None:
        process.kill()
        process.communicate()
"""


@asynccontextmanager
async def gateway_h2_upstream(base, report):
    async with http2_upstream(base, report, streaming_path=STREAM_PATH) as peer:
        # Ordinary and stale requests retain verify_gateway's existing client.
        # Only the active-stream observer needs to witness the first DATA bytes.
        (base / "project/gateway_h2_stream.py").write_text(STREAM_CLIENT)
        report["gateway_h2_stream_client_sha256"] = hashlib.sha256(
            STREAM_CLIENT.encode()
        ).hexdigest()
        yield peer


async def verify_gateway_h2(*, base, workspace, report, client, run_as=None, evidence_output=None):
    repository = Path(__file__).resolve().parents[1]
    sources = (
        "scripts/docker_http2_gateway_checks.py",
        "scripts/docker_http2_proxy_checks.py",
        "scripts/docker_http2_checks.py",
        "scripts/docker_gateway_checks.py",
        "scripts/docker_workspace_acceptance.py",
        "koder_agent/harness/sandbox/gateway.py",
        "koder_agent/harness/sandbox/proxy.py",
        "koder_agent/harness/sandbox/egress.py",
        "koder_agent/harness/sandbox/http2_client.py",
        "koder_agent/harness/sandbox/http2_server.py",
    )
    report["gateway_h2_runtime"] = {
        "versions": {
            name: importlib.metadata.version(name) for name in ("h2", "hpack", "hyperframe")
        },
        "source_sha256": {
            name: hashlib.sha256((repository / name).read_bytes()).hexdigest() for name in sources
        },
        "scope": "Direct HTTP/2 gateway route/header clients and h2-only upstream; standard gateway L7, host auth, kernel DROP, active/stale identity revocation and retained-state cleanup",
    }
    probe = make_revocation_probe(
        report=report,
        report_key="gateway_h2_stream",
        command=["python3", "/workspace/repo/gateway_h2_stream.py"],
        marker=STREAM_MARKER,
        expected_connect=0,
        run_as=run_as,
        evidence_output=evidence_output,
    )
    try:
        await verify_gateway(
            base=base,
            workspace=workspace,
            report=report,
            client=client,
            run_as=run_as,
            evidence_output=evidence_output,
            upstream_factory=gateway_h2_upstream,
            revocation_probe=probe,
        )
        commands = report["gateway_commands"]
        assert all(
            command["http_version"] == "2"
            and command["proxy_bypassed"]
            and command["authentication_input"] == "stdin config from KODER_GATEWAY_ROUTES"
            for command in commands
        )
        streamed = report["gateway_h2_stream"]["result"]
        assert streamed["proxy_bypassed"] and streamed["http_connect"] == 0
        assert streamed["authentication_input"] == "stdin config from KODER_GATEWAY_ROUTES"
        requests = report["gateway_upstream_requests"]
        assert len(requests) == 3
        assert all(
            request["alpn"] == "h2"
            and request["authenticated"]
            and not request["gateway_auth_forwarded"]
            and not request["proxy_auth_forwarded"]
            for request in requests
        )
        stale = report["gateway_revocation"]
        assert stale["result"]["curl_exit_code"] == 0
        assert stale["result"]["http_status"] in (401, 403)
        assert stale["result"]["http_version"] == "2" and stale["result"]["proxy_bypassed"]
        assert stale["upstream_request_count"] == len(requests) and stale["retries"] == 0
        terminal = [
            event
            for event in report["gateway_audit"]
            if event["scope"] == "forced-proxy-upstream-h2"
            and event["result"] in ("success", "unknown")
        ]
        assert len(terminal) == len(requests)
        unknown = [event for event in terminal if event["result"] == "unknown"]
        assert len(unknown) == 1
        assert all(report["gateway_listener_cleanup"].values())
        report["gateway_h2_observed"] = {
            "client_http_versions": sorted({command["http_version"] for command in commands}),
            "gateway_authentication": "route/header, passed through stdin config",
            "upstream_alpn": sorted({request["alpn"] for request in requests}),
            "ordinary_upstream_requests": 2,
            "streaming_upstream_requests": 1,
            "stale_gateway_status": stale["result"]["http_status"],
            "stale_upstream_effects": stale["upstream_request_count"] - len(requests),
            "unknown_terminal_count": len(unknown),
            "unknown_terminal_reason": unknown[0]["reason"],
            "unknown_request_replays": 0,
        }
        report["checks"].append(
            "direct gateway route/header curl requests negotiate HTTP/2 and upstream ALPN h2; "
            "gateway credentials remain absent upstream; active stream becomes unknown on lock "
            "after first DATA without replay, and stale gateway identity has no new upstream effect"
        )
    finally:
        if evidence_output is not None:
            evidence_output.write_text(json.dumps(report, indent=2) + "\n")

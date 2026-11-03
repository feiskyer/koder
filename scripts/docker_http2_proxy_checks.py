"""Reuse gateway acceptance with inspected inner h2 and an h2-only TLS upstream."""

from __future__ import annotations

import asyncio
import hashlib
import importlib.metadata
import json
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path

from docker_gateway_checks import verify_gateway
from docker_http2_checks import http2_upstream

from koder_agent.utils.async_tasks import await_owned_task, run_sync_owned

STREAM_PATH = "/allowed/stream?case=stream"
STREAM_MARKER = "/workspace/repo/http2-proxy-stream-ready"

CLIENT = r"""
import json
import os
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit

assert urlsplit(os.environ["HTTPS_PROXY"]).scheme == "https"
kind = sys.argv[1]
method = "POST" if kind == "post" else "PUT" if kind == "method" else "GET"
path = sys.argv[2] if len(sys.argv) > 2 else "outside" if kind == "path" else "allowed/stream" if kind == "stream" else "allowed/items"
query = "unexpected=1" if kind == "query" else "case=" + kind
body = '{"message":"gateway-post-body"}' if kind == "post" else ""
config = ["url = " + json.dumps("https://api.test:__UPSTREAM_PORT__/" + path + "?" + query),
          "request = " + json.dumps(method)]
if body:
    config += ['header = "Content-Type: application/json"', "data = " + json.dumps(body)]
argv = ["curl", "--http2", "--cacert", os.environ["SSL_CERT_FILE"],
        "--silent", "--show-error", "--max-time", "8" if kind == "stream" else "5", "--write-out",
        "\n%{http_code}|%{http_version}|%{http_connect}", "--config", "-"]
if __OUTER_HTTP2__:
    # curl applies its HTTPS2 proxy type only with an explicit proxy setting.
    # Keep the runtime credential in stdin, never argv or a retained config.
    config += ["proxy = " + json.dumps(os.environ["HTTPS_PROXY"])]
    argv += ["--proxy-http2"]
first_received = False
if kind == "stream":
    argv += ["--no-buffer"]
    process = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        process.stdin.write(("\n".join(config) + "\n").encode())
        process.stdin.close()
        process.stdin = None
        first = process.stdout.read(5)
        assert first == b"first", first
        Path("/workspace/repo/http2-proxy-stream-ready").write_text("first")
        first_received = True
        remainder, errors = process.communicate(timeout=10)
        output, error, returncode = (first + remainder).decode(), errors.decode(), process.returncode
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate()
else:
    result = subprocess.run(argv, input="\n".join(config) + "\n",
                            text=True, capture_output=True, timeout=8)
    output, error, returncode = result.stdout, result.stderr, result.returncode
payload, _, trailer = output.rpartition("\n")
status, version, connected = trailer.split("|")
print(json.dumps({"client": "curl", "uid": os.getuid(), "method": method,
                  "path": "/" + path + "?" + query, "body": body,
                  "http_status": int(status), "http_version": version,
                  "http_connect": int(connected), "curl_exit_code": returncode,
                  "response": payload, "stderr": error, "first_received": first_received,
                  "authentication_input": "HTTPS_PROXY runtime environment",
                  "proxy_bypassed": False, "ca_from": "SSL_CERT_FILE",
                  "proxy_http2_requested": __OUTER_HTTP2__,
                  "proxy_configuration_input": "stdin config from HTTPS_PROXY" if __OUTER_HTTP2__ else "HTTPS_PROXY environment",
                  "outer_ca": ".curlrc proxy-cacert", "curl_argv": argv,
                  "curl_version": subprocess.check_output(["curl", "--version"], text=True).splitlines()[0]}))
"""


@asynccontextmanager
async def proxy_http2_upstream(base, report, *, outer_http2=False):
    async with http2_upstream(base, report, streaming_path=STREAM_PATH) as peer:
        # verify_gateway creates its default client before entering this factory.
        # Replace only this run's owned project file before workspace import.
        source = CLIENT.replace("__UPSTREAM_PORT__", str(peer.port)).replace(
            "__OUTER_HTTP2__", repr(outer_http2)
        )
        (base / "project/gateway_client.py").write_text(source)
        report["http2_proxy_client_sha256"] = hashlib.sha256(source.encode()).hexdigest()
        yield peer


def make_revocation_probe(
    *,
    report,
    report_key,
    command,
    marker,
    expected_connect,
    expected_response="first",
    expected_http_version="2",
    run_as=None,
    evidence_output=None,
):
    """Share the owned raw guest observer across streaming proxy and gateway clients."""

    @asynccontextmanager
    async def revocation_probe(runtime, peer, container, environment):
        # Only command admission is bypassed. The guest still uses its captured
        # RUN credentials and the actual managed guest network path.
        running = asyncio.create_task(
            run_sync_owned(
                container.exec_run,
                command,
                user=run_as or "0",
                environment=environment,
                workdir="/workspace/repo",
            )
        )
        try:
            marker_command = [
                "python3",
                "-c",
                "from pathlib import Path; p=Path("
                + repr(marker)
                + "); print(p.read_text() if p.exists() else '')",
            ]
            async with asyncio.timeout(3):
                while True:
                    observed = await run_sync_owned(
                        container.exec_run, marker_command, user=run_as or "0", environment={}
                    )
                    if observed.exit_code == 0 and observed.output.strip() == b"first":
                        break
                    if running.done():
                        result = await running
                        raise AssertionError(
                            ("stream exited before first bytes", result.exit_code, result.output)
                        )
                    await asyncio.sleep(0.05)
            report[report_key] = {
                "observer": "raw Docker SDK exec with captured RUN environment; command admission only is bypassed",
                "command": command,
                "marker_command": marker_command,
                "first_received_before_lock": True,
                "retries": 0,
            }
            if evidence_output is not None:
                evidence_output.write_text(json.dumps(report, indent=2) + "\n")
            yield
        finally:
            result = await await_owned_task(running)
            assert result.exit_code == 0, result.output
            value = json.loads(result.output)
            report.setdefault(report_key, {})["result"] = value
            assert value["uid"] == (1000 if run_as else 0)
            assert value["first_received"] and value["response"] == expected_response
            assert value["http_status"] == 200
            assert value["http_version"] == expected_http_version
            assert value["http_connect"] == expected_connect
            assert value["curl_exit_code"] in (18, 56, 92), value
            assert len([item for item in peer.requests if item["path"] == STREAM_PATH]) == 1

    return revocation_probe


async def verify_http2_proxy(
    *,
    base,
    workspace,
    report,
    client,
    run_as=None,
    evidence_output=None,
    outer_http2=False,
    stale_validator=None,
):
    if outer_http2:
        assert stale_validator is not None, "outer h2 needs independent CONNECT rejection evidence"
    revocation_probe = make_revocation_probe(
        report=report,
        report_key="http2_proxy_stream",
        command=["python3", "/workspace/repo/gateway_client.py", "stream"],
        marker=STREAM_MARKER,
        expected_connect=0 if outer_http2 else 200,
        run_as=run_as,
        evidence_output=evidence_output,
    )
    repository = Path(__file__).resolve().parents[1]
    sources = (
        "scripts/docker_http2_proxy_checks.py",
        "scripts/docker_http2_checks.py",
        "scripts/docker_gateway_checks.py",
        "scripts/docker_workspace_acceptance.py",
        "koder_agent/harness/sandbox/proxy.py",
        "koder_agent/harness/sandbox/egress.py",
        "koder_agent/harness/sandbox/http2_client.py",
        "koder_agent/harness/sandbox/http2_server.py",
    )
    report["http2_proxy_runtime"] = {
        "versions": {
            name: importlib.metadata.version(name) for name in ("h2", "hpack", "hyperframe")
        },
        "source_sha256": {
            name: hashlib.sha256((repository / name).read_bytes()).hexdigest() for name in sources
        },
        "scope": (
            "Real Docker RUN curl uses inspected inner HTTP/2 through an HTTPS "
            + ("HTTP/2 " if outer_http2 else "HTTP/1.1 ")
            + "CONNECT proxy to an h2-only upstream. Reuses gateway authorization, L7, "
            "kernel DROP, active-stream revocation, stale access, retained-state and owned-resource checks."
        ),
        "outer_http2_requested": outer_http2,
    }
    try:
        await verify_gateway(
            base=base,
            workspace=workspace,
            report=report,
            client=client,
            run_as=run_as,
            evidence_output=evidence_output,
            upstream_factory=partial(proxy_http2_upstream, outer_http2=outer_http2),
            revocation_probe=revocation_probe,
            stale_validator=stale_validator,
        )
        commands = report["gateway_commands"]
        assert all(
            command["http_version"] == "2"
            and command["http_connect"] == (0 if outer_http2 else 200)
            and not command["proxy_bypassed"]
            and command["authentication_input"] == "HTTPS_PROXY runtime environment"
            for command in commands
        )
        requests = report["gateway_upstream_requests"]
        assert len(requests) == 3
        assert all(request["alpn"] == "h2" and request["authenticated"] for request in requests)
        stale = report["gateway_revocation"]
        assert stale["result"]["curl_exit_code"] == 56
        if outer_http2:
            assert stale["result"]["http_connect"] == 0
        else:
            assert stale["result"]["http_connect"] in (403, 407)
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
        report["http2_proxy_observed"] = {
            "client_http_versions": sorted({command["http_version"] for command in commands}),
            "upstream_alpn": sorted({request["alpn"] for request in requests}),
            "ordinary_upstream_requests": len(requests) - 1,
            "streaming_upstream_requests": 1,
            "stale_connect_status": stale["result"]["http_connect"],
            "stale_connect_status_source": "curl http_connect; unavailable for H2 proxy"
            if outer_http2
            else "curl http_connect",
            "stale_upstream_effects": stale["upstream_request_count"] - len(requests),
            "stale_retries": stale["retries"],
            "unknown_terminal_count": len(unknown),
            "unknown_terminal_reason": unknown[0]["reason"],
            "unknown_response_injected": True,
            "unknown_request_replays": 0,
        }
        report["checks"].append(
            "curl reports inner HTTP/2 for successful and L7-denied requests; actual upstream "
            "ALPN is h2; active h2 stream closes after first bytes on owner lock and is audited "
            "unknown without replay; stale CONNECT has no further upstream effect or retry"
        )
    finally:
        if evidence_output is not None:
            evidence_output.write_text(json.dumps(report, indent=2) + "\n")

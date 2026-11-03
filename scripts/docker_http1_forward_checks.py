"""Real guest HTTP/1.1 absolute-form forwarding over the managed HTTPS proxy."""

from __future__ import annotations

import hashlib
import json
from contextlib import asynccontextmanager
from copy import deepcopy
from pathlib import Path

from docker_gateway_checks import gateway_upstream, verify_gateway

from koder_agent.utils.async_tasks import run_sync_owned

CLIENT = r"""
import json
import os
import subprocess
import sys
from urllib.parse import urlsplit

kind = sys.argv[1]
method = "POST" if kind == "post" else "PUT" if kind == "method" else "GET"
body = "synthetic-plain-http-body" if kind == "post" else ""
path = "/plain/neighbor" if kind == "path" else "/plain/items"
query = "unexpected=1" if kind == "query" else "case=" + kind
url = "http://plain.test:__HTTP_PORT__" + path + "?" + query
proxy = os.environ["HTTPS_PROXY"]
assert urlsplit(proxy).scheme == "https"
config = ["url = " + json.dumps(url), "proxy = " + json.dumps(proxy),
          "request = " + json.dumps(method)]
if body:
    config += ['header = "Content-Type: text/plain"', "data = " + json.dumps(body)]
argv = ["curl", "--http1.1", "--noproxy", "", "--proxy-cacert", os.environ["SSL_CERT_FILE"],
        "--silent", "--show-error", "--verbose", "--max-time", "5", "--write-out",
        "\n%{http_code}|%{http_version}|%{http_connect}|%{proxy_ssl_verify_result}",
        "--config", "-"]
result = subprocess.run(argv, input="\n".join(config) + "\n",
                        text=True, capture_output=True, timeout=8)
payload, _, trailer = result.stdout.rpartition("\n")
status, version, connected, verified = trailer.split("|")
# Retain only the actual outgoing request line. Other verbose lines include
# proxy authentication, so they stay in process memory and are never printed.
request_lines = [line[2:] for line in result.stderr.splitlines()
                 if line.startswith("> " + method + " http://")]
assert request_lines == [method + " " + url + " HTTP/1.1"]
print(json.dumps({"client": "curl", "uid": os.getuid(), "method": method,
                  "absolute_url": url, "absolute_request_line": request_lines[0], "body": body,
                  "http_status": int(status), "http_version": version,
                  "http_connect": int(connected), "curl_exit_code": result.returncode,
                  "response": payload, "proxy_scheme": "https",
                  "proxy_ssl_verify_result": int(verified), "proxy_ca_from": "SSL_CERT_FILE",
                  "authentication_input": "stdin config from runtime HTTPS_PROXY",
                  "raw_verbose_output_retained": False, "curl_argv": argv,
                  "curl_version": subprocess.check_output(["curl", "--version"], text=True).splitlines()[0]}))
"""


async def verify_http1_forward(*, base, workspace, report, client, evidence_output=None):
    from aiohttp import web

    def persist():
        if evidence_output is not None:
            evidence_output.write_text(json.dumps(report, indent=2) + "\n")

    state = {}

    def handler_factory(peer, default_handler):
        peer.http_requests = []

        async def handle(request):
            if request.scheme == "https":
                return await default_handler(request)
            body = await request.read()
            peer.http_requests.append(
                {
                    "method": request.method,
                    "host": request.host,
                    "path": request.path_qs,
                    "body": body.decode(),
                    "http_version": f"{request.version.major}.{request.version.minor}",
                    "origin_scheme": request.scheme,
                    "origin_tls": request.transport.get_extra_info("ssl_object") is not None,
                    "authorization_received": "Authorization" in request.headers,
                    "proxy_auth_forwarded": "Proxy-Authorization" in request.headers,
                    "gateway_auth_forwarded": "X-Koder-Gateway-Authorization" in request.headers,
                }
            )
            return web.Response(text="plain-http-accepted")

        return handle

    @asynccontextmanager
    async def upstream(base, report):
        async with gateway_upstream(
            base, report, handler_factory=handler_factory, http_host="plain.test"
        ) as peer:
            state["peer"] = peer
            source = CLIENT.replace("__HTTP_PORT__", str(peer.http_port))
            (base / "project/http1_forward_client.py").write_text(source)
            report["http1_forward_client_sha256"] = hashlib.sha256(source.encode()).hexdigest()
            report["http1_forward_requests"] = peer.http_requests
            yield peer

    async def configured_workspace(name, **kwargs):
        network = deepcopy(kwargs["network"])
        network["allowedHosts"].append("plain.test")
        network["rules"].append(
            {
                "id": "plain-http",
                "scheme": "http",
                "host": "plain.test",
                "port": state["peer"].http_port,
                "methods": ["GET", "POST"],
                "exactPaths": ["/plain/items"],
                "queryKeys": ["case"],
                "allowedNetworks": ["127.0.0.1/32"],
                "requestTimeoutSeconds": 5,
            }
        )
        # Existing host_auth remains bound to api.test; the plaintext origin
        # receives only synthetic business data and no business credential.
        kwargs["network"] = network
        report["gateway_network"] = network
        return await workspace(name, **kwargs)

    @asynccontextmanager
    async def probe(runtime, peer, container, environment):
        for kind in ("get", "post"):
            argv = ["python3", "/workspace/repo/http1_forward_client.py", kind]
            result = await runtime.execute_owned_argv(argv, timeout=10)
            assert result.exit_code == 0, ("HTTP forward guest failed", result.exit_code)
            value = json.loads(result.stdout)
            report.setdefault("http1_forward_commands", []).append({"argv": argv, **value})
            persist()
            assert value["uid"] == 0 and value["curl_exit_code"] == 0
            assert value["http_status"] == 200 and value["response"] == "plain-http-accepted"
            assert value["http_version"] == "1.1" and value["http_connect"] == 0
            assert value["proxy_ssl_verify_result"] == 0
            received = peer.http_requests[-1]
            assert received["method"] == value["method"]
            assert received["host"] == f"plain.test:{peer.http_port}"
            assert received["path"] == "/plain/items?case=" + kind
            assert received["body"] == value["body"]
        assert len(peer.http_requests) == 2
        assert all(
            request["http_version"] == "1.1"
            and request["origin_scheme"] == "http"
            and not request["origin_tls"]
            and not request["authorization_received"]
            and not request["proxy_auth_forwarded"]
            and not request["gateway_auth_forwarded"]
            for request in peer.http_requests
        )
        for kind in ("method", "path", "query"):
            argv = ["python3", "/workspace/repo/http1_forward_client.py", kind]
            result = await runtime.execute_owned_argv(argv, timeout=10)
            assert result.exit_code == 0, ("HTTP rule probe failed", result.exit_code)
            value = json.loads(result.stdout)
            report.setdefault("http1_forward_rule_denials", []).append({"argv": argv, **value})
            persist()
            assert value["curl_exit_code"] == 0 and value["http_status"] == 403
            assert value["http_version"] == "1.1" and value["http_connect"] == 0
            assert value["proxy_ssl_verify_result"] == 0 and len(peer.http_requests) == 2
        yield
        # The raw observer bypasses command admission only; its request still
        # traverses the managed HTTPS proxy with the captured, revoked identity.
        argv = ["python3", "/workspace/repo/http1_forward_client.py", "get"]
        stale = await run_sync_owned(
            container.exec_run,
            argv,
            user="0",
            environment=environment,
            workdir="/workspace/repo",
        )
        assert stale.exit_code == 0, ("stale HTTP forward guest failed", stale.exit_code)
        value = json.loads(stale.output)
        report["http1_forward_revocation"] = {
            "observer": "raw Docker SDK exec with captured RUN environment; bypasses command admission only",
            "argv": argv,
            "result": {
                "curl_exit_code": value["curl_exit_code"],
                "http_status": value["http_status"],
            },
            "origin_request_count": len(peer.http_requests),
            "retries": 0,
        }
        persist()
        assert value["curl_exit_code"] == 0 and value["http_status"] in (403, 407)
        assert value["http_version"] == "1.1" and value["http_connect"] == 0
        assert value["proxy_ssl_verify_result"] == 0 and len(peer.http_requests) == 2

    repository = Path(__file__).resolve().parents[1]
    report["http1_forward_runtime"] = {
        "scope": "root guest ordinary HTTP/1.1 absolute-form request over verified HTTPS proxy; plaintext synthetic HTTP origin, without business authentication",
        "source_sha256": {
            name: hashlib.sha256((repository / name).read_bytes()).hexdigest()
            for name in (
                "scripts/docker_http1_forward_checks.py",
                "scripts/docker_gateway_checks.py",
                "scripts/docker_workspace_acceptance.py",
            )
        },
    }
    try:
        await verify_gateway(
            base=base,
            workspace=configured_workspace,
            report=report,
            client=client,
            evidence_output=evidence_output,
            upstream_factory=upstream,
            revocation_probe=probe,
            firewall_origin=lambda peer: ("http", "plain.test", peer.http_port),
        )
        plain_events = [
            event
            for event in report["gateway_audit"]
            if event["host"] == "plain.test" and event["result"] == "success"
        ]
        assert len(plain_events) == 2
        assert all(
            event["scope"] == "forced-proxy" and event["credential_id"] is None
            for event in plain_events
        )
        assert all(report["gateway_listener_cleanup"].values())
        report["http1_forward_observed"] = {
            "client_http_version": "1.1",
            "origin_http_version": "1.1",
            "absolute_form_observed": True,
            "proxy_tls_verified": True,
            "plaintext_origin_requests": len(report["http1_forward_requests"]),
            "origin_authentication_absent": True,
            "method_path_query_denials": len(report["http1_forward_rule_denials"]),
            "stale_proxy_status": report["http1_forward_revocation"]["result"]["http_status"],
            "stale_origin_effects": 0,
        }
        report["checks"].append(
            "ordinary guest curl emits observed HTTP/1.1 absolute-form GET/POST over the trusted HTTPS proxy, without CONNECT; the plaintext HTTP/1.1 origin receives only synthetic business data and no Authorization/Proxy-Authorization/gateway credentials; old proxy identity is refused with no origin effect; existing gateway auth, policy, direct-origin DROP, snapshot exclusion and cleanup pass"
        )
    finally:
        persist()

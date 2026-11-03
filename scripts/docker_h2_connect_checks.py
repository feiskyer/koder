"""Record real outer H2 CONNECT while reusing the inspected-proxy Docker flow."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
from pathlib import Path

from docker_http2_proxy_checks import verify_http2_proxy


async def verify_h2_connect(*, base, workspace, report, client, run_as=None, evidence_output=None):
    observed = report["h2_connect_observer"] = []
    installed = []

    def validate_stale(result):
        authority = "api.test:" + str(report["gateway_network"]["rules"][0]["port"])
        assert result["curl_exit_code"] == 56 and result["http_connect"] == 0
        assert observed and observed[-1]["result"] == "denied"
        assert observed[-1]["status"] == 407 and observed[-1]["outer_alpn"] == "h2"
        assert observed[-1][":method"] == "CONNECT" and observed[-1][":authority"] == authority

    async def observed_workspace(*args, **kwargs):
        runtime = await workspace(*args, **kwargs)
        proxy = runtime.proxy
        original = proxy._prepare_h2_connect

        def record_connect(writer, values):
            # Inspect only the physical TLS session and public CONNECT target.
            # Never retain ordinary headers, including Proxy-Authorization.
            connection = writer.get_extra_info("ssl_object")
            entry = {
                "writer_type": type(writer).__name__,
                "ssl_type": type(connection).__name__,
                "outer_alpn": connection.selected_alpn_protocol(),
                "outer_tls_version": connection.version(),
                **{name: value for name, value in values if name in (":method", ":authority")},
            }
            observed.append(entry)
            try:
                prepared = original(writer, values)
            except Exception as exc:
                entry.update(
                    result="denied",
                    status=getattr(exc, "status", None),
                    error_type=type(exc).__name__,
                )
                raise
            entry["result"] = "prepared"
            return prepared

        proxy._prepare_h2_connect = record_connect
        installed.append(proxy)
        return runtime

    repository = Path(__file__).resolve().parents[1]
    sources = (
        "scripts/docker_h2_connect_checks.py",
        "scripts/docker_http2_proxy_checks.py",
        "scripts/docker_http2_checks.py",
        "scripts/docker_gateway_checks.py",
        "scripts/docker_workspace_acceptance.py",
        "koder_agent/harness/sandbox/proxy.py",
        "koder_agent/harness/sandbox/http2_server.py",
        "koder_agent/harness/sandbox/tls_stream.py",
        "koder_agent/harness/sandbox/http2_client.py",
        "koder_agent/harness/sandbox/egress.py",
    )
    report["h2_connect_runtime"] = {
        "versions": {
            name: importlib.metadata.version(name) for name in ("h2", "hpack", "hyperframe")
        },
        "source_sha256": {
            name: hashlib.sha256((repository / name).read_bytes()).hexdigest() for name in sources
        },
        "scope": "Real outer HTTP/2 CONNECT, nested inspected TLS/HTTP2 and h2-only upstream; original proxy authorization, L7, active/stale revocation, DROP and retained-state acceptance",
        "observer_boundary": "Observer records then delegates the original preparation method unchanged and returns its original handler/release. It observes live physical TLS ALPN and CONNECT pseudo headers only; no credential headers or curl verbose are recorded.",
        "client_adaptation": "curl 8.14.1 config2setopts.c:713-714 applies CURLOPT_PROXYTYPE only for explicit proxy config; current HTTPS_PROXY is copied only into curl stdin config so --proxy-http2 reaches libcurl without putting credentials in argv or files.",
        "curl_connectcode_limitation": "curl 8.14.1 cf-h2-proxy.c stores CONNECT response in its tunnel context but does not populate the info.httpproxycode returned by getinfo.c. Preserve actual http_connect=0; combine inner TLS/HTTP success with physical h2 preparation, and stale curl56 with observed same-authority denial407.",
    }
    try:
        await verify_http2_proxy(
            base=base,
            workspace=observed_workspace,
            report=report,
            client=client,
            run_as=run_as,
            evidence_output=evidence_output,
            outer_http2=True,
            stale_validator=validate_stale,
        )
        authority = "api.test:" + str(report["gateway_network"]["rules"][0]["port"])
        assert observed and all(
            event["writer_type"] == "StreamWriter"
            and event["ssl_type"] == "SSLObject"
            and event["outer_alpn"] == "h2"
            and event[":method"] == "CONNECT"
            and event[":authority"] == authority
            for event in observed
        )
        assert (
            sum(event["result"] == "prepared" for event in observed)
            == len(report["gateway_commands"]) + 1
        )
        assert any(event["result"] == "denied" and event["status"] == 407 for event in observed)
        assert report["gateway_revocation"]["result"]["http_connect"] == 0
        commands = [
            *report["gateway_commands"],
            report["http2_proxy_stream"]["result"],
            report["gateway_revocation"]["result"],
        ]
        assert all(
            command["proxy_http2_requested"]
            and "--proxy-http2" in command["curl_argv"]
            and command["proxy_configuration_input"] == "stdin config from HTTPS_PROXY"
            for command in commands
        )
        report["h2_connect_observed"] = {
            "outer_alpn": sorted({event["outer_alpn"] for event in observed}),
            "outer_tls_versions": sorted({event["outer_tls_version"] for event in observed}),
            "prepared_connects": sum(event["result"] == "prepared" for event in observed),
            "denied_connects": sum(event["result"] == "denied" for event in observed),
            "inner_http_versions": report["http2_proxy_observed"]["client_http_versions"],
            "upstream_alpn": report["http2_proxy_observed"]["upstream_alpn"],
            "stale_connect_status": 407,
            "stale_connect_status_source": "physical h2 CONNECT preparation rejection observer",
            "stale_curl_http_connect": report["gateway_revocation"]["result"]["http_connect"],
            "successful_curl_http_connect": sorted(
                {command["http_connect"] for command in report["gateway_commands"]}
            ),
            "unknown_request_replays": report["http2_proxy_observed"]["unknown_request_replays"],
        }
        report["checks"].append(
            "live physical SSLObjects negotiate outer ALPN h2 for actual CONNECT requests; "
            "nested client HTTP2 and upstream h2 succeed; stale CONNECT is denied with 407"
        )
    finally:
        for proxy in installed:
            del proxy._prepare_h2_connect
        report["h2_connect_observer_restored"] = True
        if evidence_output is not None:
            evidence_output.write_text(json.dumps(report, indent=2) + "\n")

"""Real guest S3 SigV4 requests with an independent TLS/HMAC upstream verifier."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import importlib.metadata
import json
import re
import subprocess
import sys
import tarfile
from dataclasses import asdict
from pathlib import Path
from urllib.parse import parse_qsl, quote, urlsplit

from docker_gateway_checks import gateway_upstream

from koder_agent.utils.async_tasks import await_owned_task, run_sync_owned

TARGET = (
    "/bucket/a//object%20name+part?q=space%20value&repeat=z&repeat=a&literal=%2B&blank=&plus=a+b"
)
BODY = b"synthetic-s3-object\x00payload\xff\n"
STREAM_PATH = "/bucket/stream?case=proxy-stream"
STREAM_MARKER = "/workspace/repo/sigv4-stream-ready"

CLIENT = r"""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlsplit

entry, kind = sys.argv[1:3]
assert entry in ("proxy", "gateway")
assert not any(name in os.environ for name in (
    "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_SECURITY_TOKEN"
))
method = "PUT" if kind in ("put", "stream") else "DELETE" if kind == "method" else "GET"
path = "/bucket/a//object%20name+part"
query = "q=space%20value&repeat=z&repeat=a&literal=%2B&blank=&plus=a+b&case=" + entry + "-" + kind
if kind == "path":
    path = "/bucket-neighbor/object"
elif kind == "query":
    query = "unexpected=1"
elif kind == "presign":
    query = "X-Amz-Signature=untrusted-caller-signature"
elif kind == "stream":
    path, query = "/bucket/stream", "case=" + entry + "-stream"
target = path + "?" + query
body = b"synthetic-s3-object\x00payload\xff\n" if method == "PUT" else b""
config = ["request = " + json.dumps(method)]
if entry == "proxy":
    assert urlsplit(os.environ["HTTPS_PROXY"]).scheme == "https"
    url = "https://api.test:__UPSTREAM_PORT__" + target
    config += ["proxy = " + json.dumps(os.environ["HTTPS_PROXY"]), 'noproxy = ""']
else:
    routes = json.loads(os.environ["KODER_GATEWAY_ROUTES"])
    assert set(routes) == {"s3"}
    route = routes["s3"]
    url = route["base_url"] + target.lstrip("/")
    assert urlsplit(url).scheme == "https"
    config += ['noproxy = "*"']
    config += ["header = " + json.dumps(name + ": " + value)
               for name, value in route["headers"].items()]
config += ["url = " + json.dumps(url)]
if body:
    Path("sigv4-object.bin").write_bytes(body)
    config += ['header = "Content-Type: application/octet-stream"',
               'data-binary = "@sigv4-object.bin"']
if kind == "auth":
    config += ['header = "Authorization: untrusted-caller-auth"']
argv = ["curl", "--http2" if kind == "stream" else "--http1.1", "--path-as-is", "--cacert", os.environ["SSL_CERT_FILE"],
        "--silent", "--show-error", "--max-time", "8" if kind == "stream" else "5",
        "--write-out", "\n%{http_code}|%{http_version}|%{http_connect}", "--config", "-"]
first_received = False
if kind == "stream":
    argv += ["--no-buffer"]
    process = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        process.stdin.write(("\n".join(config) + "\n").encode())
        process.stdin.close()
        process.stdin = None
        first = process.stdout.read(5)
        assert first == b"first", "stream closed before its first response bytes"
        Path("/workspace/repo/sigv4-stream-ready").write_text("first")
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
print(json.dumps({"client": "curl", "uid": os.getuid(), "entry": entry, "kind": kind,
                  "method": method, "path": target, "body_sha256": hashlib.sha256(body).hexdigest(),
                  "http_status": int(status), "http_version": version, "http_connect": int(connected),
                  "curl_exit_code": returncode, "response": payload, "stderr": error,
                  "first_received": first_received, "aws_environment_absent": True,
                  "authentication_input": "stdin config from runtime " +
                     ("HTTPS_PROXY" if entry == "proxy" else "KODER_GATEWAY_ROUTES"),
                  "proxy_bypassed": entry == "gateway", "ca_from": "SSL_CERT_FILE",
                  "outer_ca": ".curlrc proxy-cacert" if entry == "proxy" else "SSL_CERT_FILE",
                  "curl_argv": argv,
                  "curl_version": subprocess.check_output(["curl", "--version"], text=True).splitlines()[0]}))
"""


def verify_s3_request(method, target, raw_headers, body, *, port, credentials, host="api.test"):
    """Verify received bytes using stdlib HMAC, independently of the signer SDK."""
    headers = {}
    for name, value in raw_headers:
        headers.setdefault(name.decode().lower(), []).append(value.decode("latin-1"))
    assert headers["host"] == [f"{host}:{port}"]
    assert len(headers["authorization"]) == 1
    match = re.fullmatch(
        r"AWS4-HMAC-SHA256 Credential=([^/]+)/([^,]+), "
        r"SignedHeaders=([^,]+), Signature=([a-f0-9]{64})",
        headers["authorization"][0],
    )
    assert match is not None
    access_key, scope, signed, signature = match.groups()
    assert access_key == credentials["access_key_id"]
    timestamp = headers["x-amz-date"][0]
    assert re.fullmatch(r"\d{8}T\d{6}Z", timestamp)
    date = timestamp[:8]
    assert scope == f"{date}/us-east-1/s3/aws4_request"
    names = signed.split(";")
    assert names == sorted(set(names))
    assert {"host", "x-amz-date", "x-amz-content-sha256"} <= set(names)
    token = credentials.get("session_token")
    if token is None:
        assert "x-amz-security-token" not in headers
    else:
        assert headers["x-amz-security-token"] == [token]
        assert "x-amz-security-token" in names
    payload_hash = hashlib.sha256(body).hexdigest()
    assert headers["x-amz-content-sha256"] == [payload_hash]
    parts = urlsplit(target)
    canonical_query = "&".join(
        f"{key}={value}"
        for key, value in sorted(
            (quote(key, safe="-_.~"), quote(value, safe="-_.~"))
            for key, value in parse_qsl(parts.query, keep_blank_values=True)
        )
    )
    canonical_headers = "".join(
        name + ":" + ",".join(" ".join(value.split()) for value in headers[name]) + "\n"
        for name in names
    )
    canonical_request = "\n".join(
        [method, parts.path, canonical_query, canonical_headers, signed, payload_hash]
    )
    string_to_sign = "\n".join(
        [
            "AWS4-HMAC-SHA256",
            timestamp,
            scope,
            hashlib.sha256(canonical_request.encode()).hexdigest(),
        ]
    )
    key = ("AWS4" + credentials["secret_access_key"]).encode()
    for value in (date, "us-east-1", "s3", "aws4_request"):
        key = hmac.new(key, value.encode(), hashlib.sha256).digest()
    expected = hmac.new(key, string_to_sign.encode(), hashlib.sha256).hexdigest()
    assert hmac.compare_digest(signature, expected)


def sigv4_handler(peer, _default_handler):
    from aiohttp import web

    suffix = peer.secret.rsplit("-", 1)[-1]
    peer.credentials = {
        "access_key_id": "AKID" + suffix[:24].upper(),
        "secret_access_key": "synthetic-sigv4-secret-" + suffix + "/+=",
        "session_token": "synthetic-sigv4-session-" + suffix + "/+=",
    }
    peer.secret = json.dumps(peer.credentials)
    peer.ready = asyncio.Event()
    peer.release = asyncio.Event()
    peer.stream_transport = None

    async def handle(request):
        body = await request.read()
        signature_valid = True
        try:
            verify_s3_request(
                request.method,
                request.raw_path,
                request.raw_headers,
                body,
                port=peer.port,
                credentials=peer.credentials,
            )
        except (AssertionError, KeyError, UnicodeError, ValueError):
            signature_valid = False
        connection = request.transport.get_extra_info("ssl_object")
        peer.requests.append(
            {
                "method": request.method,
                "path": request.raw_path,
                "body_sha256": hashlib.sha256(body).hexdigest(),
                "signature_valid": signature_valid,
                "gateway_auth_forwarded": "X-Koder-Gateway-Authorization" in request.headers,
                "proxy_auth_forwarded": "Proxy-Authorization" in request.headers,
                "tls_version": connection.version() if connection is not None else None,
            }
        )
        if not signature_valid:
            return web.Response(text="signature-rejected", status=403)
        if request.raw_path == STREAM_PATH:
            assert request.method == "PUT" and body == BODY
            response = web.StreamResponse(headers={"Content-Length": "100"})
            await response.prepare(request)
            await response.write(b"first")
            peer.stream_transport = request.transport
            peer.ready.set()
            await peer.release.wait()
            return response
        return web.Response(text="sigv4-accepted")

    return handle


async def verify_sigv4(*, base, workspace, report, client, run_as=None, evidence_output=None):
    import docker
    from cryptography.hazmat.primitives import serialization

    from koder_agent.harness.sandbox.control import Phase

    def persist():
        if evidence_output is not None:
            evidence_output.write_text(json.dumps(report, indent=2) + "\n")

    def resources(runtime):
        if runtime is None or runtime.control is None:
            return
        allocation = (
            runtime.data_root / "allocations" / (runtime.control.identity.generation + ".json")
        )
        if allocation.is_file():
            report["sigv4_allocation"] = json.loads(allocation.read_text())
            identifier = report["sigv4_allocation"].get("resource_ids", {}).get("container_id")
            if identifier and identifier not in report["containers"]:
                report["containers"].append(identifier)
        report["sigv4_volume_ids"] = list(runtime.backend_control.volume_mounts)
        persist()

    repository = Path(__file__).resolve().parents[1]
    sources = [
        "scripts/docker_sigv4_checks.py",
        "scripts/docker_gateway_checks.py",
        "scripts/docker_egress_acceptance.py",
        "scripts/docker_workspace_acceptance.py",
        *[
            "koder_agent/harness/sandbox/" + name + ".py"
            for name in (
                "sigv4",
                "config",
                "credential_approval",
                "egress",
                "gateway",
                "proxy",
                "control",
                "sdk_binding",
                "docker_control",
            )
        ],
    ]
    report["sigv4_runtime"] = {
        "python": sys.version,
        "executable": sys.executable,
        "executable_sha256": hashlib.sha256(Path(sys.executable).read_bytes()).hexdigest(),
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repository, text=True
        ).strip(),
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("openai-agents", "docker", "aiohttp", "botocore")
        },
        "source_sha256": {
            name: hashlib.sha256((repository / name).read_bytes()).hexdigest() for name in sources
        },
        "docker_version": client.version()["Version"],
        "daemon_id": client.info()["ID"],
        "configured_run_as": run_as,
        "scope": "buffered S3 HTTPS header signing; independent HMAC verifier; real proxy and gateway curl",
    }
    origin_file = base / "project/sigv4-workspace-result.txt"
    origin_file.write_text("host-original\n")
    try:
        async with gateway_upstream(base, report, handler_factory=sigv4_handler) as peer:
            try:
                source = CLIENT.replace("__UPSTREAM_PORT__", str(peer.port))
                (base / "project/sigv4_client.py").write_text(source)
                report["sigv4_client_sha256"] = hashlib.sha256(source.encode()).hexdigest()
                report["sigv4_upstream_requests"] = peer.requests
                network = {
                    "mode": "restricted",
                    "transport": "proxy",
                    "gatewayRules": ["s3"],
                    "allowedHosts": ["api.test"],
                    "rules": [
                        {
                            "id": "s3",
                            "host": "api.test",
                            "port": peer.port,
                            "methods": ["GET", "PUT"],
                            "pathPrefixes": ["/bucket"],
                            "queryKeys": ["case", "q", "repeat", "literal", "blank", "plus"],
                            "allowedNetworks": ["127.0.0.1/32"],
                            "requestTimeoutSeconds": 12,
                        }
                    ],
                }
                report["sigv4_network"] = network
                try:
                    runtime = await workspace(
                        "sigv4",
                        version=1,
                        network=network,
                        memory=False,
                        skills={"inherit": False},
                        limits={"workspaceTtlSeconds": 180},
                        **({"runAs": run_as} if run_as is not None else {}),
                        control_runtime=peer.controls,
                        on_created=lambda current: setattr(peer, "runtime", current),
                        credentials={
                            "bindings": [
                                {
                                    "id": "sigv4-auth",
                                    "kind": "host_auth",
                                    "source": {"secretRef": "vault://fixture/gateway"},
                                    "allowedHosts": ["api.test"],
                                    "phases": ["run"],
                                    "auth": {
                                        "type": "sigv4",
                                        "service": "s3",
                                        "region": "us-east-1",
                                    },
                                }
                            ]
                        },
                    )
                finally:
                    resources(peer.runtime)
                control = runtime.control
                assert control.phase == Phase.RUN and control.plan.network_path == "ForcedProxy"
                environment = await runtime.workload_environment()
                routes = json.loads(environment["KODER_GATEWAY_ROUTES"])
                assert set(routes) == {"s3"}
                assert urlsplit(environment["HTTPS_PROXY"]).scheme == "https"
                assert urlsplit(routes["s3"]["base_url"]).scheme == "https"
                secrets = {name: value.encode() for name, value in peer.credentials.items()}
                secrets["vault_json"] = peer.secret.encode()
                assert all(
                    secret not in json.dumps(environment).encode() for secret in secrets.values()
                )
                secrets["proxy_password"] = runtime.phase_access.password.encode()
                for index, value in enumerate(routes["s3"]["headers"].values()):
                    secrets[f"gateway_header_{index}"] = value.encode()
                    secrets[f"gateway_token_{index}"] = value.rsplit(" ", 1)[-1].encode()
                secrets["proxy_ca_private_key"] = runtime.proxy._ca.key.private_bytes(
                    serialization.Encoding.PEM,
                    serialization.PrivateFormat.PKCS8,
                    serialization.NoEncryption(),
                )
                secrets["upstream_ca_private_key"] = (
                    base / "gateway-upstream/upstream-key.pem"
                ).read_bytes()
                proxy_directory = runtime.proxy._directory
                proxy_certificate = runtime.proxy.ca_certificate.read_bytes()
                upstream_certificate = (base / "gateway-upstream/upstream.pem").read_bytes()
                assert proxy_certificate != upstream_certificate
                report["sigv4_tls"] = {
                    "runtime_ca_sha256": hashlib.sha256(proxy_certificate).hexdigest(),
                    "upstream_ca_sha256": hashlib.sha256(upstream_certificate).hexdigest(),
                    "independent_certificates": True,
                    "guest_trust": "runtime SSL_CERT_FILE and .curlrc proxy-cacert",
                    "gate_trust": "owned upstream CA; default TLS verification enabled",
                }
                container_id = (await runtime.workspace.start()).state.container_id
                container = client.containers.get(container_id)
                assert container.labels.get("koder.workspace-acceptance") == report["run_id"]
                report["sigv4_admission"] = asdict(runtime.phase_access.admission)

                async def execute(entry, kind, *, stale=False):
                    argv = ["python3", "/workspace/repo/sigv4_client.py", entry, kind]
                    if stale:
                        result = await run_sync_owned(
                            container.exec_run,
                            argv,
                            user=run_as or "0",
                            environment=environment,
                            workdir="/workspace/repo",
                        )
                        stdout, stderr = result.output, b""
                    else:
                        result = await runtime.execute_owned_argv(argv, timeout=10)
                        stdout, stderr = result.stdout, result.stderr
                    assert all(secret not in stdout + stderr for secret in secrets.values()), (
                        "credential in guest output"
                    )
                    assert result.exit_code == 0, (result.exit_code, stderr.decode())
                    value = json.loads(stdout)
                    report.setdefault("sigv4_commands", []).append(
                        {"argv": argv, "stale": stale, **value}
                    )
                    persist()
                    assert value["uid"] == (1000 if run_as else 0)
                    return value

                for entry in ("proxy", "gateway"):
                    for kind in ("get", "put"):
                        value = await execute(entry, kind)
                        assert value["curl_exit_code"] == 0 and value["http_status"] == 200
                        assert value["response"] == "sigv4-accepted"
                        assert value["http_version"] == "1.1"
                        assert value["http_connect"] == (200 if entry == "proxy" else 0)
                        received = peer.requests[-1]
                        assert received["method"] == ("PUT" if kind == "put" else "GET")
                        assert (
                            received["path"]
                            == TARGET.replace("space%20value", "space+value")
                            + "&case="
                            + entry
                            + "-"
                            + kind
                        )
                        assert (
                            received["body_sha256"]
                            == hashlib.sha256(BODY if kind == "put" else b"").hexdigest()
                        )
                    before = len(peer.requests)
                    for kind in ("path", "method", "query", "auth", "presign"):
                        value = await execute(entry, kind)
                        assert value["curl_exit_code"] == 0 and value["http_status"] == 403
                        assert len(peer.requests) == before
                assert len(peer.requests) == 4
                edit = [
                    "python3",
                    "-c",
                    "from pathlib import Path; Path('sigv4-workspace-result.txt').write_text('workspace-edited\\n')",
                ]
                assert (await runtime.execute_owned_argv(edit, timeout=5)).exit_code == 0
                report["sigv4_workspace_edit_command"] = edit

                command = ["python3", "/workspace/repo/sigv4_client.py", "proxy", "stream"]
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
                        + repr(STREAM_MARKER)
                        + "); print(p.read_text() if p.exists() else '')",
                    ]
                    async with asyncio.timeout(5):
                        await peer.ready.wait()
                        while True:
                            marker = await run_sync_owned(
                                container.exec_run,
                                marker_command,
                                user=run_as or "0",
                                environment={},
                            )
                            if marker.exit_code == 0 and marker.output.strip() == b"first":
                                break
                            if running.done():
                                raise AssertionError("PUT ended before first response was observed")
                            await asyncio.sleep(0.05)
                    for index, path in enumerate(proxy_directory.glob("key-*.pem")):
                        secrets[f"proxy_leaf_private_key_{index}"] = path.read_bytes()
                    report["sigv4_stream"] = {
                        "observer": "raw Docker SDK exec with captured RUN environment; bypasses command admission only",
                        "command": command,
                        "marker_command": marker_command,
                        "first_received_before_lock": True,
                        "retries": 0,
                    }
                    persist()
                    await control.lock_network("sigv4_acceptance_revoke")
                    async with asyncio.timeout(5):
                        stopped = await asyncio.shield(running)
                        while not peer.stream_transport.is_closing():
                            await asyncio.sleep(0.05)
                    assert stopped.exit_code == 0
                    assert all(secret not in stopped.output for secret in secrets.values()), (
                        "credential in stream output"
                    )
                    value = json.loads(stopped.output)
                    report["sigv4_stream"].update(result=value, upstream_closed_on_lock=True)
                    assert value["uid"] == (1000 if run_as else 0)
                    assert value["first_received"] and value["response"] == "first"
                    assert value["curl_exit_code"] in (18, 56, 92)
                    assert value["http_status"] == 200 and value["http_connect"] == 200
                    assert value["http_version"] == "2"
                    assert value["method"] == "PUT"
                finally:
                    peer.release.set()
                    await await_owned_task(running)
                assert control.phase == Phase.LOCKED and not runtime.proxy._routes
                before = len(peer.requests)
                assert (
                    before == 5 and sum(item["path"] == STREAM_PATH for item in peer.requests) == 1
                )
                for entry in ("proxy", "gateway"):
                    denied = await execute(entry, "get", stale=True)
                    if entry == "proxy":
                        assert denied["curl_exit_code"] == 56 and denied["http_connect"] in (
                            403,
                            407,
                        )
                    else:
                        assert denied["curl_exit_code"] == 0 and denied["http_status"] in (401, 403)
                    assert len(peer.requests) == before
                for received in peer.requests:
                    assert received["signature_valid"] and received["tls_version"]
                    assert (
                        not received["gateway_auth_forwarded"]
                        and not received["proxy_auth_forwarded"]
                    )
                events = await control.audit.recent(
                    control.identity.owner_id, control.identity.generation, limit=200
                )
                report["sigv4_audit"] = events
                terminal = [
                    event
                    for event in events
                    if event["scope"] == "forced-proxy"
                    and event["result"] in ("success", "unknown")
                ]
                unknown = [event for event in terminal if event["result"] == "unknown"]
                assert len(terminal) == 5 and len(unknown) == 1
                assert unknown[0]["method"] == "PUT"
                assert unknown[0]["path_digest"] == hashlib.sha256(b"/bucket/stream").hexdigest()
                report["sigv4_revocation"] = {
                    "phase": control.phase.value,
                    "epoch": control.epoch,
                    "upstream_request_count": len(peer.requests),
                    "unknown_terminal_count": len(unknown),
                    "unknown_operation_id": unknown[0]["operation_id"],
                    "unknown_reason": unknown[0]["reason"],
                    "replays": 0,
                }
                await runtime.aclose()
                assert (
                    control.phase == Phase.CLOSED
                    and control.stop_result.status == "confirmed-deleted"
                )
                await peer.controls.aclose()
                resources(runtime)
                saved = json.loads((runtime.data_root / "state.json").read_text())
                snapshot = saved["sandbox_state"]["snapshot"]
                snapshot_path = runtime.data_root / "snapshots" / (snapshot["id"] + ".tar")
                snapshot_bytes = 0
                edit_retained = False
                with tarfile.open(snapshot_path) as archive:
                    for member in archive:
                        if not member.isfile():
                            continue
                        snapshot_bytes += member.size
                        assert snapshot_bytes <= 16 * 1024 * 1024, "fixture snapshot exceeds 16 MiB"
                        with archive.extractfile(member) as stream:
                            payload = stream.read(member.size + 1)
                        assert len(payload) == member.size
                        for name, secret in secrets.items():
                            assert secret not in payload, (member.name, name)
                        if Path(member.name).name == origin_file.name:
                            assert payload == b"workspace-edited\n"
                            edit_retained = True
                assert edit_retained
                retained = [path for path in runtime.data_root.rglob("*") if path.is_file()]
                audit = list((base / "gateway-upstream").glob("audit.sqlite*"))
                assert audit
                for path in retained + audit:
                    payload = path.read_bytes()
                    for name, secret in secrets.items():
                        assert secret not in payload, (path.name, name)
                for name, secret in secrets.items():
                    assert secret not in source.encode(), ("guest source", name)
                    assert secret not in json.dumps(report).encode(), ("report", name)
                report["sigv4_snapshot"] = {
                    "id": snapshot["id"],
                    "sha256": hashlib.sha256(snapshot_path.read_bytes()).hexdigest(),
                    "member_bytes_scanned": snapshot_bytes,
                    "workspace_edit_retained": edit_retained,
                    "secret_components_scanned": list(secrets),
                    "all_secret_components_absent": True,
                }
                assert origin_file.read_text() == "host-original\n"
                report["sigv4_host_export"] = {
                    "performed": False,
                    "synthetic_origin_unchanged": True,
                    "separate_from_snapshot": True,
                }
                report["sigv4_retained_state"] = {
                    "runtime_files_scanned": [
                        str(path.relative_to(runtime.data_root)) for path in retained
                    ],
                    "audit_files_scanned": [path.name for path in audit],
                    "secret_components_scanned": list(secrets),
                    "all_secret_components_absent": True,
                }
                assert not proxy_directory.exists()
                removed = {"containers": [], "volumes": []}
                for kind, store, identifiers in (
                    ("containers", client.containers, [container_id]),
                    ("volumes", client.volumes, report["sigv4_volume_ids"]),
                ):
                    for identifier in identifiers:
                        try:
                            store.get(identifier)
                        except docker.errors.NotFound:
                            removed[kind].append(identifier)
                            continue
                        raise AssertionError("owned SigV4 resource survived close: " + identifier)
                report["sigv4_cleanup"] = {
                    "removed_owned_resources": removed,
                    "proxy_ca_directory": str(proxy_directory),
                    "proxy_ca_directory_removed": True,
                }
            finally:
                peer.release.set()
        assert all(report["gateway_listener_cleanup"].values())
        report["checks"].extend(
            [
                "real guest curl GET/PUT with the configured UID through HTTPS proxy and gateway pass independent S3 HMAC verification with actual binary payload, duplicate query keys and encoded object path",
                "SigV4 access/secret/session components stay host-held; guest uses runtime proxy/gateway credentials and CA; separate verified TLS origin receives neither proxy nor gateway authorization",
                "adjacent bucket path, DELETE, unexpected query, caller auth and presign query are refused through both entries without an upstream effect",
                "PUT first response bytes precede owner lock; both transports close, exactly one PUT terminal is unknown, and both old entry tokens are refused without replay",
                "decompressed snapshot, retained state, audit and report exclude each credential component and held private key; snapshot retains the guest edit while host export remains separate and unperformed",
                "exact allocated container and volumes, runtime CA directory, owned listeners, Gate and Vault are cleaned up",
            ]
        )
    finally:
        persist()

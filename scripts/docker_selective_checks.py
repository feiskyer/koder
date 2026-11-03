"""Real Docker selective CONNECT, forced inspection and retained-state acceptance."""

from __future__ import annotations

import asyncio
import hashlib
import importlib.metadata
import json
import re
import ssl
import subprocess
import sys
import tarfile
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

from docker_egress_acceptance import make_tls

CLIENT = r"""
import base64
import json
import os
import socket
import ssl
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

kind, port = sys.argv[1], int(sys.argv[2])
if kind == "sni":
    proxy = urlsplit(os.environ["HTTPS_PROXY"])
    context = ssl.create_default_context(cafile=os.environ["SSL_CERT_FILE"])
    auth = base64.b64encode((unquote(proxy.username) + ":" + unquote(proxy.password)).encode()).decode()
    target = "api.test:" + str(port)
    with socket.create_connection((proxy.hostname, proxy.port), timeout=4) as raw:
        with context.wrap_socket(raw, server_hostname=proxy.hostname) as transport:
            transport.sendall(("CONNECT " + target + " HTTP/1.1\r\nHost: " + target +
                               "\r\nProxy-Authorization: Basic " + auth + "\r\n\r\n").encode())
            response = b""
            while not response.endswith(b"\r\n\r\n"):
                byte = transport.recv(1)
                assert byte, "proxy closed before CONNECT response"
                response += byte
                assert len(response) < 4096
            assert response.startswith(b"HTTP/1.1 200"), response
            inner = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
            inner.set_alpn_protocols(["http/1.1"])
            outgoing = ssl.MemoryBIO()
            connection = inner.wrap_bio(ssl.MemoryBIO(), outgoing, server_hostname="host.test")
            try:
                connection.do_handshake()
            except ssl.SSLWantReadError:
                pass
            transport.sendall(outgoing.read())
            closed = transport.recv(1) == b""
    print(json.dumps({"client": "Python ssl ClientHello over authenticated HTTPS proxy",
                      "uid": os.getuid(), "sni_mismatch_closed": closed}))
else:
    host = "host.test" if kind in ("http", "http-denied") else "api.test"
    path = {"opaque": "/opaque?q=1", "http": "/allowed", "http-denied": "/denied?q=1",
            "credential": "/auth", "stream": "/stream"}[kind]
    trust = "upstream.pem" if kind in ("opaque", "stream") else os.environ["SSL_CERT_FILE"]
    argv = ["curl", "--http1.1", "--cacert", trust, "--silent", "--show-error",
            "--max-time", "8", "--write-out", "\n%{http_code}"]
    if kind == "http-denied":
        argv += ["--request", "POST"]
    if kind == "stream":
        argv += ["--no-buffer", "--output", "selective-stream-body.bin"]
    argv += ["https://" + host + ":" + str(port) + path]
    result = subprocess.run(argv, text=True, capture_output=True, timeout=10)
    body, _, status = result.stdout.rpartition("\n")
    if kind == "stream":
        body = Path("selective-stream-body.bin").read_text()
    print(json.dumps({"client": "curl", "uid": os.getuid(), "curl_exit_code": result.returncode,
                      "http_status": int(status) if status.isdigit() else 0, "response": body,
                      "stderr": result.stderr, "inner_ca": trust,
                      "outer_ca": ".curlrc proxy-cacert", "argv": argv,
                      "version": subprocess.check_output(["curl", "--version"], text=True).splitlines()[0]}))
"""


@asynccontextmanager
async def selective_upstream(base, report):
    from aiohttp import web

    from koder_agent.auth.vault import CredentialRecord, SecretRef, SecretStore, UnlockSource
    from koder_agent.harness.sandbox.control import SandboxControlRuntime
    from koder_agent.harness.sandbox.egress import EgressGate

    directory = base / "selective-upstream"
    directory.mkdir()
    certificate, tls = make_tls(directory)
    tls.set_alpn_protocols(["http/1.1"])
    (base / "project/upstream.pem").write_bytes(certificate.read_bytes())
    peer = SimpleNamespace(
        secret="synthetic-selective-host-auth-" + report["run_id"],
        requests=[],
        resolutions=[],
        ready=asyncio.Event(),
        release=asyncio.Event(),
        runtime=None,
    )

    async def handle(request):
        authenticated = request.headers.get("Authorization") == "Bearer " + peer.secret
        connection = request.transport.get_extra_info("ssl_object")
        peer.requests.append(
            {
                "host": request.host,
                "method": request.method,
                "path": request.path_qs,
                "authenticated": authenticated,
                "proxy_auth_forwarded": "Proxy-Authorization" in request.headers,
                "tls_version": connection.version(),
            }
        )
        if request.path == "/stream":
            response = web.StreamResponse(headers={"Content-Length": "100"})
            await response.prepare(request)
            await response.write(b"first")
            peer.ready.set()
            await peer.release.wait()
            return response
        response = web.Response(
            text="selective-accepted",
            status=403 if request.path == "/auth" and not authenticated else 200,
        )
        response.force_close()
        return response

    app = web.Application()
    app.router.add_route("*", "/{tail:.*}", handle)
    runner = web.AppRunner(app)
    vault = SecretStore(directory / "vault.enc")
    controls = SandboxControlRuntime(audit_path=directory / "audit.sqlite", vault=vault)
    peer.controls = controls
    try:
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", 0, ssl_context=tls).start()
        peer.port = runner.addresses[0][1]
        await vault.unlock(UnlockSource.passphrase(b"synthetic-owned-selective-vault"))
        await vault.put(CredentialRecord(SecretRef("fixture/selective"), peer.secret))

        async def resolve(host, port):
            assert host in ("api.test", "host.test") and port == peer.port
            peer.resolutions.append({"host": host, "port": port, "addresses": ["127.0.0.1"]})
            return ("127.0.0.1",)

        controls._egress = EgressGate(
            vault, ssl_context=ssl.create_default_context(cafile=certificate), resolver=resolve
        )
        yield peer
    finally:
        peer.release.set()
        try:
            if peer.runtime is not None:
                await peer.runtime.aclose()
        finally:
            try:
                await controls.aclose()
            finally:
                await runner.cleanup()
                report["selective_upstream_requests"] = peer.requests
                report["selective_resolutions"] = peer.resolutions
                report["selective_listener_cleanup"] = {
                    "upstream_closed": not runner.sites,
                    "gate_closed": controls._egress is None or controls._egress._closed,
                    "vault_locked": not vault.is_unlocked,
                }


async def verify_selective(*, base, workspace, report, client, run_as=None, evidence_output=None):
    import docker
    from cryptography.hazmat.primitives import serialization

    from koder_agent.harness.sandbox.control import Phase

    def persist():
        if evidence_output is not None:
            evidence_output.write_text(json.dumps(report, indent=2) + "\n")

    def resources(runtime):
        if runtime is None or runtime.control is None:
            return
        generation = runtime.control.identity.generation
        path = runtime.data_root / "allocations" / (generation + ".json")
        if path.is_file():
            allocation = json.loads(path.read_text())
            report.setdefault("selective_allocations", {})[generation] = allocation
            identifier = allocation.get("resource_ids", {}).get("container_id")
            if identifier and identifier not in report["containers"]:
                report["containers"].append(identifier)
        persist()

    async def retained(runtime, secrets, container_id, volumes, proxy_directory):
        await runtime.aclose()
        assert runtime.control.phase == Phase.CLOSED
        assert runtime.control.stop_result.status == "confirmed-deleted"
        snapshot = json.loads((runtime.data_root / "state.json").read_text())["sandbox_state"][
            "snapshot"
        ]
        total = 0
        with tarfile.open(runtime.data_root / "snapshots" / (snapshot["id"] + ".tar")) as archive:
            for member in archive:
                if member.isfile():
                    total += member.size
                    assert total <= 16 * 1024 * 1024, "fixture snapshot exceeds 16 MiB"
                    with archive.extractfile(member) as stream:
                        payload = stream.read(member.size + 1)
                    assert len(payload) == member.size
                    assert all(secret not in payload for secret in secrets), member.name
        files = [path for path in runtime.data_root.rglob("*") if path.is_file()]
        files += list((base / "selective-upstream").glob("audit.sqlite*"))
        assert all(secret not in path.read_bytes() for path in files for secret in secrets)
        assert all(secret not in json.dumps(report).encode() for secret in secrets)
        for store, identifiers in ((client.containers, [container_id]), (client.volumes, volumes)):
            for identifier in identifiers:
                try:
                    store.get(identifier)
                except docker.errors.NotFound:
                    continue
                raise AssertionError("owned selective resource survived close: " + identifier)
        report.setdefault("selective_retained_state", []).append(
            {
                "generation": runtime.control.identity.generation,
                "snapshot": snapshot["id"],
                "snapshot_member_bytes_scanned": total,
                "files_scanned": len(files),
                "credentials_and_private_keys_absent": True,
                "container_id_removed": container_id,
                "volume_ids_removed": volumes,
                "proxy_ca_directory": str(proxy_directory),
            }
        )
        persist()

    repository = Path(__file__).resolve().parents[1]
    sources = [
        "scripts/docker_selective_checks.py",
        "scripts/docker_workspace_acceptance.py",
        *[
            "koder_agent/harness/sandbox/" + name + ".py"
            for name in ("tls_hello", "proxy", "egress", "control", "sdk_binding", "docker_control")
        ],
    ]
    report["selective_runtime"] = {
        "python": sys.version,
        "executable": sys.executable,
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("openai-agents", "docker", "aiohttp", "idna", "cryptography")
        },
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repository, text=True
        ).strip(),
        "source_sha256": {
            name: hashlib.sha256((repository / name).read_bytes()).hexdigest() for name in sources
        },
        "docker_version": client.version()["Version"],
        "daemon_id": client.info()["ID"],
        "configured_run_as": run_as,
        "scope": "selective HTTP/1.1 CONNECT with independent upstream TLS; host-level observation only, no domain-fronting protection or inspected HTTP/2 claim",
    }
    (base / "project/selective_client.py").write_text(CLIENT)
    held_secrets = []
    try:
        async with selective_upstream(base, report) as peer:
            for profile in ("http", "credential"):
                plain = {
                    "id": "opaque",
                    "host": "api.test",
                    "port": peer.port,
                    "allowedNetworks": ["127.0.0.1/32"],
                    "requestTimeoutSeconds": 15,
                }
                network = {
                    "mode": "restricted",
                    "transport": "proxy",
                    "tlsInspection": "selective",
                    "allowedHosts": ["api.test", "host.test"],
                    "rules": [
                        plain,
                        {
                            **plain,
                            "id": "http",
                            "host": "host.test",
                            "methods": ["GET"],
                            "pathPrefixes": ["/allowed"],
                            "queryKeys": [],
                        },
                    ],
                }
                bindings = (
                    [
                        {
                            "id": "selective-auth",
                            "kind": "host_auth",
                            "source": {"secretRef": "vault://fixture/selective"},
                            "allowedHosts": ["api.test"],
                            "phases": ["run"],
                        }
                    ]
                    if profile == "credential"
                    else []
                )
                try:
                    runtime = await workspace(
                        "selective-" + profile,
                        version=1,
                        network=network,
                        memory=False,
                        skills={"inherit": False},
                        limits={"workspaceTtlSeconds": 180},
                        **({"runAs": run_as} if run_as else {}),
                        control_runtime=peer.controls,
                        credentials={"bindings": bindings},
                        on_created=lambda current: setattr(peer, "runtime", current),
                    )
                finally:
                    resources(peer.runtime)
                control = runtime.control
                assert control.phase == Phase.RUN and control.plan.network_path == "ForcedProxy"
                environment = await runtime.workload_environment()
                endpoint = urlsplit(environment["HTTPS_PROXY"])
                assert endpoint.scheme == "https"
                container_id = (await runtime.workspace.start()).state.container_id
                container = client.containers.get(container_id)
                assert container.labels.get("koder.workspace-acceptance") == report["run_id"]
                volumes = list(runtime.backend_control.volume_mounts)
                proxy_directory = runtime.proxy._directory
                secrets = [
                    peer.secret.encode(),
                    runtime.phase_access.password.encode(),
                    runtime.phase_access.proxy_authorization.encode(),
                    environment["HTTPS_PROXY"].encode(),
                    runtime.proxy._ca.key.private_bytes(
                        serialization.Encoding.PEM,
                        serialization.PrivateFormat.PKCS8,
                        serialization.NoEncryption(),
                    ),
                ]

                async def execute(kind):
                    argv = ["python3", "selective_client.py", kind, str(peer.port)]
                    result = await runtime.execute_owned_argv(argv, timeout=12)
                    assert result.exit_code == 0, result.stderr.decode()
                    value = json.loads(result.stdout)
                    report.setdefault("selective_commands", []).append(
                        {"profile": profile, "argv": argv, **value}
                    )
                    persist()
                    assert value["uid"] == (1000 if run_as else 0)
                    return value

                before = len(peer.requests)
                for kind in ("opaque", "http") if profile == "http" else ("credential",):
                    result = await execute(kind)
                    assert result["curl_exit_code"] == 0 and result["http_status"] == 200
                    assert result["response"] == "selective-accepted"
                assert len(peer.requests) == before + (2 if profile == "http" else 1)
                assert all(
                    not item["proxy_auth_forwarded"] and item["tls_version"]
                    for item in peer.requests
                )
                if profile == "credential":
                    assert peer.requests[-1]["authenticated"]
                else:
                    assert not any(item["authenticated"] for item in peer.requests)
                    denied = await execute("http-denied")
                    assert denied["curl_exit_code"] == 0 and denied["http_status"] == 403
                    resolutions = len(peer.resolutions)
                    assert (await execute("sni"))["sni_mismatch_closed"]
                    assert len(peer.resolutions) == resolutions and len(peer.requests) == before + 2

                    async def drops():
                        result = await asyncio.to_thread(
                            container.exec_run,
                            ["/usr/sbin/iptables", "-w", "2", "-nvx", "-L", "OUTPUT"],
                            privileged=True,
                            user="0",
                            environment={},
                        )
                        assert result.exit_code == 0
                        output = result.output.decode()
                        return int(re.search(r"policy DROP (\d+) packets", output)[1]) + sum(
                            int(line.split()[0])
                            for line in output.splitlines()
                            if len(line.split()) > 2 and line.split()[2] == "DROP"
                        )

                    for label, host, port in (
                        ("direct_upstream", endpoint.hostname, peer.port),
                        ("other_ip", "192.0.2.1", endpoint.port),
                    ):
                        previous = await drops()
                        argv = [
                            "curl",
                            "--noproxy",
                            "*",
                            "--silent",
                            "--cacert",
                            "upstream.pem",
                            "--max-time",
                            "1",
                            "--resolve",
                            f"api.test:{port}:{host}",
                            f"https://api.test:{port}/direct",
                        ]
                        result = await runtime.execute_owned_argv(argv, timeout=5)
                        current = await drops()
                        report.setdefault("selective_firewall", []).append(
                            {
                                "target": label,
                                "argv": argv,
                                "exit_code": result.exit_code,
                                "drop_before": previous,
                                "drop_after": current,
                            }
                        )
                        assert result.exit_code != 0 and current > previous
                        assert len(peer.requests) == before + 2

                    # This observer bypasses command admission only. It continues
                    # through the real proxy after owner lock, exposing transport closure.
                    stream = asyncio.create_task(
                        asyncio.to_thread(
                            container.exec_run,
                            [
                                "python3",
                                "/workspace/repo/selective_client.py",
                                "stream",
                                str(peer.port),
                            ],
                            user=run_as or "0",
                            environment=environment,
                            workdir="/workspace/repo",
                        )
                    )
                    try:
                        async with asyncio.timeout(5):
                            await peer.ready.wait()
                            while True:
                                observed = await asyncio.to_thread(
                                    container.exec_run,
                                    [
                                        "python3",
                                        "-c",
                                        "from pathlib import Path; p=Path('/workspace/repo/selective-stream-body.bin'); print(p.read_text() if p.exists() else '')",
                                    ],
                                    user=run_as or "0",
                                    environment={},
                                )
                                if observed.exit_code == 0 and observed.output.strip() == b"first":
                                    break
                                await asyncio.sleep(0.05)
                        await control.lock_network("selective_acceptance_revoke")
                        async with asyncio.timeout(5):
                            stopped = await asyncio.shield(stream)
                        assert stopped.exit_code == 0, stopped.output
                        value = json.loads(stopped.output)
                        assert (
                            value["curl_exit_code"] not in (0, 28) and value["response"] == "first"
                        )
                        assert control.phase == Phase.LOCKED
                        report["selective_revocation"] = {
                            "observer": "raw Docker SDK exec with captured RUN environment; only command admission bypassed",
                            "phase": control.phase.value,
                            "epoch": control.epoch,
                            "result": value,
                            "upstream_request_count": len(peer.requests),
                            "retries": 0,
                        }
                        assert len(peer.requests) == before + 3
                    finally:
                        peer.release.set()
                        await stream

                secrets += [path.read_bytes() for path in proxy_directory.glob("key-*.pem")]
                held_secrets.extend(secrets)
                # Let completed clients settle their terminal audit records.
                # Runtime close still needs its live proxy to seal the workspace.
                async with asyncio.timeout(5):
                    await asyncio.gather(
                        *(entry.task for entry in runtime.proxy._connections.values())
                    )
                events = await control.audit.recent(
                    control.identity.owner_id, control.identity.generation, limit=100
                )
                report.setdefault("selective_audit", {})[profile] = events
                tunnels = [event for event in events if event["scope"] == "host-tunnel"]
                if profile == "http":
                    completed = [
                        event
                        for event in tunnels
                        if event["result"] == "success" or event["reason"] == "client_closed_early"
                    ]
                    assert len(completed) == 1
                    assert completed[0]["request_bytes"] > 0 and completed[0]["response_bytes"] > 0
                    # Curl proves the HTTP response. An opaque proxy cannot know
                    # that a client-first EOF followed a complete HTTP exchange.
                    report["selective_opaque_terminal"] = {
                        key: completed[0][key]
                        for key in (
                            "result",
                            "reason",
                            "request_bytes",
                            "response_bytes",
                            "peer_ip",
                        )
                    }
                    assert any(event["reason"] == "sni_mismatch" for event in tunnels)
                    assert any(event["result"] == "unknown" for event in tunnels)
                    assert all(
                        event["path_digest"] is None and event["credential_id"] is None
                        for event in tunnels
                    )
                    assert all(
                        event["host"] == "api.test"
                        for event in tunnels
                        if event["result"] != "denied"
                    )
                else:
                    assert not tunnels
                await retained(runtime, secrets, container_id, volumes, proxy_directory)
            report["checks"].extend(
                [
                    "real curl verifies independent upstream TLS through opaque CONNECT and separately verifies proxy-issued TLS for HTTP/credential restricted hosts",
                    "SNI mismatch closes before upstream resolution; restricted HTTP denial has no upstream effect; host-held credential is injected only on inspected request",
                    "existing ForcedProxy kernel DROP counters increase for direct upstream and other-IP bypass attempts",
                    "active raw-Docker-observed curl receives first bytes then transport closure on owner lock, with no timeout or replay",
                    "retained snapshots, state and audit exclude proxy credentials, host secret and private CA keys; exact owned containers, volumes and CA directories removed",
                ]
            )
        # Both workspaces share the host service. Its listener/CA remain alive
        # until selective_upstream closes controls after the final workspace.
        for item in report["selective_retained_state"]:
            assert not Path(item["proxy_ca_directory"]).exists()
            item["proxy_ca_directory_removed"] = True
        for path in (base / "selective-upstream").glob("audit.sqlite*"):
            assert all(secret not in path.read_bytes() for secret in held_secrets)
        assert all(secret not in json.dumps(report).encode() for secret in held_secrets)
    finally:
        persist()

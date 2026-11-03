"""Real Docker gateway clients, ForcedProxy denial, revocation and retained-state proof."""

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
from contextlib import asynccontextmanager, nullcontext
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

from docker_egress_acceptance import make_tls

CLIENT = """\
import json
import os
import subprocess
import sys

routes = json.loads(os.environ["KODER_GATEWAY_ROUTES"])
assert set(routes) == {"api"}
route = routes["api"]
kind = sys.argv[1]
method = "POST" if kind == "post" else "PUT" if kind == "method" else "GET"
path = sys.argv[2] if len(sys.argv) > 2 else "outside" if kind == "path" else "allowed/items"
query = "unexpected=1" if kind == "query" else "case=" + kind
body = '{"message":"gateway-post-body"}' if kind == "post" else ""
assert all(value not in route["base_url"] for value in route["headers"].values())
config = ["url = " + json.dumps(route["base_url"] + path + "?" + query),
          "cacert = " + json.dumps(os.environ["SSL_CERT_FILE"]),
          'noproxy = "*"', "silent", "show-error", "max-time = 5",
          "request = " + json.dumps(method), 'write-out = "\\\\n%{http_code}|%{http_version}"']
config += ["header = " + json.dumps(key + ": " + value)
           for key, value in route["headers"].items()]
if body:
    config += ['header = "Content-Type: application/json"',
               "data = " + json.dumps(body)]
result = subprocess.run(["curl", "--config", "-"], input="\\n".join(config) + "\\n",
                        text=True, capture_output=True, timeout=8)
payload, _, trailer = result.stdout.rpartition("\\n")
status, _, version = trailer.partition("|")
print(json.dumps({"client": "curl", "uid": os.getuid(), "method": method,
                  "path": "/" + path + "?" + query, "body": body,
                  "http_status": int(status) if status.isdigit() else 0, "http_version": version,
                  "curl_exit_code": result.returncode, "response": payload,
                  "stderr": result.stderr,
                  "authentication_input": "stdin config from KODER_GATEWAY_ROUTES",
                  "proxy_bypassed": True, "ca_from": "SSL_CERT_FILE"}))
"""


@asynccontextmanager
async def gateway_upstream(base, report, *, handler_factory=None, http_host=None):
    from aiohttp import web

    from koder_agent.auth.vault import CredentialRecord, SecretRef, SecretStore, UnlockSource
    from koder_agent.harness.sandbox.control import SandboxControlRuntime
    from koder_agent.harness.sandbox.egress import EgressGate

    directory = base / "gateway-upstream"
    directory.mkdir()
    certificate, tls = make_tls(directory)
    peer = SimpleNamespace(
        secret="synthetic-gateway-host-auth-" + report["run_id"],
        requests=[],
        runtime=None,
    )

    async def handle(request):
        body = await request.read()
        authenticated = request.headers.get("Authorization") == "Bearer " + peer.secret
        connection = request.transport.get_extra_info("ssl_object")
        peer.requests.append(
            {
                "method": request.method,
                "path": request.path_qs,
                "body": body.decode(),
                "authenticated": authenticated,
                "gateway_auth_forwarded": "X-Koder-Gateway-Authorization" in request.headers,
                "proxy_auth_forwarded": "Proxy-Authorization" in request.headers,
                "tls_version": connection.version() if connection is not None else None,
                "phase": peer.runtime.control.phase.value,
                "epoch": peer.runtime.control.epoch,
            }
        )
        return web.Response(text="gateway-accepted", status=200 if authenticated else 403)

    app = web.Application()
    app.router.add_route(
        "*", "/{tail:.*}", handle if handler_factory is None else handler_factory(peer, handle)
    )
    runner = web.AppRunner(app)
    vault = SecretStore(directory / "vault.enc")
    controls = SandboxControlRuntime(audit_path=directory / "audit.sqlite", vault=vault)
    peer.controls = controls
    try:
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", 0, ssl_context=tls).start()
        peer.port = runner.addresses[0][1]
        await web.TCPSite(runner, "127.0.0.1", 0, ssl_context=tls).start()
        peer.other_port = next(port for _, port in runner.addresses if port != peer.port)
        if http_host is not None:
            before = {port for _, port in runner.addresses}
            await web.TCPSite(runner, "127.0.0.1", 0).start()
            peer.http_port = next(port for _, port in runner.addresses if port not in before)
        await vault.unlock(UnlockSource.passphrase(b"synthetic-owned-gateway-vault"))
        await vault.put(CredentialRecord(SecretRef("fixture/gateway"), peer.secret))

        async def resolve(host, port):
            assert (host, port) == ("api.test", peer.port) or (
                http_host is not None and (host, port) == (http_host, peer.http_port)
            )
            return ("127.0.0.1",)

        controls._egress = EgressGate(
            vault,
            ssl_context=ssl.create_default_context(cafile=certificate),
            websocket_ssl_context=ssl.create_default_context(cafile=certificate),
            resolver=resolve,
        )
        yield peer
    finally:
        try:
            if peer.runtime is not None:
                await peer.runtime.aclose()
        finally:
            try:
                await controls.aclose()
            finally:
                await runner.cleanup()
                report["gateway_upstream_requests"] = peer.requests
                report["gateway_listener_cleanup"] = {
                    "upstream_closed": not runner.sites,
                    "gate_closed": controls._egress is None or controls._egress._closed,
                    "vault_locked": not vault.is_unlocked,
                }


async def verify_gateway(
    *,
    base,
    workspace,
    report,
    client,
    run_as=None,
    evidence_output=None,
    upstream_factory=gateway_upstream,
    revocation_probe=None,
    stale_validator=None,
    client_exit_field="curl_exit_code",
    expected_response="gateway-accepted",
    rule_methods=("GET", "POST"),
    firewall_origin=None,
):
    import docker
    from cryptography.hazmat.primitives import serialization

    from koder_agent.harness.sandbox.control import Phase

    def persist():
        if evidence_output is not None:
            evidence_output.write_text(json.dumps(report, indent=2) + "\n")

    def resources(runtime):
        if runtime is None or runtime.control is None:
            return
        path = runtime.data_root / "allocations" / (runtime.control.identity.generation + ".json")
        if path.is_file():
            allocation = json.loads(path.read_text())
            report["gateway_allocation"] = allocation
            identifier = allocation.get("resource_ids", {}).get("container_id")
            if identifier and identifier not in report["containers"]:
                report["containers"].append(identifier)
        report["gateway_volume_ids"] = list(runtime.backend_control.volume_mounts)
        persist()

    repository = Path(__file__).resolve().parents[1]
    sources = [
        "scripts/docker_gateway_checks.py",
        "scripts/docker_workspace_acceptance.py",
        *[
            "koder_agent/harness/sandbox/" + name + ".py"
            for name in ("gateway", "proxy", "egress", "control", "sdk_binding", "docker_control")
        ],
    ]
    report["gateway_runtime"] = {
        "python": sys.version,
        "executable": sys.executable,
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repository, text=True
        ).strip(),
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("openai-agents", "docker", "aiohttp")
        },
        "source_sha256": {
            name: hashlib.sha256((repository / name).read_bytes()).hexdigest() for name in sources
        },
        "docker_version": client.version()["Version"],
        "daemon_id": client.info()["ID"],
        "configured_run_as": run_as,
        "scope": "RUN gateway GET/POST and exact owner admission revoke; no SETUP/RUN rotation",
    }
    (base / "project/gateway_client.py").write_text(CLIENT)
    try:
        async with upstream_factory(base, report) as peer:
            network = {
                "mode": "restricted",
                "transport": "proxy",
                "gatewayRules": ["api"],
                "allowedHosts": ["api.test"],
                "rules": [
                    {
                        "id": "api",
                        "host": "api.test",
                        "port": peer.port,
                        "methods": list(rule_methods),
                        "pathPrefixes": ["/allowed"],
                        "queryKeys": ["case"],
                        "allowedNetworks": ["127.0.0.1/32"],
                        "requestTimeoutSeconds": 5,
                    }
                ],
            }
            report["gateway_network"] = network
            try:
                runtime = await workspace(
                    "gateway",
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
                                "id": "gateway-auth",
                                "kind": "host_auth",
                                "source": {"secretRef": "vault://fixture/gateway"},
                                "allowedHosts": ["api.test"],
                                "phases": ["run"],
                            }
                        ]
                    },
                )
            finally:
                resources(peer.runtime)
            control = runtime.control
            assert control.phase == Phase.RUN and control.plan.network_path == "ForcedProxy"
            environment = await runtime.workload_environment()
            route = json.loads(environment["KODER_GATEWAY_ROUTES"])["api"]
            endpoint = urlsplit(route["base_url"])
            assert endpoint.scheme == "https" and endpoint.username is None
            secrets = [
                peer.secret.encode(),
                runtime.phase_access.password.encode(),
                *(value.encode() for value in route["headers"].values()),
                runtime.proxy._ca.key.private_bytes(
                    serialization.Encoding.PEM,
                    serialization.PrivateFormat.PKCS8,
                    serialization.NoEncryption(),
                ),
                *(path.read_bytes() for path in runtime.proxy._directory.glob("key-*.pem")),
            ]
            proxy_directory = runtime.proxy._directory
            container_id = (await runtime.workspace.start()).state.container_id
            container = client.containers.get(container_id)
            assert container.labels.get("koder.workspace-acceptance") == report["run_id"]
            report["gateway_admission"] = asdict(runtime.phase_access.admission)

            async def execute(kind):
                argv = ["python3", "gateway_client.py", kind]
                result = await runtime.execute_owned_argv(argv, timeout=10)
                assert result.exit_code == 0, (result.exit_code, result.stderr.decode())
                value = json.loads(result.stdout)
                report.setdefault("gateway_commands", []).append({"argv": argv, **value})
                persist()
                assert value[client_exit_field] == 0 and value["uid"] == (1000 if run_as else 0)
                return value

            for kind in ("get", "post"):
                result = await execute(kind)
                assert result["http_status"] == 200 and result["response"] == expected_response
            assert len(peer.requests) == 2
            for received, kind in zip(peer.requests, ("get", "post"), strict=True):
                assert received["method"] == ("GET" if kind == "get" else "POST")
                assert received["path"] == "/allowed/items?case=" + kind
                assert received["body"] == (
                    "" if kind == "get" else '{"message":"gateway-post-body"}'
                )
                assert received["authenticated"] and received["tls_version"]
                assert (
                    not received["gateway_auth_forwarded"] and not received["proxy_auth_forwarded"]
                )
            for kind in ("method", "path", "query"):
                assert (await execute(kind))["http_status"] == 403
                assert len(peer.requests) == 2

            async def drops():
                result = await asyncio.to_thread(
                    container.exec_run,
                    ["/usr/sbin/iptables", "-w", "2", "-nvx", "-L", "OUTPUT"],
                    privileged=True,
                    user="0",
                    environment={},
                )
                assert result.exit_code == 0, result.output
                output = result.output.decode()
                policy = int(re.search(r"policy DROP (\d+) packets", output)[1])
                return policy + sum(
                    int(line.split()[0])
                    for line in output.splitlines()
                    if len(line.split()) > 2 and line.split()[2] == "DROP"
                )

            scheme, origin_host, origin_port = (
                firewall_origin(peer) if firewall_origin else ("https", "api.test", peer.port)
            )
            for label, host, port, target_scheme, target_name in (
                ("direct_upstream", endpoint.hostname, origin_port, scheme, origin_host),
                ("other_listening_port", endpoint.hostname, peer.other_port, "https", "api.test"),
                ("other_ip", "192.0.2.1", endpoint.port, "https", "api.test"),
            ):
                before = await drops()
                result = await runtime.execute_owned_argv(
                    [
                        "curl",
                        "--noproxy",
                        "*",
                        "--silent",
                        "--insecure",
                        "--max-time",
                        "1",
                        "--resolve",
                        f"{target_name}:{port}:{host}",
                        f"{target_scheme}://{target_name}:{port}/direct",
                    ],
                    timeout=5,
                )
                after = await drops()
                report.setdefault("gateway_firewall", []).append(
                    {
                        "target": label,
                        "host": host,
                        "port": port,
                        "scheme": target_scheme,
                        "target_name": target_name,
                        "exit_code": result.exit_code,
                        "drop_before": before,
                        "drop_after": after,
                    }
                )
                persist()
                assert result.exit_code != 0 and after > before
                assert len(peer.requests) == 2

            async with (
                revocation_probe(runtime, peer, container, environment)
                if revocation_probe is not None
                else nullcontext()
            ):
                await control.lock_network("gateway_acceptance_revoke")
            assert control.phase == Phase.LOCKED and not runtime.proxy._routes
            request_count_before_stale = len(peer.requests)
            # Test observer bypasses the locked runtime, not the production gateway.
            # The old environment is supplied through Docker env, never process argv.
            stale = await asyncio.to_thread(
                container.exec_run,
                ["python3", "/workspace/repo/gateway_client.py", "stale"],
                user=run_as or "0",
                environment=environment,
                demux=True,
            )
            stale_stdout, stale_stderr = (part or b"" for part in stale.output)
            safe_stderr = stale_stderr
            for secret in secrets:
                safe_stderr = safe_stderr.replace(secret, b"[redacted credential]")
            report["gateway_stale_output"] = {
                "exit_code": stale.exit_code,
                "stdout_bytes": len(stale_stdout),
                "stdout_sha256": hashlib.sha256(stale_stdout).hexdigest(),
                "stderr_bytes": len(stale_stderr),
                "stderr_sha256": hashlib.sha256(stale_stderr).hexdigest(),
                "stderr": safe_stderr.decode("utf-8", errors="replace"),
            }
            persist()
            assert stale.exit_code == 0, safe_stderr
            denied = json.loads(stale_stdout)
            report["gateway_revocation"] = {
                "observer": "raw Docker SDK exec with previously captured RUN environment",
                "bypasses_runtime_admission": True,
                "phase": control.phase.value,
                "epoch": control.epoch,
                "result": denied,
                "upstream_request_count": len(peer.requests),
                "retries": 0,
            }
            persist()
            if stale_validator is not None:
                stale_validator(denied)
            else:
                assert (denied["curl_exit_code"] == 0 and denied["http_status"] in (401, 403)) or (
                    denied["curl_exit_code"] == 56 and denied.get("http_connect") in (403, 407)
                )
            assert len(peer.requests) == request_count_before_stale
            events = await control.audit.recent(
                control.identity.owner_id, control.identity.generation, limit=100
            )
            report["gateway_audit"] = events
            await runtime.aclose()
            assert (
                control.phase == Phase.CLOSED and control.stop_result.status == "confirmed-deleted"
            )
            await peer.controls.aclose()
            assert not proxy_directory.exists()
            resources(runtime)
            saved = json.loads((runtime.data_root / "state.json").read_text())
            assert saved["sandbox_state"]["snapshot"]
            snapshot = saved["sandbox_state"]["snapshot"]
            snapshot_path = runtime.data_root / "snapshots" / (snapshot["id"] + ".tar")
            snapshot_bytes = 0
            with tarfile.open(snapshot_path) as archive:
                for member in archive:
                    if member.isfile():
                        snapshot_bytes += member.size
                        assert snapshot_bytes <= 16 * 1024 * 1024, "fixture snapshot exceeds 16 MiB"
                        with archive.extractfile(member) as stream:
                            payload = stream.read(member.size + 1)
                        assert len(payload) == member.size
                        assert all(secret not in payload for secret in secrets), member.name
            retained = [path for path in runtime.data_root.rglob("*") if path.is_file()]
            retained += list((base / "gateway-upstream").glob("audit.sqlite*"))
            for path in retained:
                assert all(secret not in path.read_bytes() for secret in secrets), path.name
            assert all(secret not in json.dumps(report).encode() for secret in secrets)
            assert all(secret not in CLIENT.encode() for secret in secrets)
            report["gateway_retained_state"] = {
                "files_scanned": len(retained),
                "snapshot": snapshot["id"],
                "snapshot_member_bytes_scanned": snapshot_bytes,
                "business_secret_stage_credentials_and_proxy_keys_absent": True,
                "proxy_ca_directory_removed": True,
            }
            for store, identifiers in (
                (client.containers, [container_id]),
                (client.volumes, report["gateway_volume_ids"]),
            ):
                for identifier in identifiers:
                    try:
                        store.get(identifier)
                    except docker.errors.NotFound:
                        continue
                    raise AssertionError("owned gateway resource survived close: " + identifier)
            report["checks"].extend(
                [
                    "real RUN curl reads gateway route/header/CA from runtime environment; GET/POST method, path, query and body match the TLS upstream",
                    "EgressGate injects only host-held business authentication; gateway and proxy credentials are absent upstream",
                    "method/path/query refusals and kernel DROP counters prove gateway policy plus direct upstream, other-port and other-IP denial",
                    "raw Docker test observer gets HTTP rejection for old RUN gateway access after owner lock, without another upstream effect or retry",
                    "closed state, snapshot and audit exclude held credentials and proxy private keys; owned container, volumes and proxy CA directory are removed",
                ]
            )
    finally:
        persist()


async def verify_gateway_rotation(
    *,
    base,
    workspace,
    report,
    client,
    run_as=None,
    evidence_output=None,
    upstream_factory=gateway_upstream,
    phase_probe=None,
    rule_methods=("GET",),
    maintenance_probe=None,
):
    """Observe real phase changes and reimport the same retained workspace snapshot."""
    from koder_agent.harness.sandbox.control import Phase

    repository = Path(__file__).resolve().parents[1]
    report["gateway_rotation_runtime"] = {
        "python": sys.version,
        "executable": sys.executable,
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("openai-agents", "docker", "aiohttp")
        },
        "docker_version": client.version()["Version"],
        "daemon_id": client.info()["ID"],
        "run_as": run_as,
        "source_sha256": {
            name: hashlib.sha256((repository / name).read_bytes()).hexdigest()
            for name in (
                "scripts/docker_gateway_checks.py",
                "scripts/docker_workspace_acceptance.py",
                "koder_agent/harness/sandbox/sdk_binding.py",
                "koder_agent/harness/sandbox/control.py",
                "koder_agent/harness/sandbox/maintenance.py",
                "koder_agent/harness/sandbox/gateway.py",
                "koder_agent/harness/sandbox/proxy.py",
                "koder_agent/harness/sandbox/egress.py",
            )
        },
    }

    def persist():
        if evidence_output is not None:
            evidence_output.write_text(json.dumps(report, indent=2) + "\n")

    project = base / "project"
    (project / "gateway_client.py").write_text(CLIENT)
    (project / "gateway_setup.py").write_text(
        "import json, subprocess, sys\nfrom pathlib import Path\n"
        "value = json.loads(subprocess.check_output([sys.executable, 'gateway_client.py', 'setup', 'setup/items']))\n"
        "assert value['http_status'] == 200 and value['response'] == 'gateway-accepted', value\n"
        f"assert value['uid'] == {1000 if run_as else 0}, value\n"
        "with Path('gateway-setup-count.txt').open('a') as stream: stream.write('setup\\n')\n"
    )
    access_history, owners = [], []
    report["gateway_rotation"] = {"phases": [], "old_access": [], "cross_phase": []}
    rotation = report["gateway_rotation"]

    def resources(runtime):
        if runtime.control is None or runtime.backend_control is None:
            return
        if runtime not in owners:
            owners.append(runtime)
        allocation = (
            runtime.data_root / "allocations" / (runtime.control.identity.generation + ".json")
        )
        if allocation.exists():
            record = json.loads(allocation.read_text())
            identifier = record.get("resource_ids", {}).get("container_id")
            if identifier and identifier not in report["containers"]:
                report["containers"].append(identifier)
        rotation["owners"] = [
            {
                "generation": item.control.identity.generation,
                "volumes": list(item.backend_control.volume_mounts),
            }
            for item in owners
        ]
        persist()

    async with upstream_factory(base, report) as peer:

        async def raw_request(runtime, environment, path):
            session = await runtime.workspace.start()
            container = client.containers.get(session.state.container_id)
            result = await asyncio.to_thread(
                container.exec_run,
                ["python3", "/workspace/repo/gateway_client.py", "probe", path],
                user=run_as or "0",
                environment=environment,
            )
            assert result.exit_code == 0, result.output
            value = json.loads(result.output)
            assert value["curl_exit_code"] == 0, value
            return value["http_status"]

        def observe(runtime):
            peer.runtime = runtime
            original = runtime._prepare_phase_access

            async def prepare_access():
                await original()
                environment = await runtime.workload_environment()
                admission = runtime.phase_access.admission
                phase = str(admission.phase)
                route = json.loads(environment["KODER_GATEWAY_ROUTES"])["api"]
                current = {
                    "generation": admission.identity.generation,
                    "epoch": admission.epoch,
                    "phase": phase,
                    "absolute_expires_at": runtime.control.absolute_expires_at,
                    "route": route["base_url"],
                    "authorization_sha256": hashlib.sha256(
                        next(iter(route["headers"].values())).encode()
                    ).hexdigest(),
                }
                if phase_probe is None:
                    before = len(peer.requests)
                    for previous in access_history:
                        status = await raw_request(
                            runtime, previous["environment"], previous["path"]
                        )
                        assert status in (401, 403), status
                        rotation["old_access"].append(
                            {
                                "from": previous["public"],
                                "to": current,
                                "status": status,
                                "observer_bypasses_runtime_admission": True,
                            }
                        )
                    forbidden = "allowed/items" if phase == "SETUP" else "setup/items"
                    status = await raw_request(runtime, environment, forbidden)
                    assert status == 403 and len(peer.requests) == before
                    rotation["cross_phase"].append(
                        {**current, "rejected_path": forbidden, "status": status}
                    )
                else:
                    await phase_probe(runtime, environment, current, tuple(access_history))
                access_history.append(
                    {
                        "public": current,
                        "environment": environment,
                        "path": "setup/items" if phase == "SETUP" else "allowed/items",
                    }
                )
                rotation["phases"].append(current)
                resources(runtime)

            runtime._prepare_phase_access = prepare_access

        def stage(prefix):
            return {
                "mode": "restricted",
                "allowedHosts": ["api.test"],
                "rules": [
                    {
                        "id": "api",
                        "host": "api.test",
                        "port": peer.port,
                        "methods": list(rule_methods),
                        "pathPrefixes": [prefix],
                        "queryKeys": ["case"],
                        "allowedNetworks": ["127.0.0.1/32"],
                        "requestTimeoutSeconds": 5,
                    }
                ],
            }

        settings = {
            **({"runAs": run_as} if run_as else {}),
            "version": 1,
            "network": {
                **stage("/allowed"),
                "setup": stage("/setup"),
                "transport": "proxy",
                "gatewayRules": ["api"],
            },
            "credentials": {
                "bindings": [
                    {
                        "id": "gateway-auth",
                        "kind": "host_auth",
                        "source": {"secretRef": "vault://fixture/gateway"},
                        "allowedHosts": ["api.test"],
                        "phases": ["setup", "run"],
                    }
                ]
            },
            "limits": {"workspaceTtlSeconds": 300},
            "bootstrap": {
                "steps": [
                    {
                        "kind": "command",
                        "network": "proxy",
                        "argv": ["python3", "gateway_setup.py"],
                        "timeoutSeconds": 30,
                    }
                ]
            },
        }

        async def create():
            try:
                return await workspace(
                    "gateway-rotation",
                    control_runtime=peer.controls,
                    on_created=observe,
                    **settings,
                )
            finally:
                if peer.runtime is not None:
                    resources(peer.runtime)

        async def run_request(runtime):
            result = await runtime.execute_owned_argv(
                ["python3", "gateway_client.py", "run"], timeout=10
            )
            assert result.exit_code == 0
            payload = json.loads(result.stdout)
            assert payload["http_status"] == 200 and payload["response"] == "gateway-accepted"
            assert payload["uid"] == (1000 if run_as else 0)

        runtime = await create()
        await runtime._end_turn_activity()
        expiry = runtime.control.absolute_expires_at
        await run_request(runtime)
        session = await runtime.workspace.start()
        assert (
            await session.read_bounded(Path("repo/gateway-setup-count.txt"), max_bytes=100)
            == b"setup\n"
        )
        await runtime.execute_owned_argv(
            [
                "python3",
                "-c",
                "from pathlib import Path; Path('kept.txt').write_text('workspace change')",
            ],
            timeout=10,
        )
        async with (
            maintenance_probe(runtime, peer) if maintenance_probe is not None else nullcontext()
        ):
            result = await runtime.maintain(bootstrap_step=1)
        assert result.stage == "complete" and result.exit_code == 0
        assert runtime.control.absolute_expires_at == expiry
        await run_request(runtime)
        assert (
            await session.read_bounded(Path("repo/gateway-setup-count.txt"), max_bytes=100)
            == b"setup\nsetup\n"
        )
        assert (
            await session.read_bounded(Path("repo/kept.txt"), max_bytes=100) == b"workspace change"
        )
        old_generation = runtime.control.identity.generation
        await runtime.aclose()
        restored = await create()
        await restored._end_turn_activity()
        assert restored.control.identity.generation != old_generation
        assert restored.control.absolute_expires_at <= expiry
        await run_request(restored)
        session = await restored.workspace.start()
        assert (
            await session.read_bounded(Path("repo/gateway-setup-count.txt"), max_bytes=100)
            == b"setup\nsetup\n"
        )
        assert (
            await session.read_bounded(Path("repo/kept.txt"), max_bytes=100) == b"workspace change"
        )
        assert [value["phase"] for value in rotation["phases"]] == [
            "SETUP",
            "RUN",
            "SETUP",
            "RUN",
            "SETUP",
            "RUN",
        ]
        assert len({value["authorization_sha256"] for value in rotation["phases"]}) == 6
        assert len({value["route"] for value in rotation["phases"]}) == 6
        assert (
            len(
                [
                    request
                    for request in peer.requests
                    if request["path"].startswith("/setup/") and "case=setup" in request["path"]
                ]
            )
            == 2
        )
        assert (
            len(
                [
                    request
                    for request in peer.requests
                    if request["path"].startswith("/allowed/") and "case=run" in request["path"]
                ]
            )
            == 3
        )
        assert all(
            item["authenticated"] and not item["gateway_auth_forwarded"] for item in peer.requests
        )
        await restored.aclose()
        for owner in owners:
            assert (
                owner.control.phase == Phase.CLOSED
                and owner.control.stop_result.status == "confirmed-deleted"
            )
        for access in access_history:
            token = next(
                iter(
                    json.loads(access["environment"]["KODER_GATEWAY_ROUTES"])["api"][
                        "headers"
                    ].values()
                )
            )
            assert token not in json.dumps(report)
        report["checks"].extend(
            [
                "six actual SETUP/RUN admissions issue unique routes/credentials with staged client checks",
                "same-plan maintenance retains workspace data and absolute expiry; restored generation does not repeat bootstrap effects",
            ]
        )
        persist()

"""Real npm installation through same-workspace Docker maintenance and HTTPS proxy."""

from __future__ import annotations

import asyncio
import base64
import gzip
import hashlib
import importlib.metadata
import io
import json
import re
import subprocess
import sys
import tarfile
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from urllib.parse import urlsplit

from docker_gateway_checks import gateway_upstream
from docker_maintenance_checks import observe_maintenance

PACKAGE_NAME = "@koder-test/probe"
PACKAGE_VERSION = "1.0.0"
EXPORT_VALUE = "installed-through-koder-proxy"
METADATA_PATH = "/@koder-test%2fprobe"
TARBALL_PATH = "/@koder-test/probe/-/probe-1.0.0.tgz"
REQUIRE_ARGV = ["node", "-e", f"process.stdout.write(require({json.dumps(PACKAGE_NAME)}))"]


def package_tarball():
    """Return a deterministic, dependency-free package shared with TUI fixtures."""
    manifest = {"name": PACKAGE_NAME, "version": PACKAGE_VERSION, "main": "index.js"}
    files = {
        "package/package.json": json.dumps(manifest).encode(),
        "package/index.js": f"module.exports = {json.dumps(EXPORT_VALUE)};\n".encode(),
    }
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name, data in files.items():
            entry = tarfile.TarInfo(name)
            entry.size = len(data)
            entry.mode = 0o644
            archive.addfile(entry, io.BytesIO(data))
    return manifest, gzip.compress(buffer.getvalue(), mtime=0)


def registry_responses(registry):
    """Map exact wire paths to registry responses for Docker and TUI peers."""
    manifest, tarball = package_tarball()
    metadata = {
        "name": PACKAGE_NAME,
        "dist-tags": {"latest": PACKAGE_VERSION},
        "versions": {
            PACKAGE_VERSION: {
                **manifest,
                "dist": {
                    "tarball": registry.rstrip("/") + TARBALL_PATH,
                    "integrity": "sha512-"
                    + base64.b64encode(hashlib.sha512(tarball).digest()).decode(),
                },
            }
        },
    }
    return {
        METADATA_PATH: ("application/json", json.dumps(metadata).encode()),
        TARBALL_PATH: ("application/octet-stream", tarball),
    }


CLIENT = r"""import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from urllib.parse import unquote, urlsplit

kind, registry = sys.argv[1:3]
project = Path(__file__).resolve().parent
os.chdir(project)
env = dict(os.environ)
assert env.get("NODE_EXTRA_CA_CERTS") and env.get("HTTPS_PROXY"), "runtime client trust missing"
assert Path(env["NODE_EXTRA_CA_CERTS"]).is_file(), "runtime CA absent"
assert "NODE_TLS_REJECT_UNAUTHORIZED" not in env and "NODE_OPTIONS" not in env
env.update({
    "npm_config_userconfig": str(project / "npm-user.npmrc"),
    "npm_config_globalconfig": str(project / "npm-global.npmrc"),
    "npm_config_cache": str(project / ("npm-cache-" + kind)),
    "npm_config_audit": "false", "npm_config_fund": "false",
    "npm_config_update_notifier": "false", "npm_config_fetch_retries": "0",
    "npm_config_fetch_timeout": "10000", "npm_config_loglevel": "verbose",
    "npm_config_ignore_scripts": "true", "npm_config_strict_ssl": "true",
})
cache = Path(env["npm_config_cache"])
assert not cache.exists(), "npm observation requires a fresh cache"
node, npm = shutil.which("node"), shutil.which("npm")
assert node and npm, "the owned acceptance image must contain node and npm"
argv = [npm, "install", "@koder-test/probe@1.0.0", "--registry=" + registry] if kind == "install" else [
    npm, "view", "@koder-test/probe@1.0.0", "version", "--registry=" + registry]
result = subprocess.run(argv, env=env, text=True, capture_output=True, timeout=25)
proxy = urlsplit(env["HTTPS_PROXY"])
def redact(text):
    for value in (env["HTTPS_PROXY"], unquote(proxy.password or "")):
        if value:
            text = text.replace(value, "[redacted proxy credential]")
    return text
value = {
    "kind": kind, "argv": argv, "uid": os.getuid(), "cwd": str(project),
    "node_version": subprocess.check_output([node, "--version"], text=True).strip(),
    "npm_version": subprocess.check_output([npm, "--version"], text=True, env=env).strip(),
    "node_sha256": hashlib.sha256(Path(node).read_bytes()).hexdigest(),
    "npm_entrypoint_sha256": hashlib.sha256(Path(npm).read_bytes()).hexdigest(),
    "exit_code": result.returncode, "stdout": redact(result.stdout), "stderr": redact(result.stderr),
    "runtime_ca": env["NODE_EXTRA_CA_CERTS"],
    "runtime_ca_sha256": hashlib.sha256(Path(env["NODE_EXTRA_CA_CERTS"]).read_bytes()).hexdigest(),
    "ca_source": "DockerBackendControl.client_environment.NODE_EXTRA_CA_CERTS",
    "npm_config": {name: value for name, value in env.items() if name.startswith("npm_config_")},
    "fresh_cache": True,
}
if kind == "install":
    Path("npm-install-result.json").write_text(json.dumps(value, indent=2) + "\n")
print(json.dumps(value))
raise SystemExit(result.returncode if kind == "install" else 0)
"""


def write_fixture(project):
    """Write only synthetic project inputs; never write a test-side CA or credentials."""
    project.mkdir(parents=True, exist_ok=True)
    (project / "npm_client.py").write_text(CLIENT)
    for name in ("npm-user.npmrc", "npm-global.npmrc", ".npmrc"):
        (project / name).write_text("")
    (project / "package.json").write_text(
        json.dumps({"name": "koder-npm-acceptance", "version": "1.0.0", "private": True}) + "\n"
    )


@asynccontextmanager
async def npm_upstream(base, report):
    """Use the common owned Vault/CA lifecycle with an exact raw-path registry."""
    from aiohttp import web

    _, tarball = package_tarball()

    def handler_factory(peer, _):
        async def handle(request):
            responses = registry_responses(f"https://api.test:{peer.port}/")
            authenticated = request.headers.get("Authorization") == "Bearer " + peer.secret
            accepted = request.method == "GET" and request.raw_path in responses and authenticated
            content_type, body = responses.get(request.raw_path, ("application/json", b"{}"))
            connection = request.transport.get_extra_info("ssl_object")
            peer.requests.append(
                {
                    "method": request.method,
                    "raw_path": request.raw_path,
                    "host": request.host,
                    "authenticated": authenticated,
                    "proxy_auth_forwarded": "Proxy-Authorization" in request.headers,
                    "gateway_auth_forwarded": "X-Koder-Gateway-Authorization" in request.headers,
                    "tls_version": connection.version() if connection else None,
                    "phase": peer.runtime.control.phase.value,
                    "epoch": peer.runtime.control.epoch,
                    "status": 200 if accepted else 403,
                    "response_bytes": len(body) if accepted else 0,
                    "response_sha256": hashlib.sha256(body).hexdigest() if accepted else None,
                }
            )
            return web.Response(
                body=body, content_type=content_type, status=200 if accepted else 403
            )

        return handle

    async with gateway_upstream(base, report, handler_factory=handler_factory) as peer:
        peer.registry = f"https://api.test:{peer.port}/"
        peer.tarball = tarball
        report["npm_fixture"] = {
            "package": f"{PACKAGE_NAME}@{PACKAGE_VERSION}",
            "registry": peer.registry,
            "metadata_raw_path": METADATA_PATH,
            "tarball_path": TARBALL_PATH,
            "tarball_sha256": hashlib.sha256(tarball).hexdigest(),
            "export_value": EXPORT_VALUE,
        }
        yield peer


def network_policy(peer):
    common = {
        "host": "api.test",
        "port": peer.port,
        "methods": ["GET"],
        "queryKeys": [],
        "allowedNetworks": ["127.0.0.1/32"],
        "requestTimeoutSeconds": 10,
    }
    return {
        "mode": "disabled",
        "transport": "proxy",
        "setup": {
            "mode": "restricted",
            "allowedHosts": ["api.test"],
            "rules": [
                {"id": "npm-metadata", **common, "exactPaths": [METADATA_PATH]},
                {"id": "npm-tarball", **common, "pathPrefixes": ["/@koder-test/probe/-"]},
            ],
        },
    }


async def verify_npm(*, base, workspace, report, client, run_as=None, evidence_output=None):
    """Exercise real npm in the existing workspace and preserve inspectable receipts."""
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
            report["npm_allocation"] = allocation
            identifier = allocation.get("resource_ids", {}).get("container_id")
            if identifier and identifier not in report["containers"]:
                report["containers"].append(identifier)
        report["npm_volume_ids"] = list(runtime.backend_control.volume_mounts)
        persist()

    project = base / "project"
    write_fixture(project)
    root = Path(__file__).resolve().parents[1]
    sources = [
        "scripts/docker_npm_checks.py",
        "scripts/docker_workspace_acceptance.py",
        "scripts/docker_gateway_checks.py",
        "scripts/docker_maintenance_checks.py",
        *[
            "koder_agent/harness/sandbox/" + name + ".py"
            for name in (
                "config",
                "maintenance",
                "docker_control",
                "sdk_binding",
                "egress",
                "proxy",
            )
        ],
    ]
    report["npm_runtime"] = {
        "python": sys.version,
        "executable": sys.executable,
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("openai-agents", "docker", "aiohttp")
        },
        "source_sha256": {
            name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in sources
        },
        "docker_version": client.version()["Version"],
        "daemon_id": client.info()["ID"],
        "configured_run_as": run_as,
    }
    try:
        async with npm_upstream(base, report) as peer:
            report["npm_network_policy"] = network_policy(peer)
            captured, secrets = [], [peer.secret.encode()]

            def observe(runtime):
                peer.runtime = runtime
                original = runtime._prepare_phase_access

                async def prepare_access():
                    await original()
                    environment = await runtime.workload_environment()
                    captured.append((runtime.phase_access.admission.phase, environment))
                    secrets.extend(
                        value.encode()
                        for value in (
                            runtime.phase_access.password,
                            runtime.phase_access.proxy_authorization,
                            environment["HTTPS_PROXY"],
                        )
                    )
                    report.setdefault("npm_access_phases", []).append(
                        {
                            "phase": runtime.control.phase.value,
                            "epoch": runtime.control.epoch,
                            "absolute_expires_at": runtime.control.absolute_expires_at,
                            "node_ca_from_client_environment": environment.get(
                                "NODE_EXTRA_CA_CERTS"
                            )
                            == runtime.backend_control.client_environment.get(
                                "NODE_EXTRA_CA_CERTS"
                            ),
                        }
                    )
                    persist()

                runtime._prepare_phase_access = prepare_access

            try:
                runtime = await workspace(
                    "npm",
                    version=1,
                    network=network_policy(peer),
                    memory=False,
                    skills={"inherit": False},
                    limits={"workspaceTtlSeconds": 300},
                    **({"runAs": run_as} if run_as else {}),
                    control_runtime=peer.controls,
                    on_created=observe,
                    credentials={
                        "bindings": [
                            {
                                "id": "npm-auth",
                                "kind": "host_auth",
                                "source": {"secretRef": "vault://fixture/gateway"},
                                "allowedHosts": ["api.test"],
                                "phases": ["setup"],
                            }
                        ]
                    },
                )
            finally:
                resources(peer.runtime)
            control = runtime.control
            assert control.phase == Phase.RUN and control.plan.network_path == "ForcedProxy"
            identity, plan = asdict(control.identity), control.plan
            expiry, epoch = control.absolute_expires_at, control.epoch
            container_id = (await runtime.workspace.start()).state.container_id
            container = client.containers.get(container_id)
            assert container.labels.get("koder.workspace-acceptance") == report["run_id"]
            proxy_directory = runtime.proxy._directory
            secrets.append(
                runtime.proxy._ca.key.private_bytes(
                    serialization.Encoding.PEM,
                    serialization.PrivateFormat.PKCS8,
                    serialization.NoEncryption(),
                )
            )

            async def execute(argv, *, timeout=15):
                result = await runtime.execute_owned_argv(argv, timeout=timeout)
                value = {
                    "argv": argv,
                    "exit_code": result.exit_code,
                    "stdout": result.stdout.decode(errors="replace"),
                    "stderr": result.stderr.decode(errors="replace"),
                }
                report.setdefault("npm_commands", []).append(value)
                persist()
                assert result.exit_code == 0, value
                return value["stdout"]

            await execute(
                [
                    "python3",
                    "-c",
                    "from pathlib import Path; Path('npm-kept.txt').write_text('workspace edit\\n')",
                ]
            )
            argv = ["python3", "npm_client.py", "install", peer.registry]
            completed = await observe_maintenance(
                runtime, argv, report=report, key="npm_maintenance_phases"
            )
            report["npm_maintenance"] = {"argv": argv, "record": asdict(completed)}
            persist()
            assert (
                completed.stage,
                completed.setup_outcome,
                completed.exit_code,
                completed.cleanup_outcome,
            ) == ("complete", "success", 0, "confirmed")
            assert control.phase == Phase.RUN and control.model_allowed
            assert control.plan is plan and asdict(control.identity) == identity
            assert (await runtime.workspace.start()).state.container_id == container_id
            assert control.absolute_expires_at == expiry and control.epoch == epoch + 2
            assert await runtime.files._read_bytes("repo/npm-kept.txt") == b"workspace edit\n"
            report["npm_maintenance"].update(
                same_workspace_generation_plan=True,
                absolute_expiry_before=expiry,
                absolute_expiry_after=control.absolute_expires_at,
                epoch_before=epoch,
                epoch_after=control.epoch,
            )
            installed = json.loads(await runtime.files._read_bytes("repo/npm-install-result.json"))
            report["npm_install"] = installed
            assert installed["exit_code"] == 0 and installed["uid"] == (1000 if run_as else 0)
            imported = await execute(REQUIRE_ARGV)
            assert imported == EXPORT_VALUE
            report["npm_import"] = {"phase": control.phase.value, "value": imported}
            assert (
                not (project / "node_modules").exists() and not (project / "npm-kept.txt").exists()
            )
            assert all(
                item["node_ca_from_client_environment"] for item in report["npm_access_phases"]
            )
            setup_environment = next(
                env for phase, env in reversed(captured) if phase == Phase.SETUP
            )
            setup_epoch = next(
                item["epoch"]
                for item in report["npm_access_phases"]
                if item["phase"] == "SETUP" and item["epoch"] > epoch
            )
            assert {item["raw_path"] for item in peer.requests} == {METADATA_PATH, TARBALL_PATH}
            for item in peer.requests:
                assert item["method"] == "GET" and item["host"] == f"api.test:{peer.port}", item
                assert item["phase"] == "SETUP" and item["epoch"] == setup_epoch, item
                assert item["status"] == 200 and item["authenticated"], item
                assert item["tls_version"] in ("TLSv1.2", "TLSv1.3"), item
                assert not item["proxy_auth_forwarded"] and not item["gateway_auth_forwarded"], item
            tarball_observation = next(
                item for item in peer.requests if item["raw_path"] == TARBALL_PATH
            )
            assert (
                tarball_observation["response_sha256"] == hashlib.sha256(peer.tarball).hexdigest()
            )
            assert tarball_observation["response_bytes"] == len(peer.tarball)
            report["npm_registry_requests"] = peer.requests
            approvals = [
                item for item in report["approval_calls"] if item["tool"] == "sandbox_setup"
            ]
            assert len(approvals) == 1, approvals
            report["npm_maintenance"]["approval_count"] = len(approvals)
            assert any(item["phase"] == "SETUP" for item in report["npm_maintenance_phases"])
            assert all(
                not item["model_allowed"]
                for item in report["npm_maintenance_phases"]
                if item["phase"] != "RUN"
            )

            count = len(peer.requests)
            denied = json.loads(
                await execute(["python3", "npm_client.py", "run-denied", peer.registry], timeout=30)
            )
            report["npm_run_denial"] = denied
            assert denied["exit_code"] != 0 and "403" in denied["stderr"], denied
            assert len(peer.requests) == count
            old_npm = await asyncio.to_thread(
                container.exec_run,
                ["python3", "/workspace/repo/npm_client.py", "stale", peer.registry],
                user=run_as or "0",
                environment=setup_environment,
                demux=True,
            )
            npm_stdout, npm_stderr = (part or b"" for part in old_npm.output)
            assert old_npm.exit_code == 0, (old_npm.exit_code, npm_stderr.decode())
            npm_denied = json.loads(npm_stdout)
            assert npm_denied["exit_code"] != 0 and "407" in npm_denied["stderr"], npm_denied
            assert len(peer.requests) == count
            report["npm_stale_setup_denial"] = {
                "observer": "raw Docker SDK exec with captured SETUP workload environment after resealing RUN",
                "bypasses_runtime_command_admission": True,
                "result": npm_denied,
                "upstream_requests_before": count,
                "upstream_requests_after": len(peer.requests),
            }
            persist()
            stale = await asyncio.to_thread(
                container.exec_run,
                [
                    "curl",
                    "--fail",
                    "--silent",
                    "--show-error",
                    "--max-time",
                    "4",
                    "--write-out",
                    "%{http_connect}:%{http_code}",
                    peer.registry.rstrip("/") + METADATA_PATH,
                ],
                user=run_as or "0",
                environment=setup_environment,
                demux=True,
            )
            old_stdout, old_stderr = (part or b"" for part in stale.output)
            assert stale.exit_code != 0 and old_stdout == b"407:000", (stale.exit_code, old_stdout)
            assert len(peer.requests) == count
            report["npm_stale_setup_connect_status"] = {
                "observer": "supplementary curl CONNECT status through raw Docker SDK exec with captured SETUP environment",
                "bypasses_runtime_command_admission": True,
                "exit_code": stale.exit_code,
                "connect_and_http_status": old_stdout.decode(),
                "stderr_sha256": hashlib.sha256(old_stderr).hexdigest(),
                "upstream_requests_before": count,
                "upstream_requests_after": len(peer.requests),
            }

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
                return int(re.search(r"policy DROP (\d+) packets", output)[1]) + sum(
                    int(line.split()[0])
                    for line in output.splitlines()
                    if len(line.split()) > 2 and line.split()[2] == "DROP"
                )

            endpoint = urlsplit((await runtime.workload_environment())["HTTPS_PROXY"])
            for label, host, port in (
                ("direct_upstream_ip", endpoint.hostname, peer.port),
                ("other_listening_port", endpoint.hostname, peer.other_port),
                ("other_ip", "192.0.2.1", endpoint.port),
            ):
                before = await drops()
                result = await runtime.execute_owned_argv(
                    [
                        "curl",
                        "--noproxy",
                        "*",
                        "--silent",
                        "--max-time",
                        "1",
                        "--resolve",
                        f"api.test:{port}:{host}",
                        f"https://api.test:{port}{METADATA_PATH}",
                    ],
                    timeout=5,
                )
                after = await drops()
                report.setdefault("npm_firewall", []).append(
                    {
                        "target": label,
                        "host": host,
                        "port": port,
                        "exit_code": result.exit_code,
                        "drop_before": before,
                        "drop_after": after,
                    }
                )
                persist()
                assert result.exit_code != 0 and after > before
                assert len(peer.requests) == count

            installed_path = f"repo/node_modules/{PACKAGE_NAME}/index.js"
            installed_bytes = await runtime.files._read_bytes(installed_path)
            assert installed_bytes == f"module.exports = {json.dumps(EXPORT_VALUE)};\n".encode()
            report["npm_install_artifact"] = {
                "workspace_path": installed_path,
                "sha256": hashlib.sha256(installed_bytes).hexdigest(),
            }
            snapshot = await runtime.snapshot()
            assert (
                not (project / "node_modules").exists() and not (project / "npm-kept.txt").exists()
            )
            report["npm_snapshot"] = {
                "descriptor": snapshot,
                "automatically_exported_to_host": False,
            }
            session = await runtime.workspace.start()
            await runtime.files.read(str(Path(session.state.manifest.root) / "repo/npm-kept.txt"))
            export = await runtime.export(["npm-kept.txt"])
            assert (project / "npm-kept.txt").read_bytes() == b"workspace edit\n"
            assert (
                not (project / "node_modules").exists()
                and not (project / "package-lock.json").exists()
            )
            report["npm_host_export"] = {
                "requested_paths": ["npm-kept.txt"],
                "result": export,
                "receipts": runtime.files.content.exports,
                "installed_dependency_exported": False,
            }
            events = await control.audit.recent(
                control.identity.owner_id, control.identity.generation, limit=100
            )
            report["npm_audit"] = events
            successful = [
                item
                for item in events
                if item["kind"] == "network_request" and item["result"] == "success"
            ]
            assert {item["rule_id"] for item in successful} == {"npm-metadata", "npm-tarball"}
            assert {item["path_digest"] for item in successful} == {
                hashlib.sha256(path.encode()).hexdigest() for path in (METADATA_PATH, TARBALL_PATH)
            }
            secrets.extend(path.read_bytes() for path in proxy_directory.glob("key-*.pem"))
            await runtime.aclose()
            assert (
                control.phase == Phase.CLOSED and control.stop_result.status == "confirmed-deleted"
            )
            await peer.controls.aclose()
            resources(runtime)
            saved = json.loads((runtime.data_root / "state.json").read_text())
            assert saved["sandbox_state"]["snapshot"]
            snapshot_bytes, snapshot_files = 0, []
            installed_in_snapshot = False
            for snapshot_path in (runtime.data_root / "snapshots").glob("*.tar"):
                snapshot_files.append(snapshot_path.name)
                with tarfile.open(snapshot_path) as archive:
                    for member in archive:
                        if not member.isfile():
                            continue
                        snapshot_bytes += member.size
                        assert snapshot_bytes <= 32 * 1024 * 1024, "fixture snapshots exceed 32 MiB"
                        with archive.extractfile(member) as stream:
                            payload = stream.read(member.size + 1)
                        assert len(payload) == member.size
                        assert all(secret not in payload for secret in secrets), member.name
                        assert b"-----BEGIN PRIVATE KEY-----" not in payload, member.name
                        if member.name.endswith("node_modules/" + PACKAGE_NAME + "/index.js"):
                            assert payload == installed_bytes
                            installed_in_snapshot = True
            assert snapshot_files and installed_in_snapshot
            retained = [path for path in runtime.data_root.rglob("*") if path.is_file()]
            retained += list((base / "gateway-upstream").glob("audit.sqlite*"))
            retained += [path for path in project.rglob("*") if path.is_file()]
            for path in retained:
                assert all(secret not in path.read_bytes() for secret in secrets), path.name
            assert all(secret not in json.dumps(report).encode() for secret in secrets)
            report["npm_retained_state"] = {
                "files_scanned": len(retained),
                "snapshots": snapshot_files,
                "decompressed_snapshot_member_bytes_scanned": snapshot_bytes,
                "installed_dependency_retained": installed_in_snapshot,
                "business_secret_proxy_credentials_and_ca_private_keys_absent": True,
                "proxy_ca_directory_removed": not proxy_directory.exists(),
            }
            for store, identifiers in (
                (client.containers, [container_id]),
                (client.volumes, report["npm_volume_ids"]),
            ):
                for identifier in identifiers:
                    try:
                        store.get(identifier)
                    except docker.errors.NotFound:
                        continue
                    raise AssertionError("owned npm resource survived close: " + identifier)
            assert not proxy_directory.exists()
            report["checks"].extend(
                [
                    "operator-approved real npm maintenance preserves workspace, plan and original deadline; RUN node require verifies the installed package",
                    "strict encoded metadata path and tarball path reach independent TLS registry with host-held auth and no proxy credentials",
                    "fresh-cache RUN npm gets 403 and raw Docker observer's real npm gets 407 with old SETUP credentials without new upstream requests",
                    "kernel DROP counters increase for direct upstream, other listening port and other IP without insecure TLS",
                    "snapshot retains installed dependency without host export; separate explicit export copies only the preserved workspace edit",
                    "decompressed snapshots, state and audit exclude held secrets and CA private keys; owned container, volumes and proxy CA directory removed",
                ]
            )
    finally:
        persist()

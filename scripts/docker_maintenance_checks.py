"""Verify same-plan Docker maintenance using a synthetic wheel."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import importlib.metadata
import json
import platform
import re
import ssl
import subprocess
import sys
import tarfile
import zipfile
from contextlib import asynccontextmanager, suppress
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import quote, urlsplit, urlunsplit

PACKAGE = "koder_maintenance_fixture"
WHEEL_NAME = f"{PACKAGE}-1.0.0-py3-none-any.whl"


def build_wheel(directory: Path) -> Path:
    """Produce a dependency-free wheel without a build service or package index."""
    metadata = f"{PACKAGE}-1.0.0.dist-info"
    files = {
        f"{PACKAGE}/__init__.py": b'def value():\n    return "installed-offline"\n',
        f"{metadata}/METADATA": (
            f"Metadata-Version: 2.1\nName: {PACKAGE}\nVersion: 1.0.0\n"
        ).encode(),
        f"{metadata}/WHEEL": b"Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    }
    records = []
    for name, payload in files.items():
        digest = base64.urlsafe_b64encode(hashlib.sha256(payload).digest()).rstrip(b"=")
        records.append(f"{name},sha256={digest.decode()},{len(payload)}\n")
    files[f"{metadata}/RECORD"] = ("".join(records) + f"{metadata}/RECORD,,\n").encode()
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / WHEEL_NAME
    with zipfile.ZipFile(target, "w") as archive:
        for name, payload in files.items():
            archive.writestr(zipfile.ZipInfo(name), payload)
    return target


INSTALL_DRIVER = """\
import json
import os
from pathlib import Path
import subprocess
import sys

with Path('maintenance-install-count.txt').open('a') as stream:
    stream.write('install\\n')
argv = [sys.executable, '-m', 'pip', 'install', '--no-index', '--no-deps',
        '--no-cache-dir', '--retries', '0', '--disable-pip-version-check',
        '--target', 'installed', sys.argv[1]]
if sys.argv[1].startswith('https://'):
    assert os.environ.get('PIP_CERT') and os.environ.get('HTTPS_PROXY')
result = subprocess.run(argv, capture_output=True, text=True, check=False)
Path('maintenance-install-result.json').write_text(json.dumps({
    'argv': argv, 'exit_code': result.returncode,
    'stdout': result.stdout, 'stderr': result.stderr,
    'pip_cert': os.environ.get('PIP_CERT'),
}))
raise SystemExit(result.returncode)
"""

BACKGROUND_DRIVER = """\
import json
import os
from pathlib import Path
import time

role = 'child' if os.fork() == 0 else 'parent'
record = {'pid': os.getpid(), 'start_ticks': Path('/proc/self/stat').read_text().split()[21]}
Path('maintenance-old-' + role + '.json').write_text(json.dumps(record))
print(role + '-ready', flush=True)
while True:
    Path('maintenance-heartbeat-' + role).write_text(str(time.monotonic_ns()))
    time.sleep(0.1)
"""


async def observe_maintenance(runtime, argv, *, report, key, capture_access=None):
    states = report[key] = []

    def capture():
        control = runtime.control
        record = control.maintenance
        state = {
            "phase": control.phase.value,
            "epoch": control.epoch,
            "stage": record.stage if record else None,
            "model_allowed": control.model_allowed,
        }
        if not states or states[-1] != state:
            states.append(state)
        if capture_access is not None:
            capture_access(runtime)

    async def observe():
        while True:
            capture()
            await asyncio.sleep(0.01)

    capture()
    remove = runtime.control.add_revoker(capture)
    observer = asyncio.create_task(observe())
    try:
        return await runtime.maintain(argv, timeout=30)
    finally:
        capture()
        remove()
        observer.cancel()
        with suppress(asyncio.CancelledError):
            await observer


@asynccontextmanager
async def proxy_upstream(base, report):
    from aiohttp import web

    from koder_agent.auth.vault import CredentialRecord, SecretRef, SecretStore, UnlockSource
    from koder_agent.harness.sandbox.control import SandboxControlRuntime
    from koder_agent.harness.sandbox.egress import EgressGate
    from scripts.docker_egress_acceptance import make_tls

    directory = base / "maintenance-upstream"
    directory.mkdir()
    wheel = build_wheel(directory / "wheels")
    payload = wheel.read_bytes()
    certificate, tls = make_tls(directory)
    peer = SimpleNamespace(
        wheel=wheel,
        path="/wheels/" + wheel.name,
        secret="synthetic-wheel-host-auth-" + report["run_id"],
        requests=[],
        runtime=None,
        setup_access=None,
    )

    async def handle(request):
        authenticated = request.headers.get("Authorization") == "Bearer " + peer.secret
        accepted = request.method == "GET" and request.path_qs == peer.path and authenticated
        connection = request.transport.get_extra_info("ssl_object")
        peer.requests.append(
            {
                "method": request.method,
                "path": request.path_qs,
                "phase": peer.runtime.control.phase.value,
                "epoch": peer.runtime.control.epoch,
                "authenticated": authenticated,
                "proxy_auth_forwarded": "Proxy-Authorization" in request.headers,
                "tls_version": connection.version() if connection is not None else None,
                "response_bytes": len(payload) if accepted else 0,
            }
        )
        return (
            web.Response(body=payload, content_type="application/octet-stream")
            if accepted
            else web.Response(status=403)
        )

    app = web.Application()
    app.router.add_route("*", "/{tail:.*}", handle)
    runner = web.AppRunner(app)
    vault = SecretStore(directory / "vault.enc")
    controls = SandboxControlRuntime(audit_path=directory / "audit.sqlite", vault=vault)
    try:
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", 0, ssl_context=tls).start()
        peer.port = runner.addresses[0][1]
        peer.url = f"https://api.test:{peer.port}{peer.path}"
        peer.install_url = peer.url + "#sha256=" + hashlib.sha256(payload).hexdigest()
        await vault.unlock(UnlockSource.passphrase(b"synthetic-owned-wheel-vault"))
        await vault.put(CredentialRecord(SecretRef("fixture/wheel"), peer.secret))

        async def resolve(host, port):
            assert host == "api.test" and port == peer.port
            return ("127.0.0.1",)

        controls._egress = EgressGate(
            vault, ssl_context=ssl.create_default_context(cafile=certificate), resolver=resolve
        )
        peer.controls = controls
        peer.network = {
            "mode": "disabled",
            "transport": "proxy",
            "setup": {
                "mode": "restricted",
                "allowedHosts": ["api.test"],
                "rules": [
                    {
                        "id": "wheel",
                        "host": "api.test",
                        "port": peer.port,
                        "methods": ["GET"],
                        "pathPrefixes": [peer.path],
                        "queryKeys": [],
                        "allowedNetworks": ["127.0.0.1/32"],
                        "maxResponseBytes": len(payload),
                        "requestTimeoutSeconds": 10,
                    }
                ],
            },
        }
        report["maintenance_proxy_upstream"] = {
            "url": peer.url,
            "certificate_sha256": hashlib.sha256(certificate.read_bytes()).hexdigest(),
            "network_policy": peer.network,
            "policy_path_semantics": "full wheel pathname prefix, including child paths; fixture serves only the exact wheel path",
        }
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
                peer.setup_access = None
                report["maintenance_proxy_requests"] = peer.requests
                report["maintenance_proxy_cleanup"] = {
                    "upstream_closed": not runner.sites,
                    "gate_closed": controls._egress is None or controls._egress._closed,
                    "vault_locked": not vault.is_unlocked,
                }


async def verify_proxy_seal(runtime, peer, report, client):
    assert len(peer.requests) == 1, peer.requests
    received = peer.requests[0]
    assert (
        received["phase"] == "SETUP"
        and received["authenticated"]
        and not received["proxy_auth_forwarded"]
        and received["tls_version"]
        and received["response_bytes"] == peer.wheel.stat().st_size
    ), received
    assert peer.setup_access is not None, "SETUP access was not observed"
    current = await runtime.phase_environment()
    endpoint = urlsplit(current["HTTPS_PROXY"])
    access = peer.setup_access
    stale_url = urlunsplit(
        (
            endpoint.scheme,
            quote(access.username, safe="")
            + ":"
            + quote(access.password, safe="")
            + "@"
            + endpoint.netloc.split("@")[-1],
            "",
            "",
            "",
        )
    )
    stale = {
        **current,
        **{name: stale_url for name in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy")},
    }
    run = await runtime.execute_owned_argv(
        [
            "curl",
            "--fail",
            "--silent",
            "--max-time",
            "3",
            "--write-out",
            "%{http_connect}:%{http_code}",
            peer.url,
        ],
        timeout=5,
    )
    assert run.exit_code != 0 and b"403" in run.stdout, (run.exit_code, run.stdout)
    container = client.containers.get((await runtime.workspace.start()).state.container_id)
    old = await asyncio.to_thread(
        container.exec_run,
        [
            "curl",
            "--fail",
            "--silent",
            "--max-time",
            "3",
            "--write-out",
            "%{http_connect}",
            peer.url,
        ],
        environment=stale,
    )
    assert old.exit_code != 0 and old.output.endswith(b"407"), (old.exit_code, old.output)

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

    before = await drops()
    direct = await asyncio.to_thread(
        container.exec_run,
        [
            "env",
            "-i",
            "PATH=/usr/local/bin:/usr/bin:/bin",
            "curl",
            "--noproxy",
            "*",
            "--silent",
            "--max-time",
            "1",
            "--resolve",
            f"api.test:{peer.port}:{endpoint.hostname}",
            peer.url,
        ],
        environment={},
    )
    after = await drops()
    assert direct.exit_code != 0 and after > before, (direct.exit_code, before, after)
    assert len(peer.requests) == 1, peer.requests
    report["maintenance_proxy_seal"] = {
        "run_same_url": {"exit_code": run.exit_code, "http_status": run.stdout.decode()},
        "old_setup_proxy": {"exit_code": old.exit_code, "connect_status": old.output.decode()},
        "direct_without_environment": {
            "exit_code": direct.exit_code,
            "drop_before": before,
            "drop_after": after,
            "target": endpoint.hostname,
        },
        "upstream_requests_after_denials": len(peer.requests),
    }


async def verify_maintenance_proxy(**kwargs):
    async with proxy_upstream(kwargs["base"], kwargs["report"]) as peer:
        await verify_maintenance(**kwargs, peer=peer)


async def verify_maintenance(*, base, workspace, command, report, client, peer=None):
    import docker

    from koder_agent.auth.base import OAuthTokens
    from koder_agent.auth.oauth_session import OAuthConsumerDeniedError
    from koder_agent.auth.token_storage import TokenStorage
    from koder_agent.auth.vault import UnlockSource
    from koder_agent.harness.auth.vault_commands import vault_session_command
    from koder_agent.harness.commands.sandbox_control import preservation_receipts
    from koder_agent.harness.sandbox.control import ControlDeniedError, Phase

    project = base / "project"
    wheel = build_wheel(project / "wheels") if peer is None else peer.wheel
    (project / "maintenance_install.py").write_text(INSTALL_DRIVER)
    (project / "maintenance_background.py").write_text(BACKGROUND_DRIVER)
    root = Path(__file__).resolve().parents[1]
    sources = [
        "scripts/docker_maintenance_checks.py",
        "scripts/docker_workspace_acceptance.py",
        "scripts/docker_egress_acceptance.py",
        *[
            "koder_agent/harness/sandbox/" + name + ".py"
            for name in (
                "maintenance",
                "setup_commands",
                "control",
                "docker_control",
                "auth_runtime",
                "auth_transition",
                "provider_auth",
                "sdk_binding",
                "egress",
                "proxy",
            )
        ],
    ]
    report["maintenance_runtime"] = {
        "python": sys.version,
        "platform": platform.platform(),
        "sdk_versions": {
            name: importlib.metadata.version(name)
            for name in ("openai-agents", "docker", "mcp", "openai", "litellm", "anyio")
        },
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip(),
        "source_sha256": {
            path: hashlib.sha256((root / path).read_bytes()).hexdigest() for path in sources
        },
        "wheel_sha256": hashlib.sha256(wheel.read_bytes()).hexdigest(),
    }
    runtime = await workspace(
        "maintenance",
        version=1,
        network={"mode": "disabled", "transport": "host_tools"} if peer is None else peer.network,
        limits={"workspaceTtlSeconds": 300},
        **(
            {
                "control_runtime": peer.controls,
                "credentials": {
                    "bindings": [
                        {
                            "id": "wheel-auth",
                            "kind": "host_auth",
                            "source": {"secretRef": "vault://fixture/wheel"},
                            "allowedHosts": ["api.test"],
                            "phases": ["setup"],
                        }
                    ]
                },
            }
            if peer is not None
            else {}
        ),
    )
    if peer is not None:
        peer.runtime = runtime
    control = runtime.control
    session = await runtime.workspace.start()
    identity = asdict(control.identity)
    container_id = session.state.container_id
    volumes = tuple(runtime.backend_control.volume_mounts)
    allocation_path = runtime.data_root / "allocations" / f"{identity['generation']}.json"
    allocation = json.loads(allocation_path.read_text())
    daemon_id = client.info()["ID"]
    assert allocation["resource_ids"]["container_id"] == container_id
    assert allocation["backend_context"]["daemon_id"] == daemon_id
    report["maintenance_resources"] = {
        "identity": identity,
        "container_id": container_id,
        "volume_ids": list(volumes),
        "allocation": allocation,
        "docker_version": client.version()["Version"],
    }

    async def execute(argv):
        result = await runtime.execute_owned_argv(argv, timeout=15)
        item = {
            "argv": argv,
            "exit_code": result.exit_code,
            "stdout": result.stdout.decode("utf-8", errors="replace"),
            "stderr": result.stderr.decode("utf-8", errors="replace"),
        }
        report.setdefault("maintenance_commands", []).append(item)
        assert result.exit_code == 0, item
        return item["stdout"]

    # Probe only the already-created, owned workspace image; never fetch pip.
    pip = await runtime.execute_owned_argv(["python3", "-m", "pip", "--version"], timeout=10)
    report["maintenance_pip"] = {
        "exit_code": pip.exit_code,
        "stdout": pip.stdout.decode("utf-8", errors="replace"),
        "stderr": pip.stderr.decode("utf-8", errors="replace"),
    }
    assert pip.exit_code == 0, (
        "local test image lacks pip; prepare an explicitly owned pip-capable image before rerunning"
    )
    container = client.containers.get(container_id)
    networks = sorted(container.attrs["NetworkSettings"]["Networks"])
    assert networks == (["none"] if peer is None else ["bridge"]), networks
    report["maintenance_network"] = {"path": control.plan.network_path, "docker_networks": networks}
    source = TokenStorage(base / "synthetic-maintenance-tokens")
    source._use_keychain = False
    secret = "synthetic-maintenance-access"
    source.save(OAuthTokens("claude", secret, "synthetic-refresh", 9_999_999_999_999))
    vault = runtime.control_runtime.vault
    if peer is None:
        await vault.unlock(UnlockSource.passphrase(b"synthetic-owned-maintenance-vault"))
    assert "Migrated provider claude" in await vault_session_command(
        runtime.control_runtime, ["migrate-provider", "claude"], source=source
    )
    assert "Provider OAuth bound: claude" in await vault_session_command(
        runtime.control_runtime, ["bind-provider", "claude"], sandbox=runtime, source=source
    )
    assert runtime._provider_auth.status()[0]["maintenance"] is True
    old_consumer = runtime._provider_auth._consumer
    assert (await old_consumer.tokens("claude")).access_token == secret
    admission = control.capture()
    plan, expiry, epoch = control.plan, control.absolute_expires_at, control.epoch
    budget = runtime.prepared.input_budget.summary()
    await execute(
        [
            "python3",
            "-c",
            "from pathlib import Path; Path('maintenance-independent.txt').write_text('workspace edit\\n')",
        ]
    )
    background = await command(
        runtime, "python3 -u maintenance_background.py", timeout=120, yield_time_ms=1000
    )
    assert background["session_id"] is not None and background["exit_code"] is None, background
    assert "parent-ready" in background["output"] and "child-ready" in background["output"], (
        background
    )
    report["maintenance_background"] = {
        "command": "python3 -u maintenance_background.py",
        "result": background,
    }
    old_processes = {
        role: json.loads(await runtime.files._read_bytes(f"repo/maintenance-old-{role}.json"))
        for role in ("parent", "child")
    }
    before_heartbeats = {
        role: await runtime.files._read_bytes(f"repo/maintenance-heartbeat-{role}")
        for role in old_processes
    }
    argv = [
        "python3",
        "maintenance_install.py",
        "wheels/" + wheel.name if peer is None else peer.install_url,
    ]

    def capture_access(current):
        access = current.phase_access
        if (
            peer is not None
            and access is not None
            and access.admission.phase == Phase.SETUP
            and current.control.phase == Phase.SETUP
        ):
            peer.setup_access = access

    completed = await observe_maintenance(
        runtime,
        argv,
        report=report,
        key="maintenance_success_phases",
        capture_access=capture_access,
    )
    report["maintenance_success"] = {"argv": argv, "record": asdict(completed)}
    assert (
        completed.stage,
        completed.setup_outcome,
        completed.exit_code,
        completed.cleanup_outcome,
    ) == ("complete", "success", 0, "confirmed")
    assert control.phase == Phase.RUN and control.model_allowed
    assert control.plan is plan and asdict(control.identity) == identity
    assert (await runtime.workspace.start()).state.container_id == container_id
    assert control.epoch == epoch + 2 and control.absolute_expires_at == expiry
    assert runtime.prepared.input_budget.summary() == budget
    assert (
        await runtime.files._read_bytes("repo/maintenance-independent.txt") == b"workspace edit\n"
    )
    assert not (project / "maintenance-independent.txt").exists()
    assert not (project / "installed").exists()
    assert await runtime.files._read_bytes("repo/maintenance-install-count.txt") == b"install\n"
    pip_result = json.loads(await runtime.files._read_bytes("repo/maintenance-install-result.json"))
    assert pip_result["exit_code"] == 0 and "--no-index" in pip_result["argv"]
    imported = await execute(
        [
            "python3",
            "-c",
            f"import sys; sys.path.insert(0, 'installed'); import {PACKAGE}; print({PACKAGE}.value())",
        ]
    )
    assert imported.strip() == "installed-offline"
    process_check = json.loads(
        await execute(
            [
                "python3",
                "-c",
                "import json; from pathlib import Path; result = {}; "
                "\nfor role in ('parent', 'child'):"
                "\n old = json.loads(Path('maintenance-old-' + role + '.json').read_text());"
                " p = Path('/proc') / str(old['pid']) / 'stat';"
                " result[role] = not p.exists() or p.read_text().split()[21] != old['start_ticks']"
                "\nprint(json.dumps(result))",
            ]
        )
    )
    assert all(process_check.values()), process_check
    after_heartbeats = {
        role: await runtime.files._read_bytes(f"repo/maintenance-heartbeat-{role}")
        for role in old_processes
    }
    report["maintenance_handles_after_seal"] = {
        "old_session_id": background["session_id"],
        "process_handles": list(runtime._processes),
        "command_activity_handles": list(runtime._command_activities),
    }
    assert not runtime._processes and not runtime._command_activities, report[
        "maintenance_handles_after_seal"
    ]
    try:
        control.recheck(admission)
    except ControlDeniedError:
        pass
    else:
        raise AssertionError("old RUN admission survived maintenance")
    try:
        await old_consumer.tokens("claude")
    except OAuthConsumerDeniedError:
        pass
    else:
        raise AssertionError("old Provider consumer survived maintenance")
    new_consumer = runtime._provider_auth._consumer
    assert new_consumer is not old_consumer
    assert (await new_consumer.tokens("claude")).access_token == secret
    provider_approvals = [
        item for item in report["approval_calls"] if item["tool"] == "sandbox_provider_oauth"
    ]
    assert len(provider_approvals) == 1
    assert any(item["phase"] == "SETUP" for item in report["maintenance_success_phases"])
    assert all(
        not item["model_allowed"]
        for item in report["maintenance_success_phases"]
        if item["phase"] != "RUN"
    )
    for role, heartbeat in after_heartbeats.items():
        assert await runtime.files._read_bytes(f"repo/maintenance-heartbeat-{role}") == heartbeat
    report["maintenance_success"] = {
        "argv": argv,
        "record": asdict(completed),
        "pip_result": pip_result,
        "epoch_before": epoch,
        "epoch_after": control.epoch,
        "absolute_expiry_before": expiry,
        "absolute_expiry_after": control.absolute_expires_at,
        "same_container_generation_plan": True,
        "input_budget": budget,
        "old_processes": old_processes,
        "old_processes_absent": process_check,
        "heartbeats_before": {role: value.decode() for role, value in before_heartbeats.items()},
        "heartbeats_after": {role: value.decode() for role, value in after_heartbeats.items()},
        "old_admission_rejected": True,
        "old_provider_consumer_rejected": True,
        "new_provider_consumer_reads_exact_record": True,
        "provider_approval_count": 1,
    }
    if peer is not None:
        assert not (project / "wheels").exists()
        assert pip_result["pip_cert"] and "--no-cache-dir" in pip_result["argv"]
        await verify_proxy_seal(runtime, peer, report, client)
        report["maintenance_proxy_budget_boundary"] = (
            "Direct pip response bytes do not enter ContentLedger/InputBudget; this case does not validate managed fetch or package promotion budgets."
        )
    failure_argv = [
        "python3",
        "-c",
        "from pathlib import Path; p = Path('maintenance-failure-count.txt'); p.write_text(p.read_text() + 'attempt\\n' if p.exists() else 'attempt\\n'); raise SystemExit(7)",
    ]
    try:
        await observe_maintenance(
            runtime, failure_argv, report=report, key="maintenance_failure_phases"
        )
    except ControlDeniedError as error:
        assert "status 7" in str(error), str(error)
    else:
        raise AssertionError("nonzero maintenance resumed RUN")
    failed = control.maintenance
    assert (failed.stage, failed.setup_outcome, failed.exit_code, failed.cleanup_outcome) == (
        "failed",
        "failed",
        7,
        "confirmed",
    )
    assert control.phase == Phase.LOCKED and not control.model_allowed
    try:
        await new_consumer.tokens("claude")
    except OAuthConsumerDeniedError:
        pass
    else:
        raise AssertionError("failed maintenance retained its previous Provider consumer")
    try:
        await runtime.maintain(failure_argv, timeout=30)
    except ControlDeniedError:
        pass
    else:
        raise AssertionError("failed maintenance command was accepted again")
    assert control.maintenance == failed
    report["maintenance_failure"] = {
        "argv": failure_argv,
        "record": asdict(failed),
        "retry_rejected": True,
        "previous_provider_consumer_rejected": True,
    }
    events = await control.audit.recent(
        control.identity.owner_id, identity["generation"], limit=100
    )
    report["maintenance_events"] = events
    await runtime.aclose()
    assert control.phase == Phase.CLOSED and control.stop_result.status == "confirmed-deleted"
    saved = json.loads((runtime.data_root / "state.json").read_text())
    snapshot = saved["sandbox_state"]["snapshot"]
    snapshot_path = runtime.data_root / "snapshots" / f"{snapshot['id']}.tar"
    retained = {}
    with tarfile.open(snapshot_path) as archive:
        for member in archive.getmembers():
            if member.isfile() and Path(member.name).name in {
                "maintenance-independent.txt",
                "maintenance-install-count.txt",
                "maintenance-failure-count.txt",
            }:
                retained[Path(member.name).name] = archive.extractfile(member).read().decode()
    assert retained == {
        "maintenance-independent.txt": "workspace edit\n",
        "maintenance-install-count.txt": "install\n",
        "maintenance-failure-count.txt": "attempt\n",
    }, retained
    assert secret not in json.dumps(saved)
    if peer is not None:
        snapshot_bytes = snapshot_path.read_bytes()
        assert peer.secret.encode() not in snapshot_bytes
        assert peer.setup_access.password.encode() not in snapshot_bytes
    report["maintenance_snapshot"] = {
        "id": snapshot["id"],
        "size": snapshot_path.stat().st_size,
        "sha256": hashlib.sha256(snapshot_path.read_bytes()).hexdigest(),
        "retained": retained,
        "preservation": preservation_receipts(saved),
    }
    allocation = json.loads(allocation_path.read_text())
    assert allocation["request_state"] == "deleted"
    assert allocation["stop_result"]["status"] == "confirmed-deleted"
    report["maintenance_allocation_closed"] = allocation
    for kind, identifiers in ((client.containers, [container_id]), (client.volumes, volumes)):
        for identifier in identifiers:
            try:
                kind.get(identifier)
            except docker.errors.NotFound:
                continue
            raise AssertionError("owned maintenance resource survived close: " + identifier)
    if peer is None:
        assert not vault.is_unlocked
    report["checks"].extend(
        [
            f"real {'offline' if peer is None else 'HTTPS ForcedProxy'} pip install and subsequent import in the same Docker generation and execution plan",
            "maintenance retains independent workspace bytes, original absolute deadline and cumulative input budget",
            "old parent/child process identities are absent and old RUN/Provider consumers are rejected",
            "nonzero exit 7 locks maintenance; rejected retry and close snapshot retain exactly one failure attempt",
            "close saves a snapshot separately from artifacts/export and deletes the exact allocated container and volumes",
        ]
    )

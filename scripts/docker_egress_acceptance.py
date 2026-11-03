"""Production Docker/Gate/Vault phase, leak, kernel-egress and process-death proof."""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import os
import re
import ssl
import subprocess
import sys
import tarfile
import tempfile
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABEL = "koder.egress-acceptance"


def private_json(path, value):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w") as stream:
        json.dump(value, stream)


def absent(payload, secrets):
    data = payload if isinstance(payload, bytes) else repr(payload).encode()
    return all(secret.encode() not in data for secret in secrets)


async def child(base, params_path, ready_path):
    from types import SimpleNamespace

    import docker
    from agents import Runner
    from agents.testing import ScriptedModel, assistant_message, function_call

    from koder_agent.auth.vault import CredentialRecord, SecretRef, SecretStore, UnlockSource
    from koder_agent.core.session import EnhancedSQLiteSession
    from koder_agent.harness.permissions.modes import PermissionMode
    from koder_agent.harness.permissions.service import PermissionService
    from koder_agent.harness.sandbox.control import SandboxControlRuntime
    from koder_agent.harness.sandbox.egress import EgressGate
    from koder_agent.harness.sandbox.sdk_binding import ManagedSandbox
    from koder_agent.tools.permission_context import set_tool_permission_context

    params = json.loads(params_path.read_text())
    secrets = tuple(params["secrets"].values())
    origin = base / "project"
    origin.mkdir()
    (origin / "work.txt").write_text("synthetic project input\n")
    history = EnhancedSQLiteSession("egress-proof", db_path=base / "history.sqlite")
    vault = SecretStore(base / "vault/vault.enc")
    await vault.unlock(UnlockSource.passphrase(b"synthetic egress passphrase"))
    for name, value in params["secrets"].items():
        await vault.put(CredentialRecord(SecretRef("fixture/" + name), value))
    controls = SandboxControlRuntime(audit_path=base / "audit.sqlite", vault=vault)

    async def resolve(host, port):
        return ("127.0.0.1",)

    controls._egress = EgressGate(
        vault,
        ssl_context=ssl.create_default_context(cafile=params["certificate"]),
        resolver=resolve,
    )

    async def allow(*args):
        return True

    set_tool_permission_context(
        PermissionService.default(workspace_root=origin, mode=PermissionMode.BYPASS), approver=allow
    )
    port = params["port"]

    def rule(host):
        return {
            "id": host,
            "host": host,
            "port": port,
            "methods": ["GET"],
            "allowedNetworks": ["127.0.0.1/32"],
        }

    stage = {
        "mode": "restricted",
        "allowedHosts": ["api.test", "host.test"],
        "rules": [rule("api.test"), rule("host.test")],
    }
    curl_code = (
        "import os,subprocess,time;assert subprocess.check_output(['curl','--fail','--silent','--max-time','5','-H','Authorization: Bearer '+os.environ['TOKEN'],"
        + repr(f"https://api.test:{port}/setup")
        + "])==b'verified';time.sleep(.5)"
    )
    curl_code += (
        ";from pathlib import Path;Path('direct-copy.txt').write_text(os.environ['DIRECT_COMPAT'])"
    )
    runtime = await ManagedSandbox.from_settings(
        origin=origin,
        history=history,
        control_runtime=controls,
        allowed_tools=[
            SimpleNamespace(name=n)
            for n in ("run_shell", "shell_output", "read_file", "write_file", "web_fetch")
        ],
        data_root=base / "runtime",
        overrides={
            "enabled": True,
            "version": 1,
            "backend": "docker",
            "clientOptions": {"image": params["image"], "labels": {LABEL: params["run_id"]}},
            "manifest": {"environment": {"value": {"DIRECT_COMPAT": params["direct"]}}},
            "network": {**stage, "transport": "proxy", "setup": stage},
            "credentials": {
                "bindings": [
                    {
                        "id": "sandbox-token",
                        "kind": "sandbox_env",
                        "source": {"secretRef": "vault://fixture/sandbox"},
                        "env": "TOKEN",
                        "allowedHosts": ["api.test"],
                        "phases": ["setup", "run"],
                    },
                    {
                        "id": "host-token",
                        "kind": "host_auth",
                        "source": {"secretRef": "vault://fixture/host"},
                        "allowedHosts": ["host.test"],
                        "phases": ["run"],
                    },
                ]
            },
            "bootstrap": {
                "steps": [
                    {"kind": "command", "network": "proxy", "argv": ["python3", "-c", curl_code]}
                ]
            },
        },
    )
    api = docker.from_env()
    captured = {}
    samples = []
    proc_code = "from pathlib import Path;import base64,json\ndef read(p):\n try:return base64.b64encode(p.read_bytes()).decode()\n except OSError:return ''\nprint(json.dumps({kind:[read(p) for p in Path('/proc').glob('[0-9]*/'+kind)] for kind in ('environ','cmdline')}))"

    async def sample():
        container = api.containers.get(runtime.backend_control.created_container.id)
        result = await asyncio.to_thread(
            container.exec_run, ["python3", "-I", "-c", proc_code], user="root", environment={}
        )
        assert result.exit_code == 0
        import base64

        values = json.loads(result.output)
        samples.append(
            {
                name: b"\n".join(base64.b64decode(value) for value in entries)
                for name, entries in values.items()
            }
        )

    original = runtime._run_bootstrap

    async def bootstrap():
        captured["setup"] = await runtime.phase_environment()
        task = asyncio.create_task(original())
        try:
            while not task.done():
                await sample()
                await asyncio.sleep(0.05)
            await task
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    runtime._run_bootstrap = bootstrap
    await runtime.prepare()
    container = api.containers.get((await runtime.workspace.start()).state.container_id)
    phase = await runtime.phase_environment()
    assert captured["setup"]["HTTPS_PROXY"] != phase["HTTPS_PROXY"]
    old = await asyncio.to_thread(
        container.exec_run,
        [
            "sh",
            "-c",
            f'curl --silent --max-time 3 --write-out "%{{http_connect}}" -H "Authorization: Bearer $TOKEN" https://api.test:{port}/old',
        ],
        environment=captured["setup"],
    )
    assert old.exit_code != 0 and old.output.endswith(b"407")
    assert await runtime.files._read_bytes("repo/direct-copy.txt") == params["direct"].encode()
    from koder_agent.harness.commands.sandbox_control import network_summary

    exposure = network_summary(runtime)
    assert "declared literal=1" in exposure and "visible in compute" in exposure
    assert "does not remove values already copied into compute" in exposure
    assert params["direct"] not in exposure and absent(exposure, secrets)
    model = ScriptedModel(
        [
            [
                function_call(
                    "exec_command",
                    {
                        "cmd": f'curl --fail --silent --max-time 5 -H "Authorization: Bearer $TOKEN" https://api.test:{port}/run'
                    },
                    call_id="curl-run",
                )
            ],
            [
                function_call(
                    "web_fetch",
                    {"url": f"https://host.test:{port}/host", "prompt": "Return the response"},
                    call_id="host-auth",
                )
            ],
            [assistant_message("Synthetic egress verified")],
        ]
    )
    agent = runtime.agent(name="egress-proof", model=model, tools=runtime.tools)
    task = asyncio.create_task(
        Runner.run(agent, "Exercise both credential paths", run_config=await runtime.run_config())
    )
    try:
        while not task.done():
            await sample()
            await asyncio.sleep(0.05)
        result = await task
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    await runtime.capture_result(result, agent=agent)
    assert "verified" in repr(model.calls)
    await runtime.snapshot()
    await runtime.control._record("acceptance_checkpoint", "success")
    scanned = {
        "model": absent(model.calls, secrets),
        "argv": all(absent(s["cmdline"], secrets) for s in samples),
        "compute_env": all(absent(s["environ"], secrets) for s in samples),
        "state": True,
        "snapshot": True,
        "audit": True,
    }
    counts = {
        "model_calls": len(model.calls),
        "process_samples": len(samples),
        "state_files": 0,
        "snapshot_archives": 0,
        "snapshot_members": 0,
        "audit_files": 0,
    }
    for path in (base / "runtime").rglob("*"):
        if not path.is_file():
            continue
        if path.suffix == ".tar":
            counts["snapshot_archives"] += 1
            scanned["snapshot"] &= absent(path.read_bytes(), secrets)
            with tarfile.open(path) as archive:
                for member in archive:
                    if member.isfile():
                        counts["snapshot_members"] += 1
                        scanned["snapshot"] &= absent(archive.extractfile(member).read(), secrets)
        else:
            counts["state_files"] += 1
            scanned["state"] &= absent(path.read_bytes(), secrets)
    for path in base.glob("audit.sqlite*"):
        counts["audit_files"] += 1
        scanned["audit"] &= absent(path.read_bytes(), secrets)
    assert all(counts.values()), counts
    assert all(scanned.values()), {key: value for key, value in scanned.items() if not value}
    report = {
        "passed": True,
        "scans": scanned,
        "process_samples": len(samples),
        "surface_counts": counts,
        "proxy_loopback_only": all(
            sock.getsockname()[0] == "127.0.0.1" for sock in runtime.proxy._server.sockets
        ),
        "setup_old_proxy_status": 407,
        "phase_changed": True,
        "direct_exposure": {
            "source": "manifest.literal",
            "real_value_delivered": True,
            "copy_retained_after_setup_proxy_revocation": True,
            "summary_warns_about_exposure": True,
            "summary_hides_value": True,
        },
    }
    assert report["proxy_loopback_only"]
    private_json(
        ready_path,
        {
            "container": container.id,
            "owner": runtime.control.identity.generation,
            "phase": phase,
            "report": report,
            "port": port,
        },
    )
    print("READY", flush=True)
    assert await asyncio.to_thread(sys.stdin.readline) == "EXIT\n"
    os._exit(0)


def make_tls(base):
    from datetime import datetime, timedelta, timezone

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    key = ec.generate_private_key(ec.SECP256R1())
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "api.test")])
    now = datetime.now(timezone.utc)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(days=1))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(
            x509.SubjectAlternativeName([x509.DNSName("api.test"), x509.DNSName("host.test")]),
            critical=False,
        )
        .sign(key, hashes.SHA256())
    )
    certificate = base / "upstream.pem"
    private = base / "upstream-key.pem"
    certificate.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    private.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    private.chmod(0o600)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(certificate, private)
    return certificate, context


async def verify(base, image, report):
    import docker
    import h11

    api = docker.from_env()
    observed = []
    process = None
    ipv6_network = None
    certificate, tls = make_tls(base)

    async def upstream(reader, writer):
        protocol = h11.Connection(h11.SERVER)
        request = None
        try:
            while True:
                event = protocol.next_event()
                if event is h11.NEED_DATA:
                    data = await reader.read(16384)
                    if not data:
                        return
                    protocol.receive_data(data)
                elif isinstance(event, h11.Request):
                    request = event
                elif isinstance(event, h11.EndOfMessage):
                    observed.append((request.target, dict(request.headers)))
                    await asyncio.sleep(0.25)
                    writer.write(
                        protocol.send(
                            h11.Response(status_code=200, headers=[(b"Content-Length", b"8")])
                        )
                        + protocol.send(h11.Data(data=b"verified"))
                        + protocol.send(h11.EndOfMessage())
                    )
                    await writer.drain()
                    return
        finally:
            writer.close()
            await writer.wait_closed()

    server = await asyncio.start_server(upstream, "127.0.0.1", 0, ssl=tls)
    port = server.sockets[0].getsockname()[1]
    run_id = uuid.uuid4().hex
    secrets = {name: "synthetic-" + name + "-" + uuid.uuid4().hex for name in ("sandbox", "host")}
    direct = "synthetic-direct-" + uuid.uuid4().hex
    params = base / "private-params.json"
    ready = base / "private-ready.json"
    private_json(
        params,
        {
            "image": image,
            "run_id": run_id,
            "port": port,
            "certificate": str(certificate),
            "secrets": secrets,
            "direct": direct,
        },
    )
    report.update(run_id=run_id, checks=[])
    try:
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            str(Path(__file__).resolve()),
            "--child",
            str(base),
            str(params),
            str(ready),
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        line = await asyncio.wait_for(process.stdout.readline(), timeout=90)
        if line != b"READY\n":
            _, stderr = await process.communicate()
            raise RuntimeError("child failed: " + stderr.decode(errors="replace")[-2500:])
        state = json.loads(ready.read_text())
        report.update(state["report"])
        report["container_id"] = state["container"]
        container = api.containers.get(state["container"])
        assert (container.labels or {}).get(LABEL) == run_id
        by_path = {path: headers for path, headers in observed}
        for path in (b"/setup", b"/run"):
            assert by_path[path][b"authorization"] == ("Bearer " + secrets["sandbox"]).encode()
        assert by_path[b"/host"][b"authorization"] == ("Bearer " + secrets["host"]).encode()
        assert b"/old" not in by_path and all(
            b"proxy-authorization" not in headers for _, headers in observed
        )
        report["checks"] += [
            "V03 both real Vault sentinels absent from actual model requests, process argv/env, audit, state and snapshot",
            "C03 real SETUP and RUN curl succeed with host secret injection; old SETUP proxy credential receives 407",
            "V04 explicit manifest literal reaches compute and survives SETUP proxy revocation; operator summary states exposure without showing the value",
        ]

        async def execute(argv, **kwargs):
            return await asyncio.to_thread(container.exec_run, argv, **kwargs)

        async def drops(program):
            result = await execute(
                ["/usr/sbin/" + program, "-w", "2", "-nvx", "-L", "OUTPUT"], privileged=True
            )
            assert result.exit_code == 0
            text = result.output.decode()
            policy = int(re.search(r"policy DROP (\d+) packets", text)[1])
            rules = sum(
                int(line.split()[0])
                for line in text.splitlines()
                if len(line.split()) > 2 and line.split()[2] == "DROP"
            )
            return policy + rules

        from urllib.parse import urlsplit

        proxy = urlsplit(state["phase"]["HTTPS_PROXY"])
        host = proxy.hostname
        # Attach one internal test network so IPv6 actually has a route. The
        # production adapter's firewall remains unchanged and must drop it.
        prefix = "fd42:" + run_id[:4] + ":" + run_id[4:8] + "::"
        ipv6_network = api.networks.create(
            "koder-ipv6-" + run_id,
            driver="bridge",
            internal=True,
            enable_ipv6=True,
            ipam=docker.types.IPAMConfig(
                pool_configs=[docker.types.IPAMPool(subnet=prefix + "/64")]
            ),
            labels={LABEL: run_id},
        )
        ipv6_network.connect(container)
        container.reload()
        assert container.attrs["NetworkSettings"]["Networks"][ipv6_network.name][
            "GlobalIPv6Address"
        ]
        probes = {
            "ipv4": (
                "iptables",
                "s=socket.socket();s.settimeout(.5);s.connect(("
                + repr(host)
                + ","
                + str(port)
                + "))",
            ),
            "ipv6": (
                "ip6tables",
                "s=socket.socket(socket.AF_INET6);s.settimeout(.5);s.connect(("
                + repr(prefix + "ff")
                + ",443))",
            ),
            "dns": ("iptables", "socket.getaddrinfo('koder-" + run_id + ".example.com',443)"),
            "udp": (
                "iptables",
                "s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);s.settimeout(.5);s.sendto(b'synthetic',("
                + repr(host)
                + ",9));s.recv(16)",
            ),
        }
        network = {}
        for name, (program, action) in probes.items():
            before = await drops(program)
            code = (
                "import socket,json\ntry:\n "
                + action
                + "\n print(json.dumps({'connected':True}))\nexcept OSError as e:print(json.dumps({'connected':False,'errno':e.errno,'type':type(e).__name__}))"
            )
            result = await execute(
                ["python3", "-I", "-c", code], environment={"RES_OPTIONS": "attempts:1 timeout:1"}
            )
            result_value = json.loads(result.output)
            delta = await drops(program) - before
            assert not result_value["connected"] and delta > 0, (name, result_value, delta)
            network[name] = {"drop_packets": delta, **result_value}
        before = await drops("iptables")
        cleared = await execute(
            [
                "env",
                "-i",
                "PATH=/usr/bin:/bin",
                "curl",
                "--noproxy",
                "*",
                "--silent",
                "--max-time",
                "1",
                "--resolve",
                f"api.test:{port}:{host}",
                f"https://api.test:{port}/bypass",
            ]
        )
        delta = await drops("iptables") - before
        assert cleared.exit_code != 0 and delta > 0
        network["proxy_environment_cleared"] = {
            "exit_code": cleared.exit_code,
            "drop_packets": delta,
        }
        tamper = await execute(["/usr/sbin/iptables", "-F"])
        assert tamper.exit_code != 0
        report["network_negative_probes"] = network
        ipv6_network.disconnect(container)
        ipv6_network.remove()
        ipv6_network = None
        report["checks"].append(
            "N02 production adapter IPv4 IPv6 DNS UDP and cleared-proxy attempts hit measured kernel DROP counters; unprivileged firewall edit refused"
        )

        curl = [
            "sh",
            "-c",
            f'curl --fail --silent --max-time 3 -H "Authorization: Bearer $TOKEN" https://api.test:{port}/death',
        ]
        before = await execute(curl, environment=state["phase"])
        assert before.exit_code == 0 and before.output == b"verified"
        process.stdin.write(b"EXIT\n")
        await process.stdin.drain()
        assert await asyncio.wait_for(process.wait(), timeout=5) == 0
        after = await execute(curl, environment=state["phase"])
        container.reload()
        assert container.status == "running" and after.exit_code != 0
        stream, _ = await asyncio.to_thread(
            container.get_archive, "/workspace/repo/direct-copy.txt"
        )
        archive_bytes = await asyncio.to_thread(lambda: b"".join(stream))
        with tarfile.open(fileobj=io.BytesIO(archive_bytes)) as archive:
            assert archive.extractfile(archive.getmembers()[0]).read() == direct.encode()
        report["direct_exposure"]["copy_retained_after_proxy_process_death"] = True
        reader, writer = await asyncio.open_connection(
            "127.0.0.1",
            port,
            ssl=ssl.create_default_context(cafile=certificate),
            server_hostname="api.test",
        )
        writer.write(b"GET /still-alive HTTP/1.1\r\nHost: api.test\r\nConnection: close\r\n\r\n")
        await writer.drain()
        assert b"200" in await reader.read(1024)
        writer.close()
        await writer.wait_closed()
        report["process_death"] = {
            "child_exited": True,
            "guest_before_exit": 0,
            "guest_after_exit": after.exit_code,
            "docker_compute_still_running": True,
            "upstream_still_alive": True,
        }
        report["checks"].append(
            "S02 creating Koder/proxy process os._exit makes real guest proxy access fail while controlled TLS upstream and Docker compute remain alive"
        )
        report["passed"] = True
    finally:
        if process and process.returncode is None:
            process.kill()
            await process.wait()
        cleaned = []
        for container in api.containers.list(all=True, filters={"label": LABEL + "=" + run_id}):
            assert container.labels.get(LABEL) == run_id
            owner = container.labels["io.koder.workspace-control"]
            volumes = [
                item["Name"]
                for item in container.attrs.get("Mounts", [])
                if item["Type"] == "volume"
            ]
            identity = container.id
            container.remove(force=True, v=True)
            for name in volumes:
                volume = api.volumes.get(name)
                assert volume.attrs["Labels"]["io.koder.workspace-control"] == owner
                volume.remove(force=True)
                try:
                    api.volumes.get(name)
                except docker.errors.NotFound:
                    pass
                else:
                    raise AssertionError("owned volume remained after cleanup")
            cleaned.append(identity)
        report["cleaned_container_ids"] = cleaned
        report["cleanup_confirmed"] = not api.containers.list(
            all=True, filters={"label": LABEL + "=" + run_id}
        )
        if ipv6_network is not None:
            ipv6_network.remove()
        report["ipv6_test_network_removed"] = not api.networks.list(
            filters={"label": LABEL + "=" + run_id}
        )
        assert report["ipv6_test_network_removed"]
        server.close()
        await server.wait_closed()
        api.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default="koder-sandbox-control:acceptance")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    host = (
        os.environ.get("DOCKER_HOST")
        or subprocess.check_output(
            ["docker", "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"], text=True
        ).strip()
    )
    if not host.startswith("unix://"):
        parser.error("local Docker socket required")
    report = {"passed": False}
    with tempfile.TemporaryDirectory(prefix="koder-egress-proof-") as directory:
        base = Path(directory)
        for name in ("home", "config", "cache", "data", "tmp"):
            (base / name).mkdir()
        os.environ.clear()
        os.environ.update(
            HOME=str(base / "home"),
            XDG_CONFIG_HOME=str(base / "config"),
            XDG_CACHE_HOME=str(base / "cache"),
            XDG_DATA_HOME=str(base / "data"),
            TMPDIR=str(base / "tmp"),
            PATH="/usr/local/bin:/usr/bin:/bin",
            DOCKER_HOST=host,
            OPENAI_AGENTS_DISABLE_TRACING="1",
            LITELLM_LOCAL_MODEL_COST_MAP="True",
            PYTHON_DOTENV_DISABLED="1",
        )
        os.chdir(base)
        try:
            asyncio.run(verify(base, args.image, report))
        except Exception as error:
            report["passed"] = False
            report["error_type"] = type(error).__name__
            report["error"] = str(error)
            if (base / "private-params.json").exists():
                private_values = json.loads((base / "private-params.json").read_text())
                for value in (*private_values["secrets"].values(), private_values["direct"]):
                    report["error"] = report["error"].replace(value, "[synthetic-redacted]")
            if (base / "private-ready.json").exists():
                for value in json.loads((base / "private-ready.json").read_text())[
                    "phase"
                ].values():
                    if isinstance(value, str) and value:
                        report["error"] = report["error"].replace(
                            value, "[phase-capability-redacted]"
                        )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] and report.get("cleanup_confirmed") else 1


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))
    if len(sys.argv) == 5 and sys.argv[1] == "--child":
        asyncio.run(child(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])))
    else:
        raise SystemExit(main())

"""Real Docker/curl phase-credential continuity with synthetic secrets only."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


async def verify(base, image, hold):
    import ssl
    from datetime import datetime, timedelta, timezone
    from types import SimpleNamespace

    import docker
    import h11
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    from koder_agent.auth.vault import CredentialRecord, SecretRef, SecretStore, UnlockSource
    from koder_agent.core.session import EnhancedSQLiteSession
    from koder_agent.harness.permissions.modes import PermissionMode
    from koder_agent.harness.permissions.service import PermissionService
    from koder_agent.harness.sandbox.control import SandboxControlRuntime
    from koder_agent.harness.sandbox.egress import EgressGate
    from koder_agent.harness.sandbox.sdk_binding import ManagedSandbox
    from koder_agent.tools.permission_context import (
        reset_tool_permission_context,
        set_tool_permission_context,
    )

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
        .add_extension(x509.SubjectAlternativeName([x509.DNSName("api.test")]), critical=False)
        .sign(key, hashes.SHA256())
    )
    certificate, private = base / "server.pem", base / "server-key.pem"
    certificate.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    private.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    private.chmod(0o600)
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(certificate, private)
    observed = []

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
                    observed.append(dict(request.headers))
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
    vault = SecretStore(base / "vault/vault.enc")
    await vault.unlock(UnlockSource.passphrase(b"synthetic continuity passphrase"))
    secret = "synthetic-business-" + uuid.uuid4().hex
    await vault.put(CredentialRecord(SecretRef("fixture/key"), secret))
    control_runtime = SandboxControlRuntime(audit_path=base / "audit.sqlite", vault=vault)

    async def resolve(host, target_port):
        return ("127.0.0.1",)

    control_runtime._egress = EgressGate(
        vault, ssl_context=ssl.create_default_context(cafile=certificate), resolver=resolve
    )
    origin = base / "project"
    origin.mkdir()
    history = EnhancedSQLiteSession("continuity", db_path=base / "history.sqlite")

    async def allow(*args):
        return True

    token = set_tool_permission_context(
        PermissionService.default(workspace_root=origin, mode=PermissionMode.BYPASS), approver=allow
    )
    runtime = None
    api = docker.from_env()
    report = {"passed": False, "checks": [], "hold_seconds": hold}
    container_id = None
    try:
        runtime = await ManagedSandbox.from_settings(
            origin=origin,
            history=history,
            control_runtime=control_runtime,
            allowed_tools=[
                SimpleNamespace(name=name)
                for name in ("run_shell", "shell_output", "read_file", "write_file")
            ],
            data_root=base / "runtime",
            overrides={
                "enabled": True,
                "version": 1,
                "backend": "docker",
                "clientOptions": {"image": image},
                "network": {
                    "mode": "restricted",
                    "transport": "proxy",
                    "allowedHosts": ["api.test"],
                    "rules": [
                        {
                            "id": "fixture",
                            "host": "api.test",
                            "port": port,
                            "methods": ["GET"],
                            "allowedNetworks": ["127.0.0.1/32"],
                        }
                    ],
                },
                "credentials": {
                    "bindings": [
                        {
                            "id": "token",
                            "kind": "sandbox_env",
                            "source": {"secretRef": "vault://fixture/key"},
                            "env": "TOKEN",
                            "allowedHosts": ["api.test"],
                            "phases": ["run"],
                        }
                    ]
                },
            },
        )
        await runtime.run_config()
        container_id = (await runtime.workspace.start()).state.container_id
        phase = await runtime.phase_environment()
        script = (
            "import os,subprocess,time; args=['curl','--fail','--silent','--max-time','10','-H','Authorization: Bearer '+os.environ['TOKEN'],"
            + repr(f"https://api.test:{port}/")
            + "]; assert subprocess.check_output(args)==b'verified'; print('FIRST',flush=True); time.sleep("
            + str(hold)
            + "); assert subprocess.check_output(args)==b'verified'; print('SECOND',flush=True)"
        )
        import shlex

        started = time.monotonic()
        result = json.loads(
            await runtime._command(
                shlex.join(["python3", "-c", script]), None, False, 1000, 2000, hold + 45
            )
        )
        output = result.get("output", "")
        while result.get("session_id") is not None and result.get("exit_code") is None:
            tool = next(tool for tool in runtime.tools if tool.name == "write_stdin")
            result = json.loads(
                await tool.on_invoke_tool(
                    None, json.dumps({"session_id": result["session_id"], "yield_time_ms": 1000})
                )
            )
            output += result.get("output", "")
            if time.monotonic() - started > hold + 40:
                raise AssertionError("continuity command did not finish")
        elapsed = time.monotonic() - started
        assert result["exit_code"] == 0 and "FIRST" in output and "SECOND" in output
        assert elapsed >= hold and len(observed) == 2
        assert all(
            item.get(b"authorization") == f"Bearer {secret}".encode()
            and b"proxy-authorization" not in item
            for item in observed
        )
        assert phase == await runtime.phase_environment()
        assert secret not in script and all(secret not in value for value in phase.values())
        report.update(
            passed=True,
            elapsed_seconds=elapsed,
            checks=[
                "same real curl process environment after >120 seconds",
                "two verified TLS upstream requests",
                "host-only secret injection",
                "stable phase credentials",
            ],
        )
    finally:
        if runtime is not None:
            await runtime.aclose()
        await control_runtime.aclose()
        server.close()
        await server.wait_closed()
        history.close()
        reset_tool_permission_context(token)
        if container_id:
            try:
                api.containers.get(container_id)
            except docker.errors.NotFound:
                report["checks"].append("owned container deletion confirmed")
            else:
                api.containers.get(container_id).remove(force=True)
                raise AssertionError("normal cleanup left a container")
        api.close()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default="koder-sandbox-control:acceptance")
    parser.add_argument("--hold-seconds", type=int, default=125)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    host = (
        os.environ.get("DOCKER_HOST")
        or subprocess.check_output(
            ["docker", "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"], text=True
        ).strip()
    )
    if not host.startswith("unix://") or args.hold_seconds < 121:
        parser.error("requires a local Docker socket and hold >120 seconds")
    with tempfile.TemporaryDirectory(prefix="koder-continuity-") as directory:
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
        sys.path.insert(0, str(ROOT))
        try:
            report = asyncio.run(verify(base, args.image, args.hold_seconds))
        except Exception as error:
            report = {"passed": False, "error": f"{type(error).__name__}: {error}"}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

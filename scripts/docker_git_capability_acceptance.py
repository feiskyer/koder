"""Real Docker HTTPS Git packages, Skills/MCP, frozen recovery and proxy proof."""

from __future__ import annotations

import argparse
import asyncio
import base64
import copy
import hashlib
import json
import math
import os
import shutil
import ssl
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
from contextlib import nullcontext
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
LABEL = "koder.git-capability-acceptance"
PEER = r"""
import json, os, sys
from pathlib import Path
root = Path(__file__).parent
with Path("git-mcp-startups.jsonl").open("a") as out:
    out.write(json.dumps({"pid": os.getpid(), "root": str(root)}) + "\n")
for line in sys.stdin:
    request = json.loads(line)
    method = request.get("method")
    if method == "initialize":
        result = {"protocolVersion":"2025-11-25", "capabilities":{"tools":{}}, "serverInfo":{"name":"git-fixture", "version":"1"}}
    elif method == "tools/list":
        result = {"tools":[{"name":"version", "description":"Read this Git package version", "inputSchema":{"type":"object", "properties":{}}}]}
    elif method == "tools/call":
        result = {"content":[{"type":"text", "text": json.dumps({"version":(root / "version.txt").read_text(), "root":str(root)})}]}
    elif "id" not in request:
        continue
    else:
        result = {}
    print(json.dumps({"jsonrpc":"2.0", "id":request["id"], "result":result}), flush=True)
"""


def git(source, *arguments):
    return (
        subprocess.run(["git", *arguments], cwd=source, check=True, capture_output=True, timeout=30)
        .stdout.decode()
        .strip()
    )


def fixture(base, secret, *, application=False):
    """The host server exports only a fresh synthetic repository."""
    from datetime import datetime, timedelta, timezone

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    source, repositories = base / "git-source", base / "git-http"
    source.mkdir()
    repositories.mkdir()
    git(source, "init", "-b", "main")
    package = source / "library/git-fixture"
    package.mkdir(parents=True)
    (package / "server.py").write_text(PEER)
    (package / "prepare.py").write_text(
        "import sys\nfrom pathlib import Path\n"
        "assert Path('version.txt').read_text() == 'version-one'\n"
        "marker = Path(sys.argv[1])\n"
        "marker.write_text((marker.read_text() if marker.exists() else '') + 'prepared\\n')\n"
    )
    (package / "assets").mkdir()
    (package / "assets/asset.bin").write_bytes(b"git-asset\x00\xff\n")
    (package / ".env").write_text("EXCLUDED_SYNTHETIC=private\n")
    (package / ".mcp.json").write_text('{"mcpServers":{"untrusted":{"command":"false"}}}\n')

    def commit(version):
        (package / "version.txt").write_text(version)
        (package / "SKILL.md").write_text(
            "---\nname: git-fixture\ndescription: Frozen Git package acceptance\n"
            "allowed-tools: [read_file]\n---\nGit package " + version + "\n"
        )
        git(source, "add", ".")
        git(
            source,
            "-c",
            "user.name=Synthetic fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "commit",
            "-m",
            version,
        )
        return git(source, "rev-parse", "HEAD")

    first = commit("version-one")
    second = commit("version-two")
    application_revisions = None
    if application:
        (package / "editor.txt").write_text("unchanged host editor file\n")
        revisions = []
        for version in ("version-one", "version-two", "version-three"):
            (package / "assets/asset.bin").write_bytes(
                b"git-asset-" + version.encode() + b"\x00\xff\n"
            )
            revisions.append(commit(version))
        application_revisions = SimpleNamespace(
            first=revisions[0], second=revisions[1], third=revisions[2]
        )
    bare = repositories / "fixture.git"
    git(source, "clone", "--bare", str(source), str(bare))

    def select(revision):
        git(source, "--git-dir", str(bare), "update-ref", "refs/heads/main", revision)
        git(source, "--git-dir", str(bare), "update-server-info")

    select(first)
    backend = Path(git(source, "--exec-path")) / "git-http-backend"
    assert backend.is_file(), "git-http-backend is required for the HTTPS fixture"
    key = ec.generate_private_key(ec.SECP256R1())
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "git.test")])
    now = datetime.now(timezone.utc)
    certificate = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=1))
        .not_valid_after(now + timedelta(days=1))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(x509.SubjectAlternativeName([x509.DNSName("git.test")]), critical=False)
        .sign(key, hashes.SHA256())
    )
    cert, private = base / "fixture.pem", base / "fixture-key.pem"
    cert.write_bytes(certificate.public_bytes(serialization.Encoding.PEM))
    private.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    private.chmod(0o600)
    observed = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_):
            pass

        def serve_git(self):
            # Keep fetch active long enough to inspect the real compute process.
            time.sleep(0.1)
            authenticated = self.headers.get("Authorization") == "Bearer " + secret
            observed.append(
                {
                    "method": self.command,
                    "path": self.path,
                    "authenticated": authenticated,
                    "proxy_auth_forwarded": "Proxy-Authorization" in self.headers,
                }
            )
            if not authenticated:
                self.send_response(401)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            parsed = urlsplit(self.path)
            size = int(self.headers.get("Content-Length", "0"))
            assert size <= 1024 * 1024, "fixture request exceeded its bound"
            environment = {
                **os.environ,
                "GIT_PROJECT_ROOT": str(repositories),
                "GIT_HTTP_EXPORT_ALL": "1",
                "REQUEST_METHOD": self.command,
                "PATH_INFO": parsed.path,
                "QUERY_STRING": parsed.query,
                "CONTENT_TYPE": self.headers.get("Content-Type", ""),
                "CONTENT_LENGTH": str(size),
                "HTTP_GIT_PROTOCOL": self.headers.get("Git-Protocol", ""),
            }
            response = subprocess.run(
                [str(backend)],
                input=self.rfile.read(size),
                env=environment,
                check=True,
                capture_output=True,
                timeout=10,
            ).stdout
            headers, separator, body = response.partition(b"\r\n\r\n")
            assert separator, "git-http-backend returned invalid CGI headers"
            fields = [line.decode().split(":", 1) for line in headers.splitlines()]
            status = next(
                (int(value.strip().split()[0]) for key, value in fields if key.lower() == "status"),
                200,
            )
            self.send_response(status)
            for name, value in fields:
                if name.lower() not in {"status", "content-length"}:
                    self.send_header(name, value.strip())
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        do_GET = serve_git  # noqa: N815
        do_POST = serve_git  # noqa: N815

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(cert, private)
    server.socket = tls.wrap_socket(server.socket, server_side=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return SimpleNamespace(
        server=server,
        thread=thread,
        certificate=cert,
        observed=observed,
        first=first,
        second=second,
        application=application_revisions,
        select=select,
    )


async def verify(base, image, report, cases, transport="proxy"):
    import docker
    from agents import Runner
    from agents.testing import ScriptedModel, assistant_message, function_call

    from koder_agent.agentic.agent import create_dev_agent
    from koder_agent.auth.vault import CredentialRecord, SecretRef, SecretStore, UnlockSource
    from koder_agent.core.session import EnhancedSQLiteSession
    from koder_agent.harness.agents.runtime_context import agent_session_scope
    from koder_agent.harness.commands.sandbox_control import (
        input_refresh_command,
        maintenance_command,
    )
    from koder_agent.harness.permissions.modes import PermissionMode
    from koder_agent.harness.permissions.service import PermissionService
    from koder_agent.harness.sandbox.backend_control import prepare_backend_plan
    from koder_agent.harness.sandbox.control import Phase, SandboxControlRuntime
    from koder_agent.harness.sandbox.egress import EgressGate
    from koder_agent.harness.sandbox.git_refresh import validate_git_fetch
    from koder_agent.harness.sandbox.policy import SandboxPolicy
    from koder_agent.harness.sandbox.sdk_binding import ManagedSandbox
    from koder_agent.mcp.server_config import MCPServerConfig, MCPServerType
    from koder_agent.tools.permission_context import (
        reset_tool_permission_context,
        set_tool_permission_context,
    )

    secret = "synthetic-git-" + uuid.uuid4().hex
    upstream = fixture(base, secret, application=bool({"application", "preparation"} & set(cases)))
    port = upstream.server.server_port
    api = docker.from_env()
    report["image_id"] = api.images.get(image).id
    vault = SecretStore(base / "vault/vault.enc")
    await vault.unlock(UnlockSource.passphrase(b"synthetic Git acceptance passphrase"))
    await vault.put(CredentialRecord(SecretRef("fixture/git"), secret))
    controls = SandboxControlRuntime(audit_path=base / "audit.sqlite", vault=vault)

    async def resolve(host, target_port):
        assert host == "git.test" and target_port == port
        return ("127.0.0.1",)

    controls._egress = EgressGate(
        vault,
        ssl_context=ssl.create_default_context(cafile=upstream.certificate),
        resolver=resolve,
    )
    origin = base / "project"
    origin.mkdir()
    (origin / "input.txt").write_text("synthetic project\n")

    async def allow(*_):
        return True

    token = set_tool_permission_context(
        PermissionService.default(workspace_root=origin, mode=PermissionMode.BYPASS), approver=allow
    )
    allowed = [
        SimpleNamespace(name=name)
        for name in (
            "get_skill",
            "read_file",
            "run_shell",
            "shell_output",
            "write_file",
            "edit_file",
        )
    ]
    settings = {
        "enabled": True,
        "version": 1,
        "backend": "docker",
        "clientOptions": {"image": image, "labels": {LABEL: report["run_id"]}},
        "skills": {"inherit": False},
        "memory": False,
        "network": {
            "mode": "disabled",
            "transport": transport,
            "setup": {
                "mode": "restricted",
                "allowedHosts": ["git.test"],
                "rules": [
                    {
                        "id": "git-fixture",
                        "host": "git.test",
                        "port": port,
                        "methods": ["GET", "POST"],
                        "pathPrefixes": ["/fixture.git"],
                        "allowedNetworks": ["127.0.0.1/32"],
                    }
                ],
            },
        },
        "credentials": {
            "bindings": [
                {
                    "id": "git-auth",
                    "kind": "host_auth",
                    "source": {"secretRef": "vault://fixture/git"},
                    "allowedHosts": ["git.test"],
                    "phases": ["setup"],
                }
            ]
        },
        "limits": {"workspaceIdleTimeoutSeconds": 120, "setupTimeoutSeconds": 120},
    }
    mcp = MCPServerConfig(
        name="git-package",
        transport_type=MCPServerType.STDIO,
        execution={
            "location": "workspace",
            "package": "fixture",
            "required": True,
            "launch": {
                "command": "python3",
                "args": ["${PACKAGE}/server.py"],
                "cwd": "${WORKSPACE}/repo",
            },
        },
    )
    runtimes, histories, samples, containers, volumes = [], [], [], set(), set()
    ticks = []

    async def heartbeat():
        while True:
            ticks.append(time.monotonic())
            await asyncio.sleep(0.1)

    pulse = asyncio.create_task(heartbeat())
    proc_code = (
        "import base64,json;from pathlib import Path\n"
        "def read(p):\n try:return base64.b64encode(p.read_bytes()).decode()\n"
        " except OSError:return ''\n"
        "data={kind:[read(p) for p in Path('/proc').glob('[0-9]*/'+kind)] "
        "for kind in ('environ','cmdline')};"
        "data['git_stderr']=[read(p) for p in Path('/workspace').glob('.koder-git-*/stderr')];"
        "print(json.dumps(data))"
    )

    async def sampled(runtime, operation):
        task = asyncio.create_task(operation)
        try:
            while not task.done():
                adapter = runtime.backend_control
                container = getattr(adapter, "created_container", None)
                if container is not None:
                    containers.add(container.id)
                    volumes.update(adapter.volume_mounts)
                    try:
                        result = await asyncio.to_thread(
                            container.exec_run,
                            ["python3", "-I", "-c", proc_code],
                            user="root",
                            environment={},
                        )
                    except docker.errors.APIError as error:
                        if error.status_code not in {404, 409}:
                            raise
                        await asyncio.sleep(0.05)
                        continue
                    if result.exit_code == 0:
                        values = json.loads(result.output)
                        samples.append(
                            {
                                name: b"\n".join(base64.b64decode(item) for item in entries)
                                for name, entries in values.items()
                            }
                        )
                await asyncio.sleep(0.05)
            return await task
        finally:
            if not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)

    async def create(case, options, history, *, with_mcp=True):
        runtime = await ManagedSandbox.from_settings(
            origin=origin,
            history=history,
            control_runtime=controls,
            allowed_tools=allowed,
            data_root=base / case,
            overrides=options,
        )
        runtimes.append(runtime)

        async def prepare():
            if with_mcp:
                with agent_session_scope(history):
                    return await create_dev_agent(
                        runtime.tools,
                        name="Git capability acceptance",
                        sandbox=runtime,
                        extra_mcp_server_configs=[mcp],
                    )
            await runtime.run_config()
            return None

        agent = await sampled(runtime, prepare())
        session = await runtime.workspace.start()
        containers.add(session.state.container_id)
        volumes.update(runtime.backend_control.volume_mounts)
        assert runtime.execution_plan.network_path == "ForcedProxy"
        assert runtime.control.model_allowed
        return runtime, agent, session

    async def check_package(runtime, agent, session, history, case):
        assert not any(
            Path(entry.path).name.startswith(".koder-git-")
            for entry in await session.ls(session.state.manifest.root, user=runtime.run_as)
        ), "Git preparation scratch was not deleted"
        package_id = (
            "git:fixture-source"
            if case == "raw-manifest"
            else runtime.skills.package_skills["git-fixture"]
        )
        package = runtime.capability_packages.packages[package_id]
        assert package.root.startswith(".koder/capabilities/"), (
            "canonical Git package must be separate from its mutable manifest target"
        )
        if case != "raw-manifest":
            skill = await runtime.skills.get("git-fixture", activate=False)
            assert "version-one" in skill.content and "version-two" not in skill.content
            assert skill.hooks is None
            assert runtime.skills.paths["git-fixture"].startswith(package.root)
        version_path = (
            package.root + ("/git-fixture" if case == "skills-from" else "") + "/version.txt"
        )
        assert await runtime.files._read_bytes(version_path) == b"version-one", (
            "workspace target edits changed the frozen canonical package"
        )
        record = runtime.capability_packages.saved_state()["packages"][package_id]
        assert record["git_commit"] == upstream.first
        if agent is not None:
            assert package_id == "fixture"
            names = [tool.name for tool in agent.tools if tool.name.startswith("mcp__")]
            assert len(names) == 1, "Git package content added an undeclared MCP server"
            name = names[0]
            agent.model = ScriptedModel(
                [
                    [function_call(name, {}, call_id="git-version")],
                    [assistant_message("Frozen Git version checked")],
                ]
            )
            with agent_session_scope(history):
                result = await Runner.run(
                    agent, "Read the synthetic Git version", run_config=await runtime.run_config()
                )
                await runtime.capture_result(result, agent=agent)
            output = next(
                item.output
                for item in result.new_items
                if getattr(item, "type", None) == "tool_call_output_item"
            )
            assert "version-one" in str(output) and "version-two" not in str(output)
            assert str(Path(session.state.manifest.root) / package.root) in str(output)
            assert (await runtime.files._read_bytes("repo/git-setup-count.txt")) == b"prepared\n", (
                "recovery replayed capability SETUP"
            )
        assert not any(
            ".git" in Path(path).parts or ".env" in Path(path).parts for path in record["files"]
        )
        assert any(path.endswith("asset.bin") for path in record["files"])
        assert any(path.endswith("server.py") for path in record["files"])
        assert secret not in json.dumps(record)
        return record

    def check_candidate_bytes(runtime, fetch):
        validate_git_fetch(fetch)
        assert fetch["status"] == "ready"
        assert set(fetch["sources"]) == {"git:fixture-source"}
        source = fetch["sources"]["git:fixture-source"]
        assert source["status"] == "frozen" and source["charged"]
        assert set(source["views"]) == {"git:fixture-source", "fixture", "fixture-assets"}
        candidate = source["candidate"]
        record = candidate["record"]
        assert record["git_commit"] == upstream.second
        staging = runtime.data_root / candidate["staging"]
        assert (staging / "version.txt").read_bytes() == b"version-two"
        assert b"version-two" in (staging / "SKILL.md").read_bytes()
        assert (staging / "assets/asset.bin").read_bytes() == b"git-asset\x00\xff\n"
        files = {
            path.relative_to(staging).as_posix(): path.read_bytes()
            for path in staging.rglob("*")
            if path.is_file()
        }
        assert set(files) == set(record["files"])
        for path, data in files.items():
            assert hashlib.sha256(data).hexdigest() == record["files"][path]["sha256"]
            assert len(data) == record["files"][path]["size"]
        expected_usage = {
            "bytes": sum(map(len, files.values())),
            "files": len(files),
            "entries": len(files) + len(record["directories"]),
            "staging_bytes": sum(map(len, files.values())),
        }
        assert source["usage"] == expected_usage
        return source

    async def acquire_candidate(runtime, agent, session, history, target, target_bytes):
        packages = runtime.capability_packages
        active = copy.deepcopy(packages.saved_state())
        indexes = copy.deepcopy(
            {
                name: getattr(runtime.skills, name)
                for name in ("catalog", "paths", "package_skills", "saved_policies")
            }
        )
        workspace, identity = runtime.workspace, runtime.control.identity
        container, expires = session.state.container_id, runtime.control.absolute_expires_at
        assert expires is not None and math.isfinite(expires) and expires > time.time()
        before = packages.budget.summary().copy()
        request_count = len(upstream.observed)
        output = await input_refresh_command(runtime, ["--package", "fixture"])
        assert "requires maintenance" in output, output
        batch = runtime.files.content.package_refreshes[-1]
        assert batch["packages"]["fixture"]["reason"] == "source_fetch_requires_NEXT03"
        assert len(upstream.observed) == request_count, "RUN import fetched Git"
        assert packages.budget.summary() == before, "planning charged Git input"
        sample_start = len(samples)
        output = await sampled(
            runtime,
            maintenance_command(runtime, ["--package", "fixture", "--batch", batch["id"]]),
        )
        assert "Git candidates: ready; current packages not changed" in output, output
        fetch = batch["git_fetch"]
        source = check_candidate_bytes(runtime, fetch)
        assert fetch["identity"] == asdict(identity)
        for name in source["views"]:
            assert name in output
        after = packages.budget.summary().copy()
        assert after == {
            **before,
            **{name: before[name] + value for name, value in source["usage"].items()},
        }, "Git candidate was not charged exactly once for its canonical source"
        candidate_requests = upstream.observed[request_count:]
        assert candidate_requests and all(item["authenticated"] for item in candidate_requests)
        assert {item["method"] for item in candidate_requests} == {"GET", "POST"}
        assert not any(item["proxy_auth_forwarded"] for item in candidate_requests)
        maintenance_samples = samples[sample_start:]
        assert any(b"git\0" in item["cmdline"] for item in maintenance_samples)
        assert all(
            secret.encode() not in value for item in maintenance_samples for value in item.values()
        )
        assert (
            runtime.workspace,
            runtime.control.identity,
            runtime.control.absolute_expires_at,
        ) == (workspace, identity, expires)
        assert (await runtime.workspace.start()).state.container_id == container
        assert runtime.control.phase == Phase.RUN and runtime.control.model_allowed
        assert packages.saved_state() == active, (
            "candidate acquisition changed active package records"
        )
        assert indexes == {name: getattr(runtime.skills, name) for name in indexes}
        assert await runtime.files._read_bytes(target) == target_bytes
        await check_package(runtime, agent, session, history, "candidate")
        assert packages.saved_state() == active
        request_count = len(upstream.observed)
        denied = await runtime.execute_owned_argv(
            [
                "/usr/bin/git",
                "-c",
                "credential.helper=",
                "-c",
                "http.proxyAuthMethod=basic",
                "-c",
                f"http.sslCAInfo={runtime.backend_control.proxy_ca_path}",
                "-c",
                f"http.proxySSLCAInfo={runtime.backend_control.proxy_ca_path}",
                "ls-remote",
                f"https://git.test:{port}/fixture.git",
                "main",
            ]
        )
        assert denied.exit_code != 0 and b"403" in denied.stderr, denied.stderr.decode(
            errors="replace"
        )
        assert len(upstream.observed) == request_count, "RUN reached the Git fixture"
        saved = json.loads((runtime.data_root / "state.json").read_text())
        assert saved["content"]["package_refreshes"][-1]["git_fetch"] == fetch
        assert saved["input_summary"] == after
        return {
            "batch_id": batch["id"],
            "fetch": copy.deepcopy(fetch),
            "input_usage": after,
            "active_packages": active,
            "absolute_expires_at": expires,
            "candidate_setup_requests": len(candidate_requests),
            "maintenance_process_samples": len(maintenance_samples),
            "run_git_exit_code": denied.exit_code,
            "run_git_stderr": denied.stderr.decode(errors="replace"),
        }

    async def apply_candidate(options, history, *, prepare=False):
        case = "preparation" if prepare else "application"
        revisions = upstream.application
        upstream.select(revisions.first)
        options["capabilities"] = {
            "fixture": {"manifestTarget": "fixture-source"},
            "fixture-assets": {"manifestTarget": "fixture-source/assets"},
        }
        if prepare:
            options["capabilities"]["fixture"]["setup"] = [
                {
                    "kind": "command",
                    "network": "none",
                    "timeoutSeconds": 30,
                    "argv": [
                        "python3",
                        "-c",
                        "from pathlib import Path; Path('deps').mkdir(exist_ok=True); Path('deps/version.txt').write_text(Path('version.txt').read_text())",
                    ],
                }
            ]
        options["limits"]["workspaceTtlSeconds"] = 600
        runtime, agent, session = await create(case, options, history)
        packages = runtime.capability_packages
        identity, workspace = runtime.control.identity, runtime.workspace
        container, expires = session.state.container_id, runtime.control.absolute_expires_at
        assert expires is not None and math.isfinite(expires) and expires > time.time()
        editor = b"workspace editor change\n"
        new_file = b"workspace-only file\n"

        async def check(current, current_agent, current_session, version, commit, *, edited):
            records = current.capability_packages.saved_state()["packages"]
            assert set(records) == {"git:fixture-source", "fixture", "fixture-assets"}
            asset = b"git-asset-" + version.encode() + b"\x00\xff\n"
            for name, record in records.items():
                assert record["git_commit"] == commit, (name, record["git_commit"])
                root = record["root"]
                if name == "fixture-assets":
                    assert await current.files._read_bytes(root + "/asset.bin") == asset
                else:
                    assert (
                        await current.files._read_bytes(root + "/version.txt") == version.encode()
                    )
                    assert await current.files._read_bytes(root + "/assets/asset.bin") == asset
                    assert (
                        await current.files._read_bytes(root + "/editor.txt")
                        == b"unchanged host editor file\n"
                    )
            assert await current.files._read_bytes("fixture-source/version.txt") == version.encode()
            assert await current.files._read_bytes("fixture-source/assets/asset.bin") == asset
            assert await current.files._read_bytes("fixture-source/editor.txt") == (
                editor if edited else b"unchanged host editor file\n"
            )
            if edited:
                assert (
                    await current.files._read_bytes("fixture-source/workspace-only.txt") == new_file
                )
            if prepare:
                assert (
                    await current.files._read_bytes(
                        records["fixture"]["root"] + "/deps/version.txt"
                    )
                    == version.encode()
                )
            skill = await current.skills.get("git-fixture", activate=False)
            assert version in skill.content and "version-three" not in skill.content
            assert skill.hooks is None
            names = [tool.name for tool in current_agent.tools if tool.name.startswith("mcp__")]
            assert len(names) == 1
            current_agent.model = ScriptedModel(
                [
                    [function_call(names[0], {}, call_id="applied-git-version")],
                    [assistant_message("Applied Git version checked")],
                ]
            )
            with agent_session_scope(history):
                result = await Runner.run(
                    current_agent,
                    "Read the synthetic Git version",
                    run_config=await current.run_config(),
                )
                await current.capture_result(result, agent=current_agent)
            output = next(
                item.output
                for item in result.new_items
                if getattr(item, "type", None) == "tool_call_output_item"
            )
            assert version in str(output) and "version-three" not in str(output)
            assert str(
                Path(current_session.state.manifest.root) / records["fixture"]["root"]
            ) in str(output)
            assert not any(
                Path(entry.path).name.startswith(".koder-git-")
                for entry in await current_session.ls(
                    current_session.state.manifest.root, user=current.run_as
                )
            ), "Git scratch survived acquisition/application"
            assert current.control.phase == Phase.RUN and current.control.model_allowed
            assert current.control.absolute_expires_at == expires
            return records

        async def edit_target(changes):
            target = Path(session.state.manifest.root) / "fixture-source"
            result = await runtime.execute_owned_argv(
                [
                    "python3",
                    "-c",
                    "from pathlib import Path\n"
                    + "\n".join(
                        f"Path({str(target / name)!r}).write_bytes({data!r})"
                        for name, data in changes.items()
                    ),
                ]
            )
            assert result.exit_code == 0, result.stderr.decode(errors="replace")

        await check(runtime, agent, session, "version-one", revisions.first, edited=False)
        initial = copy.deepcopy(packages.saved_state())
        initial_usage = packages.budget.summary().copy()
        initial_requests = len(upstream.observed)
        upstream.select(revisions.second)
        output = await input_refresh_command(runtime, ["--package", "fixture"])
        assert "requires maintenance" in output, output
        batch = runtime.files.content.package_refreshes[-1]
        output = await sampled(
            runtime,
            maintenance_command(runtime, ["--package", "fixture", "--batch", batch["id"]]),
        )
        assert "Git candidates: ready" in output, output
        fetch = batch["git_fetch"]
        validate_git_fetch(fetch)
        assert set(fetch["sources"]) == {"git:fixture-source"}
        source = fetch["sources"]["git:fixture-source"]
        assert set(source["views"]) == set(initial["packages"])
        candidate = source["candidate"]
        assert candidate["record"]["git_commit"] == revisions.second
        staging = runtime.data_root / candidate["staging"]
        assert (staging / "version.txt").read_bytes() == b"version-two"
        for relative, metadata in candidate["record"]["files"].items():
            data = (staging / relative).read_bytes()
            assert len(data) == metadata["size"]
            assert hashlib.sha256(data).hexdigest() == metadata["sha256"]
        usage = packages.budget.summary().copy()
        assert usage == {
            **initial_usage,
            **{name: initial_usage[name] + value for name, value in source["usage"].items()},
        }
        assert packages.saved_state() == initial
        assert len(upstream.observed) > initial_requests
        request_count = len(upstream.observed)
        upstream.select(revisions.third)
        await edit_target(
            {
                "version.txt": b"version-one" if prepare else b"workspace version conflict",
                "editor.txt": editor,
                "workspace-only.txt": new_file,
            }
        )
        paths = {
            record["root"] + "/" + relative
            for record in initial["packages"].values()
            for relative in record["files"]
        }
        paths.update("fixture-source/" + relative for relative in candidate["record"]["files"])
        paths.add("fixture-source/workspace-only.txt")
        if prepare:
            conflict = None
            output = await maintenance_command(
                runtime, ["--package", "fixture", "--batch", batch["id"]]
            )
            assert "preparation: complete" in output, output
        else:
            before_conflict = {path: await runtime.files._read_bytes(path) for path in paths}
            conflict = await input_refresh_command(
                runtime, ["--package", "--continue", batch["id"]]
            )
            assert "Git application: planned" in conflict and "conflict" in conflict, conflict
            assert batch["git_apply"]["status"] == "planned"
            assert any(
                item["status"] == "conflict"
                and item["workspace_target"]
                and item["path"] == "fixture-source/version.txt"
                for item in batch["items"]
            )
            assert before_conflict == {
                path: await runtime.files._read_bytes(path) for path in paths
            }, "conflicted application changed a canonical, derived or writable view"
            conflicted = packages.saved_state()["packages"]
            assert set(conflicted) == set(initial["packages"])
            for name, record in initial["packages"].items():
                for field in (
                    "revision",
                    "files",
                    "directories",
                    "git_commit",
                    "binding_digest",
                    "root",
                ):
                    assert conflicted[name][field] == record[field]
                assert conflicted[name].get("preparation_revision") == record.get(
                    "preparation_revision"
                )
            assert len(upstream.observed) == request_count
            assert packages.budget.summary() == usage
            await edit_target({"version.txt": b"version-one"})
            output = await input_refresh_command(runtime, ["--package", "--continue", batch["id"]])
            assert "Git application: complete" in output, output
        assert batch["git_apply"]["status"] == "complete"
        assert set(batch["packages"]) == set(initial["packages"])
        assert all(receipt["status"] == "complete" for receipt in batch["packages"].values())
        applied = await check(runtime, agent, session, "version-two", revisions.second, edited=True)
        assert (runtime.control.identity, runtime.workspace) == (
            identity,
            workspace,
        )
        assert (await runtime.workspace.start()).state.container_id == container
        assert len(upstream.observed) == request_count, (
            "application refetched Git instead of using frozen v2"
        )
        assert packages.budget.summary() == usage, "application charged frozen input again"
        saved = json.loads((runtime.data_root / "state.json").read_text())
        receipt = copy.deepcopy(saved["content"]["package_refreshes"][-1])
        await runtime.aclose()
        restored, restored_agent, restored_session = await create(case, options, history)
        recovered = await check(
            restored, restored_agent, restored_session, "version-two", revisions.second, edited=True
        )
        for name, record in applied.items():
            for field in ("revision", "files", "directories", "git_commit"):
                assert recovered[name][field] == record[field]
        assert restored.files.content.package_refreshes[-1] == receipt
        assert restored.capability_packages.budget.summary() == usage
        assert len(upstream.observed) == request_count, "recovery refetched the Git source"
        assert restored.control.identity.generation != identity.generation
        assert restored_session.state.container_id != container
        await restored.aclose()
        report["cases"][case] = {
            "source_commit": revisions.first,
            "candidate_commit": revisions.second,
            "upstream_commit_at_apply": revisions.third,
            "applied_commit": revisions.second,
            "affected_views": sorted(source["views"]),
            "candidate_usage": source["usage"],
            "input_usage_after_apply": usage,
            "conflict_blocked_all_view_writes": None if prepare else True,
            "workspace_editor_change_preserved": True,
            "workspace_only_file_preserved": True,
            "canonical_version": "version-two",
            "skill_version": "version-two",
            "mcp_version": "version-two",
            "absolute_expires_at": expires,
            "application": "frozen v2 applied to canonical, full, subdirectory and writable views",
            "prepared_packages": "original recipe rebuilt deps/version.txt as v2"
            if prepare
            else "outside this case",
            "application_refetched": False,
            "application_recharged": False,
            "recovery_refetched": False,
            "recovery_recharged": False,
            "conflict_summary": conflict,
            "application_summary": output,
        }
        report["checks"].append(
            "preparation: declared setup rebuilt frozen v2 and all views survived recovery"
            if prepare
            else "application: conflict blocks all views; resolved continue applies frozen v2 while upstream is v3; "
            "W-only work and v2 Skills/MCP survive recovery without refetch or recharge"
        )

    try:
        for case in cases:
            upstream.select(upstream.first)
            history = EnhancedSQLiteSession("git-" + case, db_path=base / (case + ".sqlite"))
            histories.append(history)
            declaration = {
                "type": "git_repo",
                "host": f"git.test:{port}",
                "repo": "fixture",
                "ref": upstream.first if case == "commit" else "main",
                "subpath": "library" if case == "skills-from" else "library/git-fixture",
            }
            options = copy.deepcopy(settings)
            if case == "skills-from":
                options["skills"] = {"from_": declaration}
            else:
                options["manifest"] = {"entries": {"fixture-source": declaration}}
            if case in {"application", "preparation"}:
                await apply_candidate(options, history, prepare=case == "preparation")
                continue
            if case in {"commit", "branch", "candidate"}:
                options["capabilities"] = {
                    "fixture": {
                        "manifestTarget": "fixture-source",
                        "setup": [
                            {
                                "kind": "command",
                                "network": "none",
                                "argv": [
                                    "python3",
                                    "${PACKAGE}/prepare.py",
                                    "${WORKSPACE}/repo/git-setup-count.txt",
                                ],
                            }
                        ],
                    }
                }
            if case == "candidate":
                options["capabilities"]["fixture-assets"] = {
                    "manifestTarget": "fixture-source/assets"
                }
                options["limits"]["workspaceTtlSeconds"] = 600
            runtime, agent, session = await create(
                case, options, history, with_mcp=case in {"commit", "branch", "candidate"}
            )
            first = await check_package(runtime, agent, session, history, case)
            target = (
                ".agents/git-fixture/version.txt"
                if case == "skills-from"
                else "fixture-source/version.txt"
            )
            assert await runtime.files._read_bytes(target) == b"version-one", (
                "Git source manifest target was not materialized from the fetched bytes"
            )
            assert len(upstream.observed) > 0
            request_count = len(upstream.observed)
            target_bytes = b"version-one"
            if case != "skills-from":
                absolute = Path(session.state.manifest.root) / target
                entries = await session.ls(absolute.parent, user=runtime.run_as)
                target_entry = next(
                    entry for entry in entries if Path(entry.path).name == absolute.name
                )
                assert target_entry.permissions.to_mode() & 0o200, (
                    "Git manifest target is not writable"
                )
                await runtime.files.read(str(absolute))
                await runtime.files.apply_patch(
                    "*** Begin Patch\n*** Update File: "
                    + str(absolute)
                    + "\n@@\n-version-one\n+workspace-edit\n*** End Patch\n"
                )
                target_bytes = await runtime.files._read_bytes(target)
                assert target_bytes is not None and target_bytes.rstrip(b"\n") == b"workspace-edit"
            upstream.select(upstream.second)
            assert first == await check_package(runtime, agent, session, history, case)
            assert len(upstream.observed) == request_count, "RUN unexpectedly fetched Git"
            candidate = None
            if case == "candidate":
                candidate = await acquire_candidate(
                    runtime, agent, session, history, target, target_bytes
                )
                request_count = len(upstream.observed)
            old_generation = runtime.control.identity.generation
            old_container = session.state.container_id
            await runtime.aclose()
            restored, restored_agent, restored_session = await create(
                case, options, history, with_mcp=case in {"commit", "branch", "candidate"}
            )
            recovered = await check_package(
                restored, restored_agent, restored_session, history, case
            )
            assert recovered["revision"] == first["revision"]
            assert recovered["files"] == first["files"]
            assert recovered["directories"] == first["directories"]
            assert await restored.files._read_bytes(target) == target_bytes, (
                "recovery reset the mutable Git target instead of preserving workspace edits"
            )
            assert len(upstream.observed) == request_count, "recovery unexpectedly refetched Git"
            assert restored.control.identity.generation != old_generation
            assert restored_session.state.container_id != old_container
            if candidate is not None:
                restored_fetch = restored.files.content.package_refreshes[-1]["git_fetch"]
                assert restored_fetch == candidate["fetch"]
                source = check_candidate_bytes(restored, restored_fetch)
                assert restored.capability_packages.budget.summary() == candidate["input_usage"]
                assert restored.control.absolute_expires_at == candidate["absolute_expires_at"]
                for name, record in candidate["active_packages"]["packages"].items():
                    recovered_record = restored.capability_packages.saved_state()["packages"][name]
                    assert recovered_record["git_commit"] == upstream.first
                    for field in ("revision", "files", "directories"):
                        assert recovered_record[field] == record[field]
                output = await input_refresh_command(
                    restored, ["--package", "--continue", candidate["batch_id"]]
                )
                assert "separate from workspace application" in output, output
                assert len(upstream.observed) == request_count
                assert restored.capability_packages.budget.summary() == candidate["input_usage"]
            await restored.aclose()
            report["cases"][case] = {
                "source_commit": upstream.first,
                "source_revision": first["revision"],
                "files": len(first["files"]),
                "recovery_refetched": False,
                "manifest_target": target,
                "target_edit_recovered": case != "skills-from",
                "canonical_version": "version-one",
                "recovered_target_version": target_bytes.decode().rstrip("\n"),
            }
            if candidate is not None:
                report["cases"][case].update(
                    candidate_commit=source["candidate"]["record"]["git_commit"],
                    candidate_revision=source["candidate"]["record"]["revision"],
                    candidate_status="ready",
                    affected_views=sorted(source["views"]),
                    candidate_usage=source["usage"],
                    acquisition="frozen host candidate retained across recovery",
                    application="not performed; active packages, Skills and MCP remain version-one",
                    absolute_expires_at=candidate["absolute_expires_at"],
                    candidate_setup_requests=candidate["candidate_setup_requests"],
                    maintenance_process_samples=candidate["maintenance_process_samples"],
                    run_git_exit_code=candidate["run_git_exit_code"],
                    run_git_stderr=candidate["run_git_stderr"],
                    recovery_recharged=False,
                )
                report["checks"].append(
                    "candidate: authenticated SETUP freezes one canonical v2 candidate; "
                    "RUN denies Git; v1 packages/Skills/MCP and workspace edit survive; "
                    "recovery retains the candidate without fetching or charging again"
                )
            report["checks"].append(
                case
                + ": canonical bytes stay frozen; original Git target survives recovery"
                + (" with workspace edit" if case != "skills-from" else "")
            )

        for backend in ("docker", "e2b"):
            rejected = copy.deepcopy(settings)
            rejected["backend"] = backend
            rejected["network"]["transport"] = "host_tools"
            rejected["manifest"] = {"entries": {"fixture-source": declaration}}
            rejected["capabilities"] = {"fixture": {"manifestTarget": "fixture-source"}}
            rejected.pop("credentials")
            if backend == "e2b":
                rejected["clientOptions"] = {}
            try:
                prepare_backend_plan(
                    SandboxPolicy.from_config(rejected), SimpleNamespace(backend=backend)
                )
            except (ValueError, RuntimeError) as error:
                assert "Git" in str(error) or "git" in str(error), str(error)
                report["scope_rejections"][backend + "/HostToolsOnly"] = str(error)
            else:
                raise AssertionError(
                    backend + " Git plan was not rejected before provider creation"
                )

        rejected = copy.deepcopy(settings)
        rejected["manifest"] = {
            "entries": {"fixture-source": {**declaration, "host": "ssh://git.test"}}
        }
        rejected["capabilities"] = {"fixture": {"manifestTarget": "fixture-source"}}
        try:
            prepare_backend_plan(
                SandboxPolicy.from_config(rejected), SimpleNamespace(backend="docker")
            )
        except (ValueError, RuntimeError) as error:
            assert "Git" in str(error) or "git" in str(error), str(error)
            report["scope_rejections"]["SSH"] = str(error)
        else:
            raise AssertionError("SSH Git plan was not rejected before provider creation")

        assert upstream.observed and all(item["authenticated"] for item in upstream.observed)
        assert not any(item["proxy_auth_forwarded"] for item in upstream.observed)
        assert {item["method"] for item in upstream.observed} == {"GET", "POST"}
        assert samples and any(b"git" in item["cmdline"] for item in samples)
        assert all(secret.encode() not in value for item in samples for value in item.values())
        scanned = 0
        for runtime in runtimes:
            for path in runtime.data_root.rglob("*"):
                if path.is_file():
                    scanned += 1
                    assert secret.encode() not in path.read_bytes(), (
                        "secret leaked into runtime state"
                    )
        for path in base.glob("audit.sqlite*"):
            assert secret.encode() not in path.read_bytes(), "secret leaked into audit state"
        assert scanned > 0
        report["checks"].extend(
            [
                "verified HTTPS Git GET/POST through production ForcedProxy and EgressGate",
                "host-only synthetic credential injection; no real secret in sampled argv/env or saved state",
                "Docker/E2B HostToolsOnly and SSH reject Git before provider creation",
            ]
        )
        report["upstream_requests"] = len(upstream.observed)
        report["process_samples"] = len(samples)
        report["state_files_scanned"] = scanned
        report["passed"] = True
    finally:
        pulse.cancel()
        await asyncio.gather(pulse, return_exceptions=True)
        report["heartbeat"] = {
            "ticks": len(ticks),
            "maximum_gap_seconds": max(
                (right - left for left, right in zip(ticks, ticks[1:])), default=0
            ),
        }
        report["upstream_requests"] = len(upstream.observed)
        report["upstream_observed"] = upstream.observed
        report["process_samples"] = len(samples)
        report["git_stderr"] = next(
            (
                sample["git_stderr"].decode(errors="replace")[:4000]
                for sample in reversed(samples)
                if sample.get("git_stderr")
            ),
            "",
        )
        failures = []
        for runtime in reversed(runtimes):
            try:
                await runtime.aclose()
            except Exception as error:
                failures.append(f"runtime cleanup: {type(error).__name__}: {error}")
        await controls.aclose()
        await asyncio.to_thread(upstream.server.shutdown)
        upstream.server.server_close()
        upstream.thread.join(timeout=5)
        for history in histories:
            history.close()
        reset_tool_permission_context(token)
        for container_id in containers:
            try:
                value = api.containers.get(container_id)
            except docker.errors.NotFound:
                continue
            failures.append("normal cleanup left container " + container_id)
            await asyncio.to_thread(value.remove, force=True)
        for name in volumes:
            try:
                value = api.volumes.get(name)
            except docker.errors.NotFound:
                continue
            failures.append("normal cleanup left volume " + name)
            await asyncio.to_thread(value.remove, force=True)
        api.close()
        report["containers"] = sorted(containers)
        report["owned_volumes"] = sorted(volumes)
        report["cleanup_failures"] = failures
        if failures:
            report["passed"] = False
            if sys.exc_info()[0] is None:
                raise AssertionError("; ".join(failures))
        else:
            report["checks"].append(
                "all owned containers and volumes deleted; HTTPS fixture stopped"
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default="koder-sandbox-control:acceptance")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--case",
        choices=(
            "commit",
            "branch",
            "skills-from",
            "raw-manifest",
            "candidate",
            "application",
            "preparation",
        ),
        action="append",
    )
    parser.add_argument("--keep-artifacts", action="store_true")
    parser.add_argument(
        "--network-transport",
        choices=("proxy", "proxy_relay"),
        default="proxy",
        help="proxy lets Docker choose its route; proxy_relay forces the stdio relay",
    )
    args = parser.parse_args()
    output = args.output.resolve()
    host = (
        os.environ.get("DOCKER_HOST")
        or subprocess.check_output(
            ["docker", "context", "inspect", "--format", "{{.Endpoints.docker.Host}}"], text=True
        ).strip()
    )
    if not host.startswith("unix://") or shutil.which("git") is None:
        parser.error("requires a local Docker socket and host Git for the synthetic HTTPS fixture")
    report = {
        "passed": False,
        "run_id": uuid.uuid4().hex,
        "checks": [],
        "cases": {},
        "scope_rejections": {},
        "requested_cases": args.case or ["commit", "branch", "skills-from", "raw-manifest"],
    }
    workspace = (
        nullcontext(tempfile.mkdtemp(prefix="koder-git-acceptance-"))
        if args.keep_artifacts
        else tempfile.TemporaryDirectory(prefix="koder-git-acceptance-")
    )
    with workspace as directory:
        base = Path(directory)
        if args.keep_artifacts:
            report["artifacts_root"] = str(base)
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
            report["network_transport"] = args.network_transport
            asyncio.run(
                verify(base, args.image, report, report["requested_cases"], args.network_transport)
            )
        except (Exception, asyncio.CancelledError) as error:
            report["passed"] = False
            report["error"] = f"{type(error).__name__}: {error}"
            report["traceback"] = traceback.format_exc(limit=8)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

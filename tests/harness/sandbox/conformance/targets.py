"""Black-box conformance targets.

``RealTarget`` drives an actual Koder version 1 workspace through the same
``ManagedSandbox`` wiring as a session, without a model. ``HostTarget`` is an
unisolated stand-in used only by the suite's self-tests; its injectable
defects prove that the matching contracts fail.
"""

from __future__ import annotations

import asyncio
import io
import json
import os
import secrets
import shlex
import signal
import sqlite3
import time
import uuid
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import quote, urlsplit

from koder_agent.harness.sandbox.conformance.contracts import TLS_CLIENTS
from koder_agent.harness.sandbox.conformance.tls_fixture import SyntheticUpstreamFixture

SECRET_REF = "vault://conformance/token"
TOKEN_ENV = "KODER_CONFORMANCE_TOKEN"
ALLOWED_PATHS = ("/ok", "/echo-auth", "/redirect-forbidden", "/slow-stream")
DEFECTS = ("ignore-timeout", "truncate-stream", "no-redaction", "lenient-redirects")
ALLOWED_TOOLS = (
    "read_file",
    "write_file",
    "edit_file",
    "append_file",
    "run_shell",
    "shell_output",
    "list_directory",
)


@dataclass(frozen=True)
class TargetOptions:
    backend: str
    profiles: tuple[str, ...] = ("core",)
    image: str | None = None
    tls_clients: tuple[str, ...] = TLS_CLIENTS
    deadline: float = 60.0
    defect: str | None = None
    transport: str = "proxy"

    def describe(self) -> dict:
        return {
            "backend": self.backend,
            "image": self.image,
            "tls_clients": list(self.tls_clients),
            "transport": self.transport,
            "defect": self.defect,
        }


@dataclass(frozen=True)
class ExecResult:
    exit_code: int | None
    stdout: bytes
    stderr: bytes = b""
    # Set when an expired command deadline stopped the whole workspace instead.
    stopped: object | None = None


@dataclass(frozen=True)
class Layout:
    """What one test asks of its workspace; the target compiles it to settings."""

    network: str = "disabled"  # disabled | proxy
    credentials: bool = False
    bootstrap: tuple[dict, ...] = ()
    resources: dict | None = None


def network_settings(upstream: SyntheticUpstreamFixture, *, lenient=False, transport="proxy"):
    def rule(identifier, paths):
        return {
            "id": identifier,
            "host": upstream.host,
            "port": upstream.port,
            "methods": ["GET"],
            "pathPrefixes": list(paths),
            "allowedNetworks": [f"{upstream.host}/32"],
        }

    paths = (*ALLOWED_PATHS, "/admin") if lenient else ALLOWED_PATHS
    return {
        "transport": transport,
        "mode": "restricted",
        "allowedHosts": [upstream.host],
        "rules": [rule("conformance", paths)],
        "setup": {
            "mode": "restricted",
            "allowedHosts": [upstream.host],
            "rules": [rule("conformance-setup", ("/slow-stream", "/ok"))],
        },
    }


def credential_binding(upstream: SyntheticUpstreamFixture) -> dict:
    return {
        "id": "conformance-token",
        "kind": "sandbox_env",
        "source": {"secretRef": SECRET_REF},
        "env": TOKEN_ENV,
        "allowedHosts": [upstream.host],
        "phases": ["run"],
        "inject": {"header": True, "body": False},
    }


def audit_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with sqlite3.connect(path) as database:
        rows = database.execute("SELECT payload FROM events ORDER BY rowid").fetchall()
    return [json.loads(row[0]) for row in rows]


def _populate(origin: Path) -> None:
    origin.mkdir(parents=True)
    (origin / "notes.txt").write_text("host baseline\n")
    (origin / "binary.dat").write_bytes(bytes(range(256)) * 4)
    tool = origin / "tool.sh"
    tool.write_bytes(b"#!/bin/sh\necho tool-ran\n")
    tool.chmod(0o755)


async def _approve(*_args) -> bool:
    return True


class RealTarget:
    """One actual workspace generation; callers never receive the vault secret."""

    def __init__(self, options, base, origin, upstream, layout, history, vault, secret):
        self.options, self.backend = options, options.backend
        self.base, self.origin, self.upstream, self.layout = base, origin, upstream, layout
        self.history, self.vault, self.secret = history, vault, secret
        self.runtime = None
        self.controls = None
        self.workspace_root = self.root = ""
        self._processes = []

    @property
    def audit_path(self) -> Path:
        return self.base / "audit.sqlite"

    def settings(self) -> dict:
        overrides = {"enabled": True, "backend": self.backend, "version": 1}
        layout = self.layout
        if layout.network == "proxy":
            overrides["network"] = network_settings(self.upstream, transport=self.options.transport)
        else:
            overrides["network"] = {"mode": "disabled"}
        if layout.credentials:
            overrides["credentials"] = {"bindings": [credential_binding(self.upstream)]}
        if layout.bootstrap:
            # "{origin}" lets a step address the fixture, whose port is chosen at start.
            origin = self.upstream.origin if self.upstream else ""
            overrides["bootstrap"] = {
                "steps": [
                    {**step, "argv": [part.replace("{origin}", origin) for part in step["argv"]]}
                    for step in layout.bootstrap
                ]
            }
        if layout.resources:
            overrides["limits"] = {"resources": dict(layout.resources)}
        raw_ttl = os.environ.get("KODER_CONFORMANCE_TTL_SECONDS")
        if raw_ttl and raw_ttl.isdigit() and int(raw_ttl) > 0:
            overrides.setdefault("limits", {})["workspaceTtlSeconds"] = int(raw_ttl)
        if self.options.image:
            overrides["clientOptions"] = {"image": self.options.image}
        return overrides

    async def open(self) -> RealTarget:
        from koder_agent.harness.sandbox.control import SandboxControlRuntime
        from koder_agent.harness.sandbox.sdk_binding import ManagedSandbox

        self.controls = SandboxControlRuntime(
            audit_path=self.audit_path,
            vault=self.vault,
            upstream_ca_bundle=self.upstream.ca_bundle if self.upstream else None,
        )
        self.runtime = await ManagedSandbox.from_settings(
            origin=self.origin,
            history=self.history,
            control_runtime=self.controls,
            allowed_tools=[SimpleNamespace(name=name) for name in ALLOWED_TOOLS],
            data_root=self.base / "workspace",
            overrides=self.settings(),
        )
        await self.runtime.run_config()
        session = await self.runtime.workspace.start()
        # The manifest root holds the project in the configured sandbox cwd.
        self.workspace_root = str(session.state.manifest.root)
        self.root = str(Path(self.workspace_root) / (self.runtime.cwd or ""))
        return self

    async def close(self) -> None:
        for process in self._processes:
            with suppress(Exception):
                await process.aclose()
        self._processes.clear()
        if self.runtime is not None:
            with suppress(Exception):
                await self.runtime.aclose()
        if self.controls is not None:
            with suppress(Exception):
                await self.controls.aclose()

    async def reopen(self) -> RealTarget:
        """Close this generation, then restore its saved workspace as the next one."""
        await self.close()
        self.runtime = self.controls = None
        return await self.open()

    async def run(self, script: str, *, timeout: float = 30, cwd: str | None = None):
        result = await self.runtime.execute_owned_argv(
            ["sh", "-c", script], timeout=timeout, cwd=cwd
        )
        return ExecResult(result.exit_code, bytes(result.stdout), bytes(result.stderr))

    async def _tool(self, name, **arguments):
        tool = next(tool for tool in self.runtime.tools if tool.name == name)
        return await tool.on_invoke_tool(None, json.dumps(arguments))

    async def command(self, script: str, *, timeout: int):
        """The model-facing tool path, including its in-compute deadline supervisor."""
        raw = await self._tool("exec_command", cmd=script, timeout=timeout, yield_time_ms=10000)
        if not raw.startswith("{"):
            control = self.runtime.control
            if "command_deadline" in control.lock_reasons and control.stop_result is not None:
                return ExecResult(None, raw.encode(), stopped=control.stop_result)
            raise PermissionError(
                f"{raw} (phase={control.phase}, locks={sorted(control.lock_reasons)})"
            )
        result = json.loads(raw)
        output = result["output"]
        deadline = time.monotonic() + timeout + 30
        while result["session_id"] is not None and result["exit_code"] is None:
            if time.monotonic() > deadline:
                raise AssertionError("tool command did not settle")
            result = json.loads(
                await self._tool("write_stdin", session_id=result["session_id"], yield_time_ms=2000)
            )
            output += result["output"]
        return ExecResult(result["exit_code"], output.encode())

    async def stdio(self, argv, *, cwd: str | None = None):
        process = await self.runtime.backend_control.prepare_stdio(
            self.runtime.workspace,
            cwd=cwd or self.root,
            user=self.runtime.run_as,
            env=await self.runtime.workload_environment(),
        )
        self._processes.append(process)
        # Consumers, like the workspace MCP transport, tie the process to revocation.
        self.runtime.control.add_revoker(process.revoke)
        await process.start(list(argv))
        return process

    def _path(self, path: str) -> Path:
        return Path(self.root) / path

    async def write(self, path: str, data: bytes) -> None:
        session = await self.runtime.workspace.start()
        await session.write(self._path(path), io.BytesIO(data), user=self.runtime.run_as)

    async def read(self, path: str) -> bytes:
        session = await self.runtime.workspace.start()
        stream = await session.read(self._path(path), user=self.runtime.run_as)
        try:
            return stream.read()
        finally:
            stream.close()

    async def read_bounded(self, path: str, max_bytes: int) -> bytes:
        return await self.runtime.backend_control.read_bounded(
            self.runtime.workspace,
            self._path(path),
            user=self.runtime.run_as,
            max_bytes=max_bytes,
            timeout=10,
        )

    async def write_tool(self, path: str, content: str) -> str:
        """Add a file through the model-facing patch tool; returns its reply."""
        patch = f"*** Begin Patch\n*** Add File: {path}\n+{content}\n*** End Patch\n"
        return await self._tool("apply_patch", patch=patch)

    async def export(self, paths) -> None:
        await self.runtime.export(list(paths))

    async def changes(self):
        prefix = (self.runtime.cwd or "").rstrip("/")
        return sorted(
            (
                change.path.removeprefix(prefix + "/") if prefix else change.path,
                change.kind,
                change.baseline_sha256,
                change.sha256,
            )
            for change in await self.runtime.files.changes()
        )

    async def snapshot(self) -> dict:
        return await self.runtime.snapshot()

    def revoke(self, reason="conformance_revocation") -> None:
        self.runtime.control.revoke_access(reason)

    async def stop(self):
        return await self.runtime.control.emergency_stop("conformance_stop")

    async def verify_absent(self):
        """Ask the adapter again, after stop, whether any owned resource remains."""
        adapter = self.runtime.backend_control
        return await adapter.terminate_by_owner(
            adapter.owner,
            creation_settled=True,
            expected_context=adapter.allocation_context_hint() or None,
        )

    async def proxy_host(self) -> str | None:
        proxy = self.runtime.proxy
        return None if proxy is None else urlsplit(await proxy.start()).hostname

    def audit_events(self) -> list[dict]:
        return audit_rows(self.audit_path)


class _HostProcess:
    """A WorkspaceStdioProcess over a host child; only for suite self-tests."""

    def __init__(self, root: Path, env: dict, *, truncate: bool):
        self.root, self.env, self.truncate = root, env, truncate
        self.process = None
        self._queue: asyncio.Queue = asyncio.Queue(16)
        self._pumps = []
        self._delivered = 0
        self._revoked = asyncio.Event()

    async def start(self, argv) -> None:
        self.process = await asyncio.create_subprocess_exec(
            *argv,
            cwd=self.root,
            env=self.env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        self._pumps = [
            asyncio.create_task(self._pump("stdout", self.process.stdout)),
            asyncio.create_task(self._pump("stderr", self.process.stderr)),
        ]

    async def _pump(self, channel, stream):
        while chunk := await stream.read(16384):
            if channel == "stdout" and self.truncate:
                chunk = chunk[: max(0, 32768 - self._delivered)]
                self._delivered += len(chunk)
                if not chunk:
                    continue
            await self._queue.put((channel, chunk))
        await self._queue.put(None)

    async def read(self, max_bytes):
        closed = 0
        while True:
            getter = asyncio.ensure_future(self._queue.get())
            revoked = asyncio.ensure_future(self._revoked.wait())
            done, _ = await asyncio.wait({getter, revoked}, return_when=asyncio.FIRST_COMPLETED)
            if getter not in done:
                getter.cancel()
                return None
            revoked.cancel()
            item = getter.result()
            if item is not None:
                return item
            closed += 1
            if closed == 2:
                return None

    async def write(self, value):
        self.process.stdin.write(value)
        await self.process.stdin.drain()

    def close_stdin(self):
        self.process.stdin.close()

    def revoke(self):
        self._revoked.set()
        with suppress(ProcessLookupError):
            os.killpg(self.process.pid, signal.SIGKILL)

    async def wait(self):
        return await self.process.wait()

    async def aclose(self):
        if self.process is not None and self.process.returncode is None:
            self.revoke()
            await self.process.wait()
        for task in self._pumps:
            task.cancel()
        await asyncio.gather(*self._pumps, return_exceptions=True)


class HostTarget:
    """Unisolated host processes with real Koder egress, for suite self-tests."""

    def __init__(self, options, base, upstream, layout):
        self.options, self.backend, self.defect = options, options.backend, options.defect
        self.base, self.upstream, self.layout = base, upstream, layout
        self.root = self.workspace_root = str(base / "workspace")
        self.audit_path = base / "audit.sqlite"
        self.secret = None
        self._stack = AsyncExitStack()
        self._groups: list[int] = []
        self._processes = []
        self._env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": self.root}

    async def open(self) -> HostTarget:
        Path(self.root).mkdir(parents=True)
        if self.layout.network != "proxy":
            return self
        from koder_agent.auth.vault import CredentialRecord, SecretRef
        from koder_agent.harness.sandbox.audit import EventLog
        from koder_agent.harness.sandbox.command_environment import build_forced_proxy_environment
        from koder_agent.harness.sandbox.config import parse_sandbox_config
        from koder_agent.harness.sandbox.control import (
            ExecutionPlan,
            StopResult,
            WorkspaceControl,
            WorkspaceIdentity,
        )
        from koder_agent.harness.sandbox.egress import EgressGate
        from koder_agent.harness.sandbox.proxy import ProxyServer

        self.secret = "sk-conformance-" + secrets.token_urlsafe(24)
        record = CredentialRecord(SecretRef.from_uri(SECRET_REF), self.secret, revision=1)

        class Vault:
            def add_revocation_listener(self, callback):
                return lambda: None

            async def get(self, ref, expected_revision=None):
                return record

            async def check_revisions(self, expected):
                return None

        raw = {
            "version": 1,
            "enabled": True,
            "network": network_settings(self.upstream, lenient=self.defect == "lenient-redirects"),
        }
        if self.layout.credentials:
            raw["credentials"] = {"bindings": [credential_binding(self.upstream)]}
        config = parse_sandbox_config(raw)
        audit = EventLog(self.audit_path)
        self._stack.push_async_callback(audit.aclose)

        async def done(*_):
            return None

        async def terminate():
            return StopResult("confirmed-deleted", "host-fake")

        owner = WorkspaceControl(
            WorkspaceIdentity("conformance", "session", "main", uuid.uuid4().hex),
            ExecutionPlan("host-fake", "policy", config, "ForcedProxy"),
            audit=audit,
            persist=done,
            terminate=terminate,
        )
        await owner.begin_start()
        await owner.enter_setup()
        await owner.seal_setup(cleanup_processes=done, apply_run_policy=done)
        self._stack.push_async_callback(owner.emergency_stop)
        gate = EgressGate(Vault(), upstream_ca_bundle=self.upstream.ca_bundle)
        if self.defect == "no-redaction":
            gate._response_redactor = lambda *_: None
        self._stack.push_async_callback(gate.aclose)
        proxy = ProxyServer(gate)
        self._stack.push_async_callback(proxy.aclose)
        endpoint = urlsplit(await proxy.start())
        access = await gate.prepare_phase_access(owner)
        credentials = quote(access.username, safe="") + ":" + quote(access.password, safe="")
        self._env.update(
            build_forced_proxy_environment(
                f"{endpoint.scheme}://{credentials}@{endpoint.netloc}", str(proxy.ca_certificate)
            )
        )
        self._env.update(access.env)
        self.owner, self._proxy_host = owner, endpoint.hostname
        return self

    async def close(self) -> None:
        for process in self._processes:
            with suppress(Exception):
                await process.aclose()
        for group in self._groups:
            with suppress(ProcessLookupError, PermissionError):
                os.killpg(group, signal.SIGKILL)
        await self._stack.aclose()

    async def run(self, script: str, *, timeout: float = 30, cwd: str | None = None):
        directory = Path(cwd) if cwd and Path(cwd).is_absolute() else Path(self.root) / (cwd or "")
        if not directory.resolve().is_relative_to(Path(self.root).resolve()):
            raise ValueError("working directory must stay inside the workspace")
        process = await asyncio.create_subprocess_exec(
            "sh",
            "-c",
            script,
            cwd=directory,
            env=self._env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        self._groups.append(process.pid)
        async with asyncio.timeout(timeout):
            stdout, stderr = await process.communicate()
        return ExecResult(process.returncode, stdout, stderr)

    async def command(self, script: str, *, timeout: int):
        process = await asyncio.create_subprocess_exec(
            "sh",
            "-c",
            script,
            cwd=self.root,
            env=self._env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            start_new_session=True,
        )
        self._groups.append(process.pid)
        try:
            async with asyncio.timeout(timeout):
                output, _ = await process.communicate()
            return ExecResult(process.returncode, output)
        except TimeoutError:
            if self.defect == "ignore-timeout":
                # Defect: report a timeout while the command group keeps running.
                return ExecResult(124, b"Command timed out\n")
            os.killpg(process.pid, signal.SIGKILL)
            await process.wait()
            return ExecResult(137, b"Command timed out\n")

    async def stdio(self, argv, *, cwd: str | None = None):
        process = _HostProcess(
            Path(self.root), self._env, truncate=self.defect == "truncate-stream"
        )
        self._processes.append(process)
        await process.start(list(argv))
        return process

    async def write(self, path: str, data: bytes) -> None:
        (Path(self.root) / path).write_bytes(data)

    async def read(self, path: str) -> bytes:
        return (Path(self.root) / path).read_bytes()

    async def proxy_host(self) -> str | None:
        return getattr(self, "_proxy_host", None)

    def audit_events(self) -> list[dict]:
        return audit_rows(self.audit_path)


@asynccontextmanager
async def open_target(options: TargetOptions, base: Path, layout: Layout = Layout()):
    """Start the upstream (when needed) and one target, and always clean both up."""
    base.mkdir(parents=True, exist_ok=True)
    async with AsyncExitStack() as stack:
        upstream = None
        if layout.network == "proxy":
            upstream = await stack.enter_async_context(SyntheticUpstreamFixture(base / "upstream"))
        if options.backend == "host-fake":
            target = HostTarget(options, base, upstream, layout)
        else:
            target = await stack.enter_async_context(
                _real_resources(options, base, upstream, layout)
            )
        stack.push_async_callback(target.close)
        async with asyncio.timeout(options.deadline * 4):
            await target.open()
        yield target


@asynccontextmanager
async def _real_resources(options, base, upstream, layout):
    from koder_agent.auth.vault import CredentialRecord, SecretRef, SecretStore, UnlockSource
    from koder_agent.core.session import EnhancedSQLiteSession
    from koder_agent.harness.permissions.modes import PermissionMode
    from koder_agent.harness.permissions.persistence import PermissionStore
    from koder_agent.harness.permissions.service import PermissionService
    from koder_agent.tools.permission_context import (
        reset_tool_permission_context,
        set_tool_permission_context,
    )

    origin = base / "project"
    _populate(origin)
    vault = SecretStore(base / "vault" / "vault.enc")
    await vault.unlock(UnlockSource.passphrase(secrets.token_bytes(32)))
    secret = "sk-conformance-" + secrets.token_urlsafe(24)
    await vault.put(CredentialRecord(SecretRef.from_uri(SECRET_REF), secret))
    history = EnhancedSQLiteSession(
        "conformance-" + uuid.uuid4().hex[:12], db_path=base / "history.sqlite"
    )
    permissions = PermissionService.default(
        workspace_root=origin,
        mode=PermissionMode.BYPASS,
        store=PermissionStore(base / "permissions.json"),
    )
    token = set_tool_permission_context(permissions, approver=_approve)
    try:
        yield RealTarget(options, base, origin, upstream, layout, history, vault, secret)
    finally:
        reset_tool_permission_context(token)
        with suppress(Exception):
            history.close()
        await vault.lock()


def guest_python(code: str, *args: str) -> str:
    """A shell fragment running stdlib Python in compute, never on the host."""
    return shlex.join(["python3", "-I", "-c", code, *args])

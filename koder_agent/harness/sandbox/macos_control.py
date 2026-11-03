"""Owned macOS Unix-local workspaces using the signed runtime's process domain."""

from __future__ import annotations

import asyncio
import ctypes
import errno
import fnmatch
import hashlib
import json
import math
import os
import platform
import re
import shlex
import shutil
import stat
import sys
import tempfile
import uuid
from contextlib import asynccontextmanager, suppress
from contextvars import ContextVar
from dataclasses import replace
from pathlib import Path, PurePosixPath

from agents.sandbox import Manifest
from agents.sandbox.entries import Dir, File, LocalDir, LocalFile
from agents.sandbox.errors import ExecTimeoutError
from agents.sandbox.sandboxes.unix_local import (
    UnixLocalSandboxClient,
    UnixLocalSandboxClientOptions,
    UnixLocalSandboxSession,
    UnixLocalSandboxSessionState,
    _UnixPtyProcessEntry,
)
from agents.sandbox.session.pty_types import allocate_pty_process_id, clamp_pty_yield_time_ms
from agents.sandbox.snapshot import resolve_snapshot
from agents.sandbox.types import ExecResult

from koder_agent.utils.async_tasks import await_owned_task, run_sync_owned

from .backend_control import (
    BackendControlError,
    BackendExecutionIdentity,
    validate_bounded_read_limits,
)
from .control import ExecutionPlan, Phase, StopResult
from .enforcement import PolicyEnforcement, sandbox_policy_digest
from .unix_compat import snapshot_mode_client

_SYSTEM_ROOTS = ("/bin", "/sbin", "/usr/bin", "/usr/sbin", "/usr/lib", "/System/Library")
_CONTROL_ENV = {"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "LANG": "C.UTF-8"}
_PROXY_PROBE = """import socket,ssl,sys
context=ssl.create_default_context(cafile=sys.argv[1])
for family,address in ((socket.AF_INET,'127.0.0.1'),(socket.AF_INET6,'::1')):
 with socket.socket(family,socket.SOCK_STREAM) as raw:
  raw.settimeout(3)
  raw.connect((address,int(sys.argv[2])))
  with context.wrap_socket(raw,server_hostname='127.0.0.1') as peer:
   peer.sendall(b'CONNECT no-egress.invalid:443 HTTP/1.1\\r\\nHost: no-egress.invalid:443\\r\\nConnection: close\\r\\n\\r\\n')
   response=b''
   while b'\\r\\n' not in response and len(response)<4096:
    chunk=peer.recv(4096-len(response))
    if not chunk: break
    response+=chunk
   if not response.startswith(b'HTTP/1.1 407 '):
    raise RuntimeError('local proxy did not reject unauthenticated CONNECT')
print('koder-proxy-ready')
"""


def prepare_unix_local_plan(policy, config, prepared_plan=None):
    if policy.raw.get("runAs") is not None or policy.raw.get("exposedPorts"):
        raise BackendControlError("macOS v1 uses the existing host UID and no exposed ports")
    if config.network.transport == "native":
        raise BackendControlError("macOS v1 requires HostToolsOnly or ForcedProxy networking")
    route = config.network.proxy_route
    if route is not None and (route.bind_address, route.advertised_address) != (
        "127.0.0.1",
        "127.0.0.1",
    ):
        raise BackendControlError(
            "macOS ForcedProxy requires loopback bind and advertised addresses"
        )
    steps = (
        *config.bootstrap,
        *(step for package in config.capabilities for step in package.setup),
    )
    needs_proxy = any(binding.kind == "sandbox_env" for binding in config.credentials) or any(
        step.kind == "command" and step.network == "proxy" for step in steps
    )
    path = (
        "ForcedProxy"
        if config.network.transport == "proxy"
        or (config.network.transport == "auto" and needs_proxy)
        else "HostToolsOnly"
    )
    if prepared_plan is not None:
        path = prepared_plan.network_path
    if path == "HostToolsOnly" and needs_proxy:
        raise BackendControlError(
            "macOS HostToolsOnly cannot provide guest proxy credentials or commands"
        )
    plan = (
        replace(prepared_plan, config=config, network_path=path)
        if prepared_plan
        else ExecutionPlan("unix-local", sandbox_policy_digest(policy), config, path)
    )
    adapter = UnixLocalBackendControl(plan)
    adapter.check_required_capabilities()
    return plan, adapter


def _native_api():
    from . import macos_process

    return macos_process


def runtime_read_roots():
    """Only this interpreter's installation roots, never PATH-derived host trees."""
    roots = {Path(value) for value in _SYSTEM_ROOTS}
    roots.add(Path(sys.executable).parent.resolve())
    for value in (sys.prefix, sys.base_prefix):
        root = Path(value).resolve()
        if root not in {Path("/"), Path("/usr"), Path("/usr/local")}:
            roots.add(root)
    return tuple(sorted(roots, key=str))


def _glob_tokens(pattern):
    tokens, index = [], 0
    while index < len(pattern):
        end = index + 1
        if pattern[index] == "[":
            close = end + (end < len(pattern) and pattern[end] == "!")
            close += close < len(pattern) and pattern[close] == "]"
            close = pattern.find("]", close)
            if close != -1:
                end = close + 1
        token = pattern[index:end]
        if token != "*" or not tokens or tokens[-1] != "*":
            tokens.append(token)
        index = end
    return tokens


def _glob_regex(tokens):
    result = []
    for token in tokens:
        if token == "*":
            result.append("(.|\n)*")
        elif token == "?":
            result.append("(.|\n)")
        elif token.startswith("[") and len(token) > 1:
            # A single fnmatch class has no Python-only atomic groups. Keep its
            # bracket expression while dropping the full-match wrapper.
            atom = fnmatch.translate(token)[4:-3]
            result.append("$^" if atom == "(?!)" else atom)
        else:
            result.append(re.escape(token))
    return "".join(result)


def _glob_suffix(pattern, prefix):
    """Derive the remaining fnmatch language after a fixed mapped host prefix."""
    tokens = _glob_tokens(pattern)

    def closure(states):
        result = set(states)
        for index in sorted(states):
            while index < len(tokens) and tokens[index] == "*":
                index += 1
                result.add(index)
        return result

    states = closure({0})
    for character in prefix:
        states = closure(
            {
                index if tokens[index] == "*" else index + 1
                for index in states
                if index < len(tokens)
                and (tokens[index] == "*" or fnmatch.fnmatchcase(character, tokens[index]))
            }
        )
    alternatives = sorted({_glob_regex(tokens[index:]) for index in states})
    if not alternatives:
        return None
    empty = "" in alternatives
    alternatives = [value for value in alternatives if value]
    if not alternatives:
        return ""
    return "(" + "|".join(alternatives) + ")" + ("?" if empty else "")


def _path_filter(kind, path):
    return f"({kind} {json.dumps(str(path), ensure_ascii=False)})"


def _regex_filter(pattern):
    # SBPL #"..." is a regex literal: JSON/string escaping would double its
    # regex backslashes (for example, \. would stop matching a literal dot).
    return '(regex #"' + pattern.replace('"', '\\"') + '")'


def macos_profile(
    root,
    *,
    read_roots=(),
    read_only_roots=(),
    writable_roots=(),
    deny_reads=(),
    deny_writes=(),
    deny_unlinks=(),
    proxy=None,
    terminal=None,
):
    """Deny-default filesystem, IPC and network policy inherited by descendants."""

    def literal(value):
        return json.dumps(str(value), ensure_ascii=False)

    roots = tuple(dict.fromkeys((Path(root), *map(Path, read_roots))))
    readable = " ".join(f"(subpath {literal(path)})" for path in roots)
    ancestors = {parent for path in roots for parent in path.parents}
    rules = [
        "(version 1)",
        "(deny default)",
        # Codex seatbelt.rs / XNU kern_descrip.c: extent-transfer fcntls can
        # mutate a same-UID read-only-open file without file-write mediation.
        "(deny system-fcntl (fcntl-command 80 110))",
        "(allow process-fork)",
        f"(allow process-exec {readable})",
        # Every invocation has an owned root/profile; descendants inherit that
        # sandbox identity, while host and other workspace processes do not.
        "(allow process-info* (target same-sandbox))",
        "(allow signal (target same-sandbox))",
        f"(allow file-read* file-map-executable {readable})",
        # libignition opens '/' as a directory fd before using relative openat.
        '(allow file-read-data (literal "/"))',
        "(allow file-read-metadata "
        + " ".join(f"(literal {literal(path)})" for path in sorted(ancestors, key=str))
        + ")",
        f"(allow file-write* (subpath {literal(root)}))",
        '(allow file-read* file-write* file-ioctl (literal "/dev/null") (literal "/dev/tty"))',
        '(allow file-read* (literal "/dev/random") (literal "/dev/urandom") (literal "/dev/zero"))',
        '(allow file-read* (literal "/private/var/select/sh"))',
        "(allow sysctl-read "
        + " ".join(
            f'(sysctl-name "{name}")'
            for name in (
                "hw.ncpu",
                "hw.activecpu",
                "hw.logicalcpu",
                "hw.physicalcpu",
                "hw.memsize",
                "hw.pagesize",
                "kern.osrelease",
                "kern.ostype",
                "kern.osversion",
                "kern.argmax",
            )
        )
        + ")",
    ]
    if terminal is not None:
        rules.append(f"(allow file-read* file-write* file-ioctl (literal {literal(terminal)}))")
    for path in writable_roots:
        rules.append(f"(allow file-read* file-write* (subpath {literal(path)}))")
    for path in read_only_roots:
        rules.append(f"(deny file-write* (subpath {literal(path)}))")
        for parent in Path(path).parents:
            if parent.is_relative_to(root):
                rules.append(f"(deny file-write-unlink (literal {literal(parent)}))")
    rules.extend(f"(deny file-read* file-map-executable {predicate})" for predicate in deny_reads)
    rules.extend(f"(deny file-write* {predicate})" for predicate in deny_writes)
    rules.extend(
        f"(deny file-write-unlink {predicate})" for predicate in (*deny_reads, *deny_unlinks)
    )
    if proxy is not None:
        address, port = proxy
        if address != "127.0.0.1":
            raise BackendControlError(
                "macOS proxy profile requires its canonical paired loopback broker"
            )
        endpoint = f"localhost:{port}"
        rules.append(f"(allow network-outbound (remote tcp {literal(endpoint)}))")
    return "\n".join(rules)


def _root_identity(path):
    metadata = path.lstat()
    if not stat.S_ISDIR(metadata.st_mode) or metadata.st_uid != os.getuid():
        raise BackendControlError("macOS workspace root is not its owned directory")
    return {"root_device": str(metadata.st_dev), "root_inode": str(metadata.st_ino)}


def _delete_owned_root(path, expected):
    if not path.exists() and not path.is_symlink():
        return
    if _root_identity(path) != {key: expected[key] for key in ("root_device", "root_inode")}:
        raise BackendControlError(
            "macOS workspace root identity changed; cleanup was not attempted"
        )
    if "workspace_inode" in expected:
        identity = _root_identity(path / "workspace")
        if identity != {
            "root_device": expected["workspace_device"],
            "root_inode": expected["workspace_inode"],
        }:
            raise BackendControlError(
                "macOS workspace directory was replaced; cleanup was not attempted"
            )

    def restore_directory_access(fd):
        os.fchmod(fd, stat.S_IMODE(os.fstat(fd).st_mode) | 0o700)
        for name in os.listdir(fd):
            child = os.stat(name, dir_fd=fd, follow_symlinks=False)
            if stat.S_ISDIR(child.st_mode):
                os.chmod(
                    name, stat.S_IMODE(child.st_mode) | 0o700, dir_fd=fd, follow_symlinks=False
                )
                nested = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd)
                try:
                    restore_directory_access(nested)
                finally:
                    os.close(nested)

    root_fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        restore_directory_access(root_fd)
    finally:
        os.close(root_fd)
    shutil.rmtree(path)
    if path.exists() or path.is_symlink():
        raise BackendControlError("macOS owned workspace deletion was not confirmed")


class _ControlledUnixSession(UnixLocalSandboxSession):
    def __init__(self, *, state, adapter):
        super().__init__(state=state)
        self.adapter = adapter
        self._host_environment_allowlist = frozenset()

    def _prepare_exec_command(self, *command, shell, user):
        if user is not None:
            raise BackendControlError("macOS controlled workspaces use the existing host UID")
        return super()._prepare_exec_command(*command, shell=shell, user=None)

    async def _exec_checked_nonzero(self, *command):
        if (
            len(command) == 3
            and command[0] == "chmod"
            and re.fullmatch(r"0?[0-7]{3}", str(command[1]))
        ):
            path = self.normalize_path(command[2], for_write=True)
            mode = int(str(command[1]), 8)

            def apply():
                if path.is_dir():
                    with self._files.directory(path) as fd:
                        os.fchmod(fd, mode)
                else:
                    with self._files.read(path) as stream:
                        os.fchmod(stream.fileno(), mode)

            await run_sync_owned(apply)
            return
        return await super()._exec_checked_nonzero(*command)

    async def _run_file_operation_as_user(self, *args, **kwargs):
        raise BackendControlError(
            "macOS controlled file operations cannot select another host identity"
        )

    async def _resolved_exec_context(self):
        self.adapter.verify_root()
        root = self.adapter.root
        env = {
            **_CONTROL_ENV,
            "PATH": str(Path(sys.executable).parent) + os.pathsep + _CONTROL_ENV["PATH"],
            "HOME": str(root),
            "TMPDIR": str(self.adapter.directory / "scratch"),
            "PYTHONNOUSERSITE": "1",
            "PYTHONSAFEPATH": "1",
        }
        env.update(await self.state.manifest.environment.resolve())
        return env, str(root)

    async def _stage_environment(self, argv, env, *, terminal=None):
        path = await self._environment_file(env)
        quoted = shlex.quote(str(path))
        return [
            "/usr/bin/sandbox-exec",
            "-p",
            self.adapter.profile(self.state.manifest, terminal=terminal, environment_file=path),
            "/bin/sh",
            "-c",
            f'. {quoted} && exec "$@"',
            "koder-macos-workload",
            *map(str, argv),
        ], path

    async def _environment_file(self, env):
        if any(
            not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key) or "\0" in value
            for key, value in env.items()
        ):
            raise ValueError("macOS workload environment contains an invalid name or value")
        directory = self.adapter.directory / "control"
        path = directory / (uuid.uuid4().hex + ".sh")
        payload = (
            "\n".join(f"export {key}={shlex.quote(value)}" for key, value in sorted(env.items()))
            + "\n"
        )

        def write():
            self.adapter.verify_root()
            fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                output = os.open(
                    path.name,
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                    0o600,
                    dir_fd=fd,
                )
                with os.fdopen(output, "wb") as stream:
                    stream.write(payload.encode())
            finally:
                os.close(fd)

        await run_sync_owned(write)
        return path

    async def _cleanup_environment(self, path):
        def remove():
            directory = self.adapter.directory / "control"
            if path.parent != directory:
                raise BackendControlError(
                    "macOS environment cleanup left its owned control directory"
                )
            fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                os.unlink(path.name, dir_fd=fd)
            finally:
                os.close(fd)

        with suppress(OSError):
            await run_sync_owned(remove)

    async def spawn_workload(self, argv, *, cwd=None, env=None, stdio=None):
        owner = self.adapter.control
        admission = owner.capture(setup=owner.phase == Phase.SETUP)
        environment, workspace = await self._resolved_exec_context()
        environment.update(env or {})
        cwd = workspace if cwd is None else str(self.normalize_path(cwd))
        terminal = os.ttyname(stdio[0]) if stdio is not None and os.isatty(stdio[0]) else None
        wrapped, path = await self._stage_environment(argv, environment, terminal=terminal)
        process = None
        try:
            owner.recheck(admission)
            process = await self.adapter.domain.spawn(
                wrapped, cwd=cwd, env=dict(_CONTROL_ENV), stdio=stdio
            )
            for helper in self.adapter._command_environment.get():
                self.adapter._environment_owners.setdefault(helper, set()).add(process)
            scope = self.adapter._package_setup.get()
            if scope is not None:
                scope["processes"].append(process)
            owner.recheck(admission)
            return process, path, admission
        except BaseException:
            if process is not None:
                await await_owned_task(
                    asyncio.create_task(self.adapter.stop_process(process, admission))
                )
            if process is None or process.returncode is not None:
                await self._cleanup_environment(path)
            raise

    async def _exec_internal(self, *command, timeout=None):
        limits = self.adapter.control.limits
        timeout = (
            limits.command_timeout_seconds
            if timeout is None
            else min(timeout, limits.max_command_timeout_seconds)
        )
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("macOS exec timeout must be positive")
        process = path = None
        try:
            process, path, admission = await self.spawn_workload(command)
            try:
                async with asyncio.timeout(timeout):
                    stdout, stderr = await process.communicate()
            except TimeoutError as error:
                await self.adapter.stop_process(process, admission)
                raise ExecTimeoutError(command=command, timeout_s=timeout, cause=error) from error
            return ExecResult(stdout=stdout, stderr=stderr, exit_code=process.returncode)
        except asyncio.CancelledError:
            if process is not None:
                await await_owned_task(
                    asyncio.create_task(self.adapter.stop_process(process, admission))
                )
            raise
        finally:
            if path is not None and (process is None or process.returncode is not None):
                await self._cleanup_environment(path)
            if process is not None:
                await self.adapter.finish_process_environment(process)

    async def pty_exec_start(
        self,
        *command,
        timeout=None,
        shell=True,
        user=None,
        tty=False,
        yield_time_s=None,
        max_output_tokens=None,
    ):
        if timeout is not None and (not math.isfinite(timeout) or timeout <= 0):
            raise ValueError("macOS PTY timeout must be finite and positive")
        argv = self._prepare_exec_command(*command, shell=shell, user=user)
        primary = secondary = None
        try:
            if tty:
                primary, secondary = os.openpty()
            process, path, admission = await self.spawn_workload(
                argv,
                stdio=(secondary, secondary, secondary) if tty else None,
            )
        except BaseException:
            if primary is not None:
                os.close(primary)
            raise
        finally:
            if secondary is not None:
                os.close(secondary)
        entry = _UnixPtyProcessEntry(process=process, tty=tty, primary_fd=primary)
        entry.environment_path, entry.admission = path, admission
        entry.timeout_task = None
        if timeout is not None:

            async def expire():
                await asyncio.sleep(
                    min(timeout, self.adapter.control.limits.max_command_timeout_seconds)
                )
                await self.adapter.stop_process(process, admission)

            entry.timeout_task = asyncio.create_task(expire(), name="macos-pty-timeout")
        if tty:
            os.set_blocking(primary, False)
            entry.pump_tasks = [asyncio.create_task(self._pump_owned_pty(entry))]
        else:
            process.stdin.close()
            entry.pump_tasks = [
                asyncio.create_task(self._pump_process_stream(entry, stream))
                for stream in (process.stdout, process.stderr)
            ]
        entry.wait_task = asyncio.create_task(self._watch_process_exit(entry))
        async with self._pty_lock:
            process_id = allocate_pty_process_id(self._reserved_pty_process_ids)
            self._reserved_pty_process_ids.add(process_id)
            pruned = self._prune_pty_processes_if_needed()
            self._pty_processes[process_id] = entry
        if pruned is not None:
            await self._terminate_pty_entry(pruned)
        output, tokens, closed = await self._collect_pty_output(
            entry=entry,
            yield_time_ms=clamp_pty_yield_time_ms(
                10_000 if yield_time_s is None else int(yield_time_s * 1000)
            ),
            max_output_tokens=max_output_tokens,
        )
        return await self._finalize_pty_update(
            process_id=process_id,
            entry=entry,
            output=output,
            original_token_count=tokens,
            output_closed=closed,
        )

    async def _watch_process_exit(self, entry):
        try:
            await super()._watch_process_exit(entry)
        finally:
            if entry.timeout_task is not None:
                entry.timeout_task.cancel()
            await self._cleanup_environment(entry.environment_path)
            await self.adapter.finish_process_environment(entry.process)

    async def _pump_owned_pty(self, entry):
        loop = asyncio.get_running_loop()
        ready = asyncio.Event()
        fd = entry.primary_fd
        loop.add_reader(fd, ready.set)
        try:
            while True:
                await ready.wait()
                ready.clear()
                try:
                    data = os.read(fd, 16384)
                except BlockingIOError:
                    continue
                except OSError:
                    return
                if not data:
                    return
                async with entry.output_lock:
                    entry.output_chunks.append(data)
                entry.output_notify.set()
        finally:
            loop.remove_reader(fd)

    async def _terminate_pty_entry(self, entry):
        await self.adapter.stop_process(entry.process, entry.admission)
        if entry.timeout_task is not None:
            entry.timeout_task.cancel()
        for task in (*entry.pump_tasks, entry.wait_task):
            if task is not None:
                task.cancel()
        await asyncio.gather(
            *entry.pump_tasks,
            *(tuple([entry.wait_task]) if entry.wait_task else ()),
            return_exceptions=True,
        )
        if entry.primary_fd is not None:
            os.close(entry.primary_fd)
            entry.primary_fd = None
        await self._cleanup_environment(entry.environment_path)
        entry.output_closed.set()
        entry.output_notify.set()

    async def _before_stop(self):
        await super()._before_stop()
        await self.adapter.seal(None)

    async def _before_shutdown(self):
        await super()._before_shutdown()
        await self.adapter.seal(None)


class _ControlledUnixClient(snapshot_mode_client(UnixLocalSandboxClient)):
    def __init__(self, original, adapter):
        super().__init__(
            instrumentation=original._instrumentation,
            dependencies=original._dependencies,
            inherit_host_environment=False,
            host_environment_allowlist=(),
        )
        self.adapter = adapter

    async def create(self, *, snapshot=None, manifest=None, options=None):
        manifest = self.adapter.manifest_copy(manifest or Manifest())
        self._validate_manifest_for_create(manifest)
        await self.adapter.allocate(manifest)
        if self.adapter._stopping:
            raise BackendControlError("macOS allocation was revoked before session creation")
        session_id = uuid.uuid4()
        state = UnixLocalSandboxSessionState(
            session_id=session_id,
            manifest=manifest,
            snapshot=resolve_snapshot(snapshot, str(session_id)),
            workspace_root_owned=True,
            exposed_ports=(),
        )
        inner = _ControlledUnixSession(state=state, adapter=self.adapter)
        self.adapter.session = inner
        return self._wrap_session(inner, instrumentation=self._instrumentation)

    async def resume(self, state):
        if not isinstance(state, UnixLocalSandboxSessionState):
            raise TypeError("controlled macOS recovery requires Unix-local session state")
        state.assert_path_grants_rebound()
        if not self.adapter.recovery_confirmed:
            raise BackendControlError("macOS recovery requires confirmed prior domain cleanup")
        return await self.create(manifest=state.manifest, snapshot=state.snapshot)

    async def delete(self, session):
        result = await self.adapter.terminate(self, session)
        if result.status != "confirmed-deleted":
            raise BackendControlError("macOS workspace deletion is unconfirmed")
        return session


class UnixLocalBackendControl:
    execution_identity = BackendExecutionIdentity()
    workload_environment = {}
    requires_loopback_pair = True

    def __init__(self, plan):
        self.plan, self.owner = plan, uuid.uuid4().hex
        self.control = self.domain = self.session = None
        self.allocation_started = False
        self.directory = self.root_for(self.owner)
        self.root = self.directory / "workspace"
        self._context = self._root_identity = None
        self._workspace_identity = None
        self.prepared = self.origin = self.settings_origin = None
        self._command_environment = ContextVar("macos_command_environment", default=())
        self._package_setup = ContextVar("macos_package_setup", default=None)
        self._environment_owners, self._retired_environment = {}, set()
        self._proxy = self._ca = None
        self._domain_lock = asyncio.Lock()
        self._revoker = self._revoke_task = None
        self._stopping = self._profile_ready = self.recovery_confirmed = False

    @staticmethod
    def root_for(owner):
        return Path(tempfile.gettempdir()).resolve() / (
            "koder-macos-" + hashlib.sha256(owner.encode()).hexdigest()[:32]
        )

    @property
    def client_environment(self):
        return (
            {}
            if self._ca is None
            else {
                name: str(self._ca)
                for name in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "NODE_EXTRA_CA_CERTS")
            }
        )

    def check_required_capabilities(self, *, workspace_stdio=False):
        _native_api().check_native_runtime()
        if self.plan.network_path not in {"HostToolsOnly", "ForcedProxy"}:
            raise BackendControlError(
                "macOS supports HostToolsOnly or the exact local ForcedProxy route"
            )
        limits = self.plan.config.limits
        if any(
            value is not None
            for value in (limits.resources.cpu, limits.resources.memory_mib, limits.resources.pids)
        ):
            raise BackendControlError(
                "macOS controlled workspaces have no per-workspace CPU/memory/PID quota"
            )
        if limits.require_native_expiry:
            raise BackendControlError(
                "macOS process ownership has no native owner-death or absolute-expiry guarantee"
            )

    def bind_control(self, control):
        self.control, self.owner = control, control.identity.generation
        self.directory = self.root_for(self.owner)
        self.root = self.directory / "workspace"
        self._revoker = control.add_revoker(self._revoke)

    def bind_file_policy(self, prepared, *, origin, settings_origin):
        self.prepared, self.origin, self.settings_origin = (
            prepared,
            Path(origin),
            Path(settings_origin),
        )

    def file_predicates(self):
        from .policy import DEFAULT_PROTECTED_PATHS

        bases = tuple(
            dict.fromkeys(
                base
                for base in (
                    self.plan.base_policy,
                    *(bound.base_policy for bound in self.plan.authority_bounds),
                )
                if base is not None
            )
        )
        if not bases:
            return (), (), ()
        if self.prepared is None:
            raise BackendControlError(
                "macOS base file policy requires its current prepared input mapping"
            )
        mappings = [(PurePosixPath(), self.prepared.origin, False)]

        def mapped(path):
            candidates = [
                item
                for item in mappings
                if path == item[0] or not item[2] and path.is_relative_to(item[0])
            ]
            prefix, source, _ = max(candidates, key=lambda item: (len(item[0].parts), item[2]))
            return source / path.relative_to(prefix)

        for prefix, source in sorted(
            self.prepared.source_roots.items(), key=lambda item: len(PurePosixPath(item[0]).parts)
        ):
            prefix, source = PurePosixPath(prefix), Path(source)
            if mapped(prefix) != source:
                mappings = [item for item in mappings if item[0] != prefix or item[2]]
                mappings.append((prefix, source, False))
        for name, imported in self.prepared.imported.items():
            prefix = PurePosixPath(name)
            if mapped(prefix) != imported.source:
                mappings.append((prefix, imported.source, True))
        reads, writes, unlinks = set(), set(), set()

        def protect_ancestors(path):
            for parent in path.parents:
                if parent.is_relative_to(self.root):
                    unlinks.add(_path_filter("literal", parent))

        if any(base.mode == "read-only" for base in bases):
            writes.add(_path_filter("subpath", self.root))
        for base in bases:
            policy = base.policy()
            for base_root in {Path(base.origin), Path(base.settings_origin)}:
                for pattern in base.deny_read:
                    denied = Path(pattern).expanduser()
                    denied = denied if denied.is_absolute() else base_root / denied
                    reads.add(_path_filter("subpath", denied))
                    reads.add(_regex_filter("^" + _glob_regex(_glob_tokens(str(denied))) + "$"))
                writes.update(
                    _path_filter("subpath", path) for path in policy.protected_path_roots(base_root)
                )
                for pattern in policy.deny_write_globs():
                    writes.add(_regex_filter("^" + _glob_regex(_glob_tokens(pattern)) + "$"))
                    if "/" not in pattern:
                        writes.add(
                            _regex_filter("^(.*/)?" + _glob_regex(_glob_tokens(pattern)) + "$")
                        )
            for prefix, source, exact in mappings:
                destination = self.root / prefix
                exclusions = (
                    []
                    if exact
                    else [
                        _path_filter("literal" if child_exact else "subpath", self.root / child)
                        for child, _, child_exact in mappings
                        if (child != prefix or child_exact) and child.is_relative_to(prefix)
                    ]
                )

                def bounded(predicate):
                    return (
                        "(require-all "
                        + " ".join(
                            (
                                _path_filter("literal" if exact else "subpath", destination),
                                predicate,
                                *(f"(require-not {item})" for item in exclusions),
                            )
                        )
                        + ")"
                    )

                def literal_rule(host, denied):
                    if host.is_relative_to(denied):
                        protect_ancestors(destination)
                        return bounded(_path_filter("literal" if exact else "subpath", destination))
                    if not exact and denied.is_relative_to(host):
                        protect_ancestors(destination / denied.relative_to(host))
                        return bounded(
                            _path_filter("subpath", destination / denied.relative_to(host))
                        )
                    return None

                def glob_rule(host, pattern, *, protect=True):
                    if exact:
                        result = (
                            bounded(_path_filter("literal", destination))
                            if fnmatch.fnmatchcase(str(host), pattern)
                            else None
                        )
                        if result and protect:
                            protect_ancestors(destination)
                        return result
                    suffix = _glob_suffix(pattern, str(host))
                    result = (
                        bounded(_regex_filter("^" + re.escape(str(destination)) + suffix + "$"))
                        if suffix is not None
                        else None
                    )
                    if result and protect:
                        for parent_pattern in PurePosixPath(pattern).parents:
                            parent = glob_rule(host, str(parent_pattern), protect=False)
                            if parent:
                                unlinks.add("(require-all (vnode-type DIRECTORY) " + parent + ")")
                    return result

                for host, base_root in base.path_views(
                    source, origin=self.origin, settings_origin=self.settings_origin
                ):
                    for pattern in base.deny_read:
                        denied = Path(pattern).expanduser()
                        denied = denied if denied.is_absolute() else base_root / denied
                        reads.update(
                            item
                            for item in (literal_rule(host, denied), glob_rule(host, str(denied)))
                            if item
                        )
                    for pattern, protected in (
                        *((value, True) for value in base.protected_paths),
                        *((value, False) for value in base.deny_write),
                    ):
                        if "*" in pattern:
                            continue
                        denied = Path(pattern).expanduser()
                        denied = denied if denied.is_absolute() else base_root / denied
                        for candidate in {denied, denied.resolve()}:
                            item = literal_rule(host, candidate)
                            if item:
                                scope = self._package_setup.get()
                                if (
                                    scope is not None
                                    and protected
                                    and pattern == ".koder"
                                    and base.protected_paths == DEFAULT_PROTECTED_PATHS
                                ):
                                    self.control.recheck(scope["admission"])
                                    item = (
                                        "(require-all "
                                        + item
                                        + " (require-not "
                                        + _path_filter("subpath", scope["root"])
                                        + "))"
                                    )
                                writes.add(item)
                    for pattern in policy.deny_write_globs():
                        item = glob_rule(host, pattern)
                        if item:
                            writes.add(item)
                        if fnmatch.fnmatchcase(host.name, pattern):
                            writes.add(bounded(_path_filter("literal", destination)))
                        if "/" not in pattern:
                            writes.add(
                                _regex_filter(
                                    "^"
                                    + re.escape(str(self.root))
                                    + "/(.*/)?"
                                    + _glob_regex(_glob_tokens(pattern))
                                    + "$"
                                )
                            )
        return tuple(sorted(reads)), tuple(sorted(writes)), tuple(sorted(unlinks))

    def _owned_session(self, session):
        inner = session._inner
        if inner is not self.session:
            raise BackendControlError(
                "macOS filesystem operation belongs to another execution session"
            )
        self.verify_root()
        return inner

    async def publish_directory(self, session, source, destination):
        inner = self._owned_session(session)
        source, destination = (
            inner.normalize_path(path, for_write=True) for path in (source, destination)
        )
        if not source.is_relative_to(self.root) or not destination.is_relative_to(self.root):
            raise BackendControlError("macOS publication must remain inside its owned workspace")

        def rename():
            library = ctypes.CDLL(None, use_errno=True)
            operation = library.renameatx_np
            operation.argtypes = [
                ctypes.c_int,
                ctypes.c_char_p,
                ctypes.c_int,
                ctypes.c_char_p,
                ctypes.c_uint,
            ]
            operation.restype = ctypes.c_int
            with (
                inner._files.parent(source, for_write=True) as (src_fd, src_name),
                inner._files.parent(destination, for_write=True) as (dst_fd, dst_name),
            ):
                if not stat.S_ISDIR(
                    os.stat(src_name, dir_fd=src_fd, follow_symlinks=False).st_mode
                ):
                    raise BackendControlError("macOS publication requires a directory source")
                if (
                    operation(
                        src_fd, os.fsencode(src_name), dst_fd, os.fsencode(dst_name), 0x00000004
                    )
                    == 0
                ):
                    return ExecResult(stdout=b"", stderr=b"", exit_code=0)
                code = ctypes.get_errno()
                if code == errno.EEXIST:
                    return ExecResult(stdout=b"", stderr=b"destination already exists", exit_code=1)
                raise BackendControlError("macOS directory publication outcome is unconfirmed")

        return await run_sync_owned(rename)

    async def workspace_metadata(self, session, path, *, user=None):
        if user is not None:
            raise BackendControlError("macOS metadata uses the existing host UID")
        inner = self._owned_session(session)
        path = inner._normalize_entry_path(path)

        def inspect():
            try:
                with inner._files.parent(path) as (parent, name):
                    entry = os.stat(name, dir_fd=parent, follow_symlinks=False)
            except FileNotFoundError:
                return None
            kind = (
                "d"
                if stat.S_ISDIR(entry.st_mode)
                else "-"
                if stat.S_ISREG(entry.st_mode)
                else "l"
                if stat.S_ISLNK(entry.st_mode)
                else "?"
            )
            return kind, stat.S_IMODE(entry.st_mode) & 0o777

        return await run_sync_owned(inspect)

    async def chmod_workspace(self, session, path, mode, *, user=None):
        if user is not None:
            raise BackendControlError("macOS chmod uses the existing host UID")
        if type(mode) is not int or not 0 <= mode <= 0o777:
            raise ValueError("macOS workspace mode must contain only 0777 permission bits")
        inner = self._owned_session(session)
        await inner._exec_checked_nonzero("chmod", f"{mode:04o}", path)

    async def remove_empty_directory(self, session, path, *, user=None):
        if user is not None:
            raise BackendControlError("macOS rmdir uses the existing host UID")
        inner = self._owned_session(session)
        path = inner._normalize_entry_path(path, for_write=True)

        def remove():
            with inner._files.parent(path, for_write=True) as (parent, name):
                os.rmdir(name, dir_fd=parent)

        await run_sync_owned(remove)

    async def prepare_command_environment(self, session, command, values):
        inner = self._owned_session(session)
        if not values:
            return command, None
        path = await inner._environment_file(values)
        pending = set(self._command_environment.get())
        pending.add(path)
        self._command_environment.set(pending)
        self._environment_owners[path] = set()
        return f". {shlex.quote(str(path))} && {command}", path

    async def cleanup_command_environment(self, session, path):
        if path is None:
            return
        inner = self._owned_session(session)
        pending = self._command_environment.get()
        if isinstance(pending, set):
            pending.discard(path)
        self._retired_environment.add(path)
        if not any(
            process.returncode is None for process in self._environment_owners.get(path, ())
        ):
            await inner._cleanup_environment(path)
            self._environment_owners.pop(path, None)
            self._retired_environment.discard(path)

    async def finish_process_environment(self, process):
        if process.returncode is None:
            return
        for path, owners in tuple(self._environment_owners.items()):
            owners.discard(process)
            if not owners and path in self._retired_environment:
                await self.session._cleanup_environment(path)
                self._environment_owners.pop(path, None)
                self._retired_environment.discard(path)

    def _setup_write_denied(self, path, manifest):
        from .policy import DEFAULT_PROTECTED_PATHS
        from .workspace import protected_write_violation

        if any(
            grant.read_only and path.is_relative_to(Path(grant.path))
            for grant in manifest.extra_path_grants
        ):
            return True
        source = (
            self.prepared.source_path(PurePosixPath(path.relative_to(self.root)))
            if self.prepared is not None
            else path
        )
        for base in (
            self.plan.base_policy,
            *(bound.base_policy for bound in self.plan.authority_bounds),
        ):
            if base is None:
                continue
            if base.mode == "read-only":
                return True
            policy = base.policy()
            if policy.protected_paths == DEFAULT_PROTECTED_PATHS:
                policy = replace(
                    policy,
                    protected_paths=tuple(
                        value for value in policy.protected_paths if value != ".koder"
                    ),
                )
            for target, root in base.path_views(
                source, origin=self.origin, settings_origin=self.settings_origin
            ):
                if protected_write_violation(
                    "touch -- " + shlex.quote(str(target)),
                    policy=policy,
                    repo_root=root,
                    allow_opaque_scripts=True,
                ):
                    return True
        return False

    @asynccontextmanager
    async def package_setup_scope(self, session, root):
        inner = self._owned_session(session)
        admission = self.control.capture(setup=True)
        root = inner.normalize_path(root, for_write=True)
        declared = {
            self.root / ".koder/capabilities" / hashlib.sha256(item.id.encode()).hexdigest()[:24]
            for item in self.plan.config.capabilities
        }
        if root not in declared or self._setup_write_denied(root, inner.state.manifest):
            raise BackendControlError(
                "macOS package SETUP scope is not authorized by the current file policy"
            )
        modes = []

        def prepare(path):
            if self._setup_write_denied(path, inner.state.manifest):
                return
            with inner._files.directory(path) as fd:
                metadata = os.fstat(fd)
                mode = stat.S_IMODE(metadata.st_mode)
                modes.append((path, metadata.st_dev, metadata.st_ino, mode))
                os.fchmod(fd, mode | 0o700)
                for name in os.listdir(fd):
                    if stat.S_ISDIR(os.stat(name, dir_fd=fd, follow_symlinks=False).st_mode):
                        prepare(path / name)

        def restore():
            for path, device, inode, mode in reversed(modes):
                with inner._files.directory(path) as fd:
                    current = os.fstat(fd)
                    if (current.st_dev, current.st_ino) != (device, inode):
                        raise BackendControlError(
                            "macOS package directory changed before mode restoration"
                        )
                    os.fchmod(fd, mode)

        scope = {"root": root, "admission": admission, "processes": []}
        token = self._package_setup.set(scope)
        try:
            await run_sync_owned(prepare, root)
            self.control.recheck(admission)
            yield
        finally:
            self._package_setup.reset(token)
            try:
                for process in scope["processes"]:
                    await await_owned_task(
                        asyncio.create_task(self.stop_process(process, admission))
                    )
                await run_sync_owned(restore)
            except BaseException:
                self.control.revoke_access("package_mode_restore_unconfirmed")
                raise

    def _revoke(self):
        if (
            self.domain is not None
            and not self._stopping
            and (self._revoke_task is None or self._revoke_task.done())
        ):
            self._revoke_task = asyncio.create_task(self.seal(None), name="macos-domain-revoke")
            self._revoke_task.add_done_callback(
                lambda task: None if task.cancelled() else task.exception()
            )

    async def proxy_host(self, client=None):
        route = self.plan.config.network.proxy_route
        return route.advertised_address if route is not None else "127.0.0.1"

    def configure_proxy(self, ip, port, public_ca=None):
        if ip != "127.0.0.1" or type(port) is not int or not 1 <= port <= 65535:
            raise BackendControlError("macOS ForcedProxy requires an exact loopback TCP endpoint")
        self._proxy, self._ca = (
            (ip, port),
            Path(public_ca).resolve() if public_ca is not None else None,
        )

    def manifest_copy(self, manifest):
        if (
            manifest.users
            or manifest.groups
            or any(
                type(entry) not in {Dir, File, LocalDir, LocalFile}
                or entry.group is not None
                or entry.permissions.to_mode() & 0o7000
                for _, entry in manifest.iter_entries()
            )
        ):
            raise BackendControlError(
                "macOS v1 requires passive manifest entries and the existing host UID"
            )
        for grant in manifest.extra_path_grants:
            if grant.host_path is not None or not grant.read_only:
                raise BackendControlError("macOS host path grants must be explicit read-only paths")
        old_root = Path(manifest.root)
        grants = tuple(
            grant.model_copy(
                update={"path": str(self.root / Path(grant.path).relative_to(old_root))}
            )
            if Path(grant.path).is_relative_to(old_root)
            else grant.model_copy(update={"path": str(Path(grant.path).resolve())})
            for grant in manifest.extra_path_grants
        )
        return manifest.model_copy(
            update={"root": str(self.root), "extra_path_grants": grants}, deep=True
        )

    def configure(self, client, options, manifest):
        self.check_required_capabilities()
        options = options or UnixLocalSandboxClientOptions()
        if options.exposed_ports:
            raise BackendControlError("macOS controlled workspaces do not expose listening ports")
        if self.plan.network_path == "ForcedProxy" and (self._proxy is None or self._ca is None):
            raise BackendControlError(
                "macOS ForcedProxy route must be configured before allocation"
            )
        self.manifest_copy(manifest)
        return _ControlledUnixClient(client, self), options

    def profile(self, manifest, *, terminal=None, environment_file=None):
        roots = [
            *runtime_read_roots(),
            *(Path(grant.path) for grant in manifest.extra_path_grants),
        ]
        if self._ca is not None:
            roots.append(self._ca)
        if environment_file is not None:
            roots.append(environment_file)
        roots.extend(sorted(self._command_environment.get()))
        read_only = tuple(
            dict.fromkeys(
                path
                for grant in manifest.extra_path_grants
                if grant.read_only
                for path in (Path(grant.path), Path(grant.path).resolve())
            )
        )
        deny_reads, deny_writes, deny_unlinks = self.file_predicates()
        return macos_profile(
            self.root,
            read_roots=roots,
            read_only_roots=read_only,
            writable_roots=(self.directory / "scratch",),
            deny_reads=deny_reads,
            deny_writes=deny_writes,
            deny_unlinks=deny_unlinks,
            proxy=self._proxy if self.plan.network_path == "ForcedProxy" else None,
            terminal=terminal,
        )

    async def allocation_context(self):
        self._context = {
            "owner": self.owner,
            "controller_id": self.domain.controller_id
            if self.domain is not None
            else _native_api().MacOSProcessDomain._controller_id,
            "root": str(self.directory),
            **(self._root_identity or {}),
            **(
                {
                    "workspace_device": self._workspace_identity["root_device"],
                    "workspace_inode": self._workspace_identity["root_inode"],
                }
                if self._workspace_identity is not None
                else {}
            ),
        }
        return dict(self._context)

    def allocation_context_hint(self):
        return {} if self._context is None else dict(self._context)

    def allocation_identity(self):
        return {} if self._root_identity is None else {"workspace_root": str(self.root)}

    async def allocate(self, manifest):
        async def owned():
            if self._stopping or self.allocation_started:
                raise BackendControlError("macOS owned allocation is stopped or already started")
            self.allocation_started = True
            async with self._domain_lock:
                await self._allocate_owned(manifest)

        await await_owned_task(asyncio.create_task(owned(), name="macos-owned-allocation"))

    async def _allocate_owned(self, manifest):
        await self.allocation_context()
        try:
            self.domain = await _native_api().MacOSProcessDomain.create(self.owner)
        finally:
            if self.domain is None:
                self.domain = _native_api().MacOSProcessDomain.lookup(self.owner)
            await self.allocation_context()
        await self.domain.set_admission(False)
        if self._stopping:
            raise BackendControlError("macOS allocation was revoked before workspace creation")
        await run_sync_owned(self.directory.mkdir, mode=0o700)
        self._root_identity = _root_identity(self.directory)
        await run_sync_owned(self.root.mkdir, mode=0o700)
        self._workspace_identity = _root_identity(self.root)
        await self.allocation_context()
        await run_sync_owned((self.directory / "control").mkdir, mode=0o700)
        await run_sync_owned((self.directory / "scratch").mkdir, mode=0o700)
        if self._stopping:
            raise BackendControlError("macOS allocation was revoked before profile validation")
        await self.domain.set_admission(True)
        try:
            process = await self.domain.spawn(
                ["/usr/bin/sandbox-exec", "-p", self.profile(manifest), "/usr/bin/true"],
                cwd=str(self.root),
                env=dict(_CONTROL_ENV),
            )
            async with asyncio.timeout(5):
                await process.communicate()
            if process.returncode != 0:
                raise BackendControlError("macOS workspace profile was not accepted")
            if self.plan.network_path == "ForcedProxy":
                await self._probe_proxy(manifest)
            self._profile_ready = True
        finally:
            await self.domain.set_admission(False)
            await self.domain.stop()

    async def _probe_proxy(self, manifest):
        process = await self.domain.spawn(
            [
                "/usr/bin/sandbox-exec",
                "-p",
                self.profile(manifest),
                sys.executable,
                "-I",
                "-S",
                "-c",
                _PROXY_PROBE,
                str(self._ca),
                str(self._proxy[1]),
            ],
            cwd=str(self.root),
            env=dict(_CONTROL_ENV),
        )
        async with asyncio.timeout(10):
            stdout, _ = await process.communicate()
        if process.returncode != 0 or stdout != b"koder-proxy-ready\n":
            raise BackendControlError("macOS paired proxy TLS/auth probe was not confirmed")

    def verify_root(self):
        if (
            self._root_identity is None
            or _root_identity(self.directory) != self._root_identity
            or _root_identity(self.root) != self._workspace_identity
        ):
            raise BackendControlError("macOS owned workspace root identity changed")

    async def verify(self, workspace):
        session = await workspace.start()
        if session._inner is not self.session or not self._profile_ready:
            raise BackendControlError("macOS execution session/profile ownership is unconfirmed")
        self.verify_root()
        status = await self.domain.status()
        if not status["valid"]:
            self.control.revoke_access("process_domain_unconfirmed")
            raise BackendControlError("macOS native process ownership is unconfirmed")
        return (
            PolicyEnforcement(
                "compute network",
                "backend",
                "deny-default macOS profile",
                requested=self.plan.network_path,
                effective=self.plan.network_path,
                executor="unix-local",
                evidence=("native profile launch accepted",),
            ),
            PolicyEnforcement(
                "process domain",
                "backend",
                "Endpoint Security descendant domain",
                effective="owned",
                executor="unix-local",
                evidence=("current native domain status",),
            ),
        )

    async def control_updated(self, record):
        if self.domain is None or self._stopping:
            return
        if self._revoke_task is not None and self._revoke_task is not asyncio.current_task():
            await asyncio.shield(self._revoke_task)
            self._revoke_task = None
        async with self._domain_lock:
            phase = self.control.phase
            await self.domain.set_admission(phase in {Phase.SETUP, Phase.RUN})

    async def seal(self, workspace):
        if self.domain is None:
            return
        try:
            async with self._domain_lock:
                await self.domain.set_admission(False)
                await self.domain.stop()
                status = await self.domain.status()
                if (
                    not status["valid"]
                    or not status["quiescent"]
                    or status["active_processes"]
                    or status["pending_spawns"]
                ):
                    raise BackendControlError("macOS process domain seal is unconfirmed")
        except Exception:
            if self.control is not None:
                self.control.revoke_access("process_domain_unconfirmed")
            raise

    async def stop_process(self, process, admission):
        async with self._domain_lock:
            try:
                await process.terminate()
            except Exception:
                self.control.revoke_access("process_domain_unconfirmed")
                raise
            if self.control is not None and not self._stopping:
                try:
                    self.control.recheck(admission)
                except PermissionError:
                    return
                await self.domain.set_admission(True)
                try:
                    self.control.recheck(admission)
                except PermissionError:
                    await self.domain.set_admission(False)
                    await self.domain.stop()

    async def command_running(self, workspace, process_id):
        session = await workspace.start()
        entry = session._inner._pty_processes.get(process_id)
        if entry is None:
            return False
        status = await self.domain.status(command_id=entry.process.command_id)
        return bool(status["active_processes"] or status["pending_spawns"])

    async def read_bounded(self, workspace, path, *, user, max_bytes, timeout):
        validate_bounded_read_limits(max_bytes, timeout)
        if user is not None:
            raise BackendControlError("macOS file access uses the existing host UID")
        session = await workspace.start()
        self.verify_root()
        async with asyncio.timeout(timeout):
            return await session.read_bounded(path, max_bytes=max_bytes)

    async def preparation_environment(self, workspace):
        await self.verify(workspace)
        return {
            "architecture": platform.machine(),
            "kernel": platform.release(),
            "runtime": str(Path(sys.executable).resolve()),
            "process_domain_abi": "1",
        }

    async def apply_limits(self, new_plan):
        previous = self.plan
        self.plan = new_plan
        try:
            self.check_required_capabilities()
        except BaseException:
            self.plan = previous
            raise
        await self.control_updated({})

    async def prepare_recovery(self, record, *, data_root, allocations):
        from .recovery import load_allocation_generation

        previous = record["control"]["identity"]["generation"]
        allocation = next((item for item in allocations if item["generation"] == previous), None)
        if allocation is None:
            allocation = await run_sync_owned(load_allocation_generation, data_root, previous)
        if (
            allocation["session_id"] != self.control.identity.session_id
            or allocation["node_id"] != self.control.identity.node_id
        ):
            raise BackendControlError("macOS recovery receipt belongs to another workspace")
        self.recovery_confirmed = (allocation.get("stop_result") or {}).get(
            "status"
        ) == "confirmed-deleted"
        if not self.recovery_confirmed:
            result = await self.terminate_by_owner(
                previous,
                expected_context=allocation.get("backend_context"),
                creation_settled=allocation.get("creation_settled", False),
            )
            self.recovery_confirmed = result.status == "confirmed-deleted"
        if not self.recovery_confirmed:
            raise BackendControlError("macOS prior process domain cleanup remains unconfirmed")

    async def terminate_by_owner(self, owner, *, creation_settled=False, expected_context=None):
        domain = _native_api().MacOSProcessDomain.lookup(owner)
        if (
            not expected_context
            or expected_context.get("owner") != owner
            or expected_context.get("root") != str(self.root_for(owner))
        ):
            return StopResult("unconfirmed", "macOS-owner-context-mismatch")
        if not creation_settled:
            return StopResult("unconfirmed", "macOS-allocation-still-pending")
        if (
            domain is None
            and expected_context.get("controller_id")
            == _native_api().MacOSProcessDomain._controller_id
            and not self.root_for(owner).exists()
        ):
            return StopResult("confirmed-deleted", "macOS-current-controller-resource-absent")
        if domain is None or domain.controller_id != expected_context.get("controller_id"):
            return StopResult("unconfirmed", "macOS-prior-controller-outcome-unknown")
        try:
            await domain.set_admission(False)
            await domain.stop()
            status = await domain.status()
            if (
                not status["valid"]
                or not status["quiescent"]
                or status["active_processes"]
                or status["pending_spawns"]
            ):
                return StopResult("unconfirmed", "macOS-process-domain-not-empty")
            root = self.root_for(owner)
            if root.exists() or root.is_symlink():
                if not all(key in expected_context for key in ("root_device", "root_inode")):
                    return StopResult("unconfirmed", "macOS-workspace-identity-missing")
                await run_sync_owned(_delete_owned_root, root, expected_context)
            await domain.aclose()
            return StopResult("confirmed-deleted", "macOS-owned-domain-and-root-deleted")
        except Exception as error:
            return StopResult(
                "unconfirmed", "macOS-owned-cleanup-unconfirmed:" + type(error).__name__
            )

    async def terminate(self, client, session):
        self._stopping = True
        if self.domain is None and not self.allocation_started:
            return StopResult("confirmed-deleted", "macOS-not-allocated")
        async with self._domain_lock:
            result = await self.terminate_by_owner(
                self.owner, expected_context=self._context, creation_settled=True
            )
        if result.status == "confirmed-deleted":
            self.domain = None
            self.allocation_started = False
            self.prepared = self.origin = self.settings_origin = None
            self._environment_owners.clear()
            self._retired_environment.clear()
        return result

    async def closed_result(self, workspace):
        return await self.terminate(None, None)

    async def aclose(self):
        if self._revoker is not None:
            self._revoker()
            self._revoker = None
        if self._revoke_task is not None:
            await asyncio.gather(self._revoke_task, return_exceptions=True)
        if self.domain is not None and not self.allocation_started:
            await self.domain.aclose()
            self.domain = None

    async def prepare_stdio(self, workspace, *, cwd, user=None, env=None):
        if user is not None:
            raise BackendControlError("macOS stdio uses the existing host UID")
        session = await workspace.start()
        self.verify_root()
        return _MacOSStdio(self, session._inner, cwd=cwd, env=dict(env or {}))


class _MacOSStdio:
    def __init__(self, adapter, session, *, cwd, env):
        self.adapter, self.session, self.cwd, self.env = adapter, session, cwd, env
        self.control, self.admission = adapter.control, adapter.control.capture()
        self.process = self.environment_path = None
        self.revoked = self.started = False
        self._pending, self._buffer, self._requests = {}, {}, set()
        self._lock = asyncio.Lock()
        self._remove_revoker = self.control.add_revoker(self.revoke)

    def _check(self):
        if self.revoked:
            raise ConnectionError("macOS stdio was revoked")
        self.control.recheck(self.admission)

    async def start(self, argv):
        self._check()
        if self.started:
            raise RuntimeError("macOS stdio cannot be restarted")
        self.started = True
        task = asyncio.current_task()
        self._requests.add(task)
        try:
            self.process, self.environment_path, _ = await self.session.spawn_workload(
                argv, cwd=self.cwd, env=self.env
            )
            self._check()
        finally:
            self._requests.discard(task)

    async def read(self, max_bytes):
        self._check()
        if max_bytes <= 0:
            raise ValueError("macOS stdio reads require a positive byte limit")
        task = asyncio.current_task()
        self._requests.add(task)
        try:
            async with self._lock:
                while True:
                    self._check()
                    for channel, data in tuple(self._buffer.items()):
                        self._buffer.pop(channel)
                        if len(data) > max_bytes:
                            self._buffer[channel] = data[max_bytes:]
                        return channel, data[:max_bytes]
                    for channel in ("stdout", "stderr"):
                        if channel not in self._pending:
                            stream = getattr(self.process, channel)
                            self._pending[channel] = asyncio.create_task(stream.read(max_bytes))
                    active = [task for task in self._pending.values() if task is not None]
                    if not active:
                        return None
                    done, _ = await asyncio.wait(active, return_when=asyncio.FIRST_COMPLETED)
                    self._check()
                    for channel, pending in tuple(self._pending.items()):
                        if pending in done:
                            data = pending.result()
                            if data:
                                self._buffer[channel] = data
                                self._pending.pop(channel)
                            else:
                                self._pending[channel] = None
        finally:
            self._requests.discard(task)

    async def write(self, value):
        self._check()
        task = asyncio.current_task()
        self._requests.add(task)
        try:
            self.process.stdin.write(value)
            await self.process.stdin.drain()
            self._check()
        finally:
            self._requests.discard(task)

    def close_stdin(self):
        if self.process is not None and self.process.stdin is not None:
            self.process.stdin.close()

    def revoke(self):
        self.revoked = True
        self.close_stdin()
        for task in (*self._requests, *self._pending.values()):
            if task is not None and task is not asyncio.current_task():
                task.cancel()

    async def wait(self):
        return None if self.process is None else await self.process.wait()

    async def aclose(self):
        self.revoke()
        if self.process is not None:
            await self.adapter.stop_process(self.process, self.admission)
            await self.adapter.finish_process_environment(self.process)
        await asyncio.gather(
            *(task for task in self._pending.values() if task is not None), return_exceptions=True
        )
        if self.environment_path is not None:
            await self.session._cleanup_environment(self.environment_path)
        self._remove_revoker()

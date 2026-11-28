"""Agents SDK sandbox client for Apple's ``container`` CLI.

Apple ``container`` runs every OCI container as its own lightweight Linux VM
on Apple silicon (macOS 26+). Each call is an argument vector, never a host
shell string. The workspace is a copy hydrated through ``container exec -i``
tar streams; host sources are never bind-mounted read-write, and only
explicitly declared read-only reference mounts are attached.
"""

from __future__ import annotations

import asyncio
import io
import json
import shlex
import uuid
from contextlib import suppress
from pathlib import Path
from typing import Literal

from agents.sandbox import Manifest
from agents.sandbox.session.base_sandbox_session import BaseSandboxSession
from agents.sandbox.session.sandbox_client import BaseSandboxClient, BaseSandboxClientOptions
from agents.sandbox.session.sandbox_session_state import SandboxSessionState
from agents.sandbox.snapshot import SnapshotBase, SnapshotSpec, resolve_snapshot
from agents.sandbox.types import ExecResult, User
from pydantic import AliasChoices, Field

from .guest_cgroup import (
    CGROUP_JOIN_DAEMON,
    CGROUP_JOIN_SOCKET,
    CGROUP_SETUP,
    WORKLOAD_CGROUP,
    cgroup_values,
    joined,
)
from .guest_file_io import (
    EXIT_NOT_FOUND,
    EXIT_NOT_REGULAR,
    EXIT_SYMLINK_OR_ESCAPE,
    anchor_root_for,
    read_command,
    write_command,
)

OWNER_ENV = "KODER_WORKSPACE_OWNER"
OWNER_LABEL = "io.koder.workspace-control"
IDLE_COMMAND = (
    "mkdir -p /workspace /koder-runtime && trap 'exit 0' TERM INT; "
    "while :; do sleep 3600 & wait $!; done"
)


class AppleContainerError(RuntimeError):
    """A container CLI call failed; its stderr is not echoed (it may hold paths)."""


async def run_container(
    binary: str, *arguments, input: bytes | None = None, timeout: float | None = 60
) -> tuple[int, bytes, bytes]:
    process = await asyncio.create_subprocess_exec(
        binary,
        *(str(argument) for argument in arguments),
        stdin=asyncio.subprocess.PIPE if input is not None else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        async with asyncio.timeout(timeout):
            stdout, stderr = await process.communicate(input)
    except BaseException:
        with suppress(ProcessLookupError):
            process.kill()
        await process.wait()
        raise
    return process.returncode, stdout, stderr


class AppleContainerSandboxClientOptions(BaseSandboxClientOptions):
    type: Literal["apple-container"] = "apple-container"
    image: str = "python:3.13-slim"
    container_bin: str = Field(
        default="container",
        validation_alias=AliasChoices("container_bin", "containerBin"),
    )
    cpus: float = 2.0
    memory_mib: int = Field(
        default=1024,
        validation_alias=AliasChoices("memory_mib", "memoryMib"),
    )
    boot_timeout_seconds: float = Field(
        default=60.0,
        validation_alias=AliasChoices("boot_timeout_seconds", "bootTimeoutSeconds"),
    )
    # Host path -> guest path; validated by the control adapter before creation.
    read_only_mounts: dict[str, str] = Field(
        default_factory=dict,
        validation_alias=AliasChoices("read_only_mounts", "readOnlyMounts"),
    )
    labels: dict[str, str] = Field(default_factory=dict)
    # Exact guest cgroup v2 quotas (cpu, memory_mib, pids) inside the VM sizing.
    workload_quotas: dict[str, float | int] = Field(
        default_factory=dict,
        json_schema_extra={"internal": True},
    )


class AppleContainerSessionState(SandboxSessionState):
    type: Literal["apple-container"] = "apple-container"
    container_id: str
    image: str
    image_digest: str | None = None
    container_bin: str = "container"
    owner_id: str = ""
    # The creation options, so recovery can start an equivalent fresh container.
    run_options: dict = Field(default_factory=dict)


def run_arguments(
    options: AppleContainerSandboxClientOptions, container_id: str, owner_id: str
) -> list[str]:
    """The exact ``container run`` vector: no network, no capabilities, idle PID 1."""
    mounts = [
        argument
        for source, target in sorted(options.read_only_mounts.items())
        for argument in ("--mount", f"type=bind,source={source},target={target},readonly")
    ]
    labels = [
        argument
        for key, value in sorted(options.labels.items())
        for argument in ("--label", f"{key}={value}")
    ]
    return [
        "run",
        "--detach",
        "--name",
        container_id,
        "--network",
        "none",
        "--cap-drop",
        "ALL",
        "--cpus",
        f"{options.cpus:g}",
        "--memory",
        f"{options.memory_mib}M",
        "--progress",
        "none",
        "--env",
        f"{OWNER_ENV}={owner_id}",
        "--label",
        f"{OWNER_LABEL}={owner_id}",
        *labels,
        *mounts,
        "--entrypoint",
        "/bin/sh",
        options.image,
        "-c",
        IDLE_COMMAND,
    ]


class AppleContainerSandboxSession(BaseSandboxSession):
    state: AppleContainerSessionState

    def __init__(self, *, state: AppleContainerSessionState) -> None:
        self.state = state
        self._workspace_root_ready = state.workspace_root_ready

    @classmethod
    def from_state(cls, state: AppleContainerSessionState) -> AppleContainerSandboxSession:
        return cls(state=state)

    @property
    def workload_quotas(self) -> dict:
        return dict(self.state.run_options.get("workload_quotas") or {})

    async def setup_workload_cgroup(self) -> None:
        """Create the guest quota cgroup after every VM (re)start."""
        quotas = self.workload_quotas
        if not quotas:
            return
        code, _stdout, stderr = await self._run(
            "exec",
            self.state.container_id,
            "/bin/sh",
            "-c",
            CGROUP_SETUP,
            "koder-cgroup",
            *cgroup_values(quotas),
            timeout=30,
        )
        if code != 0:
            raise RuntimeError(
                "Apple container guest cgroup quotas could not be applied: "
                + stderr.decode("utf-8", "replace")[-200:]
            )
        # Start the root-owned SO_PEERCRED join helper in koder-init (needed when a
        # non-root runAs user joins koder-workload under --cap-drop ALL). Stop any
        # prior instance via its PID file and wait until the socket is ready.
        pid_file = CGROUP_JOIN_SOCKET + ".pid"
        daemon_cmd = (
            f"if [ -f {shlex.quote(pid_file)} ]; then "
            f"kill $(cat {shlex.quote(pid_file)}) 2>/dev/null || true; "
            f"rm -f {shlex.quote(pid_file)}; fi; "
            f"rm -f {shlex.quote(CGROUP_JOIN_SOCKET)}; "
            f"nohup python3 -I -c {shlex.quote(CGROUP_JOIN_DAEMON)} "
            f"{shlex.quote(CGROUP_JOIN_SOCKET)} {shlex.quote(WORKLOAD_CGROUP)} "
            f">/dev/null 2>&1 & echo $! > {shlex.quote(pid_file)}; "
            f"i=0; while [ $i -lt 50 ] && [ ! -S {shlex.quote(CGROUP_JOIN_SOCKET)} ]; do "
            "sleep 0.05; i=$((i+1)); done; "
            f"test -S {shlex.quote(CGROUP_JOIN_SOCKET)}"
        )
        dcode, _, derr = await self._run(
            "exec", self.state.container_id, "/bin/sh", "-c", daemon_cmd, timeout=15
        )
        if dcode != 0:
            raise RuntimeError(
                "Apple container cgroup-join helper failed to start: "
                + derr.decode("utf-8", "replace")[-200:]
            )

    async def _after_start(self) -> None:
        await super()._after_start()
        # Later commands start in the materialized workspace root, as on Docker.
        self._workspace_root_ready = True

    @property
    def container_id(self) -> str:
        return self.state.container_id

    def exec_arguments(
        self,
        command,
        *,
        user: str | None = None,
        workdir: str | None = None,
        environment: dict[str, str] | None = None,
        interactive: bool = False,
    ) -> list[str]:
        return [
            "exec",
            *(["--interactive"] if interactive else []),
            *(["--user", user] if user else []),
            *(["--workdir", workdir] if workdir else []),
            *(
                argument
                for name, value in sorted((environment or {}).items())
                for argument in ("--env", f"{name}={value}")
            ),
            self.state.container_id,
            *joined(command, self.workload_quotas, user=user),
        ]

    async def _run(self, *arguments, input=None, timeout=60):
        return await run_container(
            self.state.container_bin, *arguments, input=input, timeout=timeout
        )

    async def exec(
        self,
        *command: str | Path,
        timeout: float | None = None,
        shell: bool | list[str] = True,
        user: str | User | None = None,
    ) -> ExecResult:
        if user is None:
            return await super().exec(*command, timeout=timeout, shell=shell, user=None)
        prepared = self._prepare_exec_command(*command, shell=shell, user=None)
        return await self._exec_as(prepared, timeout=timeout, user=_user_name(user))

    async def _exec_internal(self, *command: str | Path, timeout: float | None = None):
        return await self._exec_as(command, timeout=timeout, user=None)

    async def _exec_as(self, command, *, timeout, user, input=None) -> ExecResult:
        workdir = self.state.manifest.root if self._workspace_root_ready else None
        code, stdout, stderr = await self._run(
            *self.exec_arguments(
                command, user=user, workdir=workdir, interactive=input is not None
            ),
            input=input,
            timeout=timeout,
        )
        return ExecResult(stdout=stdout, stderr=stderr, exit_code=code)

    async def read(self, path: Path, *, user: str | User | None = None) -> io.IOBase:
        target = await self._validate_path_access(path)
        root = anchor_root_for(
            target,
            self.state.manifest.root,
            getattr(self.state, "extra_path_grants", ()),
        )
        result = await self._exec_as(
            read_command(root, target),
            timeout=60,
            user=_user_name(user),
        )
        if result.exit_code == EXIT_NOT_FOUND:
            from agents.sandbox.errors import WorkspaceReadNotFoundError

            raise WorkspaceReadNotFoundError(path=target)
        if result.exit_code in (EXIT_SYMLINK_OR_ESCAPE, EXIT_NOT_REGULAR):
            raise PermissionError(f"refused non-regular or symlink path: {target}")
        if result.exit_code != 0:
            from agents.sandbox.errors import WorkspaceReadNotFoundError

            raise WorkspaceReadNotFoundError(path=target)
        return io.BytesIO(result.stdout)

    async def write(self, path: Path, data: io.IOBase, *, user: str | User | None = None) -> None:
        target = await self._validate_path_access(path, for_write=True)
        payload = data.read()
        if isinstance(payload, str):
            payload = payload.encode()
        root = anchor_root_for(
            target,
            self.state.manifest.root,
            getattr(self.state, "extra_path_grants", ()),
        )
        result = await self._exec_as(
            write_command(root, target),
            timeout=60,
            user=_user_name(user),
            input=payload,
        )
        if result.exit_code in (EXIT_SYMLINK_OR_ESCAPE, EXIT_NOT_REGULAR):
            raise PermissionError(f"refused symlink or non-regular write target: {target}")
        if result.exit_code != 0:
            raise AppleContainerError("workspace write failed")

    async def running(self) -> bool:
        code, stdout, _ = await self._run("inspect", self.state.container_id, timeout=10)
        return code == 0 and container_status(stdout) == "running"

    async def persist_workspace(self) -> io.IOBase:
        root = shlex.quote(str(self.state.manifest.root))
        result = await self._exec_as(
            ["sh", "-c", f"cd {root} && tar -cf - ."], timeout=600, user=None
        )
        if result.exit_code != 0:
            raise AppleContainerError("workspace archive failed")
        return io.BytesIO(result.stdout)

    async def hydrate_workspace(self, data: io.IOBase) -> None:
        root = str(self.state.manifest.root)
        result = await self._exec_as(
            ["sh", "-c", 'mkdir -p -- "$1" && tar -xf - -C "$1"', "koder-hydrate", root],
            timeout=600,
            user=None,
            input=data.read(),
        )
        if result.exit_code != 0:
            raise AppleContainerError("workspace restore failed")

    async def _shutdown_backend(self) -> None:
        await self._run("stop", "--time", "1", self.state.container_id, timeout=30)


def container_status(payload: bytes) -> str | None:
    """Read the status from ``container inspect`` JSON (a list of one object)."""
    try:
        value = json.loads(payload or b"[]")
    except ValueError:
        return None
    if isinstance(value, list):
        value = value[0] if value else {}
    status = value.get("status") if isinstance(value, dict) else None
    if isinstance(status, dict):
        status = status.get("state") or status.get("status")
    return str(status).lower() if status is not None else None


def container_image_digest(payload: bytes) -> str | None:
    """Extract the resolved image digest from ``container inspect`` JSON, if present."""
    try:
        value = json.loads(payload or b"[]")
    except ValueError:
        return None
    if isinstance(value, list):
        value = value[0] if value else {}
    if not isinstance(value, dict):
        return None
    for candidate in (
        value.get("imageDigest"),
        value.get("image_digest"),
        (value.get("configuration") or {}).get("image", {}).get("digest")
        if isinstance(value.get("configuration"), dict)
        and isinstance((value.get("configuration") or {}).get("image"), dict)
        else None,
        (value.get("image") or {}).get("digest") if isinstance(value.get("image"), dict) else None,
    ):
        if isinstance(candidate, str) and candidate:
            return candidate
    return None


def _user_name(user):
    return user.name if isinstance(user, User) else user


class AppleContainerSandboxClient(BaseSandboxClient[AppleContainerSandboxClientOptions]):
    backend_id = "apple-container"

    def __init__(self, *, instrumentation=None, dependencies=None) -> None:
        super().__init__()
        self._instrumentation = instrumentation
        self._dependencies = dependencies

    async def create(
        self,
        *,
        snapshot: SnapshotSpec | SnapshotBase | None = None,
        manifest: Manifest | None = None,
        options: AppleContainerSandboxClientOptions,
    ):
        manifest = manifest if manifest is not None else Manifest()
        session_id = uuid.uuid4()
        container_id = "koder-" + session_id.hex
        owner = options.labels.get(OWNER_LABEL) or session_id.hex
        code, _, _ = await run_container(
            options.container_bin,
            *run_arguments(options, container_id, owner),
            timeout=options.boot_timeout_seconds,
        )
        if code != 0:
            await run_container(options.container_bin, "rm", "--force", container_id, timeout=30)
            raise AppleContainerError("container run failed")
        ic, inspect_out, _ = await run_container(
            options.container_bin, "inspect", container_id, timeout=15
        )
        digest = container_image_digest(inspect_out) if ic == 0 else None
        state = AppleContainerSessionState(
            session_id=session_id,
            manifest=manifest,
            snapshot=resolve_snapshot(snapshot, str(session_id)),
            container_id=container_id,
            image=options.image,
            image_digest=digest,
            container_bin=options.container_bin,
            owner_id=owner,
            run_options=options.model_dump(mode="json"),
        )
        session = AppleContainerSandboxSession(state=state)
        try:
            # Quotas exist before the first workload command joins them.
            await session.setup_workload_cgroup()
        except RuntimeError:
            await run_container(options.container_bin, "rm", "--force", container_id, timeout=30)
            raise
        return self._wrap_session(session, instrumentation=self._instrumentation)

    async def delete(self, session):
        inner = session._inner
        if not isinstance(inner, AppleContainerSandboxSession):
            raise TypeError("AppleContainerSandboxClient.delete expects its own session")
        with suppress(Exception):
            await inner.shutdown()
        await run_container(
            inner.state.container_bin, "rm", "--force", inner.state.container_id, timeout=30
        )
        return session

    async def resume(self, state: SandboxSessionState):
        if not isinstance(state, AppleContainerSessionState):
            raise TypeError("AppleContainerSandboxClient.resume expects its own state")
        code, _, _ = await run_container(state.container_bin, "inspect", state.container_id)
        if code == 0:
            session = AppleContainerSandboxSession(state=state)
            if not await session.running():
                code, _, _ = await run_container(
                    state.container_bin, "start", state.container_id, timeout=60
                )
                if code != 0:
                    raise AppleContainerError("saved container could not be restarted")
                await session.setup_workload_cgroup()
            return self._wrap_session(session, instrumentation=self._instrumentation)
        # The container is gone: start an equivalent one; start() restores the snapshot.
        options = AppleContainerSandboxClientOptions.model_validate(
            state.run_options or {"image": state.image, "container_bin": state.container_bin}
        )
        container_id = "koder-" + uuid.uuid4().hex
        owner = options.labels.get(OWNER_LABEL) or state.owner_id
        code, _, _ = await run_container(
            options.container_bin,
            *run_arguments(options, container_id, owner),
            timeout=options.boot_timeout_seconds,
        )
        if code != 0:
            await run_container(options.container_bin, "rm", "--force", container_id, timeout=30)
            raise AppleContainerError("container run failed during recovery")
        state.container_id, state.workspace_root_ready = container_id, False
        session = AppleContainerSandboxSession(state=state)
        await session.setup_workload_cgroup()
        return self._wrap_session(session, instrumentation=self._instrumentation)

    def deserialize_session_state(self, payload: dict[str, object]) -> SandboxSessionState:
        return AppleContainerSessionState.model_validate(payload)

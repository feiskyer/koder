"""Agents SDK sandbox client for Microsoft Quicksand QEMU virtual machines.

Every VM starts with ``NetworkMode.NONE``: no SLIRP interface, port forward or
SMB share. The workspace is a copy hydrated through tar streams. Quicksand's
``execute`` returns text, so commands run behind a small POSIX wrapper that
base64-encodes both output streams and keeps binary data exact.
"""

from __future__ import annotations

import asyncio
import base64
import functools
import io
import shlex
import shutil
import sys
import tempfile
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

from .guest_cgroup import CGROUP_SETUP, cgroup_values, joined
from .guest_file_io import (
    EXIT_NOT_FOUND,
    EXIT_NOT_REGULAR,
    EXIT_SYMLINK_OR_ESCAPE,
    anchor_root_for,
    read_command,
    write_command,
)

_SPLIT = ":koder-stderr:"


class QuicksandError(RuntimeError):
    """A VM operation failed; guest output is not echoed."""


class QuicksandSandboxClientOptions(BaseSandboxClientOptions):
    type: Literal["quicksand"] = "quicksand"
    # Ubuntu provides python3 for the relay and deadline helper; alpine needs a prepared save.
    image: str = "ubuntu"
    # A Quicksand save directory prepared with python3, tar and CA support.
    prepared_image: str | None = Field(
        default=None,
        validation_alias=AliasChoices("prepared_image", "preparedImage"),
    )
    # Exact guest cgroup v2 quotas (cpu, memory_mib, pids) inside the VM sizing.
    workload_quotas: dict[str, float | int] = Field(
        default_factory=dict,
        json_schema_extra={"internal": True},
    )
    cpus: int = 2
    memory_mib: int = Field(
        default=1024,
        validation_alias=AliasChoices("memory_mib", "memoryMib"),
    )
    accel: str = "auto"
    allow_software_emulation: bool = Field(
        default=False,
        validation_alias=AliasChoices("allow_software_emulation", "allowSoftwareEmulation"),
    )
    boot_timeout_seconds: float = Field(
        default=120.0,
        validation_alias=AliasChoices("boot_timeout_seconds", "bootTimeoutSeconds"),
    )
    # The owning workspace generation, marked on QEMU and its VM directory.
    owner: str = Field(default="", json_schema_extra={"internal": True})


class QuicksandSessionState(SandboxSessionState):
    type: Literal["quicksand"] = "quicksand"
    vm_id: str
    image: str
    prepared_image: str | None = None
    owner_id: str = ""
    accelerator: str | None = None
    run_options: dict = {}


def wrap_command(command) -> str:
    """Run argv with separate, base64-framed stdout and stderr; keep its exit code."""
    inner = " ".join(shlex.quote(str(part)) for part in command)
    return (
        "o=$(mktemp) e=$(mktemp); (" + inner + ') >"$o" 2>"$e"; c=$?; '
        f'base64 "$o"; echo {_SPLIT}; base64 "$e"; rm -f -- "$o" "$e"; exit $c'
    )


def unwrap_output(text: str) -> tuple[bytes, bytes]:
    stdout, separator, stderr = text.partition(_SPLIT)
    if not separator:
        raise QuicksandError("guest command output framing was lost")
    return base64.b64decode(stdout), base64.b64decode(stderr)


class QuicksandSandboxSession(BaseSandboxSession):
    state: QuicksandSessionState

    def __init__(self, *, state: QuicksandSessionState, vm) -> None:
        self.state, self.vm = state, vm
        self._workspace_root_ready = state.workspace_root_ready
        self._save_root: str | None = None
        self.workload_launcher_path: str | None = None
        self.relay_launcher_path: str | None = None

    async def _after_start(self) -> None:
        await super()._after_start()
        self._workspace_root_ready = True

    async def exec(self, *command, timeout=None, shell=True, user: str | User | None = None):
        if user is None:
            return await super().exec(*command, timeout=timeout, shell=shell, user=None)
        prepared = self._prepare_exec_command(*command, shell=shell, user=None)
        return await self.run(prepared, timeout=timeout, user=_user_name(user))

    async def _exec_internal(self, *command, timeout=None) -> ExecResult:
        return await self.run(command, timeout=timeout, user=None)

    @property
    def workload_quotas(self) -> dict:
        return dict((self.state.run_options or {}).get("workload_quotas") or {})

    async def setup_workload_cgroup(self) -> None:
        """Create the guest quota cgroup after every VM boot."""
        quotas = self.workload_quotas
        if not quotas:
            return
        script = shlex.join(["/bin/sh", "-c", CGROUP_SETUP, "koder-cgroup", *cgroup_values(quotas)])
        result = await self.vm.execute(script, timeout=30)
        if result.exit_code != 0:
            raise QuicksandError("Quicksand guest cgroup quotas could not be applied")

    async def run(self, command, *, timeout=None, user=None, stdin: bytes | None = None):
        cwd = str(self.state.manifest.root) if self._workspace_root_ready else None
        if user == "koder-workload" and self.workload_launcher_path:
            # Root launcher joins non-delegated cgroup, sets PR_SET_NO_NEW_PRIVS,
            # and drops irreversibly to koder-workload before exec.
            argv = [
                "/usr/bin/python3",
                "-I",
                self.workload_launcher_path,
                *[str(part) for part in command],
            ]
            exec_user = None
        else:
            argv = (
                joined(command, self.workload_quotas, user=user)
                if user
                else [str(part) for part in command]
            )
            exec_user = user
        result = await self.vm.execute(
            wrap_command(argv),
            timeout=timeout or 300,
            cwd=cwd,
            user=exec_user,
            **({"stdin": stdin} if stdin is not None else {}),
        )
        stdout, stderr = unwrap_output(result.stdout)
        return ExecResult(stdout=stdout, stderr=stderr, exit_code=result.exit_code)

    async def read(self, path, *, user: str | User | None = None) -> io.IOBase:
        target = await self._validate_path_access(path)
        root = anchor_root_for(
            target,
            self.state.manifest.root,
            getattr(self.state, "extra_path_grants", ()),
        )
        result = await self.run(read_command(root, target), timeout=60, user=_user_name(user))
        if result.exit_code == EXIT_NOT_FOUND:
            from agents.sandbox.errors import WorkspaceReadNotFoundError

            raise WorkspaceReadNotFoundError(path=target)
        if result.exit_code in (EXIT_SYMLINK_OR_ESCAPE, EXIT_NOT_REGULAR):
            raise PermissionError(f"refused non-regular or symlink path: {target}")
        if result.exit_code != 0:
            from agents.sandbox.errors import WorkspaceReadNotFoundError

            raise WorkspaceReadNotFoundError(path=target)
        return io.BytesIO(result.stdout)

    async def write(self, path, data: io.IOBase, *, user: str | User | None = None) -> None:
        target = await self._validate_path_access(path, for_write=True)
        payload = data.read()
        payload = payload.encode() if isinstance(payload, str) else payload
        root = anchor_root_for(
            target,
            self.state.manifest.root,
            getattr(self.state, "extra_path_grants", ()),
        )
        result = await self.run(
            write_command(root, target),
            timeout=60,
            user=_user_name(user),
            stdin=payload,
        )
        if result.exit_code in (EXIT_SYMLINK_OR_ESCAPE, EXIT_NOT_REGULAR):
            raise PermissionError(f"refused symlink or non-regular write target: {target}")
        if result.exit_code != 0:
            raise QuicksandError("workspace write failed")

    async def running(self) -> bool:
        return bool(getattr(self.vm, "is_running", False))

    async def persist_workspace(self) -> io.IOBase:
        root = str(self.state.manifest.root)
        result = await self.run(["tar", "-cf", "-", "-C", root, "."], timeout=600)
        if result.exit_code != 0:
            raise QuicksandError("workspace archive failed")
        return io.BytesIO(result.stdout)

    async def hydrate_workspace(self, data: io.IOBase) -> None:
        root = str(self.state.manifest.root)
        result = await self.run(
            ["sh", "-c", 'mkdir -p -- "$1" && tar -xf - -C "$1"', "koder-hydrate", root],
            timeout=600,
            stdin=data.read(),
        )
        if result.exit_code != 0:
            detail = bytes(result.stderr or b"").decode("utf-8", "replace").strip()[-300:]
            raise QuicksandError("workspace restore failed" + (f": {detail}" if detail else ""))

    async def restart_process_domain(self) -> None:
        """Keep the disk but replace every guest process: save, stop, boot the save."""
        root = tempfile.mkdtemp(prefix="kq-seal-", dir=None if sys.platform == "win32" else "/tmp")
        try:
            await self.vm.save("seal", workspace=root)
            await stop_vm(self.vm)
            options = QuicksandSandboxClientOptions.model_validate(self.state.run_options)
            vm = new_vm(options, image=str(Path(root) / "seal"))
            await vm.start()
            remember_vm(vm)
        except BaseException:
            shutil.rmtree(root, ignore_errors=True)
            raise
        # The previous save backed the stopped VM's overlay chain only.
        previous, self._save_root, self.vm = self._save_root, root, vm
        if previous:
            shutil.rmtree(previous, ignore_errors=True)
        await self.setup_workload_cgroup()

    async def close_vm(self) -> None:
        await stop_vm(self.vm)
        if self._save_root:
            shutil.rmtree(self._save_root, ignore_errors=True)
            self._save_root = None

    async def _shutdown_backend(self) -> None:
        await self.close_vm()


async def stop_vm(vm) -> None:
    if getattr(vm, "is_running", False):
        try:
            await asyncio.wait_for(vm.stop(), 30)
        except (Exception, asyncio.TimeoutError):
            cleanup = getattr(vm, "_cleanup", None)
            if cleanup is not None:
                await cleanup()
    socket = getattr(vm, "koder_control_socket", None)
    if socket:
        shutil.rmtree(Path(socket).parent, ignore_errors=True)


def _user_name(user):
    return user.name if isinstance(user, User) else user


@functools.cache
def _sandbox_class():
    """Quicksand keeps QEMU's agent socket in each VM directory under TMPDIR.

    Unix socket paths are limited to 104 bytes on macOS, so a long TMPDIR makes
    QEMU exit at boot. Each VM directory is still a private ``mkdtemp`` (0700,
    unpredictable name) and is removed by Quicksand's cleanup, but lives in /tmp.
    """
    from quicksand_core import Sandbox
    from quicksand_core._types import FilePatterns

    class KoderSandbox(Sandbox):
        def _setup_disk(self) -> None:
            root = None if sys.platform == "win32" else "/tmp"
            prefix = vm_directory_prefix(getattr(self, "koder_owner", ""))
            self._temp_dir = Path(tempfile.mkdtemp(prefix=prefix, dir=root))
            if getattr(self, "_image", None) is not None:
                self._image = localize_saved_layers(
                    self._image, self._temp_dir, self._overlay_manager
                )
            self._overlay_path = self._temp_dir / FilePatterns.OVERLAY
            self._create_overlay()

    return KoderSandbox


def localize_saved_layers(image, directory: Path, manager):
    """Copy a loaded save's own disk layers into the VM directory.

    Quicksand re-saves only layers inside the VM directory and names a save by its
    root base image, so sealing a VM booted from a prepared save would otherwise
    drop the prepared layers and expose zero-filled files.
    """
    import dataclasses
    import shutil
    import subprocess
    from importlib.metadata import entry_points

    packaged = []
    for entry in entry_points(group="quicksand.images"):
        try:
            packaged.append(Path(entry.load().images_dir).resolve())
        except Exception:
            continue
    chain, parent_copied, changed = [image.chain[0]], False, False
    for index, layer in enumerate(image.chain[1:], start=1):
        path = Path(layer).resolve()
        if any(path.is_relative_to(root) for root in packaged) or path.is_relative_to(
            directory.resolve()
        ):
            chain.append(layer)
            parent_copied = False
            continue
        copy = directory / f"layer-{index}.qcow2"
        shutil.copyfile(path, copy)
        if parent_copied:
            subprocess.run(
                [manager._qemu_img, "rebase", "-u", "-F", "qcow2", "-b", str(chain[-1]), str(copy)],
                check=True,
                capture_output=True,
                timeout=60,
            )
        chain.append(copy)
        parent_copied = changed = True
    if not changed:
        return image
    if dataclasses.is_dataclass(image):
        return dataclasses.replace(image, chain=type(image.chain)(chain))
    return image.model_copy(update={"chain": type(image.chain)(chain)})


def vm_directory_prefix(owner: str) -> str:
    return f"kq-{owner[:12]}-" if owner else "kq-"


CONTROL_PORT = "io.koder.ctrl.0"


def owner_marker(owner: str) -> str:
    """The QEMU ``-name`` value that identifies a generation's VMs after a crash."""
    return f"koder-{owner}"


def remember_vm(vm) -> None:
    """Record the booted QEMU's PID and start time for crash recovery (best effort)."""
    import subprocess

    from .quicksand_control import record_vm_identity

    with suppress(OSError, ValueError, subprocess.SubprocessError):
        record_vm_identity(getattr(vm, "koder_owner", ""), getattr(vm, "_temp_dir", None))


def new_vm(options: QuicksandSandboxClientOptions, *, image: str | None = None):
    """A VM with no network surface; only an explicit save replaces the image."""
    from quicksand_core import NetworkMode

    from .quicksand_platform import preferred_accelerator

    marker = ["-name", owner_marker(options.owner)] if options.owner else []
    control_bus, control_socket = [], None
    if options.owner:
        # A dedicated virtio-serial port, io.koder.ctrl.0, for the proxy relay; its
        # host socket lives in an owner-prefixed directory that cleanup reclaims.
        directory = tempfile.mkdtemp(
            prefix=vm_directory_prefix(options.owner) + "ctrl-", dir="/tmp"
        )
        control_socket = str(Path(directory) / "c.sock")
        control_bus = [
            "-device",
            "virtio-serial-pci",
            "-chardev",
            f"socket,id=koderctrl,path={control_socket},server=on,wait=off",
            "-device",
            f"virtserialport,chardev=koderctrl,name={CONTROL_PORT}",
        ]
    # ``save=`` would auto-save on every stop; a prepared image is booted by path.
    vm = _sandbox_class()(
        image=image or options.prepared_image or options.image,
        network_mode=NetworkMode.NONE,
        cpus=options.cpus,
        memory=f"{options.memory_mib}M",
        accel=(preferred_accelerator() or "auto") if options.accel == "auto" else options.accel,
        boot_timeout=options.boot_timeout_seconds,
        extra_qemu_args=[*marker, *control_bus] if options.owner else [],
    )
    vm.koder_owner = options.owner
    vm.koder_control_socket = control_socket
    return vm


class QuicksandSandboxClient(BaseSandboxClient[QuicksandSandboxClientOptions]):
    backend_id = "quicksand"

    def __init__(self, *, instrumentation=None, dependencies=None) -> None:
        super().__init__()
        self._instrumentation = instrumentation
        self._dependencies = dependencies

    async def _boot(self, options: QuicksandSandboxClientOptions):
        from .quicksand_platform import HARDWARE_ACCELERATORS, accelerator_name

        vm = new_vm(options)
        await vm.start()
        remember_vm(vm)
        accelerator = accelerator_name(getattr(vm, "accelerator", None))
        if accelerator not in HARDWARE_ACCELERATORS and not options.allow_software_emulation:
            await stop_vm(vm)
            raise QuicksandError("the VM started without hardware acceleration")
        return vm, accelerator

    async def create(
        self,
        *,
        snapshot: SnapshotSpec | SnapshotBase | None = None,
        manifest: Manifest | None = None,
        options: QuicksandSandboxClientOptions,
    ):
        manifest = manifest if manifest is not None else Manifest()
        session_id = uuid.uuid4()
        vm, accelerator = await self._boot(options)
        state = QuicksandSessionState(
            session_id=session_id,
            manifest=manifest,
            snapshot=resolve_snapshot(snapshot, str(session_id)),
            vm_id="koder-" + session_id.hex,
            image=options.image,
            prepared_image=options.prepared_image,
            accelerator=accelerator,
            run_options=options.model_dump(mode="json"),
        )
        session = QuicksandSandboxSession(state=state, vm=vm)
        try:
            # Quotas exist before the first workload command joins them.
            await session.setup_workload_cgroup()
        except BaseException:
            await stop_vm(vm)
            raise
        return self._wrap_session(session, instrumentation=self._instrumentation)

    async def delete(self, session):
        inner = session._inner
        if not isinstance(inner, QuicksandSandboxSession):
            raise TypeError("QuicksandSandboxClient.delete expects its own session")
        await inner.close_vm()
        return session

    async def resume(self, state: SandboxSessionState):
        """A VM never outlives its process; boot a fresh one and restore the snapshot."""
        if not isinstance(state, QuicksandSessionState):
            raise TypeError("QuicksandSandboxClient.resume expects its own state")
        options = QuicksandSandboxClientOptions.model_validate(state.run_options)
        vm, state.accelerator = await self._boot(options)
        # The fresh VM has no workspace yet; the session reads this when built.
        state.workspace_root_ready = False
        session = QuicksandSandboxSession(state=state, vm=vm)
        await session.setup_workload_cgroup()
        return self._wrap_session(session, instrumentation=self._instrumentation)

    def deserialize_session_state(self, payload: dict[str, object]) -> SandboxSessionState:
        return QuicksandSessionState.model_validate(payload)

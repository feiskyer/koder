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
        self.rpc_client = None

    async def _after_start(self) -> None:
        await super()._after_start()
        if self.workload_launcher_path:
            root = str(self.state.manifest.root)
            chown_res = await self.vm.execute(
                shlex.join(
                    [
                        "/bin/sh",
                        "-c",
                        'mkdir -p -- "$1" && chown -R koder-workload:koder-workload "$1"',
                        "koder-chown",
                        root,
                    ]
                ),
                timeout=60,
            )
            if chown_res.exit_code != 0:
                raise QuicksandError("workspace ownership assignment failed after start")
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
                joined(command, self.workload_quotas, user=None)
                if user in (None, "root", "0", "0:0") and self.workload_quotas and user is not None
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
        if self.rpc_client is not None:
            try:
                data = await self.rpc_client.read_bounded(root, str(target))
                return io.BytesIO(data)
            except FileNotFoundError:
                from agents.sandbox.errors import WorkspaceReadNotFoundError

                raise WorkspaceReadNotFoundError(path=target) from None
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
        if self.rpc_client is not None:
            await self.rpc_client.write_file(root, str(target), payload, user=_user_name(user))
            return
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
        if self.rpc_client is not None:
            sink = tempfile.SpooledTemporaryFile(max_size=4 * 1024 * 1024)
            rc = await self.rpc_client.tar_out(root, sink)
            if rc != 0:
                sink.close()
                raise QuicksandError("workspace archive failed")
            sink.seek(0)
            return sink
        result = await self.run(["tar", "-cf", "-", "-C", root, "."], timeout=600)
        if result.exit_code != 0:
            raise QuicksandError("workspace archive failed")
        return io.BytesIO(result.stdout)

    async def hydrate_workspace(self, data: io.IOBase) -> None:
        root = str(self.state.manifest.root)
        if self.rpc_client is not None:
            owner_user = "koder-workload" if self.workload_launcher_path else None
            rc = await self.rpc_client.tar_in(root, data, user=owner_user)
            if rc != 0:
                raise QuicksandError("workspace restore failed via RPC")
            return
        # Prefer --no-same-owner so tar does not restore foreign UIDs; fall back for BusyBox tar.
        extract = (
            'mkdir -p -- "$1" && '
            '(tar --no-same-owner -xf - -C "$1" 2>/dev/null || tar -xf - -C "$1")'
        )
        if self.workload_launcher_path:
            extract += ' && chown -R koder-workload:koder-workload "$1"'
        result = await self.run(
            ["sh", "-c", extract, "koder-hydrate", root],
            timeout=600,
            stdin=data.read(),
        )
        if result.exit_code != 0:
            detail = bytes(result.stderr or b"").decode("utf-8", "replace").strip()[-300:]
            raise QuicksandError("workspace restore failed" + (f": {detail}" if detail else ""))

    async def _close_rpc(self) -> None:
        if self.rpc_client is not None:
            client, self.rpc_client = self.rpc_client, None
            with suppress(Exception):
                await client.aclose()

    async def restore_cow_overlay(self, frozen_overlay: Path) -> None:
        """Boot a fresh CoW overlay backed by a QMP-frozen qcow2 checkpoint."""
        frozen_overlay = Path(frozen_overlay)
        if not frozen_overlay.is_file():
            raise QuicksandError(f"frozen qcow2 checkpoint missing: {frozen_overlay}")
        await self._close_rpc()
        root = tempfile.mkdtemp(
            prefix="kq-rewind-", dir=None if sys.platform == "win32" else "/tmp"
        )
        try:
            active = Path(root) / "disk.qcow2"
            qemu_img = shutil.which("qemu-img")
            if qemu_img:
                proc = await asyncio.create_subprocess_exec(
                    qemu_img,
                    "create",
                    "-f",
                    "qcow2",
                    "-F",
                    "qcow2",
                    "-b",
                    str(frozen_overlay.resolve()),
                    str(active),
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                _, err = await proc.communicate()
                if proc.returncode != 0:
                    raise QuicksandError(
                        "qemu-img overlay create failed: " + err.decode("utf-8", "replace")[-200:]
                    )
            else:
                shutil.copyfile(frozen_overlay, active)
            await stop_vm(self.vm)
            options = QuicksandSandboxClientOptions.model_validate(self.state.run_options)
            vm = new_vm(options, image=str(active))
            await vm.start()
            remember_vm(vm)
        except BaseException:
            shutil.rmtree(root, ignore_errors=True)
            raise
        previous, self._save_root, self.vm = self._save_root, root, vm
        if previous:
            shutil.rmtree(previous, ignore_errors=True)
        await self.setup_workload_cgroup()

    async def restart_process_domain(self) -> None:
        """Keep the disk but replace every guest process: save, stop, boot the save."""
        await self._close_rpc()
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
        await self._close_rpc()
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
    ctrl_dir = getattr(vm, "koder_control_dir", None)
    if ctrl_dir:
        shutil.rmtree(ctrl_dir, ignore_errors=True)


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
RELAY_PORT = "io.koder.relay.0"
RPC_PORT = "io.koder.rpc.0"


class QMPClient:
    """Lightweight async QEMU Machine Protocol client (Unix socket on POSIX, loopback TCP on Windows)."""

    def __init__(self, *, socket_path: str | None = None, tcp_port: int | None = None) -> None:
        self.socket_path = socket_path
        self.tcp_port = tcp_port
        self._reader: asyncio.StreamReader | None = None
        self._writer: asyncio.StreamWriter | None = None

    async def __aenter__(self) -> QMPClient:
        import json as _json

        if self.tcp_port is not None:
            self._reader, self._writer = await asyncio.open_connection("127.0.0.1", self.tcp_port)
        elif self.socket_path is not None:
            self._reader, self._writer = await asyncio.open_unix_connection(self.socket_path)
        else:
            raise ValueError("QMPClient requires socket_path or tcp_port")
        # Consume QMP greeting banner
        greeting = await asyncio.wait_for(self._reader.readline(), timeout=10)
        if not greeting:
            raise ConnectionError("QMP closed before greeting")
        _json.loads(greeting.decode("utf-8"))
        await self.execute("qmp_capabilities")
        return self

    async def execute(self, command: str, arguments: dict | None = None) -> dict:
        import json as _json

        payload: dict = {"execute": command}
        if arguments:
            payload["arguments"] = arguments
        self._writer.write((_json.dumps(payload) + "\n").encode("utf-8"))
        await self._writer.drain()
        while True:
            line = await asyncio.wait_for(self._reader.readline(), timeout=30)
            if not line:
                raise ConnectionError(f"QMP closed during {command}")
            message = _json.loads(line.decode("utf-8"))
            if "event" in message:
                continue
            if "error" in message:
                raise QuicksandError(f"QMP {command} failed: {message['error']}")
            return message.get("return", {})

    async def __aexit__(self, *_exc) -> None:
        if self._writer is not None:
            with suppress(Exception):
                self._writer.close()
                await self._writer.wait_closed()
            self._writer = self._reader = None


async def qmp_snapshot_overlay(
    vm,
    target_path: Path,
    *,
    qmp_socket: str | None = None,
    qmp_port: int | None = None,
) -> Path:
    """Freeze active qcow2 overlay online via QMP blockdev-snapshot-sync and copy it."""
    target_path = Path(target_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    # Flush guest page cache before atomic snapshot pivot
    with suppress(Exception):
        await vm.execute("sync", timeout=30)
    async with QMPClient(
        socket_path=qmp_socket or getattr(vm, "koder_qmp_socket", None),
        tcp_port=qmp_port or getattr(vm, "koder_qmp_port", None),
    ) as qmp:
        blocks = await qmp.execute("query-block")
        device = None
        frozen_file = None
        for entry in blocks if isinstance(blocks, list) else ():
            inserted = entry.get("inserted") if isinstance(entry, dict) else None
            if isinstance(inserted, dict) and inserted.get("file"):
                device = entry.get("device")
                frozen_file = inserted.get("file")
                break
        if not device or not frozen_file:
            raise QuicksandError("QMP query-block returned no active block device")
        new_overlay = Path(frozen_file).with_name(f"overlay-{uuid.uuid4().hex[:8]}.qcow2")
        await qmp.execute(
            "blockdev-snapshot-sync",
            {
                "device": device,
                "snapshot-file": str(new_overlay),
                "format": "qcow2",
            },
        )
    shutil.copyfile(frozen_file, target_path)
    return target_path


def _reserve_loopback_port() -> int:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def build_control_bus_args(
    owner: str, *, platform: str | None = None
) -> tuple[list[str], dict[str, object]]:
    """Build dual-port virtio-serial (relay + rpc) and QMP QEMU args for POSIX or Windows."""
    import os as _os

    plat = platform or sys.platform
    temp_root = None if plat == "win32" else "/tmp"
    directory = tempfile.mkdtemp(prefix=vm_directory_prefix(owner) + "ctrl-", dir=temp_root)
    if plat == "win32":
        ctrl_port = _reserve_loopback_port()
        rpc_port = _reserve_loopback_port()
        qmp_port = _reserve_loopback_port()
        rpc_secret = _os.urandom(32)
        args = [
            "-device",
            "virtio-serial-pci",
            "-chardev",
            f"socket,id=koderctrl,host=127.0.0.1,port={ctrl_port},server=on,wait=off",
            "-device",
            f"virtserialport,chardev=koderctrl,name={CONTROL_PORT}",
            "-chardev",
            f"socket,id=koderrpc,host=127.0.0.1,port={rpc_port},server=on,wait=off",
            "-device",
            f"virtserialport,chardev=koderrpc,name={RPC_PORT}",
            "-qmp",
            f"tcp:127.0.0.1:{qmp_port},server=on,wait=off",
        ]
        return args, {
            "dir": directory,
            "control_socket": None,
            "rpc_socket": None,
            "qmp_socket": None,
            "control_port": ctrl_port,
            "rpc_port": rpc_port,
            "qmp_port": qmp_port,
            "rpc_secret": rpc_secret,
        }
    control_socket = str(Path(directory) / "c.sock")
    rpc_socket = str(Path(directory) / "rpc.sock")
    qmp_socket = str(Path(directory) / "qmp.sock")
    args = [
        "-device",
        "virtio-serial-pci",
        "-chardev",
        f"socket,id=koderctrl,path={control_socket},server=on,wait=off",
        "-device",
        f"virtserialport,chardev=koderctrl,name={CONTROL_PORT}",
        "-chardev",
        f"socket,id=koderrpc,path={rpc_socket},server=on,wait=off",
        "-device",
        f"virtserialport,chardev=koderrpc,name={RPC_PORT}",
        "-qmp",
        f"unix:{qmp_socket},server=on,wait=off",
    ]
    return args, {
        "dir": directory,
        "control_socket": control_socket,
        "rpc_socket": rpc_socket,
        "qmp_socket": qmp_socket,
        "control_port": None,
        "rpc_port": None,
        "qmp_port": None,
        "rpc_secret": None,
    }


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
    control_bus: list[str] = []
    bus_meta: dict[str, str | None] = {}
    if options.owner:
        control_bus, bus_meta = build_control_bus_args(options.owner)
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
    vm.koder_control_dir = bus_meta.get("dir")
    vm.koder_control_socket = bus_meta.get("control_socket")
    vm.koder_rpc_socket = bus_meta.get("rpc_socket")
    vm.koder_qmp_socket = bus_meta.get("qmp_socket")
    vm.koder_control_port = bus_meta.get("control_port")
    vm.koder_rpc_port = bus_meta.get("rpc_port")
    vm.koder_qmp_port = bus_meta.get("qmp_port")
    vm.koder_rpc_secret = bus_meta.get("rpc_secret")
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

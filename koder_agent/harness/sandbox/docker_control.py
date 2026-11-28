"""Docker creation and network/process controls, without an additional service."""

from __future__ import annotations

import asyncio
import base64
import ipaddress
import os
import socket
import struct
import uuid
from contextlib import suppress
from pathlib import Path, PurePosixPath

from agents.sandbox.errors import (
    ExecTimeoutError,
    ExecTransportError,
    WorkspaceArchiveReadError,
    WorkspaceReadNotFoundError,
)
from agents.sandbox.sandboxes.docker import DockerSandboxClient
from agents.sandbox.workspace_paths import sandbox_path_str

from koder_agent.utils.async_tasks import await_owned_task, run_sync_owned

from .backend_control import (
    BackendControlError,
    BackendExecutionIdentity,
    validate_bounded_read_limits,
)
from .command_environment import forced_proxy_trust_environment
from .control import ExecutionPlan, StopResult
from .enforcement import PolicyEnforcement
from .sessions import SandboxSessionError

_OWNER_LABEL = "io.koder.workspace-control"
_IMAGE_LABEL = "io.koder.control-image-version"


def _resource_options(resources):
    values = {}
    if resources.cpu is not None:
        values["nano_cpus"] = int(resources.cpu * 1_000_000_000)
        if values["nano_cpus"] < 1:
            raise BackendControlError("Docker CPU limit is below one NanoCPU")
    if resources.memory_mib is not None:
        values["mem_limit"] = resources.memory_mib * 1024 * 1024
        values["memswap_limit"] = resources.memory_mib * 1024 * 1024
    if resources.pids is not None:
        values["pids_limit"] = resources.pids
    return values


class _StartedContainer:
    """SDK create calls start synchronously; the owned I/O task already did it."""

    def __init__(self, container):
        self._container = container

    def __getattr__(self, name):
        return getattr(self._container, name)

    def start(self):
        return None


class _AsyncDockerClient(DockerSandboxClient):
    """SDK 0.24 seam: daemon I/O is owned off-loop; contexts stay on their owner."""

    def __init__(self, original, facade, adapter):
        super().__init__(
            facade, instrumentation=original._instrumentation, dependencies=original._dependencies
        )
        self._control = adapter

    async def _create_container(
        self,
        image,
        *,
        manifest=None,
        exposed_ports=(),
        network_mode=None,
        session_id=None,
        labels=None,
    ):
        if exposed_ports:
            raise BackendControlError("controlled Docker does not expose inbound ports")
        environment = await manifest.environment.resolve() if manifest is not None else {}

        def create():
            import docker
            from docker.utils import parse_repository_tag

            try:
                self.docker_client.images.get(image)
            except docker.errors.ImageNotFound:
                repository, tag = parse_repository_tag(image)
                self.docker_client.images.pull(repository, tag=tag or None, all_tags=False)
            container = self.docker_client.containers.create(
                image=image,
                entrypoint=["/usr/bin/tail"],
                command=["-f", "/dev/null"],
                detach=True,
                network_mode=network_mode,
                environment=environment,
                labels=labels or {},
            )
            self._control.created_container = container
            try:
                container.start()
            except BaseException:
                container.remove(force=True, v=True)
                raise
            return _StartedContainer(container)

        return await run_sync_owned(create)

    def get_container(self, container_id):
        # The control adapter retires the saved generation before SDK resume.
        return None

    def _cleanup_failed_create_resources(self, *, container, volume_names):
        if container is not None:
            self._control.cleanup_tasks.add(
                asyncio.create_task(self._control.remove_container(container.id, force=True))
            )

    def _wrap_session(self, inner, *, instrumentation=None):
        async def running():
            return await self._control.container_running(inner.state.container_id)

        async def ensure_started():
            if not await running():
                raise BackendControlError(
                    "controlled Docker stopped; explicit snapshot recovery is required"
                )

        async def shutdown():
            await self._control.stop_container(inner.state.container_id)

        inner.running = running
        inner._ensure_backend_started = ensure_started
        inner._shutdown_backend = shutdown
        # Docker archive APIs cannot see tmpfs-backed /tmp. Keep SDK archive
        # staging on a separate owned volume, outside the project.
        inner._ARCHIVE_STAGING_DIR = Path("/koder-runtime/archive")
        original_checked = inner._exec_checked_nonzero

        async def checked_accounts(*command):
            if command and str(command[0]) in {"useradd", "groupadd"}:
                database = "passwd" if str(command[0]) == "useradd" else "group"
                result = await inner.exec(
                    "getent", database, "--", command[-1], shell=False, user="0"
                )
                if result.ok():
                    return result
                raise BackendControlError(
                    "runAs users and groups must be preinstalled in the read-only image"
                )
            if command and str(command[0]) == "usermod":
                result = await inner.exec("id", "-nG", "--", command[-1], shell=False, user="0")
                if result.ok() and str(command[-2]) in result.stdout.decode().split():
                    return result
                raise BackendControlError(
                    "requested user/group membership must be preinstalled in the read-only image"
                )
            if command and str(command[0]) == "chgrp":
                result = await inner.exec(*command, shell=False, user="0")
                if not result.ok():
                    raise BackendControlError("trusted manifest group assignment failed")
                return result
            return await original_checked(*command)

        inner._exec_checked_nonzero = checked_accounts
        original_stage = inner._stage_workspace_copy

        async def copy_pruned_with_metadata(*, src_dir, dst_dir, rel_dir, skip_rel_paths):
            for entry in await inner.ls(src_dir):
                src_child = Path(entry.path)
                rel_child = rel_dir / src_child.name
                if rel_child in skip_rel_paths:
                    continue
                dst_child = dst_dir / src_child.name
                if entry.is_dir() and inner._path_has_nested_skip(
                    rel_child, skip_rel_paths=skip_rel_paths
                ):
                    await inner._exec_checked(
                        "mkdir",
                        "-p",
                        sandbox_path_str(dst_child),
                        error_cls=WorkspaceArchiveReadError,
                        error_path=src_child,
                    )
                    await copy_pruned_with_metadata(
                        src_dir=src_child,
                        dst_dir=dst_child,
                        rel_dir=rel_child,
                        skip_rel_paths=skip_rel_paths,
                    )
                else:
                    await copy_with_metadata(src_child, dst_child)
            # SDK 0.24's staging mkdir/cp -R lose actual directory modes or groups.
            for command in ("chown", "chmod"):
                await inner._exec_checked(
                    command,
                    f"--reference={src_dir}",
                    "--",
                    str(dst_dir),
                    error_cls=WorkspaceArchiveReadError,
                    error_path=src_dir,
                )

        async def copy_with_metadata(source, target):
            await inner._exec_checked(
                "cp",
                "-Rp",
                "--",
                sandbox_path_str(source),
                sandbox_path_str(target),
                error_cls=WorkspaceArchiveReadError,
                error_path=source,
            )

        async def stage_with_metadata(*, skip_rel_paths):
            root = inner._workspace_root_path()
            if skip_rel_paths or any(
                mount_path == root
                for _mount, mount_path in inner.state.manifest.ephemeral_mount_targets()
            ):
                return await original_stage(skip_rel_paths=skip_rel_paths)
            parent = inner._archive_stage_path(name_hint="workspace")
            staged = parent / (root.name or "workspace")
            await inner._exec_checked(
                "mkdir",
                "-p",
                sandbox_path_str(parent),
                error_cls=WorkspaceArchiveReadError,
                error_path=root,
            )
            await copy_with_metadata(root, staged)
            return parent, staged

        inner._copy_workspace_tree_pruned = copy_pruned_with_metadata
        inner._stage_workspace_copy = stage_with_metadata
        return super()._wrap_session(inner, instrumentation=instrumentation)

    async def delete(self, session):
        await session._inner.shutdown()
        await self._control.remove_container(session.state.container_id, force=False)
        return session


class _GuestAPI:
    def __init__(self, api, adapter):
        self._api, self._adapter = api, adapter

    def __getattr__(self, name):
        return getattr(self._api, name)

    def exec_create(self, *args, **kwargs):
        if kwargs.get("privileged"):
            raise BackendControlError("workload exec cannot request Docker privileged mode")
        kwargs["environment"] = {
            **self._adapter._control_environment,
            **(kwargs.get("environment") or {}),
        }
        return self._api.exec_create(*args, **kwargs)


class _GuestDockerClient:
    def __init__(self, client, adapter):
        self._client = client
        self.api = _GuestAPI(client.api, adapter)

    def __getattr__(self, name):
        return getattr(self._client, name)


class _GuestContainer:
    def __init__(self, container, adapter):
        self._container, self._adapter = container, adapter
        self.client = _GuestDockerClient(container.client, adapter)

    def __getattr__(self, name):
        return getattr(self._container, name)

    def exec_run(self, *args, **kwargs):
        if kwargs.get("privileged"):
            raise BackendControlError("workload exec cannot request Docker privileged mode")
        kwargs["environment"] = {
            **self._adapter._control_environment,
            **(kwargs.get("environment") or {}),
        }
        return self._container.exec_run(*args, **kwargs)


class _ContainerCollection:
    def __init__(self, collection, adapter):
        self._collection = collection
        self._adapter = adapter

    def __getattr__(self, name):
        return getattr(self._collection, name)

    def get(self, container_id):
        container = self._collection.get(container_id)
        return _GuestContainer(container, self._adapter)

    def create(self, **kwargs):
        # This is the SDK's final Docker API call, before even its entrypoint runs.
        # No process is first launched and then constrained with docker update.
        if kwargs.get("cap_add") or kwargs.get("devices") or kwargs.get("mounts"):
            raise BackendControlError(
                "version 1 Docker does not accept privileged or external mounts"
            )
        if kwargs.get("ports") or kwargs.get("network_mode") not in {None, "none"}:
            raise BackendControlError("Docker create did not retain its deny-all network boundary")
        kwargs["network_mode"] = "none"
        kwargs.update(self._adapter.resource_options)
        kwargs["use_config_proxy"] = False
        kwargs["labels"] = {**kwargs.get("labels", {}), _OWNER_LABEL: self._adapter.owner}
        self._adapter.allocation_started = True
        kwargs = self._adapter.constrain_create(kwargs)
        container = self._collection.create(**kwargs)
        self._adapter.created_container = container
        return _GuestContainer(container, self._adapter)


class _DockerFacade:
    def __init__(self, docker_client, adapter):
        self._client = docker_client
        self.containers = _ContainerCollection(docker_client.containers, adapter)

    def __getattr__(self, name):
        return getattr(self._client, name)


class _ControlledSDKClient:
    """Retain the SDK contract while verifying before session context entry."""

    def __init__(self, client, adapter):
        self._client = client
        self._adapter = adapter

    def __getattr__(self, name):
        return getattr(self._client, name)

    async def create(self, **kwargs):
        try:
            await self._adapter.allocation_context()
            kwargs["options"] = await self._adapter.prepare_image(kwargs["options"])
            session = await self._client.create(**kwargs)
        except BaseException:
            await self._adapter.cleanup_failed_create()
            raise
        try:
            await self._adapter.start_session(session)
            await self._adapter.verify_session(session)
        except BaseException:
            await self._adapter.terminate(self, session)
            raise
        return session

    async def resume(self, state):
        previous_owner = getattr(state, "labels", {}).get(_OWNER_LABEL)
        if not isinstance(previous_owner, str) or len(previous_owner) != 32:
            raise BackendControlError("saved Docker state has no version 1 owner binding")
        if previous_owner == self._adapter.owner:
            raise BackendControlError("Docker recovery requires a fresh workspace generation")
        if not await state.snapshot.restorable(dependencies=self._client._dependencies):
            raise BackendControlError(
                "saved Docker snapshot is unavailable; old resources were retained"
            )
        await run_sync_owned(self._adapter._require_kernel_limits, self._adapter.resource_options)
        await self._adapter.verify_saved_image(state.image)
        await self._adapter.retire_for_recovery(state.container_id, previous_owner=previous_owner)
        state.labels = {**state.labels, _OWNER_LABEL: self._adapter.owner}
        session = await self._client.resume(state)
        try:
            await self._adapter.start_session(session)
            await self._adapter.verify_session(session)
        except BaseException:
            await self._adapter.terminate(self, session)
            raise
        return session

    async def delete(self, session):
        result = await self._client.delete(session)
        await self._adapter.remove_owned_volume()
        return result


# A non-TTY Docker exec process leads its own session. The wrapper records that
# PID (an exclusive, unpredictable name) before exec, so revocation can signal
# the whole group as the same user, without Python in the image.
_STDIO_LAUNCH = 'set -C && echo "$$" > "$0" && exec "$@"'
_STDIO_RECLAIM = (
    'p=$(cat -- "$0" 2>/dev/null); rm -f -- "$0"; '
    'case $p in ""|*[!0-9]*) exit 0;; esac; kill -KILL -"$p" 2>/dev/null; exit 0'
)
# Revocation closes input first; a process that then exits keeps its own status.
_STDIO_RECLAIM_GRACE = 1.0


_MAX_STDIO_FRAME_BYTES = 16 * 1024 * 1024


class DockerStdioProcess:
    """Docker exec framing and HTTP-hijacked socket ownership."""

    def __init__(self, api, options):
        self.api, self.options = api, options
        self.exec_id = None
        self.stream = None
        self.pid_file = f"/tmp/.koder-stdio-{uuid.uuid4().hex}.pid"
        self._reclaim: asyncio.Task | None = None
        self._frame_channel: str | None = None
        self._frame_remaining = 0

    async def start(self, argv):
        if self.exec_id is not None:
            raise RuntimeError("Docker stdio process cannot be restarted")
        argv = ["/bin/sh", "-c", _STDIO_LAUNCH, self.pid_file, *argv]

        def start():
            self.exec_id = self.api.exec_create(cmd=argv, **self.options)["Id"]
            self.stream = self.api.exec_start(self.exec_id, socket=True, tty=False)
            # Keep the HTTP establishment timeout, then let owner/call deadlines
            # bound the upgraded stream rather than the control request timeout.
            if isinstance(self.stream, socket.SocketIO):
                os.set_blocking(self.stream.fileno(), True)
            elif isinstance(self.stream, socket.socket):
                self.stream.settimeout(None)

        await run_sync_owned(start)

    def _shutdown(self, how):
        if self.stream is None:
            return
        try:
            with socket.socket(fileno=os.dup(self.stream.fileno())) as signal_socket:
                signal_socket.shutdown(how)
        except (OSError, ValueError):
            pass

    def close_stdin(self):
        self._shutdown(socket.SHUT_WR)

    def revoke(self):
        """Wake pending I/O now, then kill the command's process group."""
        self._shutdown(socket.SHUT_RDWR)
        if self.exec_id is not None and self._reclaim is None:
            with suppress(RuntimeError):
                self._reclaim = asyncio.get_running_loop().create_task(
                    self._reclaim_group(), name="docker-stdio-reclaim"
                )

    async def _reclaim_group(self):
        await asyncio.sleep(_STDIO_RECLAIM_GRACE)
        await run_sync_owned(self._kill_group)

    def _kill_group(self):
        exec_id = self.api.exec_create(
            container=self.options["container"],
            cmd=["/bin/sh", "-c", _STDIO_RECLAIM, self.pid_file],
            user=self.options["user"],
            environment={},
            privileged=False,
            tty=False,
            stdin=False,
            stdout=False,
            stderr=False,
        )["Id"]
        self.api.exec_start(exec_id)

    async def _read_exact(self, size):
        data = bytearray()
        while len(data) < size:
            if isinstance(self.stream, socket.SocketIO):
                # The Unix/plain-HTTP read wrapper still has a public duplex fd.
                chunk = await run_sync_owned(os.read, self.stream.fileno(), size - len(data))
            else:
                # TLS must retain the socket's framing and decryption.
                read = getattr(self.stream, "recv", None) or self.stream.read
                chunk = await run_sync_owned(read, size - len(data))
            if not chunk:
                if not data:
                    return None
                raise ConnectionError("workspace stdio ended inside a Docker frame")
            data.extend(chunk)
        return bytes(data)

    async def read(self, max_bytes):
        if max_bytes <= 0:
            raise ValueError("max_bytes must be positive")
        if self._frame_remaining > 0 and self._frame_channel is not None:
            take = min(self._frame_remaining, max_bytes)
            chunk = await self._read_exact(take)
            if chunk is None:
                raise ConnectionError("workspace stdio frame was truncated")
            self._frame_remaining -= len(chunk)
            return self._frame_channel, chunk
        frame = await self._read_exact(8)
        if frame is None:
            return None
        channel, reserved, length = frame[0], frame[1:4], struct.unpack("!I", frame[4:])[0]
        if channel not in (1, 2) or reserved != b"\0\0\0" or length > _MAX_STDIO_FRAME_BYTES:
            raise ValueError("invalid or oversized Docker stdio output frame")
        self._frame_channel = "stdout" if channel == 1 else "stderr"
        if length == 0:
            self._frame_remaining = 0
            return self._frame_channel, b""
        take = min(length, max_bytes)
        chunk = await self._read_exact(take)
        if chunk is None:
            raise ConnectionError("workspace stdio frame was truncated")
        self._frame_remaining = length - len(chunk)
        return self._frame_channel, chunk

    async def write(self, value):
        def send():
            offset = 0
            while offset < len(value):
                if isinstance(self.stream, socket.SocketIO):
                    count = os.write(self.stream.fileno(), value[offset:])
                else:
                    write = getattr(self.stream, "send", None) or self.stream.write
                    count = write(value[offset:])
                if not count:
                    raise ConnectionError("workspace stdio stdin closed")
                offset += count

        await run_sync_owned(send)

    async def wait(self):
        if self.exec_id is None:
            return None
        while True:
            result = await run_sync_owned(self.api.exec_inspect, self.exec_id)
            if not result.get("Running", True):
                return result.get("ExitCode")
            await asyncio.sleep(0.05)

    async def aclose(self):
        self.revoke()
        if self._reclaim is not None:
            with suppress(Exception):
                await await_owned_task(self._reclaim)
        if self.stream is not None:
            # Close the HTTP response owner first; its later finalizer must not
            # flush an already-closed SocketIO wrapper.
            response = getattr(self.stream, "_response", None)
            await run_sync_owned(response.close if response is not None else self.stream.close)


class DockerBackendControl:
    execution_identity = BackendExecutionIdentity()

    def check_required_capabilities(self, *, workspace_stdio=False):
        return None

    def bind_control(self, control):
        self.owner = control.identity.generation
        self.control = control

    async def prepare_recovery(self, record, *, data_root, allocations):
        # Docker recovery validates its previous container and daemon in resume.
        return None

    async def control_updated(self, record):
        # Docker has no renewable native lease; WorkspaceControl owns deadlines.
        return None

    def __init__(self, plan: ExecutionPlan):
        self.plan = plan
        self.owner = uuid.uuid4().hex
        self.control = None
        self.docker_client = None
        self.forced_proxy = plan.network_path == "ForcedProxy"
        # Chosen before creation: a direct TLS route, or a stdio relay with no network.
        self.proxy_relay = False
        self.proxy_endpoint: tuple[str, int] | None = None
        self.proxy_ca_path = "/tmp/koder-proxy-ca.pem"
        self.proxy_curl_home = "/tmp/koder-proxy-client"
        self._proxy_ca: bytes | None = None
        self._transport_verified = False
        self._new_volume = False
        self.cleanup_error: str | None = None
        self.cleanup_tasks: set[asyncio.Task] = set()
        self.created_container = None
        self.allocation_started = False
        self._owns_control_client = False
        self._workload_client = None
        self._daemon_id = None
        self.workspace_root = None
        self.preserved_alias_path: str | None = None
        self.workload_environment: dict[str, str] = {}
        self._image_environment: dict[str, str] = {}
        self._control_environment: dict[str, str] = {}
        self._required_users = ()
        self._required_groups = ()
        self.resource_options = _resource_options(plan.config.limits.resources)

    async def select_proxy_relay(self, client, options) -> bool:
        """Relay unless an explicit route or OrbStack's control-image route applies."""
        network = self.plan.config.network
        if network.transport == "proxy_relay":
            if network.gateway_rules:
                raise BackendControlError(
                    "Docker proxy_relay transport does not support gatewayRules"
                )
            self.proxy_relay = True
        elif network.proxy_route is not None or network.gateway_rules:
            self.proxy_relay = False
        else:
            import docker

            def direct_route_available():
                api = client.docker_client
                info = api.info()
                if info.get("OperatingSystem") != "OrbStack" or info.get("OSType") != "linux":
                    return False
                try:
                    labels = api.images.get(options.image).attrs.get("Config", {}).get("Labels")
                except docker.errors.ImageNotFound:
                    return False
                return (labels or {}).get(_IMAGE_LABEL) == "1"

            self.proxy_relay = not await run_sync_owned(direct_route_available)
        return self.proxy_relay

    async def proxy_host(self, client=None) -> str:
        """Select an explicit route or the measured OrbStack loopback route."""
        route = self.plan.config.network.proxy_route
        if route is not None:
            return route.advertised_address
        import docker

        def inspect():
            api = client.docker_client if client is not None else docker.from_env()
            try:
                info = api.info()
                if info.get("OperatingSystem") != "OrbStack" or info.get("OSType") != "linux":
                    raise BackendControlError(
                        "Docker ForcedProxy requires network.proxyRoute for this daemon"
                    )
                return "0.250.250.254"
            finally:
                if client is None:
                    api.close()

        return await run_sync_owned(inspect)

    def configure_proxy(self, ip: str, port: int, public_ca: Path | str | None = None) -> None:
        address = ipaddress.IPv4Address(ip)
        if (
            self.docker_client is not None
            or address.is_unspecified
            or address.is_multicast
            or type(port) is not int
            or not 1 <= port <= 65535
        ):
            raise BackendControlError(
                "proxy endpoint must be a fixed IPv4 address before backend creation"
            )
        if public_ca is None:
            raise BackendControlError("ForcedProxy requires the current Koder proxy public CA")
        with Path(public_ca).open("rb") as stream:
            certificate = stream.read(65537)
        if (
            len(certificate) > 65536
            or b"-----BEGIN CERTIFICATE-----" not in certificate
            or b"PRIVATE KEY" in certificate
        ):
            raise BackendControlError("proxy CA must be a bounded public certificate")
        self._proxy_ca = certificate
        self.proxy_endpoint = (str(address), port)

    def configure(self, client, options, manifest, *, control_client=None):
        """Install constraints on this client instance without patching the SDK."""
        from agents.sandbox.entries import Dir, File, LocalDir, LocalFile

        if self.docker_client is not None:
            raise BackendControlError("backend controls are already configured")
        for path, entry in manifest.iter_entries():
            if type(entry) not in {Dir, File, LocalFile, LocalDir}:
                raise BackendControlError(
                    f"active manifest entry {path} must be materialized before controlled SETUP"
                )
        if any(grant.host_path is not None for grant in manifest.extra_path_grants):
            raise BackendControlError("version 1 Docker does not accept host bind mounts")
        if client._removal_service is not None:
            raise BackendControlError(
                "version 1 Docker does not support an external removal service"
            )
        workload_client = client.docker_client
        self._workload_client = workload_client
        self.docker_client = workload_client
        if self.forced_proxy and self.proxy_endpoint is None:
            raise BackendControlError(
                "ForcedProxy requires its trusted TLS proxy endpoint before creation"
            )
        root = PurePosixPath(manifest.root)
        protected = tuple(
            PurePosixPath(path)
            for path in (
                "/usr",
                "/bin",
                "/sbin",
                "/lib",
                "/lib64",
                "/etc",
                "/proc",
                "/sys",
                "/dev",
                "/koder-runtime",
            )
        )
        if (
            not root.is_absolute()
            or ".." in root.parts
            or str(root) in {"/tmp", "/run"}
            or any(root.is_relative_to(path) or path.is_relative_to(root) for path in protected)
        ):
            raise BackendControlError(
                "workspace volume cannot replace the immutable control image or system paths"
            )
        self.workspace_root = str(root)
        if self.preserved_alias_path is not None:
            self.set_preserved_alias_path(self.preserved_alias_path)
        self._required_users = tuple(
            {user.name for user in manifest.users}
            | {user.name for group in manifest.groups for user in group.users}
        )
        self._required_groups = tuple(group.name for group in manifest.groups)
        if control_client is None:
            import docker

            # Reuse the negotiated API version to avoid a synchronous version
            # request here. Only control I/O gets the short timeout; long SDK
            # exec streams keep their existing transport settings.
            control_client = docker.from_env(timeout=3, version=workload_client.api._version)
            self._owns_control_client = True
        self.docker_client = control_client
        client = _AsyncDockerClient(client, _DockerFacade(workload_client, self), self)
        options = options.model_copy(
            update={
                "network_mode": None if self.forced_proxy and not self.proxy_relay else "none",
                "labels": {**options.labels, _OWNER_LABEL: self.owner},
            }
        )
        return _ControlledSDKClient(client, self), options

    async def verify_saved_image(self, image):
        def inspect():
            value = self.docker_client.images.get(image)
            config = value.attrs.get("Config", {})
            if config.get("Volumes"):
                raise BackendControlError(
                    "v1 Docker requires only Koder-owned volumes; image-declared volumes are unsupported"
                )
            if (
                self.forced_proxy
                and not self.proxy_relay
                and (config.get("Labels") or {}).get(_IMAGE_LABEL) != "1"
            ):
                raise BackendControlError(
                    "ForcedProxy requires the trusted Koder control image; build scripts/sandbox-control-image/Dockerfile and select it in clientOptions.image; dependencies must install inside workspace/venv, not the read-only system image"
                )
            self._image_environment = dict(
                item.split("=", 1) for item in (config.get("Env") or ()) if "=" in item
            )
            return value.id

        return await run_sync_owned(inspect)

    async def prepare_image(self, options):
        await run_sync_owned(self._require_kernel_limits, self.resource_options)

        def ensure_image():
            import docker
            from docker.utils import parse_repository_tag

            try:
                self._workload_client.images.get(options.image)
            except docker.errors.ImageNotFound:
                repository, tag = parse_repository_tag(options.image)
                self._workload_client.images.pull(repository, tag=tag or None, all_tags=False)

        await run_sync_owned(ensure_image)
        image_id = await self.verify_saved_image(options.image)
        return options.model_copy(update={"image": image_id}) if image_id else options

    def _require_kernel_limits(self, values):
        required = []
        if "nano_cpus" in values:
            required.extend(("CpuCfsPeriod", "CpuCfsQuota"))
        if "mem_limit" in values:
            required.extend(("MemoryLimit", "SwapLimit"))
        if "pids_limit" in values:
            required.append("PidsLimit")
        if required:
            info = self.docker_client.info()
            missing = [name for name in required if info.get(name) is not True]
            if missing:
                raise BackendControlError(
                    "Docker kernel lacks requested resource controls: " + ", ".join(missing)
                )

    @property
    def volume_name(self):
        return f"koder-workspace-{self.owner}"

    def allocation_identity(self) -> dict[str, str]:
        return (
            {"container_id": self.created_container.id}
            if self.created_container is not None
            else {}
        )

    async def preparation_environment(self, workspace):
        session = await workspace.start()

        def inspect():
            container = self._container(session.state.container_id)
            image = self.docker_client.images.get(container.attrs["Image"])
            result = {
                "kind": "docker-image-v1",
                "image_id": image.id,
                "os": image.attrs.get("Os"),
                "architecture": image.attrs.get("Architecture"),
                "variant": image.attrs.get("Variant") or "",
            }
            if any(
                not isinstance(result[key], str) or not result[key]
                for key in ("image_id", "os", "architecture")
            ):
                raise BackendControlError("Docker preparation image identity is unavailable")
            return result

        return await run_sync_owned(inspect)

    def allocation_context_hint(self) -> dict[str, str]:
        return {"daemon_id": self._daemon_id} if self._daemon_id else {}

    async def allocation_context(self) -> dict[str, str]:
        if self._daemon_id is None:

            def inspect():
                identifier = self.docker_client.info().get("ID")
                if not isinstance(identifier, str) or not identifier:
                    raise BackendControlError("Docker daemon identity is unavailable")
                if (
                    self._workload_client is not self.docker_client
                    and self._workload_client.info().get("ID") != identifier
                ):
                    raise BackendControlError(
                        "Docker workload/control connections use different daemons"
                    )
                return identifier

            self._daemon_id = await run_sync_owned(inspect)
        return self.allocation_context_hint()

    @property
    def scratch_volume_name(self):
        return f"koder-runtime-{self.owner}"

    def set_preserved_alias_path(self, path: str | None) -> None:
        """Register an additional mount target for the owned workspace volume under read-only '/'."""
        if path is None:
            self.preserved_alias_path = None
            return
        alias = PurePosixPath(path)
        protected = (
            "/usr",
            "/bin",
            "/sbin",
            "/lib",
            "/lib64",
            "/etc",
            "/proc",
            "/sys",
            "/dev",
            "/koder-runtime",
        )
        if (
            not alias.is_absolute()
            or str(alias) in {"/", "/tmp", "/run"}
            or ".." in alias.parts
            or "\0" in str(alias)
            or any(
                alias.is_relative_to(PurePosixPath(p)) or PurePosixPath(p).is_relative_to(alias)
                for p in protected
            )
        ):
            raise BackendControlError(
                f"Docker preserved alias path {path!r} overlaps a protected system path"
            )
        if self.workspace_root is not None:
            root = PurePosixPath(self.workspace_root)
            if alias == root or alias.is_relative_to(root) or root.is_relative_to(alias):
                raise BackendControlError(
                    f"Docker preserved alias path {path!r} overlaps workspace root {self.workspace_root!r}"
                )
        self.preserved_alias_path = str(alias)

    @property
    def volume_mount_pairs(self) -> tuple[tuple[str, str], ...]:
        pairs = [(self.volume_name, self.workspace_root)]
        if self.preserved_alias_path and self.preserved_alias_path != self.workspace_root:
            pairs.append((self.volume_name, self.preserved_alias_path))
        pairs.append((self.scratch_volume_name, "/koder-runtime"))
        return tuple(pairs)

    @property
    def volume_mounts(self):
        return {self.volume_name: self.workspace_root, self.scratch_volume_name: "/koder-runtime"}

    @property
    def client_environment(self) -> dict[str, str]:
        if not self.forced_proxy:
            return {}
        return forced_proxy_trust_environment(self.proxy_ca_path, curl_home=self.proxy_curl_home)

    def constrain_create(self, kwargs):
        import docker

        self.workload_environment = {
            "HOME": "/root",
            "PYTHONSAFEPATH": "",
            "PYTHONNOUSERSITE": "",
            **self._image_environment,
            **(kwargs.get("environment") or {}),
        }
        # SDK filesystem helpers and control commands never inherit image or
        # manifest loader settings. Workload consumers opt in at their launch.
        self._control_environment = {
            **dict.fromkeys(self._image_environment, ""),
            "PATH": "/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin",
            "HOME": "/",
            "PYTHONSAFEPATH": "1",
            "PYTHONNOUSERSITE": "1",
        }
        kwargs["environment"] = dict(self._control_environment)
        for name in dict.fromkeys(vol for vol, _ in self.volume_mount_pairs):
            try:
                volume = self.docker_client.volumes.get(name)
            except docker.errors.NotFound:
                volume = self.docker_client.volumes.create(
                    name=name, driver="local", labels={_OWNER_LABEL: self.owner}
                )
                self._new_volume = True
            if (volume.attrs.get("Labels") or {}).get(_OWNER_LABEL) != self.owner:
                raise BackendControlError("workspace volume does not match its control owner")
        kwargs.update(
            read_only=True,
            cap_drop=["NET_RAW"],
            security_opt=["no-new-privileges:true"],
            mounts=[
                docker.types.Mount(target=target, source=name, type="volume")
                for name, target in self.volume_mount_pairs
            ],
            tmpfs={"/tmp": "rw,nosuid,exec,size=64m", "/run": "rw,nosuid,size=8m"},
        )
        return kwargs

    def _verify_control_layout(self, container):
        host = container.attrs["HostConfig"]
        config = container.attrs.get("Config", {})
        if config.get("Entrypoint") != ["/usr/bin/tail"] or config.get("Cmd") != [
            "-f",
            "/dev/null",
        ]:
            raise BackendControlError("Docker PID1 does not match the trusted fixed entrypoint")
        environment = dict(item.split("=", 1) for item in (config.get("Env") or ()) if "=" in item)
        if environment != self._control_environment:
            raise BackendControlError("Docker control environment contains undeclared values")
        if not host.get("ReadonlyRootfs") or "NET_RAW" not in (host.get("CapDrop") or []):
            raise BackendControlError("v1 Docker requires an immutable image and no guest NET_RAW")
        if "no-new-privileges:true" not in (host.get("SecurityOpt") or []):
            raise BackendControlError("Docker no-new-privileges was not confirmed")
        mounts = container.attrs.get("Mounts", [])
        expected_pairs = set(self.volume_mount_pairs)
        observed_pairs = {
            (item.get("Name"), item.get("Destination"))
            for item in mounts
            if item.get("Type") == "volume" and item.get("RW")
        }
        if len(mounts) != len(expected_pairs) or observed_pairs != expected_pairs:
            raise BackendControlError("Docker workspace is not the owner's exact internal volume")
        for name in self.volume_mounts:
            volume = self.docker_client.volumes.get(name)
            if (volume.attrs.get("Labels") or {}).get(_OWNER_LABEL) != self.owner:
                raise BackendControlError("Docker volume owner was not confirmed")

    def _rules(self):
        assert self.proxy_endpoint is not None
        ip, port = self.proxy_endpoint
        common = [("-P", chain, "DROP") for chain in ("INPUT", "FORWARD", "OUTPUT")]
        return {
            "iptables": [
                *common,
                ("-A", "INPUT", "-i", "lo", "-j", "ACCEPT"),
                (
                    "-A",
                    "INPUT",
                    "-m",
                    "conntrack",
                    "--ctstate",
                    "RELATED,ESTABLISHED",
                    "-j",
                    "ACCEPT",
                ),
                ("-A", "OUTPUT", "-d", "127.0.0.11/32", "-j", "DROP"),
                ("-A", "OUTPUT", "-o", "lo", "-p", "tcp", "-j", "ACCEPT"),
                (
                    "-A",
                    "OUTPUT",
                    "-d",
                    f"{ip}/32",
                    "-p",
                    "tcp",
                    "-m",
                    "tcp",
                    "--dport",
                    str(port),
                    "-j",
                    "ACCEPT",
                ),
            ],
            "ip6tables": [
                *common,
                ("-A", "INPUT", "-i", "lo", "-j", "ACCEPT"),
                ("-A", "OUTPUT", "-o", "lo", "-p", "tcp", "-j", "ACCEPT"),
            ],
        }

    @staticmethod
    def _admin(container, program, *args):
        result = container.exec_run(
            [f"/usr/sbin/{program}", "-w", "2", *args],
            privileged=True,
            user="0",
            environment={},
            demux=True,
        )
        if result.exit_code != 0:
            raise BackendControlError(f"trusted Docker {program} operation failed")
        return (result.output[0] or b"").decode("utf-8")

    def _install_firewall(self, container):
        self._verify_control_layout(container)
        networks = set(container.attrs.get("NetworkSettings", {}).get("Networks", {}))
        if networks - {"none"}:
            raise BackendControlError("firewall installation requires detached compute networking")
        for program, rules in self._rules().items():
            self._admin(container, program, "-P", "OUTPUT", "DROP")
            self._admin(container, program, "-F")
            for rule in rules:
                self._admin(container, program, *rule)
        self._verify_firewall(container)

    def _verify_firewall(self, container):
        for program, rules in self._rules().items():
            actual = self._admin(container, program, "-S").strip().splitlines()
            if actual != [" ".join(rule) for rule in rules]:
                raise BackendControlError(
                    f"Docker {program} differs from the compiled proxy barrier"
                )

    def _attach_proxy_network(self, container):
        container.reload()
        if "none" in container.attrs.get("NetworkSettings", {}).get("Networks", {}):
            self.docker_client.networks.get("none").disconnect(container)
        self.docker_client.networks.get("bridge").connect(container)
        container.reload()

    def _connect_proxy(self, container):
        """Prepare the trusted route for a freshly started process domain."""
        if not self.forced_proxy:
            return
        if self.proxy_relay:
            # No interface is attached; only the public CA must exist in compute.
            self._install_proxy_ca(container, python="python3")
            self._transport_verified = True
            return
        self._install_firewall(container)
        self._attach_proxy_network(container)
        self._probe_proxy(container)

    def _install_proxy_ca(self, container, *, python="/usr/local/bin/python"):
        assert self._proxy_ca is not None
        # Docker's archive API rejects writes into a read-only root even for
        # tmpfs paths. This bounded public certificate is safe as an argument;
        # the private CA key and proxy credential are never sent here.
        copy = container.exec_run(
            [
                python,
                "-I",
                "-c",
                "import base64,os,sys; "
                "fd=os.open(sys.argv[1],os.O_WRONLY|os.O_CREAT|os.O_TRUNC|os.O_NOFOLLOW,0o444); "
                "os.write(fd,base64.b64decode(sys.argv[2])); os.close(fd); "
                "os.makedirs(sys.argv[3],mode=0o755,exist_ok=True); "
                "fd=os.open(sys.argv[3]+'/.curlrc',os.O_WRONLY|os.O_CREAT|os.O_TRUNC|os.O_NOFOLLOW,0o444); "
                "os.write(fd,('proxy-cacert = '+sys.argv[1]+'\\ncacert = '+sys.argv[1]+'\\n').encode()); os.close(fd)",
                self.proxy_ca_path,
                base64.b64encode(self._proxy_ca).decode("ascii"),
                self.proxy_curl_home,
            ],
            user="0",
            privileged=False,
            environment={},
            demux=True,
        )
        if copy.exit_code != 0:
            raise BackendControlError("could not materialize the public proxy CA")

    def _probe_proxy(self, container):
        assert self.proxy_endpoint is not None
        self._install_proxy_ca(container)
        ip, port = self.proxy_endpoint
        result = container.exec_run(
            [
                "/usr/bin/curl",
                "--disable",
                "--noproxy",
                "",
                "--silent",
                "--show-error",
                "--max-time",
                "3",
                "--proxy",
                f"https://{ip}:{port}",
                "--proxy-cacert",
                self.proxy_ca_path,
                "--output",
                "/dev/null",
                "--write-out",
                "%{http_code}",
                "http://koder-probe.invalid/",
            ],
            user="0",
            privileged=False,
            environment={},
            demux=True,
        )
        if result.exit_code != 0 or (result.output[0] or b"").strip() != b"407":
            raise BackendControlError(
                "guest could not verify the Koder TLS proxy authentication challenge"
            )
        self._transport_verified = True

    def _detach_proxy_network(self, container):
        self._transport_verified = False
        networks = set(container.attrs.get("NetworkSettings", {}).get("Networks", {}))
        if networks - {"none", "bridge"}:
            raise BackendControlError("unexpected network attached to controlled Docker workspace")
        if "bridge" in networks:
            self.docker_client.networks.get("bridge").disconnect(container, force=True)
        container.reload()
        if set(container.attrs.get("NetworkSettings", {}).get("Networks", {})) - {"none"}:
            raise BackendControlError("Docker compute network detachment was not confirmed")

    async def start_session(self, session):
        def configure_network():
            container = self._container(session.state.container_id)
            if not container.attrs.get("State", {}).get("Running"):
                container.start()
                container.reload()
            self._verify_control_layout(container)
            self._prepare_accounts_and_volumes(container)
            self._connect_proxy(container)

        await run_sync_owned(configure_network)

    def _prepare_accounts_and_volumes(self, container):
        for database, names in (("passwd", self._required_users), ("group", self._required_groups)):
            for name in names:
                found = container.exec_run(
                    ["/usr/bin/getent", database, "--", name],
                    user="0",
                    privileged=False,
                    environment={},
                )
                if found.exit_code != 0:
                    raise BackendControlError(
                        "runAs users/groups must be preinstalled in the trusted read-only image; install dependencies in workspace/venv"
                    )
        uid = container.exec_run(["/usr/bin/id", "-u"], privileged=False, environment={})
        gid = container.exec_run(["/usr/bin/id", "-g"], privileged=False, environment={})
        owner = uid.output.strip() + b":" + gid.output.strip()
        if uid.exit_code or gid.exit_code or not all(part.isdigit() for part in owner.split(b":")):
            raise BackendControlError("Docker image default user identity is unavailable")
        result = container.exec_run(
            ["/usr/bin/chown", owner.decode(), *(target for _, target in self.volume_mount_pairs)],
            user="0",
            privileged=False,
            environment={},
        )
        if result.exit_code:
            raise BackendControlError("owned Docker volume initialization failed")

    async def retire_for_recovery(self, container_id, *, previous_owner):
        import docker

        def retire():
            container = self._container(
                container_id, allow_missing=True, expected_owner=previous_owner
            )
            if container is not None:
                if self.forced_proxy and not self.proxy_relay:
                    self._detach_proxy_network(container)
                container.remove(force=True, v=True)
            for prefix in ("koder-workspace", "koder-runtime"):
                try:
                    volume = self.docker_client.volumes.get(f"{prefix}-{previous_owner}")
                except docker.errors.NotFound:
                    continue
                if (volume.attrs.get("Labels") or {}).get(_OWNER_LABEL) != previous_owner:
                    raise BackendControlError("saved Docker volume has a different owner")
                volume.remove()

        await run_sync_owned(retire)

    async def remove_owned_volume(self):
        import docker

        def remove():
            for name in self.volume_mounts:
                try:
                    volume = self.docker_client.volumes.get(name)
                except docker.errors.NotFound:
                    continue
                if (volume.attrs.get("Labels") or {}).get(_OWNER_LABEL) != self.owner:
                    raise BackendControlError(
                        "refusing to remove a different owner's Docker volume"
                    )
                volume.remove()

        await run_sync_owned(remove)

    async def cleanup_failed_create(self):
        pending, self.cleanup_tasks = self.cleanup_tasks, set()
        if pending:
            results = await asyncio.gather(*pending, return_exceptions=True)
            if any(isinstance(item, BaseException) for item in results):
                self.cleanup_error = "owned-container-cleanup-unconfirmed"
        if self.created_container is not None:
            try:
                await self.remove_container(self.created_container.id, force=True)
            except Exception:
                self.cleanup_error = "owned-container-cleanup-unconfirmed"
        if self._new_volume:
            try:
                await self.remove_owned_volume()
            except Exception:
                # An uncertain create may still own the volume. Keep its label
                # for reconciliation instead of claiming that no resource exists.
                self.cleanup_error = "owned-volume-cleanup-unconfirmed"

    async def container_running(self, container_id):
        def inspect():
            container = self._container(container_id, allow_missing=True)
            return bool(container is not None and container.attrs.get("State", {}).get("Running"))

        return await run_sync_owned(inspect)

    async def stop_container(self, container_id):
        def stop():
            container = self._container(container_id, allow_missing=True)
            if container is not None and container.attrs.get("State", {}).get("Running"):
                container.stop(timeout=1)
                container.reload()
                if container.attrs.get("State", {}).get("Running"):
                    raise BackendControlError("Docker process domain stop was not confirmed")

        await run_sync_owned(stop)

    async def remove_container(self, container_id, *, force):
        import docker

        def remove():
            container = self._container(container_id, allow_missing=True)
            if container is not None:
                try:
                    container.remove(force=force, v=True)
                except docker.errors.NotFound:
                    pass

        await run_sync_owned(remove)

    async def aclose(self):
        if self._owns_control_client:
            await run_sync_owned(self.docker_client.close)
            self._owns_control_client = False

    async def reconcile_owner(self, owner: str, *, expected_context=None) -> dict:
        """Inspect only a generation named in this Koder's durable control record."""
        return await self._owner_resources(
            owner, terminate=False, creation_settled=False, expected_context=expected_context
        )

    async def terminate_by_owner(
        self, owner: str, *, creation_settled: bool = False, expected_context=None
    ) -> StopResult:
        result = await self._owner_resources(
            owner,
            terminate=True,
            creation_settled=creation_settled,
            expected_context=expected_context,
        )
        return StopResult(result["status"], result["reason"])

    async def _owner_resources(
        self, owner: str, *, terminate: bool, creation_settled: bool, expected_context=None
    ):
        if (
            not isinstance(owner, str)
            or len(owner) != 32
            or any(char not in "0123456789abcdef" for char in owner)
        ):
            raise BackendControlError(
                "reconciliation requires an exact opaque workspace generation"
            )

        def inspect():
            import docker

            api = self.docker_client or docker.from_env(timeout=3)
            expected_volumes = {f"koder-workspace-{owner}", f"koder-runtime-{owner}"}
            selector = {"label": f"{_OWNER_LABEL}={owner}"}
            try:
                context = expected_context or self.allocation_context_hint()
                context_verified = bool(context)
                if context and api.info().get("ID") != context.get("daemon_id"):
                    return {
                        "owner": owner,
                        "containers": [],
                        "volumes": [],
                        "status": "unconfirmed",
                        "reason": "docker-daemon-context-mismatch",
                        "observed": False,
                        "creation_settled": creation_settled,
                    }
                containers = api.containers.list(all=True, filters=selector)
                volumes = api.volumes.list(filters=selector)
                if any(
                    (item.attrs.get("Config", {}).get("Labels") or {}).get(_OWNER_LABEL) != owner
                    for item in containers
                ):
                    raise BackendControlError("Docker returned a different owner's container")
                if any(
                    (item.attrs.get("Labels") or {}).get(_OWNER_LABEL) != owner
                    or item.name not in expected_volumes
                    for item in volumes
                ):
                    raise BackendControlError("Docker returned an unrecognized owned volume")
                observed = bool(containers or volumes)
                if terminate:
                    for container in containers:
                        container.remove(force=True, v=True)
                    for volume in volumes:
                        volume.remove()
                    containers = api.containers.list(all=True, filters=selector)
                    volumes = api.volumes.list(filters=selector)
                absent = not containers and not volumes
                return {
                    "owner": owner,
                    "containers": [item.id for item in containers],
                    "volumes": [item.name for item in volumes],
                    "status": "confirmed-deleted"
                    if terminate and absent and creation_settled and (context_verified or observed)
                    else "unconfirmed",
                    "reason": (
                        "docker-owned-resources-absent"
                        if absent and creation_settled and (context_verified or observed)
                        else "docker-daemon-context-unverified"
                        if absent and creation_settled
                        else "docker-owner-create-unsettled"
                        if absent
                        else "docker-owned-resources-remain"
                    ),
                    "observed": observed,
                    "creation_settled": creation_settled,
                }
            finally:
                if self.docker_client is None:
                    api.close()

        return await run_sync_owned(inspect)

    def _container(self, container_id: str, *, allow_missing: bool = False, expected_owner=None):
        import docker

        if self.docker_client is None:
            raise BackendControlError("backend controls are not configured")
        try:
            container = self.docker_client.containers.get(container_id)
        except docker.errors.NotFound:
            if allow_missing:
                return None
            raise BackendControlError("owned Docker container is missing") from None
        labels = container.attrs.get("Config", {}).get("Labels", {}) or {}
        if labels.get(_OWNER_LABEL) != (expected_owner or self.owner):
            raise BackendControlError("Docker container does not match this workspace owner")
        return container

    def _verify(self, container_id: str, *, allow_missing: bool = False):
        container = self._container(container_id, allow_missing=allow_missing)
        if container is None:
            return ()
        if not container.attrs.get("State", {}).get("Running"):
            raise BackendControlError("Docker compute is not running")
        host = container.attrs["HostConfig"]
        if host.get("NetworkMode") != "none" or host.get("PortBindings"):
            raise BackendControlError("Docker compute deny-all network policy was not confirmed")
        if host.get("Privileged") or host.get("CapAdd") or host.get("PidMode") == "host":
            raise BackendControlError(
                "Docker process/network boundary has unexpected host privileges"
            )
        networks = set(container.attrs.get("NetworkSettings", {}).get("Networks", {}))
        self._verify_control_layout(container)
        if self.forced_proxy and not self.proxy_relay:
            if networks != {"bridge"}:
                raise BackendControlError("Docker proxy network attachment was not confirmed")
            self._verify_firewall(container)
            if not self._transport_verified:
                raise BackendControlError("guest TLS proxy reachability has not been verified")
        elif networks - {"none"}:
            raise BackendControlError(
                "Docker has unverified external mounts or network attachments"
            )
        expected = {
            "NanoCpus": self.resource_options.get("nano_cpus"),
            "Memory": self.resource_options.get("mem_limit"),
            "MemorySwap": self.resource_options.get("memswap_limit"),
            "PidsLimit": self.resource_options.get("pids_limit"),
        }
        relay = self.forced_proxy and self.proxy_relay
        result = [
            PolicyEnforcement(
                "compute network",
                "backend",
                "Docker has no external interface; HTTP(S) reaches one host proxy over stdio"
                if relay
                else "Docker permits only its TLS proxy endpoint and local TCP"
                if self.forced_proxy
                else "Docker network namespace has no external interface",
                requested="forced-proxy" if self.forced_proxy else "deny-all",
                effective="forced-proxy (stdio-relay)"
                if relay
                else "forced-proxy (direct-tls)"
                if self.forced_proxy
                else "none",
                executor="docker-daemon",
                evidence=(
                    "HostConfig.NetworkMode=none",
                    "NetworkSettings has no external network",
                    "relay OPEN frames carry no destination",
                    "pinned guest relay source",
                )
                if relay
                else (
                    "iptables/ip6tables exact rules",
                    "read-only control image",
                    "owned workspace volume",
                    "guest lacks NET_ADMIN/NET_RAW",
                )
                if self.forced_proxy
                else (
                    "HostConfig.NetworkMode=none",
                    "NetworkSettings has no external network",
                    "HostConfig.PortBindings=empty",
                ),
            )
        ]
        for field, value in expected.items():
            if value is not None and host.get(field) != value:
                raise BackendControlError(f"Docker {field} resource limit was not confirmed")
            result.append(
                PolicyEnforcement(
                    f"resource {field}",
                    "backend",
                    "Docker create-time cgroup limit"
                    if value is not None
                    else "backend default; no Koder limit requested",
                    requested=value,
                    effective=host.get(field),
                    executor="docker-cgroup",
                    evidence=(f"HostConfig.{field}",),
                )
            )
        return tuple(result)

    async def verify_container_id(self, container_id, *, allow_missing=False):
        return await run_sync_owned(self._verify, container_id, allow_missing=allow_missing)

    async def verify_session(self, session):
        return await self.verify_container_id(session.state.container_id)

    async def verify(self, workspace):
        return await self.verify_session(await workspace.start())

    async def read_bounded(self, workspace, path, *, user, max_bytes, timeout):
        """Use the SDK's fixed image utilities with the actual requested UID.

        This retains the SDK head-prefix contract. It is not a host-side wire
        cap against a malicious control image or replacement system utility.
        """
        validate_bounded_read_limits(max_bytes, timeout)
        path = Path(path)

        async def read():
            executing = False
            deadline = asyncio.get_running_loop().time() + timeout
            try:
                async with asyncio.timeout_at(deadline):
                    session = await workspace.start()
                    await self.verify_session(session)
                    executing = True
                    target = await session._inner._validate_path_access(path)
                    remaining = deadline - asyncio.get_running_loop().time()
                    if remaining <= 0:
                        raise TimeoutError("bounded read deadline expired")
                    result = await session.exec(
                        "/bin/sh",
                        "-c",
                        "PATH=/usr/bin:/bin; export PATH; "
                        '[ -e "$1" ] || exit 44; [ -f "$1" ] || exit 45; head -c "$2" < "$1"',
                        "sh",
                        sandbox_path_str(target),
                        str(max_bytes),
                        shell=False,
                        user=user,
                        timeout=remaining,
                    )
            except (TimeoutError, ExecTimeoutError, ExecTransportError):
                cleanup = "not-started"
                if executing:
                    try:
                        stopped = (
                            await self.control.emergency_stop("bounded_read_unconfirmed")
                            if self.control is not None
                            else await workspace.emergency_stop()
                        )
                        cleanup = stopped.status
                    except Exception:
                        cleanup = "unconfirmed"
                raise WorkspaceArchiveReadError(
                    path=path,
                    context={"reason": "bounded_read_failed", "cleanup": cleanup},
                    retryable=False,
                ) from None
            if result.exit_code == 44:
                raise WorkspaceReadNotFoundError(path=path)
            if result.exit_code != 0:
                raise WorkspaceArchiveReadError(path=path, retryable=False)
            if len(result.stdout) > max_bytes:
                raise WorkspaceArchiveReadError(
                    path=path, context={"reason": "bounded_read_prefix_exceeded"}, retryable=False
                )
            return result.stdout

        return await await_owned_task(asyncio.create_task(read(), name="docker-bounded-file-read"))

    async def command_running(self, workspace, process_id: int) -> bool | None:
        """Observe SDK 0.24's exec ID without reading or consuming PTY output."""
        import docker

        session = await workspace.start()
        entry = session._inner._pty_processes.get(process_id)
        if entry is None:
            return None

        def inspect():
            self._container(session.state.container_id)
            try:
                result = self.docker_client.api.exec_inspect(entry.exec_id)
            except docker.errors.APIError:
                return None
            running = result.get("Running")
            return running if type(running) is bool else None

        return await run_sync_owned(inspect)

    async def prepare_stdio(self, workspace, *, cwd: str, user=None, env=None):
        """Bind a non-PTY transport to this verified container, cwd and runAs."""
        session = await workspace.start()
        await self.verify_session(session)
        root = PurePosixPath(session.state.manifest.root)
        target = PurePosixPath(cwd)
        if not target.is_absolute():
            target = root / target
        allowed_roots = [root]
        if self.preserved_alias_path:
            allowed_roots.append(PurePosixPath(self.preserved_alias_path))
        if (
            ".." in target.parts
            or not any(target.is_relative_to(r) for r in allowed_roots)
            or "\0" in str(target)
        ):
            raise BackendControlError("workspace stdio cwd must stay inside its owned workspace")
        options = {
            "container": session.state.container_id,
            "workdir": str(target),
            "user": getattr(user, "name", user) or "",
            "environment": dict(env or {}),
            "privileged": False,
            "tty": False,
            "stdin": True,
            "stdout": True,
            "stderr": True,
        }
        return DockerStdioProcess(_GuestAPI(self.docker_client.api, self), options)

    async def prepare_relay_channel(self, workspace):
        """Launch the guest proxy relay under a dedicated numeric UID:GID distinct from workload."""
        session = await workspace.start()
        await self.verify_session(session)
        workload_user = str(getattr(self.plan.config, "run_as", None) or "")
        relay_uid = "10003:10003" if workload_user.startswith("10002") else "10002:10002"
        options = {
            "container": session.state.container_id,
            "workdir": "/",
            "user": relay_uid,
            "environment": {},
            "privileged": False,
            "tty": False,
            "stdin": True,
            "stdout": True,
            "stderr": True,
        }
        return DockerStdioProcess(_GuestAPI(self.docker_client.api, self), options)

    async def closed_result(self, workspace) -> StopResult:
        """Report observed cleanup without changing a retained resource."""
        try:
            container_id = workspace.serialize_state().get("container_id")
        except SandboxSessionError:
            return StopResult("unconfirmed", "docker-container-identity-unavailable")
        if not container_id:
            return StopResult("unconfirmed", "docker-container-identity-unavailable")

        def inspect():
            container = self._container(container_id, allow_missing=True)
            if container is None:
                return StopResult("confirmed-deleted", "docker-container-absent")
            running = container.attrs.get("State", {}).get("Running")
            return StopResult(
                "retained",
                "docker-container-still-running" if running else "docker-container-retained",
            )

        return await run_sync_owned(inspect)

    async def apply_limits(self, new_plan: ExecutionPlan):
        """Narrow an already quiescent generation's resources, then read them back."""
        if (
            new_plan.backend != self.plan.backend
            or new_plan.network_path != self.plan.network_path
            or new_plan.config.network.proxy_route != self.plan.config.network.proxy_route
        ):
            raise BackendControlError(
                "changing backend transport requires a new workspace generation"
            )
        old, new = self.plan.config.limits.resources, new_plan.config.limits.resources
        for name in ("cpu", "memory_mib", "pids"):
            previous, desired = getattr(old, name), getattr(new, name)
            if previous is not None and (desired is None or desired > previous):
                raise BackendControlError(f"resource update would widen {name}")
        if self.created_container is None:
            raise BackendControlError("resource update requires a created workspace")
        desired = _resource_options(new_plan.config.limits.resources)
        container_id = self.created_container.id

        def update():
            self._require_kernel_limits(desired)
            container = self._container(container_id)
            host = container.attrs["HostConfig"]
            values = {
                "NanoCpus": desired.get("nano_cpus"),
                "Memory": desired.get("mem_limit"),
                "MemorySwap": desired.get("memswap_limit"),
                "PidsLimit": desired.get("pids_limit"),
            }
            for field, value in values.items():
                current = host.get(field)
                if (
                    value is not None
                    and isinstance(current, (int, float))
                    and current > 0
                    and value > current
                ):
                    raise BackendControlError(f"resource update would widen effective {field}")
            quota, period = host.get("CpuQuota", 0), host.get("CpuPeriod", 0)
            if values["NanoCpus"] is not None and quota > 0 and period > 0:
                if values["NanoCpus"] > int(quota / period * 1_000_000_000):
                    raise BackendControlError("resource update would widen effective CPU quota")
            payload = {key: value for key, value in values.items() if value is not None}
            # docker-py's high-level update omits NanoCpus/PidsLimit. Use the
            # same authenticated daemon connection for its documented REST API.
            if payload:
                api = self.docker_client.api
                response = api._post_json(
                    api._url("/containers/{0}/update", container_id), data=payload
                )
                api._raise_for_status(response)
            previous_options = self.resource_options
            self.resource_options = desired
            try:
                result = self._verify(container_id)
            except BaseException:
                self.resource_options = previous_options
                raise
            self.plan = new_plan
            return result

        return await run_sync_owned(update)

    async def seal(self, workspace):
        session = await workspace.start()

        def restart_process_domain():
            container = self._container(session.state.container_id)
            if self.forced_proxy and not self.proxy_relay:
                self._detach_proxy_network(container)
            if container.attrs.get("State", {}).get("Running"):
                container.kill()
            container.wait(condition="not-running", timeout=5)
            container.reload()
            if container.attrs.get("State", {}).get("Running"):
                raise BackendControlError("Docker setup process domain did not stop")
            container.start()
            container.reload()
            self._connect_proxy(container)
            return self._verify(session.state.container_id)

        result = await run_sync_owned(restart_process_domain)
        # SDK 0.24 caches helpers under /tmp, which is deliberately fresh after
        # the setup PID namespace is replaced.
        session._inner._runtime_helpers_installed = None
        return result

    async def terminate(self, client, session) -> StopResult:
        """Bypass SDK shutdown/snapshot: delete only this bound container ID."""
        import docker

        def remove():
            container = self._container(session.state.container_id, allow_missing=True)
            if container is None:
                return StopResult("confirmed-deleted", "docker-container-absent")
            container.remove(force=True, v=True)
            try:
                self.docker_client.containers.get(session.state.container_id)
            except docker.errors.NotFound:
                return StopResult("confirmed-deleted", "docker-container-deleted")
            return StopResult("unconfirmed", "docker-container-still-present")

        result = await run_sync_owned(remove)
        if result.status == "confirmed-deleted":
            await self.remove_owned_volume()
        return result

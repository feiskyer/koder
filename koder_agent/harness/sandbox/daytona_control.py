"""Owned Daytona workspaces with native network readback and absolute expiry.

The optional provider SDK is loaded only at the configured Daytona boundary.
Byte stdio uses an owned per-command framing supervisor with adapter EOF.
SDK shutdown and implicit resume are replaced:
neither a swallowed delete failure nor a failed lookup settles ownership.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import inspect
import io
import ipaddress
import json
import math
import re
import shlex
import tarfile
import textwrap
import time
import uuid
from contextvars import ContextVar
from dataclasses import replace
from datetime import datetime
from pathlib import Path, PurePosixPath

from agents.extensions.sandbox.daytona.sandbox import (
    DaytonaSandboxClient,
    DaytonaSandboxResources,
    DaytonaSandboxSession,
    DaytonaSandboxSessionState,
    DaytonaSandboxTimeouts,
)
from agents.sandbox.entries import Dir, File, LocalDir, LocalFile
from agents.sandbox.errors import ExecTimeoutError, WorkspaceArchiveWriteError
from agents.sandbox.snapshot import resolve_snapshot
from agents.sandbox.types import ExecResult
from agents.sandbox.util.tar_utils import validate_tarfile

from koder_agent.utils.async_tasks import await_owned_task, run_sync_owned

from .authority import intersect_native_hosts
from .backend_control import (
    BackendControlError,
    BackendExecutionIdentity,
    validate_bounded_read_limits,
)
from .command_environment import forced_proxy_trust_environment
from .config import StageNetworkPolicy
from .control import ExecutionPlan, Phase, StopResult
from .enforcement import PolicyEnforcement, sandbox_policy_digest
from .process_domain import join_source, process_domain_path, run_process_domain

WORKLOAD_USER = "koder-workload"
_OWNER_LABEL = "koder_workspace_generation"
_CONTROL_ENV = {
    "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
    "HOME": "/root",
    "LANG": "C.UTF-8",
    "PYTHONNOUSERSITE": "1",
}


def _sdk():
    try:
        import daytona
    except ImportError as error:
        raise BackendControlError(
            "Daytona version 1 requires its optional SDK with native TTL and network readback"
        ) from error
    return daytona


def native_network_policy(plan, stage, *, phase="run"):
    if plan.network_path not in {"HostToolsOnly", "NativeRestricted", "ForcedProxy"}:
        raise BackendControlError("Daytona requires HostToolsOnly or NativeRestricted networking")
    closed = {"network_block_all": True, "network_allow_list": "", "domain_allow_list": ""}
    # A relayed forced proxy needs no native egress at all.
    if plan.network_path in {"HostToolsOnly", "ForcedProxy"} or stage.mode == "disabled":
        return closed
    stage = intersect_native_hosts(plan, phase)
    if stage.mode == "disabled":
        return closed
    if stage.rules or stage.denied_hosts:
        raise BackendControlError("Daytona cannot enforce HTTP rules or host-deny precedence")
    if stage.mode == "enabled":
        return {**closed, "network_block_all": False}
    addresses, domains = [], []
    for host in stage.allowed_hosts:
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            domains.append(host)
        else:
            if address.version != 4:
                raise BackendControlError("Daytona native CIDR allowlists require IPv4")
            addresses.append(str(address) + "/32")
    return {
        "network_block_all": not (addresses or domains),
        "network_allow_list": ",".join(sorted(addresses)),
        "domain_allow_list": ",".join(sorted(domains)),
    }


def resource_options(resources):
    if resources.pids is not None:
        raise BackendControlError("Daytona has no native configurable PID limit")
    if resources.cpu is not None and not float(resources.cpu).is_integer():
        raise BackendControlError("Daytona CPU limits require integer vCPUs")
    if resources.memory_mib is not None and resources.memory_mib % 1024:
        raise BackendControlError("Daytona memory limits require whole GiB (1024 MiB)")
    return {
        "cpu": int(resources.cpu) if resources.cpu is not None else None,
        "memory": resources.memory_mib // 1024 if resources.memory_mib is not None else None,
    }


def prepare_daytona_plan(policy, config, prepared_plan=None):
    if policy.raw.get("runAs") not in (None, WORKLOAD_USER):
        raise BackendControlError("Daytona version 1 requires the owned koder-workload identity")
    if policy.raw.get("exposedPorts") or config.network.gateway_rules:
        raise BackendControlError("Daytona controlled workspaces do not expose ports or gateways")
    if config.network.transport == "proxy" and config.network.proxy_route is not None:
        raise BackendControlError(
            "Daytona has no direct route to Koder ForcedProxy; omit proxyRoute to use the stdio relay"
        )
    from .backend_control import relay_requested

    relay = relay_requested(policy, config)
    if not relay and any(binding.kind == "sandbox_env" for binding in config.credentials):
        raise BackendControlError("Daytona native networking cannot inject phase credentials")
    if not relay and any(
        step.kind == "command" and step.network == "proxy"
        for step in (
            *config.bootstrap,
            *(step for package in config.capabilities for step in package.setup),
        )
    ):
        raise BackendControlError("Daytona cannot run a command requiring Koder ForcedProxy")
    path = (
        "ForcedProxy"
        if relay
        else "HostToolsOnly"
        if config.network.transport == "host_tools"
        or config.network.transport == "auto"
        and config.network.setup.mode == config.network.run.mode == "disabled"
        else "NativeRestricted"
    )
    if prepared_plan is not None:
        path = prepared_plan.network_path
    if path == "ForcedProxy" and not relay:
        raise BackendControlError("Daytona reaches Koder ForcedProxy only through the stdio relay")
    plan = (
        replace(prepared_plan, config=config, network_path=path)
        if prepared_plan is not None
        else ExecutionPlan("daytona", sandbox_policy_digest(policy), config, path)
    )
    adapter = DaytonaBackendControl(plan)
    adapter.check_required_capabilities()
    return plan, adapter


def _validate_archive(stream):
    stream.seek(0)
    with tarfile.open(fileobj=stream, mode="r:*") as archive:
        validate_tarfile(archive, allow_external_symlink_targets=False)
        if any(member.mode & 0o6000 for member in archive.getmembers()):
            raise BackendControlError("Daytona workspace archives cannot contain setuid files")
    stream.seek(0)


class _ControlledState(DaytonaSandboxSessionState):
    koder_owner: str


class _ControlledSession(DaytonaSandboxSession):
    def __init__(self, *, adapter, state, sandbox):
        super().__init__(state=state, sandbox=sandbox)
        self.adapter = adapter
        self._replace_pty_shell = ContextVar("daytona_replace_pty_shell", default=False)

    def _prepare_exec_command(self, *command, shell, user):
        argv = super()._prepare_exec_command(*command, shell=shell, user=None)
        argv = self.adapter.command(argv, user=user)
        return ["exec", *argv] if self._replace_pty_shell.get() else argv

    def should_provision_manifest_accounts_on_resume(self):
        if self.state.manifest.groups or any(
            user.name != WORKLOAD_USER for user in self.state.manifest.users
        ):
            raise BackendControlError(
                "Daytona controlled manifests require the owned workload account"
            )
        return False  # Creation already provisioned the controlled account.

    async def pty_exec_start(self, *command, tty=False, user=None, **kwargs):
        if tty and getattr(user, "name", user) != WORKLOAD_USER:
            raise BackendControlError("Daytona interactive PTY requires the workload identity")
        # Replace the native root shell itself, so exit cannot reveal its prompt.
        token = self._replace_pty_shell.set(tty)
        try:
            return await super().pty_exec_start(*command, tty=tty, user=user, **kwargs)
        finally:
            self._replace_pty_shell.reset(token)

    async def _resolved_envs(self):
        # Workspace environment is applied by Koder after dropping privilege.
        return dict(_CONTROL_ENV)

    async def _exec_internal(self, *command, timeout=None):
        return await self.adapter._exec(command, cwd=str(self.state.manifest.root), timeout=timeout)

    async def _shutdown_backend(self):
        result = await self.adapter.terminate(None, None)
        if result.status != "confirmed-deleted":
            raise BackendControlError("Daytona shutdown was not confirmed")

    async def mkdir(self, path, *, parents=False, user=None):
        path = await self._validate_path_access(path, for_write=True)
        result = await self.exec(
            "mkdir", *(("-p",) if parents else ()), "--", path, shell=False, user=user
        )
        if not result.ok():
            raise WorkspaceArchiveWriteError(path=path)

    async def read(self, path, *, user=None):
        path = await self._validate_path_access(path)
        result = await self.exec(
            "/usr/bin/python3",
            "-I",
            "-c",
            "import base64,sys; sys.stdout.buffer.write(base64.b64encode(open(sys.argv[1],'rb').read()))",
            path,
            shell=False,
            user=user,
        )
        if not result.ok():
            raise BackendControlError("Daytona file read failed")
        return io.BytesIO(base64.b64decode(result.stdout, validate=True))

    async def write(self, path, data, *, user=None):
        path = await self._validate_path_access(path, for_write=True)
        payload = data.read()
        if not isinstance(payload, bytes):
            raise TypeError("Daytona controlled writes require bytes")
        transfer = f"/root/koder-control/input-{uuid.uuid4().hex}"
        try:
            await self._sandbox.fs.upload_file(
                payload, transfer, timeout=self.state.timeouts.file_upload_s
            )
            argv = self.adapter.command(
                [
                    "/usr/bin/python3",
                    "-I",
                    "-c",
                    "import shutil,sys; f=open(sys.argv[1],'wb'); shutil.copyfileobj(sys.stdin.buffer,f); f.close()",
                    str(path),
                ],
                user=user,
                input_path=transfer,
            )
            result = await self.adapter._exec(argv, timeout=self.state.timeouts.file_upload_s)
            if not result.ok():
                raise WorkspaceArchiveWriteError(path=path)
        finally:
            await await_owned_task(
                asyncio.create_task(
                    self._sandbox.fs.delete_file(
                        transfer, request_timeout=self.state.timeouts.cleanup_s
                    )
                )
            )

    async def hydrate_workspace(self, data):
        await run_sync_owned(_validate_archive, data)
        await super().hydrate_workspace(data)


class _ControlledDaytonaClient(DaytonaSandboxClient):
    def __init__(self, original, adapter, options):
        # Reuse the SDK client; constructing another would reload ambient credentials.
        self._daytona = original._daytona
        self._instrumentation = original._instrumentation
        self._dependencies = original._dependencies
        self.adapter, self.options = adapter, options

    def deserialize_session_state(self, payload):
        return self._deserialize_session_state_payload(payload, _ControlledState)

    async def create(self, *, manifest, options, snapshot=None):
        self._validate_manifest_for_create(manifest)
        snapshot = resolve_snapshot(snapshot, str(uuid.uuid4()))
        if await snapshot.restorable(dependencies=self._dependencies):
            stream = await snapshot.restore(dependencies=self._dependencies)
            try:
                await run_sync_owned(_validate_archive, stream)
            finally:
                stream.close()
        adapter = self.adapter
        adapter.workload_environment = {
            "HOME": f"/home/{WORKLOAD_USER}",
            **(options.env_vars or {}),
            **(await manifest.environment.resolve()),
        }
        native = await adapter.allocate()
        try:
            state = _ControlledState(
                session_id=uuid.uuid4(),
                manifest=manifest,
                snapshot=snapshot,
                sandbox_id=native.id,
                koder_owner=adapter.owner,
                image=options.image,
                resources=options.resources,
                name=adapter.name_for(adapter.owner),
                base_env_vars=dict(_CONTROL_ENV),
                pause_on_exit=False,
                auto_stop_interval=0,
                create_timeout=options.create_timeout,
                start_timeout=options.start_timeout,
                timeouts=options.timeouts or DaytonaSandboxTimeouts(),
            )
            inner = _ControlledSession(adapter=adapter, state=state, sandbox=native)
            session = self._wrap_session(inner, instrumentation=self._instrumentation)
            await adapter.verify_session(session)
            await adapter.prepare_process_domain()
            if adapter.forced_proxy:
                await adapter._install_proxy_ca()
            return session
        except BaseException:
            await await_owned_task(asyncio.create_task(adapter.terminate(self, None)))
            raise

    async def resume(self, state):
        state.assert_path_grants_rebound()
        context = self.adapter.recovery_context
        if (
            not isinstance(state, _ControlledState)
            or not context
            or context.get("owner") != state.koder_owner
            or context.get("sandbox_id") != state.sandbox_id
            or state.koder_owner == self.adapter.owner
            or state.image != self.options.image
            or not await state.snapshot.restorable(dependencies=self._dependencies)
        ):
            raise BackendControlError(
                "Daytona recovery requires its owned workspace tar and pinned image"
            )
        result = await self.adapter.terminate_by_owner(
            state.koder_owner, creation_settled=True, expected_context=context
        )
        if result.status != "confirmed-deleted":
            raise BackendControlError("Daytona recovery could not confirm old resource deletion")
        return await self.create(
            manifest=state.manifest, options=self.options, snapshot=state.snapshot
        )

    async def delete(self, session):
        result = await self.adapter.terminate(self, session)
        if result.status != "confirmed-deleted":
            raise BackendControlError("Daytona deletion was not confirmed")
        return session


class DaytonaBackendControl:
    @property
    def client_environment(self):
        if not self.forced_proxy:
            return {}
        return forced_proxy_trust_environment(self.proxy_ca_path, curl_home=self.proxy_curl_home)

    execution_identity = BackendExecutionIdentity(WORKLOAD_USER, "root")

    def __init__(self, plan):
        self.plan, self.owner = plan, uuid.uuid4().hex
        self.control = self.sandbox = self.client = self.options = None
        self._context = self.recovery_context = None
        self.allocation_started = False
        self.workload_environment = {}
        self.native_expires_at = self._deadline = None
        self._policy = {
            "network_block_all": True,
            "network_allow_list": "",
            "domain_allow_list": "",
        }
        self.launcher_path = "/root/koder-control/launch.py"
        self._update_lock = asyncio.Lock()
        self._remove_revoker = self._revoke_task = None
        self._stopping = False
        # Only the stdio relay reaches Koder's proxy; the native policy stays closed.
        self.forced_proxy = self.proxy_relay = plan.network_path == "ForcedProxy"
        self._proxy_ca = None
        self.proxy_ca_path = "/usr/local/share/koder-proxy/ca.pem"
        self.proxy_curl_home = "/usr/local/share/koder-proxy"

    async def select_proxy_relay(self, client, options) -> bool:
        return self.proxy_relay

    async def proxy_host(self, client=None) -> str:
        return "127.0.0.1"

    def configure_proxy(self, ip, port, public_ca=None) -> None:
        if not self.proxy_relay or ip != "127.0.0.1" or not 0 < int(port) < 65536:
            raise BackendControlError("Daytona relays only to a host loopback proxy")
        if public_ca is None:
            raise BackendControlError("ForcedProxy requires the current Koder proxy public CA")
        certificate = Path(public_ca).read_bytes()[:65537]
        if len(certificate) > 65536 or b"PRIVATE KEY" in certificate:
            raise BackendControlError("proxy CA must be a bounded public certificate")
        self._proxy_ca = certificate

    async def _install_proxy_ca(self):
        import base64

        code = (
            "import base64,os\n"
            f"d={self.proxy_curl_home!r};os.makedirs(d,mode=0o755,exist_ok=True)\n"
            "def put(path,data):\n"
            " try:os.unlink(path)\n"
            " except FileNotFoundError:pass\n"
            " fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o444)\n"
            " os.write(fd,data);os.close(fd)\n"
            f"put({self.proxy_ca_path!r},base64.b64decode({base64.b64encode(self._proxy_ca).decode()!r}))\n"
            f"put(d+'/.curlrc',{('cacert = ' + self.proxy_ca_path + chr(10)).encode()!r})\n"
        )
        await self._root_command(code)
        self._owns_client = False

    @staticmethod
    def name_for(owner):
        return "koder-" + hashlib.sha256(owner.encode()).hexdigest()[:32]

    def check_required_capabilities(self, *, workspace_stdio=False):
        resource_options(self.plan.config.limits.resources)
        ttl = self.plan.config.limits.workspace_ttl_seconds
        if ttl is None or ttl < 60:
            raise BackendControlError(
                "Daytona requires finite workspaceTtlSeconds of at least 60 seconds"
            )
        for phase in ("setup", "run"):
            native_network_policy(self.plan, getattr(self.plan.config.network, phase), phase=phase)
        sdk = _sdk()
        fields = sdk.CreateSandboxFromImageParams.model_fields
        if (
            not {
                "ttl_minutes",
                "domain_allow_list",
                "network_block_all",
                "labels",
                "network_allow_list",
                "name",
                "public",
                "os_user",
                "env_vars",
                "auto_stop_interval",
                "auto_pause_interval",
                "auto_delete_interval",
                "volumes",
                "secrets",
            }
            <= fields.keys()
        ):
            raise BackendControlError(
                "Daytona SDK lacks native TTL/network allocation fields; upgrade the optional SDK"
            )
        if (
            not hasattr(sdk.AsyncSandbox, "update_network_settings")
            or not {
                "network_block_all",
                "network_allow_list",
                "domain_allow_list",
                "request_timeout",
            }
            <= inspect.signature(sdk.AsyncSandbox.update_network_settings).parameters.keys()
            or not {"wait", "timeout"}
            <= inspect.signature(sdk.AsyncSandbox.delete).parameters.keys()
        ):
            raise BackendControlError("Daytona SDK lacks network replacement or confirmed deletion")

    async def prepare_stdio(self, workspace, *, cwd, user=None, env=None):
        from .daytona_stdio import DaytonaStdioProcess

        if getattr(user, "name", user) not in {None, WORKLOAD_USER}:
            raise BackendControlError("Daytona stdio requires the owned workload user")
        admission = self.control.capture()
        session = await workspace.start()
        await self.verify_session(session)
        path = await session._inner._validate_path_access(Path(cwd))
        self.control.recheck(admission)
        return DaytonaStdioProcess(self, session, cwd=str(path), env=dict(env or {}))

    async def prepare_relay_channel(self, workspace):
        """Launch the guest proxy relay as dedicated koder-relay outside workload cgroups."""
        from .daytona_stdio import DaytonaStdioProcess

        admission = self.control.capture()
        session = await workspace.start()
        await self.verify_session(session)
        self.control.recheck(admission)
        return DaytonaStdioProcess(self, session, cwd="/", env={}, user="koder-relay")

    def configure(self, client, options, manifest):
        self.check_required_capabilities()
        if any(
            type(entry) not in {Dir, File, LocalDir, LocalFile}
            for _, entry in manifest.iter_entries()
        ):
            raise BackendControlError(
                "Daytona active manifest entries require controlled materialization"
            )
        root = PurePosixPath(manifest.root)
        if not (
            root == PurePosixPath("/workspace")
            or root.is_relative_to("/home/daytona")
            and len(root.parts) >= 4
            and ".." not in root.parts
        ):
            raise BackendControlError(
                "Daytona requires /workspace or a dedicated /home/daytona subdirectory"
            )
        if (
            options.exposed_ports
            or options.pause_on_exit
            or options.name
            or options.auto_stop_interval != 0
            or options.sandbox_snapshot_name
        ):
            raise BackendControlError(
                "Daytona controlled allocation requires a fresh image without ports, pause, or custom lifecycle"
            )
        if not options.image or not re.fullmatch(r"[^\s]+@sha256:[0-9a-f]{64}", options.image):
            raise BackendControlError("Daytona requires an explicit immutable image@sha256 digest")
        if options.create_timeout <= 0:
            raise BackendControlError("Daytona create timeout must be positive")
        resources = resource_options(self.plan.config.limits.resources)
        given = options.resources or DaytonaSandboxResources()
        for name, value in resources.items():
            if value is not None and getattr(given, name) not in (None, value):
                raise BackendControlError(
                    f"Daytona {name} options conflict with the execution plan"
                )
        self.options = options.model_copy(
            update={
                "resources": given.model_copy(
                    update={key: value for key, value in resources.items() if value is not None}
                )
            }
        )
        self.client = client._daytona
        return _ControlledDaytonaClient(client, self, self.options), self.options

    def bind_control(self, control):
        self.control, self.owner = control, control.identity.generation
        self._remove_revoker = control.add_revoker(self._revoke)

    def _revoke(self):
        if (
            self.sandbox is not None
            and not self._stopping
            and (self._revoke_task is None or self._revoke_task.done())
        ):
            self._revoke_task = asyncio.create_task(self._close_access(), name="daytona-revoke")
            self._revoke_task.add_done_callback(
                lambda task: None if task.cancelled() else task.exception()
            )

    async def _close_access(self):
        try:
            async with self._update_lock:
                await self._set_network(native_network_policy(self.plan, StageNetworkPolicy()))
                await self.seal(None)
        except BaseException:
            await await_owned_task(asyncio.create_task(self.terminate(None, None)))
            raise

    async def allocation_context(self):
        if self.client is None:
            self.client = _sdk().AsyncDaytona()
            self._owns_client = True
        credential = self.client._api_key or self.client._jwt_token
        if not credential:
            raise BackendControlError("Daytona requires an authenticated cloud context")
        context = {
            "api_url": self.client._api_url,
            "organization_id": self.client._organization_id or "",
            "credential_fingerprint": hashlib.sha256(credential.encode()).hexdigest(),
        }
        if self._context is not None and self._context != context:
            raise BackendControlError("Daytona account context changed during allocation")
        self._context = context
        return self.allocation_context_hint()

    def allocation_context_hint(self):
        return (
            {}
            if self._context is None
            else {**self._context, "owner": self.owner, "sandbox_name": self.name_for(self.owner)}
        )

    def allocation_identity(self):
        return {} if self.sandbox is None else {"sandbox_id": self.sandbox.id}

    async def allocate(self):
        await self.allocation_context()
        if self.allocation_started:
            raise BackendControlError("Daytona allocation cannot be automatically replayed")
        now = time.time()
        self._deadline = now + self.plan.config.limits.workspace_ttl_seconds
        if self.control is not None and self.control.absolute_expires_at is not None:
            self._deadline = min(self._deadline, self.control.absolute_expires_at)
        # The TTL starts on the provider, after request transit/queueing. Reserve
        # the entire bounded create window so rounding cannot extend our deadline.
        minutes = math.floor((self._deadline - now - self.options.create_timeout) / 60)
        if minutes < 1:
            raise BackendControlError(
                "Daytona remaining deadline cannot cover creation and one native TTL minute"
            )
        params = _sdk().CreateSandboxFromImageParams(
            image=self.options.image,
            resources=_sdk().Resources(**self.options.resources.model_dump()),
            os_user="root",
            env_vars=dict(_CONTROL_ENV),
            name=self.name_for(self.owner),
            labels={_OWNER_LABEL: self.owner},
            public=False,
            network_block_all=True,
            ttl_minutes=minutes,
            auto_stop_interval=0,
            auto_pause_interval=0,
            auto_delete_interval=0,
            volumes=[],
            secrets={},
        )
        self.allocation_started = True
        async with asyncio.timeout(self.options.create_timeout):
            self.sandbox = await self.client.create(params, timeout=self.options.create_timeout)
        return self.sandbox

    async def _verify_owner(self, sandbox, owner):
        await sandbox.refresh_data(request_timeout=10)
        if sandbox.name != self.name_for(owner) or sandbox.labels.get(_OWNER_LABEL) != owner:
            raise BackendControlError("Daytona sandbox owner metadata changed")
        if sandbox.state != _sdk().SandboxState.STARTED:
            raise BackendControlError("Daytona sandbox is no longer running")

    def _verify_network(self):
        observed = {
            "network_block_all": self.sandbox.network_block_all,
            "network_allow_list": ",".join(
                sorted(filter(None, (self.sandbox.network_allow_list or "").split(",")))
            ),
            "domain_allow_list": ",".join(
                sorted(filter(None, (self.sandbox.domain_allow_list or "").split(",")))
            ),
        }
        if observed != self._policy:
            raise BackendControlError(
                "Daytona native network readback differs from its owned policy"
            )

    async def verify_session(self, session):
        if session.state.sandbox_id != self.sandbox.id or session.state.koder_owner != self.owner:
            raise BackendControlError("Daytona session belongs to another allocation")
        await self._verify_owner(self.sandbox, self.owner)
        self._verify_network()
        if self.sandbox.public or self.sandbox.user != "root" or self.sandbox.volumes:
            raise BackendControlError(
                "Daytona exposure, execution identity, or mounts differ from allocation"
            )
        for name in ("cpu", "memory", "disk"):
            requested = getattr(self.options.resources, name)
            if requested is not None and getattr(self.sandbox, name) != requested:
                raise BackendControlError(f"Daytona native {name} readback differs from allocation")
        expiry = self.sandbox.auto_destroy_at
        if not expiry:
            raise BackendControlError("Daytona native expiry is missing")
        expiry = datetime.fromisoformat(expiry.replace("Z", "+00:00"))
        if expiry.tzinfo is None or not time.time() < expiry.timestamp() <= self._deadline:
            raise BackendControlError(
                "Daytona native expiry exceeds the owned deadline or has elapsed"
            )
        self.native_expires_at = expiry.timestamp()
        return (
            PolicyEnforcement(
                "compute network",
                "backend",
                "Daytona native policy readback",
                requested=self.plan.network_path,
                effective=self._policy,
                executor="daytona",
            ),
            PolicyEnforcement(
                "compute resources",
                "backend",
                "Daytona native resource readback",
                requested=self.options.resources.model_dump(),
                effective={
                    "cpu": self.sandbox.cpu,
                    "memory_gib": self.sandbox.memory,
                    "disk_gib": self.sandbox.disk,
                },
                executor="daytona",
            ),
            PolicyEnforcement(
                "native expiry",
                "backend",
                "Daytona wall-clock destruction deadline",
                effective=self.native_expires_at,
                executor="daytona",
            ),
        )

    async def verify(self, workspace):
        return await self.verify_session(await workspace.start())

    async def _set_network(self, policy):
        await self.sandbox.update_network_settings(**policy, request_timeout=10)
        await self.sandbox.refresh_data(request_timeout=10)
        self._policy = policy
        self._verify_network()

    async def control_updated(self, record):
        if self.sandbox is None or self._stopping:
            return
        if self._revoke_task is not None and self._revoke_task is not asyncio.current_task():
            await asyncio.shield(self._revoke_task)
            self._revoke_task = None
        phase = self.control.phase if self.control is not None else Phase.STARTING
        stage = (
            self.plan.config.network.setup if phase == Phase.SETUP else self.plan.config.network.run
        )
        policy = (
            native_network_policy(
                self.plan, stage, phase="setup" if phase == Phase.SETUP else "run"
            )
            if phase in {Phase.SETUP, Phase.RUN}
            else {"network_block_all": True, "network_allow_list": "", "domain_allow_list": ""}
        )
        try:
            async with self._update_lock:
                await self._verify_owner(self.sandbox, self.owner)
                await self._set_network(policy)
        except BaseException:
            await await_owned_task(asyncio.create_task(self.terminate(None, None)))
            raise

    def command(self, argv, *, user=None, input_path=None, stdio_timeout=None):
        name = getattr(user, "name", user) or "root"
        if name not in {"root", "0", WORKLOAD_USER, "koder-relay"}:
            raise BackendControlError("Daytona operation selected an unowned execution identity")
        if stdio_timeout is not None and name not in {WORKLOAD_USER, "koder-relay"}:
            raise BackendControlError("Daytona stdio supervisor requires the workload identity")
        if name in {"root", "0"} and input_path is None:
            return list(argv)
        return [
            "/usr/bin/python3",
            "-I",
            self.launcher_path,
            json.dumps(
                {
                    "argv": list(map(str, argv)),
                    "user": name,
                    "input": input_path,
                    **({"stdio_timeout": stdio_timeout} if stdio_timeout is not None else {}),
                }
            ),
        ]

    async def _exec(self, argv, *, cwd="/", timeout=None):
        deadline = timeout or self.plan.config.limits.max_command_timeout_seconds
        process = self.sandbox.process
        session_id = "koder-control-" + uuid.uuid4().hex
        command = shlex.join(
            ["/usr/bin/env", "-i", *(f"{k}={v}" for k, v in _CONTROL_ENV.items()), *map(str, argv)]
        )
        command = f"cd {shlex.quote(cwd)} && exec {command}"
        try:
            async with asyncio.timeout(deadline):
                await process.create_session(session_id, request_timeout=deadline)
                result = await process.execute_session_command(
                    session_id,
                    _sdk().SessionExecuteRequest(command=command, run_async=False),
                    timeout=max(1, math.ceil(deadline)),
                )
                if type(result.exit_code) is not int:
                    raise BackendControlError("Daytona command has no observed exit status")
                return ExecResult(
                    stdout=result.stdout.encode(),
                    stderr=result.stderr.encode(),
                    exit_code=result.exit_code,
                )
        except TimeoutError as error:
            await await_owned_task(asyncio.create_task(self.terminate(None, None)))
            raise ExecTimeoutError(command=tuple(argv), timeout_s=deadline, cause=error) from error
        except BaseException:
            await await_owned_task(asyncio.create_task(self.terminate(None, None)))
            raise
        finally:
            try:
                await await_owned_task(
                    asyncio.create_task(process.delete_session(session_id, request_timeout=10))
                )
            except _sdk().DaytonaNotFoundError:
                pass
            except BaseException:
                await await_owned_task(asyncio.create_task(self.terminate(None, None)))
                raise

    async def _root_command(self, code):
        result = await self._exec(("/usr/bin/python3", "-I", "-c", code), timeout=10)
        if not result.ok():
            raise BackendControlError("Daytona controlled guest operation failed")
        return result

    @property
    def cgroup_path(self):
        return process_domain_path(self.owner)

    async def prepare_process_domain(self):
        await run_process_domain(
            self._root_command, action="create", path=self.cgroup_path, provider="Daytona"
        )
        stdio_path = "/root/koder-control/stdio.py"
        stdio_source = Path(__file__).with_name("daytona_stdio_guest.py").read_text()
        launcher = (
            "import ctypes,json,os,pwd,sys\n"
            "p=json.loads(sys.argv[1]); assert os.geteuid()==0\n"
            f"if p['user']=={WORKLOAD_USER!r}:\n"
            + textwrap.indent(join_source(self.cgroup_path), " ")
            + f"stdio_source=open({stdio_path!r}).read() if 'stdio_timeout' in p else None\n"
            "if p['input'] is not None:\n f=open(p['input'],'rb'); os.dup2(f.fileno(),0)\n"
            "assert ctypes.CDLL(None,use_errno=True).prctl(38,1,0,0,0)==0\n"
            f"if p['user'] in ({WORKLOAD_USER!r}, 'koder-relay'):\n u=pwd.getpwnam(p['user']); assert u.pw_uid!=0 and u.pw_gid!=0; os.setgroups([]); os.setgid(u.pw_gid); os.setuid(u.pw_uid); os.environ['HOME']=u.pw_dir\n"
            f"if stdio_source is not None:\n sys.argv=[{stdio_path!r},str(p['stdio_timeout']),*p['argv']]; exec(compile(stdio_source,{stdio_path!r},'exec'),{{'__name__':'__main__'}}); raise AssertionError('stdio supervisor returned')\n"
            "os.execvp(p['argv'][0],p['argv'])\n"
        )
        await self._root_command(
            "import os,pwd,subprocess\nfrom pathlib import Path\nassert os.geteuid()==0\n"
            f"try: pwd.getpwnam({WORKLOAD_USER!r})\n"
            f"except KeyError: subprocess.run(['useradd','--create-home','--shell','/bin/sh',{WORKLOAD_USER!r}],check=True)\n"
            "try: pwd.getpwnam('koder-relay')\n"
            "except KeyError: subprocess.run(['useradd','--system','--shell','/sbin/nologin','--home-dir','/nonexistent','koder-relay'],check=True)\n"
            f"p=Path({self.launcher_path!r});p.parent.mkdir(mode=0o700,exist_ok=True);p.parent.chmod(0o700);p.write_text({launcher!r});p.chmod(0o700)\n"
            f"p=Path({stdio_path!r});p.write_text({stdio_source!r});p.chmod(0o700)\n"
        )
        probe = await self._exec(
            self.command(
                ["/usr/bin/python3", "-I", "-c", "import os; assert os.geteuid()!=0"],
                user=WORKLOAD_USER,
            ),
            timeout=10,
        )
        if not probe.ok():
            raise BackendControlError("Daytona image cannot enforce the workload identity")
        resources = self.plan.config.limits.resources
        checks = ["from pathlib import Path"]
        if resources.cpu is not None:
            checks += [
                "quota,period=Path('/sys/fs/cgroup/cpu.max').read_text().split()",
                f"assert quota!='max' and int(quota)/int(period)<={resources.cpu!r}",
            ]
        if resources.memory_mib is not None:
            checks += [
                "memory=Path('/sys/fs/cgroup/memory.max').read_text().strip()",
                f"assert memory!='max' and int(memory)<={resources.memory_mib * 1024 * 1024}",
            ]
        if len(checks) > 1:
            await self._root_command("\n".join(checks))

    async def seal(self, workspace):
        if self.sandbox is None:
            return
        await self._verify_owner(self.sandbox, self.owner)
        await run_process_domain(
            self._root_command, action="seal", path=self.cgroup_path, provider="Daytona"
        )

    async def preparation_environment(self, workspace):
        await self.verify(workspace)
        result = await self._root_command(
            "import json,platform; print(json.dumps({'os':platform.system(),'architecture':platform.machine(),'python':platform.python_version()}))"
        )
        if len(result.stdout) > 4096:
            raise BackendControlError("Daytona runtime identity exceeds its bound")
        measured = json.loads(result.stdout)
        if set(measured) != {"os", "architecture", "python"} or any(
            not isinstance(v, str) or not v for v in measured.values()
        ):
            raise BackendControlError("Daytona runtime identity is incomplete")
        return {"kind": "daytona-image-runtime-v1", "image": self.options.image, **measured}

    async def read_bounded(self, workspace, path, *, user, max_bytes, timeout):
        validate_bounded_read_limits(max_bytes, timeout)
        session = await workspace.start()
        path = await session._inner._validate_path_access(path)
        result = await session.exec(
            "/usr/bin/python3",
            "-I",
            "-c",
            "import base64,sys; f=open(sys.argv[1],'rb'); sys.stdout.buffer.write(base64.b64encode(f.read(int(sys.argv[2]))))",
            str(path),
            str(max_bytes),
            shell=False,
            user=user,
            timeout=timeout,
        )
        if not result.ok() or len(result.stdout) > 4 * math.ceil(max_bytes / 3):
            raise BackendControlError("Daytona bounded read failed")
        data = base64.b64decode(result.stdout, validate=True)
        if len(data) > max_bytes:
            raise BackendControlError("Daytona bounded read exceeded its limit")
        return data

    async def command_running(self, workspace, process_id):
        session = await workspace.start()
        entry = session._inner._pty_sessions.get(process_id)
        if entry is None:
            return False
        if entry.tty:
            info = await self.sandbox.process.get_pty_session_info(
                entry.daytona_session_id, request_timeout=10
            )
            return info.active
        info = await self.sandbox.process.get_session_command(
            entry.daytona_session_id, entry.cmd_id, request_timeout=10
        )
        return info.exit_code is None

    async def apply_limits(self, new_plan):
        if new_plan.config.limits.resources != self.plan.config.limits.resources:
            raise BackendControlError("Daytona resource changes require a new generation")
        if (
            new_plan.config.limits.workspace_ttl_seconds
            != self.plan.config.limits.workspace_ttl_seconds
        ):
            raise BackendControlError("Daytona native lifetime changes require a new generation")
        for phase in ("setup", "run"):
            native_network_policy(new_plan, getattr(new_plan.config.network, phase), phase=phase)
        self.plan = new_plan
        await self.control_updated({})

    async def prepare_recovery(self, record, *, data_root, allocations):
        from .recovery import load_allocation_generation

        owner = record["control"]["identity"]["generation"]
        allocation = next((item for item in allocations if item["generation"] == owner), None)
        if allocation is None:
            allocation = await run_sync_owned(load_allocation_generation, data_root, owner)
        if (
            allocation["session_id"] != self.control.identity.session_id
            or allocation["node_id"] != self.control.identity.node_id
        ):
            raise BackendControlError("Daytona recovery allocation belongs to another workspace")
        self.recovery_context = {**allocation["backend_context"], **allocation["resource_ids"]}
        if record["sandbox_state"].get("image") != self.options.image:
            raise BackendControlError("Daytona recovery changed its pinned image")

    async def terminate(self, client, session):
        self._stopping = True
        if not self.allocation_started and self.sandbox is None:
            return StopResult("confirmed-deleted", "Daytona-not-allocated")
        return await self.terminate_by_owner(
            self.owner,
            creation_settled=self.sandbox is not None,
            expected_context={**(await self.allocation_context()), **self.allocation_identity()},
        )

    async def terminate_by_owner(self, owner, *, creation_settled=False, expected_context=None):
        if not expected_context:
            return StopResult("unconfirmed", "Daytona-missing-account-context")
        try:
            context = await self.allocation_context()
            if (
                any(
                    expected_context.get(key) != context[key]
                    for key in ("api_url", "organization_id", "credential_fingerprint")
                )
                or expected_context.get("owner") != owner
                or expected_context.get("sandbox_name") != self.name_for(owner)
            ):
                return StopResult("unconfirmed", "Daytona-owner-context-mismatch")
            async with asyncio.timeout(30):
                try:
                    native = await self.client.get(
                        expected_context.get("sandbox_id") or self.name_for(owner),
                        request_timeout=10,
                    )
                except _sdk().DaytonaNotFoundError:
                    return StopResult(
                        "confirmed-deleted" if creation_settled else "unconfirmed",
                        "Daytona-owned-allocation-absent",
                    )
                if (
                    native.name != self.name_for(owner)
                    or native.labels.get(_OWNER_LABEL) != owner
                    or expected_context.get("sandbox_id", native.id) != native.id
                ):
                    return StopResult("unconfirmed", "Daytona-owner-metadata-mismatch")
                await native.delete(timeout=20, wait=True)
                try:
                    remaining = await self.client.get(native.id, request_timeout=10)
                except _sdk().DaytonaNotFoundError:
                    return StopResult("confirmed-deleted", "Daytona-native-deletion")
                if remaining.id == native.id and remaining.state == _sdk().SandboxState.DESTROYED:
                    return StopResult("confirmed-deleted", "Daytona-native-destruction")
                return StopResult("unconfirmed", "Daytona-deletion-not-confirmed")
        except Exception:
            return StopResult("unconfirmed", "Daytona-termination-failed")

    async def closed_result(self, workspace):
        return await self.terminate(None, None)

    async def aclose(self):
        if self._remove_revoker is not None:
            self._remove_revoker()
            self._remove_revoker = None
        if self._revoke_task is not None and self._revoke_task is not asyncio.current_task():
            await await_owned_task(self._revoke_task)
        if self._owns_client and self.client is not None:
            await self.client.close()
            self._owns_client = False

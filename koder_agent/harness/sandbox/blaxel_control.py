"""Blaxel native firewall, expiring allocations and owned workload controls."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import math
import shlex
import tarfile
import time
import uuid
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

from agents.extensions.sandbox.blaxel.sandbox import (
    BlaxelSandboxClient,
    BlaxelSandboxSession,
    BlaxelSandboxSessionState,
    BlaxelTimeouts,
)
from agents.sandbox.entries import Dir, File, LocalDir, LocalFile
from agents.sandbox.errors import (
    ExecTimeoutError,
    WorkspaceArchiveReadError,
    WorkspaceArchiveWriteError,
)
from agents.sandbox.session.base_sandbox_session import BaseSandboxSession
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
from .config import FORCED_PROXY_ENVIRONMENT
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
_CONTROL_ROOT = "/root/koder-control"


def native_network_policy(plan, stage, *, phase="run"):
    """An empty Blaxel allowlist permits traffic; '*' in the denylist closes it."""
    if plan.network_path not in {"HostToolsOnly", "NativeRestricted", "ForcedProxy"}:
        raise BackendControlError("Blaxel network path is unsupported")
    if plan.network_path == "NativeRestricted" and stage.mode != "disabled":
        stage = intersect_native_hosts(plan, phase)
    if stage.rules:
        raise BackendControlError(
            "Blaxel native policy cannot enforce Koder request budgets and HTTP rule contracts"
        )
    closed = (
        # A relayed forced proxy needs no native egress at all.
        plan.network_path in {"HostToolsOnly", "ForcedProxy"}
        or stage.mode == "disabled"
        or stage.mode == "restricted"
        and not stage.allowed_hosts
    )
    return {
        "firewall": {"rulesets": ["proxy"]},
        "allowedDomains": [] if closed or stage.mode == "enabled" else list(stage.allowed_hosts),
        "forbiddenDomains": ["*"] if closed else list(stage.denied_hosts),
        "proxy": {"routing": [], "bypass": []},
    }


def resource_memory(resources):
    if resources.pids is not None:
        raise BackendControlError("Blaxel has no native configurable PID limit")
    # Blaxel's only sizing input is memory (MB), with CPU = memory / 2048.
    memory = resources.memory_mib
    if resources.cpu is not None:
        cpu_memory = float(resources.cpu) * 2048
        if not cpu_memory.is_integer():
            raise BackendControlError("Blaxel CPU sizing requires whole megabytes (CPU * 2048)")
        if memory is not None and memory != int(cpu_memory):
            raise BackendControlError("Blaxel CPU and memory are coupled: CPU = memory / 2048")
        memory = int(cpu_memory)
    return memory


def prepare_blaxel_plan(policy, config, prepared_plan=None):
    if policy.raw.get("runAs") not in (None, WORKLOAD_USER):
        raise BackendControlError("Blaxel version 1 requires its owned koder-workload identity")
    if policy.raw.get("exposedPorts") or config.network.gateway_rules:
        raise BackendControlError("Blaxel controlled workspaces do not expose ports or gateways")
    if config.network.transport == "proxy" and config.network.proxy_route is not None:
        raise BackendControlError(
            "Blaxel has no direct route to Koder ForcedProxy; omit proxyRoute to use the stdio relay"
        )
    from .backend_control import relay_requested

    relay = relay_requested(policy, config)
    if not relay and any(binding.kind == "sandbox_env" for binding in config.credentials):
        raise BackendControlError("Blaxel native policy cannot inject Koder phase credentials")
    if not relay and any(
        step.kind == "command" and step.network == "proxy"
        for step in (
            *config.bootstrap,
            *(step for package in config.capabilities for step in package.setup),
        )
    ):
        raise BackendControlError("Blaxel cannot run a command requiring Koder ForcedProxy")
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
        raise BackendControlError("Blaxel reaches Koder ForcedProxy only through the stdio relay")
    plan = (
        replace(prepared_plan, config=config, network_path=path)
        if prepared_plan is not None
        else ExecutionPlan("blaxel", sandbox_policy_digest(policy), config, path)
    )
    adapter = BlaxelBackendControl(plan)
    adapter.check_required_capabilities()
    return plan, adapter


def _validate_archive(stream):
    stream.seek(0)
    with tarfile.open(fileobj=stream, mode="r:*") as archive:
        validate_tarfile(archive, allow_external_symlink_targets=False)
        if any(member.mode & 0o6000 for member in archive.getmembers()):
            raise BackendControlError("Blaxel workspace archive contains setuid/setgid entries")
    stream.seek(0)


class _ControlledState(BlaxelSandboxSessionState):
    koder_owner: str
    koder_created_at: str


class _ControlledSession(BlaxelSandboxSession):
    def __init__(self, *, adapter, state, sandbox):
        super().__init__(state=state, sandbox=sandbox)
        self.adapter = adapter

    def should_provision_manifest_accounts_on_resume(self):
        if self.state.manifest.groups or any(
            user.name != WORKLOAD_USER for user in self.state.manifest.users
        ):
            raise BackendControlError(
                "Blaxel controlled manifests require the owned workload account"
            )
        return False

    @staticmethod
    def _user(user):
        name = getattr(user, "name", user) or "root"
        if name not in {"root", "0", WORKLOAD_USER}:
            raise BackendControlError("Blaxel operation selected an unowned execution identity")
        return "root" if name == "0" else name

    def _prepare_exec_command(self, *command, shell, user):
        argv = super()._prepare_exec_command(*command, shell=shell, user=None)
        return self.adapter.user_argv(argv, self._user(user))

    async def _exec_internal(self, *command, timeout=None):
        try:
            return await self.adapter._exec(
                tuple(map(str, command)), timeout=timeout, cwd=self.state.manifest.root
            )
        except TimeoutError as error:
            raise ExecTimeoutError(command=command, timeout_s=timeout, cause=error) from error

    async def start(self):
        await self._validate_manifest_application()
        await self.mkdir(self.state.manifest.root, parents=True)
        await BaseSandboxSession.start(self)

    async def shutdown(self):
        result = await self.adapter.terminate(None, None)
        if result.status != "confirmed-deleted":
            raise BackendControlError("Blaxel shutdown was not confirmed")

    def supports_pty(self):
        # The SDK PTY starts a root login shell without a user/exec contract.
        return False

    async def pty_exec_start(self, *command, **kwargs):
        raise BackendControlError("Blaxel native PTY cannot select the owned workload identity")

    async def mkdir(self, path, *, parents=False, user=None):
        path = await self._validate_path_access(path, for_write=True)
        result = await self.exec(
            "mkdir", *(("-p",) if parents else ()), "--", path, shell=False, user=user
        )
        if not result.ok():
            raise WorkspaceArchiveWriteError(path=path)

    async def read(self, path, *, user=None):
        path = await self._validate_path_access(path)
        data = await self.adapter._read_file(
            path, user=self._user(user), timeout=self.state.timeouts.file_download_s
        )
        return io.BytesIO(data)

    async def write(self, path, data, *, user=None):
        path = await self._validate_path_access(path, for_write=True)
        payload = data.read()
        if not isinstance(payload, bytes):
            raise TypeError("Blaxel controlled writes require bytes")
        await self.adapter._write_file(
            path, payload, user=self._user(user), timeout=self.state.timeouts.file_upload_s
        )

    async def hydrate_workspace(self, data):
        await run_sync_owned(_validate_archive, data)
        await self.mkdir(self.state.manifest.root, parents=True)
        temporary = self.adapter.temporary_path()
        try:
            await self._sandbox.fs.write_binary(temporary, data.read())
            result = await self._exec_internal(
                "tar",
                "-C",
                self.state.manifest.root,
                "-xf",
                temporary,
                timeout=self.state.timeouts.workspace_tar_s,
            )
            if not result.ok():
                raise WorkspaceArchiveWriteError(path=self.state.manifest.root)
        finally:
            await self.adapter._remove_temporary(temporary)

    async def persist_workspace(self):
        temporary = self.adapter.temporary_path()
        try:
            result = await self._exec_internal(
                "tar",
                *(arg for fragment in self._tar_exclude_args() for arg in shlex.split(fragment)),
                "-C",
                self.state.manifest.root,
                "-cf",
                temporary,
                ".",
                timeout=self.state.timeouts.workspace_tar_s,
            )
            if not result.ok():
                raise WorkspaceArchiveReadError(path=self.state.manifest.root)
            stream = io.BytesIO(await self._sandbox.fs.read_binary(temporary))
            await run_sync_owned(_validate_archive, stream)
            return stream
        finally:
            await self.adapter._remove_temporary(temporary)


class _ControlledBlaxelClient(BlaxelSandboxClient):
    def __init__(self, original, adapter, options):
        super().__init__(
            token=original._token,
            instrumentation=original._instrumentation,
            dependencies=original._dependencies,
        )
        self.adapter, self.options = adapter, options

    def deserialize_session_state(self, payload):
        return _ControlledState.model_validate(payload)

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
            await adapter.prepare_process_domain()
            if adapter.forced_proxy:
                await adapter._install_proxy_ca()
            state = _ControlledState(
                session_id=uuid.uuid4(),
                manifest=manifest,
                snapshot=snapshot,
                sandbox_name=native.metadata.name,
                image=options.image,
                memory=options.memory,
                region=options.region,
                labels={_OWNER_LABEL: adapter.owner},
                pause_on_exit=False,
                timeouts=BlaxelTimeouts.model_validate(options.timeouts or {}),
                sandbox_url=native.config.force_url,
                koder_owner=adapter.owner,
                koder_created_at=native.metadata.created_at,
            )
            inner = _ControlledSession(adapter=adapter, state=state, sandbox=native)
            session = self._wrap_session(inner, instrumentation=self._instrumentation)
            await adapter.verify_session(session)
            adapter.start_lease()
            return session
        except BaseException:
            await adapter.terminate(self, None)
            raise

    async def resume(self, state):
        state.assert_path_grants_rebound()
        context = self.adapter.recovery_context
        if (
            not isinstance(state, _ControlledState)
            or not context
            or state.koder_owner != context.get("owner")
            or state.koder_created_at != context.get("created_at")
            or state.sandbox_name != context.get("sandbox_name")
            or state.image != self.options.image
            or state.region != self.options.region
            or not await state.snapshot.restorable(dependencies=self._dependencies)
        ):
            raise BackendControlError("Blaxel recovery requires its owned workspace tar receipt")
        result = await self.adapter.terminate_by_owner(
            state.koder_owner, creation_settled=True, expected_context=context
        )
        if result.status != "confirmed-deleted":
            raise BackendControlError("Blaxel recovery could not confirm old resource deletion")
        return await self.create(
            manifest=state.manifest, options=self.options, snapshot=state.snapshot
        )

    async def delete(self, session):
        result = await self.adapter.terminate(self, session)
        if result.status != "confirmed-deleted":
            raise BackendControlError("Blaxel deletion was not confirmed")
        return session


class BlaxelBackendControl:
    @property
    def client_environment(self):
        if not self.forced_proxy:
            return {}
        return forced_proxy_trust_environment(self.proxy_ca_path, curl_home=self.proxy_curl_home)

    execution_identity = BackendExecutionIdentity(WORKLOAD_USER, "root")

    def __init__(self, plan):
        self.plan, self.owner = plan, uuid.uuid4().hex
        self.control = self.sandbox = self.client = self.original = None
        self.options = self._context = self.recovery_context = None
        self.allocation_started = False
        self.workload_environment = {}
        self._headers = {}
        self._native_window = 60
        self._expires_at = None
        self._applied_network = None
        self._lease_task = self._revoke_task = self._remove_revoker = None
        self._lease_wake = asyncio.Event()
        self._update_lock = asyncio.Lock()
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
            raise BackendControlError("Blaxel relays only to a host loopback proxy")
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
        self.launcher_path = _CONTROL_ROOT + "/launch.py"

    @staticmethod
    def name_for(owner):
        return "koder-" + hashlib.sha256(owner.encode()).hexdigest()[:32]

    def check_required_capabilities(self, *, workspace_stdio=False):
        resource_memory(self.plan.config.limits.resources)
        for phase in ("setup", "run"):
            native_network_policy(self.plan, getattr(self.plan.config.network, phase), phase=phase)

    async def prepare_stdio(self, workspace, *, cwd, user=None, env=None):
        from .blaxel_stdio import BlaxelStdioProcess

        if getattr(user, "name", user) not in {None, WORKLOAD_USER}:
            raise BackendControlError("Blaxel stdio requires the owned workload user")
        admission = self.control.capture()
        session = await workspace.start()
        await self.verify_session(session)
        path = await session._inner._validate_path_access(Path(cwd))
        self.control.recheck(admission)
        return BlaxelStdioProcess(self, session, cwd=str(path), env=dict(env or {}))

    async def prepare_relay_channel(self, workspace):
        """Launch the guest proxy relay as dedicated koder-relay outside workload cgroups."""
        from .blaxel_stdio import BlaxelStdioProcess

        admission = self.control.capture()
        session = await workspace.start()
        await self.verify_session(session)
        self.control.recheck(admission)
        return BlaxelStdioProcess(
            self,
            session,
            cwd="/",
            env={},
            user="koder-relay",
            launcher_path=getattr(self, "relay_launcher_path", _CONTROL_ROOT + "/launch-relay.py"),
        )

    def configure(self, client, options, manifest):
        self.check_required_capabilities()
        if any(
            type(entry) not in {Dir, File, LocalDir, LocalFile}
            for _, entry in manifest.iter_entries()
        ):
            raise BackendControlError(
                "Blaxel active manifest entries require controlled materialization"
            )
        root = PurePosixPath(manifest.root)
        if ".." in root.parts or not (
            root == PurePosixPath("/workspace")
            or root.is_relative_to(f"/home/{WORKLOAD_USER}/workspaces")
            and len(root.parts) > 4
        ):
            raise BackendControlError(
                "Blaxel requires /workspace or an owned home/workspaces subdirectory"
            )
        if options.ports or options.pause_on_exit or options.name or options.labels or options.ttl:
            raise BackendControlError(
                "Blaxel ports, name, labels, TTL and pause must be owned by the control"
            )
        memory = resource_memory(self.plan.config.limits.resources)
        if memory is not None and options.memory not in (None, memory):
            raise BackendControlError("Blaxel memory options conflict with the execution plan")
        if options.memory is not None and (type(options.memory) is not int or options.memory <= 0):
            raise BackendControlError("Blaxel memory must be a positive number of megabytes")
        self.options = replace(
            options,
            image=options.image or "blaxel/base-image:latest",
            memory=memory
            if memory is not None
            else options.memory
            if options.memory is not None
            else 4096,
            region=options.region or "us-pdx-1",
        )
        self.original = client
        return _ControlledBlaxelClient(client, self, self.options), self.options

    def bind_control(self, control):
        self.control, self.owner = control, control.identity.generation
        self._remove_revoker = control.add_revoker(self._revoke)

    async def allocation_context(self):
        if self._context is None:
            import httpx
            from blaxel.core.client.client import Client
            from blaxel.core.common.settings import settings

            self._headers = dict(settings.headers)
            if self.original is not None and self.original._token:
                self._headers["X-Blaxel-Authorization"] = "Bearer " + self.original._token
            workspace = self._headers.get("X-Blaxel-Workspace")
            if not workspace:
                raise BackendControlError("Blaxel requires an explicit authenticated workspace")
            self._context = {
                "base_url": settings.base_url,
                "run_url": settings.run_url,
                "workspace": workspace,
                "credential_fingerprint": hashlib.sha256(
                    self._headers["X-Blaxel-Authorization"].encode()
                ).hexdigest(),
            }
            # Bind auth once to this owner, without mutating the provider's shared client.
            self.client = Client(
                base_url=settings.base_url,
                headers=self._headers,
                timeout=httpx.Timeout(30, connect=10),
                raise_on_unexpected_status=False,
            )
        return {**self._context, "owner": self.owner, "sandbox_name": self.name_for(self.owner)}

    def allocation_context_hint(self):
        return (
            {}
            if self._context is None
            else {**self._context, "owner": self.owner, "sandbox_name": self.name_for(self.owner)}
        )

    def allocation_identity(self):
        return (
            {}
            if self.sandbox is None
            else {
                "sandbox_name": self.sandbox.metadata.name,
                "created_at": self.sandbox.metadata.created_at,
            }
        )

    async def _api(self, operation, *, name=None, body=None):
        from blaxel.core.client.api.compute import (
            create_sandbox,
            delete_sandbox,
            get_sandbox,
            update_sandbox,
        )
        from blaxel.core.client.models import Sandbox

        call = {
            "create": create_sandbox,
            "get": get_sandbox,
            "update": update_sandbox,
            "delete": delete_sandbox,
        }[operation]
        args = {"client": self.client}
        if name is not None:
            args["sandbox_name"] = name
        if body is not None:
            args["body"] = body
        if operation == "create":
            args["create_if_not_exist"] = False
        response = await call.asyncio_detailed(**args)
        if operation == "get" and response.status_code == 404:
            return None
        if response.status_code != 200 or not isinstance(response.parsed, Sandbox):
            raise BackendControlError(f"Blaxel {operation} failed (HTTP {response.status_code})")
        return response.parsed

    def lease_seconds(self):
        remaining = self._native_window
        if self.control is not None:
            lease = self.control.remaining_lease_seconds()
            if lease is not None:
                remaining = min(remaining, lease)
        seconds = math.floor(remaining)
        if seconds < 1:
            raise BackendControlError("Blaxel workspace deadline expired")
        return seconds

    def network_policy(self):
        phase = self.control.phase if self.control is not None else Phase.STARTING
        stage = (
            self.plan.config.network.setup if phase == Phase.SETUP else self.plan.config.network.run
        )
        if phase not in {Phase.SETUP, Phase.RUN}:
            stage = replace(stage, mode="disabled")
        return native_network_policy(
            self.plan, stage, phase="setup" if phase == Phase.SETUP else "run"
        )

    async def allocate(self):
        from blaxel.core.client.models import Sandbox
        from blaxel.core.sandbox import SandboxInstance

        await self.allocation_context()
        if self.allocation_started:
            raise BackendControlError("Blaxel allocation cannot be automatically replayed")
        self._expires_at = math.floor(time.time() + self.lease_seconds())
        self._applied_network = self.network_policy()
        body = Sandbox.from_dict(
            {
                "metadata": {
                    "name": self.name_for(self.owner),
                    "labels": {_OWNER_LABEL: self.owner},
                },
                "spec": {
                    "enabled": True,
                    "region": self.options.region,
                    "network": self._applied_network,
                    "runtime": {
                        "image": self.options.image,
                        "memory": self.options.memory,
                        "expires": datetime.fromtimestamp(self._expires_at, UTC).isoformat(),
                        "ports": [],
                        "envs": [
                            {"name": key, "value": value} for key, value in _CONTROL_ENV.items()
                        ],
                        "terminationGracePeriodSeconds": 0,
                    },
                    "volumes": [],
                    "lifecycle": {"expirationPolicies": []},
                },
            }
        )
        self.allocation_started = True

        async def create():
            async with asyncio.timeout(min(30, self.lease_seconds())):
                record = await self._api("create", body=body)
            self._check_owner(record, self.owner)
            # The explicit provider URL and headers also freeze data-plane routing.
            url = f"{self._context['run_url']}/{self._context['workspace']}/sandboxes/{record.metadata.name}"
            self.sandbox = SandboxInstance(record, force_url=url, headers=self._headers)
            return self.sandbox

        return await await_owned_task(asyncio.create_task(create(), name="blaxel-owned-create"))

    def _check_owner(self, record, owner, expected_created_at=None):
        if record is None:
            raise BackendControlError("Blaxel owned sandbox is absent")
        metadata = record.metadata.to_dict()
        if (
            metadata.get("name") != self.name_for(owner)
            or metadata.get("workspace") != self._context["workspace"]
            or metadata.get("labels", {}).get(_OWNER_LABEL) != owner
            or not isinstance(metadata.get("createdAt"), str)
            or not metadata["createdAt"]
            or expected_created_at is not None
            and metadata["createdAt"] != expected_created_at
        ):
            raise BackendControlError("Blaxel resource owner or creation identity changed")

    async def _verify_native(self, *, expected_network=None):
        record = await self._api("get", name=self.name_for(self.owner))
        self._check_owner(record, self.owner, self.sandbox.metadata.created_at)
        spec = record.spec.to_dict()
        runtime = spec.get("runtime", {})
        if (
            str(record.status) not in {"DEPLOYED", "STANDBY"}
            or spec.get("enabled") is not True
            or spec.get("region") != self.options.region
            or spec.get("volumes")
            or spec.get("lifecycle", {}).get("expirationPolicies")
            or runtime.get("image") != self.options.image
            or runtime.get("memory") != self.options.memory
            or runtime.get("ports")
            or runtime.get("terminationGracePeriodSeconds", 0) != 0
        ):
            raise BackendControlError("Blaxel native resource/lifecycle configuration changed")
        actual = spec.get("network")
        if actual != (expected_network if expected_network is not None else self.network_policy()):
            raise BackendControlError("Blaxel native firewall/domain policy was not confirmed")
        expires = runtime.get("expires")
        if not isinstance(expires, str):
            raise BackendControlError("Blaxel native expiry is missing")
        end = datetime.fromisoformat(expires.replace("Z", "+00:00")).timestamp()
        if end != self._expires_at or end <= time.time():
            raise BackendControlError("Blaxel native expiry differs from its owned lease")
        return record

    async def verify_session(self, session):
        if (
            session.state.sandbox_name != self.name_for(self.owner)
            or session.state.koder_owner != self.owner
            or session.state.koder_created_at != self.sandbox.metadata.created_at
        ):
            raise BackendControlError("Blaxel session belongs to another allocation")
        await self._verify_native()
        return (
            PolicyEnforcement(
                "compute network",
                "backend",
                "Blaxel native proxy firewall and domain policy",
                requested=self.plan.network_path,
                effective=self.plan.network_path,
                executor="blaxel",
                evidence=("native configuration readback; provider feature is public preview",),
            ),
            PolicyEnforcement(
                "compute resources",
                "backend",
                "Blaxel memory sizing with coupled CPU allocation",
                effective={"memory_mb": self.options.memory, "cpu": self.options.memory / 2048},
                executor="blaxel",
            ),
            PolicyEnforcement(
                "native expiry",
                "backend",
                "Blaxel absolute provider expiry with bounded renewal",
                effective=self._expires_at,
                executor="blaxel",
            ),
        )

    async def verify(self, workspace):
        return await self.verify_session(await workspace.start())

    async def _update_native(self, *, network=None):
        record = await self._verify_native(expected_network=self._applied_network)
        data = record.to_dict()
        network = self.network_policy() if network is None else network
        expires = math.floor(time.time() + self.lease_seconds())
        data["spec"]["network"] = network
        data["spec"]["runtime"]["expires"] = datetime.fromtimestamp(expires, UTC).isoformat()
        await self._api("update", name=self.name_for(self.owner), body=data)
        self._expires_at, self._applied_network = expires, network
        await self._verify_native(expected_network=network)

    async def control_updated(self, record):
        if self.sandbox is None or self._stopping:
            return
        if self._revoke_task is not None and self._revoke_task is not asyncio.current_task():
            await asyncio.shield(self._revoke_task)
            self._revoke_task = None
        async with self._update_lock:
            await self._update_native()
        self._lease_wake.set()

    def _revoke(self):
        if (
            self.sandbox is not None
            and not self._stopping
            and (self._revoke_task is None or self._revoke_task.done())
        ):
            self._revoke_task = asyncio.create_task(self._close_access(), name="blaxel-revoke")
            self._revoke_task.add_done_callback(
                lambda task: None if task.cancelled() else task.exception()
            )

    async def _close_access(self):
        try:
            async with self._update_lock:
                closed = native_network_policy(
                    self.plan, replace(self.plan.config.network.run, mode="disabled")
                )
                await self._update_native(network=closed)
                await self.seal(None)
        except BaseException:
            await self.terminate(None, None)
            raise

    def start_lease(self):
        if self.control is not None and self._lease_task is None:
            self._lease_task = asyncio.create_task(self._renew_lease(), name="blaxel-native-lease")

    async def _renew_lease(self):
        try:
            while not self._stopping:
                self._lease_wake.clear()
                try:
                    await asyncio.wait_for(
                        self._lease_wake.wait(), timeout=max(0.2, self.lease_seconds() / 3)
                    )
                except TimeoutError:
                    pass
                if not self._stopping:
                    async with self._update_lock:
                        await self._update_native(network=self._applied_network)
        except asyncio.CancelledError:
            raise
        except Exception:
            if not self._stopping:
                await self.control.emergency_stop("native_lease_unconfirmed")

    def user_argv(self, argv, user):
        return (
            ["/usr/bin/python3", "-I", self.launcher_path, *argv]
            if user == WORKLOAD_USER
            else list(argv)
        )

    async def _exec(self, argv, *, timeout=None, cwd="/"):
        deadline = timeout or self.plan.config.limits.max_command_timeout_seconds
        name = "koder-command-" + uuid.uuid4().hex
        await self._verify_native(expected_network=self._applied_network)
        try:
            async with asyncio.timeout(deadline):
                result = await self.sandbox.process.exec(
                    {
                        "name": name,
                        "command": shlex.join(argv),
                        "env": dict(_CONTROL_ENV),
                        "working_dir": cwd,
                        "wait_for_completion": True,
                        "timeout": max(1, math.ceil(deadline)),
                        "restart_on_failure": False,
                    }
                )
        except BaseException:
            # A cancelled POST may have started a process without returning its PID.
            await await_owned_task(asyncio.create_task(self.terminate(None, None)))
            raise
        if (
            str(result.status) not in {"completed", "failed", "killed"}
            or type(result.exit_code) is not int
        ):
            await await_owned_task(asyncio.create_task(self.terminate(None, None)))
            raise BackendControlError("Blaxel command returned without a confirmed process exit")
        return ExecResult(
            stdout=(result.stdout or "").encode(),
            stderr=(result.stderr or "").encode(),
            exit_code=result.exit_code,
        )

    async def _root_command(self, code):
        result = await self._exec(("/usr/bin/python3", "-I", "-c", code), timeout=10)
        if not result.ok():
            raise BackendControlError("Blaxel controlled guest operation failed")
        return result

    @property
    def cgroup_path(self):
        return process_domain_path(self.owner)

    async def prepare_process_domain(self):
        await run_process_domain(
            self._root_command, action="create", path=self.cgroup_path, provider="Blaxel"
        )
        launcher = (
            "import ctypes,os,pwd,sys\n"
            f"u=pwd.getpwnam({WORKLOAD_USER!r})\n"
            "assert os.geteuid()==0 and u.pw_uid!=0\n"
            + join_source(self.cgroup_path)
            + "assert ctypes.CDLL(None,use_errno=True).prctl(38,1,0,0,0)==0\n"
            "os.setgroups([]);os.setgid(u.pw_gid);os.setuid(u.pw_uid)\n"
            "proxy={k:v for k,v in os.environ.items() if k.upper() in "
            f"{tuple(sorted(FORCED_PROXY_ENVIRONMENT))!r}}}\n"
            f"os.environ.clear();os.environ.update({_CONTROL_ENV!r});os.environ.update(proxy)\n"
            f"os.environ.update({self.workload_environment!r});os.environ['HOME']=u.pw_dir\n"
            "os.execvp(sys.argv[1],sys.argv[1:])\n"
        )
        relay_launcher = (
            "import ctypes,os,pwd,sys\n"
            "u=pwd.getpwnam('koder-relay')\n"
            "assert os.geteuid()==0 and u.pw_uid!=0\n"
            "assert ctypes.CDLL(None,use_errno=True).prctl(38,1,0,0,0)==0\n"
            "os.setgroups([]);os.setgid(u.pw_gid);os.setuid(u.pw_uid)\n"
            f"os.environ.clear();os.environ.update({_CONTROL_ENV!r});os.environ['HOME']='/nonexistent'\n"
            "os.execvp(sys.argv[1],sys.argv[1:])\n"
        )
        self.relay_launcher_path = _CONTROL_ROOT + "/launch-relay.py"
        await self._root_command(
            "import os,pwd,subprocess\nfrom pathlib import Path\n"
            "assert os.geteuid()==0\n"
            f"try: pwd.getpwnam({WORKLOAD_USER!r})\n"
            f"except KeyError: subprocess.run(['useradd','--create-home','--shell','/bin/sh',{WORKLOAD_USER!r}],check=True)\n"
            "try: pwd.getpwnam('koder-relay')\n"
            "except KeyError: subprocess.run(['useradd','--system','--shell','/sbin/nologin','--home-dir','/nonexistent','koder-relay'],check=True)\n"
            f"assert pwd.getpwnam({WORKLOAD_USER!r}).pw_uid!=0 and pwd.getpwnam('koder-relay').pw_uid!=0\n"
            f"p=Path({self.launcher_path!r});p.parent.mkdir(mode=0o700,exist_ok=True);p.write_text({launcher!r});p.chmod(0o700)\n"
            f"r=Path({self.relay_launcher_path!r});r.write_text({relay_launcher!r});r.chmod(0o700)\n"
        )
        probe = await self._exec(
            self.user_argv(
                [
                    "/usr/bin/python3",
                    "-I",
                    "-c",
                    "import os;assert os.geteuid()!=0",
                ],
                WORKLOAD_USER,
            ),
            timeout=10,
        )
        if not probe.ok():
            raise BackendControlError("Blaxel image cannot enforce workload identity")

    async def seal(self, workspace):
        if self.sandbox is None:
            return
        await run_process_domain(
            self._root_command, action="seal", path=self.cgroup_path, provider="Blaxel"
        )

    @staticmethod
    def temporary_path():
        return _CONTROL_ROOT + "/transfer-" + uuid.uuid4().hex

    async def _remove_temporary(self, path):
        await self._root_command(f"from pathlib import Path;Path({path!r}).unlink(missing_ok=True)")

    async def _read_file(self, path, *, user, timeout, max_bytes=None):
        temporary = self.temporary_path()
        code = (
            "import sys;f=open(sys.argv[1],'rb');sys.stdout.buffer.write(f.read("
            + (str(max_bytes) if max_bytes is not None else "")
            + "))"
        )
        argv = self.user_argv(["/usr/bin/python3", "-I", "-c", code, str(path)], user)
        try:
            async with asyncio.timeout(timeout):
                await self._root_command(
                    f"import subprocess;f=open({temporary!r},'xb');subprocess.run({argv!r},stdout=f,check=True)"
                )
                return bytes(await self.sandbox.fs.read_binary(temporary))
        finally:
            await self._remove_temporary(temporary)

    async def _write_file(self, path, payload, *, user, timeout):
        temporary = self.temporary_path()
        argv = self.user_argv(
            [
                "/usr/bin/python3",
                "-I",
                "-c",
                "import shutil,sys;f=open(sys.argv[1],'wb');shutil.copyfileobj(sys.stdin.buffer,f)",
                str(path),
            ],
            user,
        )
        try:
            async with asyncio.timeout(timeout):
                await self.sandbox.fs.write_binary(temporary, payload)
                await self._root_command(
                    f"import subprocess;f=open({temporary!r},'rb');subprocess.run({argv!r},stdin=f,check=True)"
                )
        finally:
            await self._remove_temporary(temporary)

    async def read_bounded(self, workspace, path, *, user, max_bytes, timeout):
        validate_bounded_read_limits(max_bytes, timeout)
        async with asyncio.timeout(timeout):
            session = await workspace.start()
            await self.verify_session(session)
            target = await session._inner._validate_path_access(path)
            return await self._read_file(
                target, user=session._inner._user(user), max_bytes=max_bytes, timeout=timeout
            )

    async def preparation_environment(self, workspace):
        record = await self._verify_native()
        result = await self._root_command(
            "import hashlib,json,platform;from pathlib import Path;"
            "print(json.dumps({'architecture':platform.machine(),'kernel':platform.release(),"
            "'os_release_sha256':hashlib.sha256(Path('/etc/os-release').read_bytes()).hexdigest()}))"
        )
        environment = json.loads(result.stdout)
        if not isinstance(environment, dict) or any(
            not isinstance(environment.get(key), str) or not environment[key]
            for key in ("architecture", "kernel", "os_release_sha256")
        ):
            raise BackendControlError("Blaxel preparation environment was not confirmed")
        return {
            **environment,
            "image": record.spec.runtime.image,
            "provider": "blaxel",
            "workload_user": WORKLOAD_USER,
        }

    async def command_running(self, workspace, process_id):
        await self.verify_session(await workspace.start())
        process = await self.sandbox.process.get(str(process_id), retry=False)
        return str(process.status) == "running"

    async def apply_limits(self, new_plan):
        if new_plan.config.limits.resources != self.plan.config.limits.resources:
            raise BackendControlError("Blaxel resource changes require a new allocation")
        for phase in ("setup", "run"):
            native_network_policy(new_plan, getattr(new_plan.config.network, phase), phase=phase)
        self.plan = new_plan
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
            raise BackendControlError("Blaxel recovery allocation belongs to another workspace")
        self.recovery_context = {**allocation["backend_context"], **allocation["resource_ids"]}

    async def terminate(self, client, session):
        self._stopping = True
        self._lease_wake.set()
        if not self.allocation_started and self.sandbox is None:
            return StopResult("confirmed-deleted", "Blaxel-not-allocated")
        context = {**(await self.allocation_context()), **self.allocation_identity()}
        return await self.terminate_by_owner(
            self.owner, creation_settled=self.sandbox is not None, expected_context=context
        )

    async def terminate_by_owner(self, owner, *, creation_settled=False, expected_context=None):
        try:
            context = await self.allocation_context()
            if not expected_context or any(
                expected_context.get(key) != context[key]
                for key in ("base_url", "run_url", "workspace", "credential_fingerprint")
            ):
                return StopResult("unconfirmed", "Blaxel-account-context-mismatch")
            name = self.name_for(owner)
            if (
                expected_context.get("owner") != owner
                or expected_context.get("sandbox_name") != name
            ):
                return StopResult("unconfirmed", "Blaxel-owner-context-mismatch")
            record = await self._api("get", name=name)
            if record is None:
                return StopResult(
                    "confirmed-deleted" if creation_settled else "unconfirmed",
                    "Blaxel-owned-resource-absent"
                    if creation_settled
                    else "Blaxel-create-unsettled",
                )
            self._check_owner(record, owner, expected_context.get("created_at"))
            created_at = record.metadata.created_at
            if str(record.status) != "TERMINATED":
                await self._api("delete", name=name)
            deadline = time.monotonic() + 5
            while True:
                record = await self._api("get", name=name)
                if record is None:
                    return StopResult("confirmed-deleted", "Blaxel-owned-resource-deleted")
                self._check_owner(record, owner, created_at)
                if str(record.status) == "TERMINATED":
                    return StopResult("confirmed-deleted", "Blaxel-owned-resource-terminated")
                if time.monotonic() >= deadline:
                    return StopResult("unconfirmed", "Blaxel-owned-resource-still-present")
                await asyncio.sleep(0.1)
        except Exception:
            return StopResult("unconfirmed", "Blaxel-allocation-or-delete-unconfirmed")

    async def closed_result(self, workspace):
        return await self.terminate(None, None)

    async def aclose(self):
        self._stopping = True
        self._lease_wake.set()
        if self._lease_task is not None and self._lease_task is not asyncio.current_task():
            self._lease_task.cancel()
            await asyncio.gather(self._lease_task, return_exceptions=True)
        if self._remove_revoker is not None:
            self._remove_revoker()
            self._remove_revoker = None
        if self._revoke_task is not None and self._revoke_task is not asyncio.current_task():
            await asyncio.gather(self._revoke_task, return_exceptions=True)
        if self.sandbox is not None:
            for component in (self.sandbox.process, self.sandbox.fs):
                if component._client is not None:
                    await component._client.aclose()
        if self.client is not None:
            await self.client.__aexit__(None, None, None)

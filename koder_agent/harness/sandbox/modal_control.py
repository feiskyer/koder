"""Modal native network policy, bounded lifetime and owned process-domain control."""

from __future__ import annotations

import asyncio
import hashlib
import io
import ipaddress
import json
import math
import tarfile
import time
import uuid
from dataclasses import replace
from pathlib import Path, PurePosixPath

import modal
from agents.extensions.sandbox.modal.sandbox import (
    _DEFAULT_IMAGE_TAG,
    ModalSandboxClient,
    ModalSandboxSession,
    ModalSandboxSessionState,
    _write_process_stdin,
)
from agents.sandbox.errors import (
    ExecTimeoutError,
    WorkspaceArchiveReadError,
    WorkspaceArchiveWriteError,
)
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
from .control import ExecutionPlan, Phase, StopResult
from .enforcement import PolicyEnforcement, sandbox_policy_digest
from .process_domain import join_source, process_domain_path, run_process_domain

WORKLOAD_USER = "koder-workload"
_OWNER_TAG = "koder_workspace_generation"
_MAX_TTL = 86400
_CONTROL_ENV = {
    "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
    "HOME": "/root",
    "LANG": "C.UTF-8",
    "PYTHONNOUSERSITE": "1",
}


def native_network_policy(plan, stage, *, phase="run"):
    # A relayed forced proxy needs no native egress at all.
    if plan.network_path in {"HostToolsOnly", "ForcedProxy"} or stage.mode == "disabled":
        return {"outbound_cidr_allowlist": [], "outbound_domain_allowlist": []}
    stage = intersect_native_hosts(plan, phase)
    if stage.mode == "disabled":
        return {"outbound_cidr_allowlist": [], "outbound_domain_allowlist": []}
    if stage.rules or stage.denied_hosts:
        raise BackendControlError(
            "Modal native networking cannot enforce HTTP rules or deny-host precedence"
        )
    if stage.mode == "enabled":
        return {"outbound_cidr_allowlist": None, "outbound_domain_allowlist": None}
    if not stage.allowed_hosts:
        return {"outbound_cidr_allowlist": [], "outbound_domain_allowlist": []}
    cidrs, domains = [], []
    for host in stage.allowed_hosts:
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            domains.append(host)
        else:
            cidrs.append(f"{address}/{address.max_prefixlen}")
    return {"outbound_cidr_allowlist": cidrs, "outbound_domain_allowlist": domains}


def prepare_modal_plan(policy, config, prepared_plan=None):
    if policy.raw.get("runAs") not in (None, WORKLOAD_USER):
        raise BackendControlError("Modal version 1 requires the owned koder-workload identity")
    if policy.raw.get("exposedPorts") or config.network.gateway_rules:
        raise BackendControlError(
            "Modal controlled workspaces do not expose ports or gateway routes"
        )
    if config.network.transport == "proxy" and config.network.proxy_route is not None:
        raise BackendControlError(
            "Modal has no direct route to Koder ForcedProxy; omit proxyRoute to use the stdio relay"
        )
    from .backend_control import relay_requested

    relay = relay_requested(policy, config)
    if not relay and any(binding.kind == "sandbox_env" for binding in config.credentials):
        raise BackendControlError("Modal native networking cannot inject phase credentials")
    if not relay and any(
        step.kind == "command" and step.network == "proxy"
        for step in (
            *config.bootstrap,
            *(step for package in config.capabilities for step in package.setup),
        )
    ):
        raise BackendControlError("Modal cannot run a command requiring Koder ForcedProxy")
    ttl = config.limits.workspace_ttl_seconds
    if ttl is None or not 1 <= ttl <= _MAX_TTL:
        raise BackendControlError(
            "Modal requires finite workspaceTtlSeconds between 1 and 86400; native lifetime cannot renew"
        )
    if config.limits.resources.pids is not None:
        raise BackendControlError("Modal has no native configurable PID limit")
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
    if path not in {"HostToolsOnly", "NativeRestricted", "ForcedProxy"} or (
        path == "ForcedProxy" and not relay
    ):
        raise BackendControlError("Modal cannot implement the constrained network path")
    plan = (
        replace(prepared_plan, config=config, network_path=path)
        if prepared_plan
        else ExecutionPlan("modal", sandbox_policy_digest(policy), config, path)
    )
    for phase in ("setup", "run"):
        native_network_policy(plan, getattr(config.network, phase), phase=phase)
    adapter = ModalBackendControl(plan)
    adapter.check_required_capabilities()
    return plan, adapter


def _validate_archive(stream):
    stream.seek(0)
    with tarfile.open(fileobj=stream, mode="r:*") as archive:
        validate_tarfile(archive, allow_external_symlink_targets=False)
        if any(member.mode & 0o6000 for member in archive.getmembers()):
            raise BackendControlError("Modal workspace archive contains setuid/setgid entries")
    stream.seek(0)


class _ControlledState(ModalSandboxSessionState):
    koder_owner: str


class _ControlledSession(ModalSandboxSession):
    def __init__(self, *, adapter, state, sandbox):
        super().__init__(state=state, sandbox=sandbox)
        self.adapter = adapter

    def should_provision_manifest_accounts_on_resume(self):
        if self.state.manifest.groups or any(
            user.name != WORKLOAD_USER for user in self.state.manifest.users
        ):
            raise BackendControlError(
                "Modal controlled manifests require the owned workload account"
            )
        return False  # The controlled create path already provisioned this account.

    @staticmethod
    def _user(user):
        value = getattr(user, "name", user) or "root"
        if value not in {"root", "0", WORKLOAD_USER}:
            raise BackendControlError("Modal operation selected an unowned execution identity")
        return "root" if value == "0" else value

    def _prepare_exec_command(self, *command, shell, user):
        argv = super()._prepare_exec_command(*command, shell=shell, user=None)
        if self._user(user) == WORKLOAD_USER:
            return ["/usr/bin/python3", "-I", self.adapter.launcher_path, *argv]
        return argv

    async def _ensure_sandbox(self):
        if self._sandbox is None or self._sandbox is not self.adapter.sandbox:
            raise BackendControlError("Modal compute requires an explicit controlled allocation")
        return False

    async def _shutdown_backend(self):
        result = await self.adapter.terminate(None, None)
        if result.status != "confirmed-deleted":
            raise BackendControlError("Modal shutdown was not confirmed")
        self._sandbox = None
        self._running = False

    async def _exec_internal(self, *command, timeout=None):
        await self._ensure_sandbox()
        try:
            return await self.adapter._exec(tuple(map(str, command)), timeout=timeout)
        except TimeoutError as error:
            raise ExecTimeoutError(command=command, timeout_s=timeout, cause=error) from error

    async def read(self, path, *, user=None):
        path = await self._validate_path_access(path)
        result = await self.exec("cat", "--", path, user=user, shell=False)
        if not result.ok():
            raise WorkspaceArchiveReadError(path=path)
        return io.BytesIO(result.stdout)

    async def write(self, path, data, *, user=None):
        path = await self._validate_path_access(path, for_write=True)
        await self.mkdir(path.parent, parents=True, user=user)
        payload = data.read()
        if not isinstance(payload, bytes):
            raise TypeError("Modal controlled writes require bytes")
        argv = self._prepare_exec_command(
            "sh", "-c", 'cat > "$1"', "koder-write", path, shell=False, user=user
        )
        result = await self.adapter._exec(argv, timeout=30, stdin=payload)
        if not result.ok():
            raise WorkspaceArchiveWriteError(path=path)


class _ControlledModalClient(ModalSandboxClient):
    def __init__(self, original, adapter, options):
        super().__init__(
            instrumentation=original._instrumentation, dependencies=original._dependencies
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
            **(await manifest.environment.resolve()),
        }
        sandbox = await adapter.allocate()
        try:
            await adapter.prepare_process_domain()
            if adapter.forced_proxy:
                await adapter._install_proxy_ca()
            state = _ControlledState(
                session_id=uuid.uuid4(),
                manifest=manifest,
                snapshot=snapshot,
                app_name=options.app_name,
                image_id=adapter.image_id,
                image_tag=adapter.image_tag,
                sandbox_id=sandbox.object_id,
                koder_owner=adapter.owner,
                timeout=adapter.native_timeout,
                use_sleep_cmd=False,
                workspace_persistence="tar",
                cpu=options.cpu,
                memory=options.memory,
            )
            inner = _ControlledSession(adapter=adapter, state=state, sandbox=sandbox)
            session = self._wrap_session(inner, instrumentation=self._instrumentation)
            await adapter.verify_session(session)
            return session
        except BaseException:
            await adapter.terminate(self, None)
            raise

    async def resume(self, state):
        state.assert_path_grants_rebound()
        if (
            not isinstance(state, _ControlledState)
            or state.koder_owner == self.adapter.owner
            or state.workspace_persistence != "tar"
            or not await state.snapshot.restorable(dependencies=self._dependencies)
        ):
            raise BackendControlError("Modal recovery requires another generation's workspace tar")
        if state.image_id != self.adapter.image_id or state.app_name != self.options.app_name:
            raise BackendControlError("Modal recovery changed its app or immutable image")
        result = await self.adapter.terminate_by_owner(
            state.koder_owner, creation_settled=True, expected_context=self.adapter.recovery_context
        )
        if result.status != "confirmed-deleted":
            raise BackendControlError("Modal recovery could not confirm old compute termination")
        return await self.create(
            manifest=state.manifest, options=self.options, snapshot=state.snapshot
        )

    async def delete(self, session):
        result = await self.adapter.terminate(self, session)
        if result.status != "confirmed-deleted":
            raise BackendControlError("Modal deletion was not confirmed")
        return session


class ModalBackendControl:
    @property
    def client_environment(self):
        if not self.forced_proxy:
            return {}
        return forced_proxy_trust_environment(self.proxy_ca_path, curl_home=self.proxy_curl_home)

    execution_identity = BackendExecutionIdentity(WORKLOAD_USER, "root")

    def __init__(self, plan):
        self.plan, self.owner = plan, uuid.uuid4().hex
        self.control = self.sandbox = self.client = self.app = None
        self.options = self.image_id = self.image_tag = self._image = None
        self._context = self.recovery_context = None
        self.allocation_started = False
        self.workload_environment = {}
        self.native_timeout = None
        self.native_expires_at = None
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
            raise BackendControlError("Modal relays only to a host loopback proxy")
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

    @staticmethod
    def name_for(owner):
        return "koder-" + hashlib.sha256(owner.encode()).hexdigest()[:32]

    def check_required_capabilities(self, *, workspace_stdio=False):
        if not hasattr(modal.Sandbox, "_experimental_set_outbound_network_policy"):
            raise BackendControlError("Modal SDK lacks required native outbound policy replacement")

    async def prepare_stdio(self, workspace, *, cwd, user=None, env=None):
        from .modal_stdio import ModalStdioProcess

        if getattr(user, "name", user) not in {None, WORKLOAD_USER}:
            raise BackendControlError("Modal stdio requires the owned workload user")
        admission = self.control.capture()
        session = await workspace.start()
        await self.verify_session(session)
        path = await session._inner._validate_path_access(Path(cwd))
        self.control.recheck(admission)
        return ModalStdioProcess(self, session, cwd=str(path), env=dict(env or {}))

    async def prepare_relay_channel(self, workspace):
        """Launch the guest proxy relay as dedicated koder-relay outside workload cgroups."""
        from .modal_stdio import ModalStdioProcess

        admission = self.control.capture()
        session = await workspace.start()
        await self.verify_session(session)
        self.control.recheck(admission)
        return ModalStdioProcess(
            self,
            session,
            cwd="/",
            env={},
            user="koder-relay",
            launcher_path=getattr(
                self, "relay_launcher_path", "/root/koder-control/launch-relay.py"
            ),
        )

    def configure(self, client, options, manifest):
        from agents.sandbox.entries import Dir, File, LocalDir, LocalFile

        for path, entry in manifest.iter_entries():
            if type(entry) not in {Dir, File, LocalFile, LocalDir}:
                raise BackendControlError(
                    f"active manifest entry {path} must be materialized before Modal creation"
                )
        root = PurePosixPath(manifest.root)
        if not (
            root == PurePosixPath("/workspace")
            or root.is_relative_to(f"/home/{WORKLOAD_USER}/workspaces")
            and len(root.parts) > 4
            and ".." not in root.parts
        ):
            raise BackendControlError(
                "Modal requires /workspace or an owned home/workspaces subdirectory"
            )
        if (
            options.exposed_ports
            or options.gpu
            or options.workspace_persistence != "tar"
            or client._default_sandbox is not None
        ):
            raise BackendControlError(
                "Modal controlled allocation requires fresh tar workspaces without ports/GPU"
            )
        image = client._default_image
        if image is None or image.kind == "tag":
            self.image_tag = _DEFAULT_IMAGE_TAG if image is None else image.value
        elif image.kind == "id":
            self.image_id = image.value
        else:
            self._image = image.value
        if options.sandbox_create_timeout_s is not None and (
            not math.isfinite(options.sandbox_create_timeout_s)
            or options.sandbox_create_timeout_s <= 0
        ):
            raise BackendControlError("Modal create timeout must be finite and positive")
        resources = self.plan.config.limits.resources
        updates = {}
        for field, value in (("cpu", resources.cpu), ("memory", resources.memory_mib)):
            if value is not None:
                wanted = (value, value)
                if getattr(options, field) not in (None, value, wanted):
                    raise BackendControlError(
                        f"Modal {field} options conflict with the execution plan"
                    )
                updates[field] = wanted
        self.options = options.model_copy(
            update={**updates, "idle_timeout": None, "workspace_persistence": "tar"}
        )
        return _ControlledModalClient(client, self, self.options), self.options

    def bind_control(self, control):
        self.control, self.owner = control, control.identity.generation
        self._remove_revoker = control.add_revoker(self._revoke)

    def _revoke(self):
        if (
            self.sandbox is not None
            and not self._stopping
            and (self._revoke_task is None or self._revoke_task.done())
        ):
            self._revoke_task = asyncio.create_task(self._close_access(), name="modal-revoke")
            self._revoke_task.add_done_callback(
                lambda task: None if task.cancelled() else task.exception()
            )

    async def _close_access(self):
        try:
            async with self._update_lock:
                await self._set_network(
                    {"outbound_cidr_allowlist": [], "outbound_domain_allowlist": []}
                )
                await self.seal(None)
        except BaseException:
            await self.terminate(None, None)
            raise

    async def allocation_context(self):
        if self._context is not None:
            return {**self._context, "owner": self.owner, "sandbox_name": self.name_for(self.owner)}
        from modal.config import _get_environment_name

        if self.options is None:
            if self.recovery_context is None:
                raise BackendControlError("Modal allocation has no configured app context")
            app_name = self.recovery_context["app_name"]
            environment = self.recovery_context["environment"]
        else:
            app_name, environment = self.options.app_name, _get_environment_name()
        self.client = await modal.Client.from_env.aio()
        self.app = await modal.App.lookup.aio(
            app_name, client=self.client, environment_name=environment, create_if_missing=False
        )
        self._context = {
            "server_url": self.client.server_url,
            "app_id": self.app.app_id,
            "app_name": app_name,
            "environment": environment,
        }
        return {**self._context, "owner": self.owner, "sandbox_name": self.name_for(self.owner)}

    def allocation_identity(self):
        return {} if self.sandbox is None else {"sandbox_id": self.sandbox.object_id}

    def allocation_context_hint(self):
        return (
            {}
            if self._context is None
            else {**self._context, "owner": self.owner, "sandbox_name": self.name_for(self.owner)}
        )

    async def allocate(self):
        await self.allocation_context()
        if self.allocation_started:
            raise BackendControlError("Modal allocation cannot be automatically replayed")
        remaining = self.plan.config.limits.workspace_ttl_seconds
        if self.control is not None and self.control.absolute_expires_at is not None:
            remaining = min(remaining, self.control.absolute_expires_at - time.time())
        self.native_timeout = math.floor(remaining)
        if self.native_timeout < 1:
            raise BackendControlError("Modal workspace deadline expired before allocation")
        self.allocation_started = True

        async def create():
            image = self._image or (
                modal.Image.from_id(self.image_id)
                if self.image_id
                else modal.Image.from_registry(self.image_tag)
            )
            self.sandbox = await modal.Sandbox.create.aio(
                "sleep",
                "infinity",
                app=self.app,
                client=self.client,
                environment_name=self._context["environment"],
                name=self.name_for(self.owner),
                tags={_OWNER_TAG: self.owner},
                image=image,
                env=dict(_CONTROL_ENV),
                timeout=self.native_timeout,
                idle_timeout=None,
                cpu=self.options.cpu,
                memory=self.options.memory,
                runtime="vm",
                block_network=True,
                inbound_cidr_allowlist=[],
                workdir="/",
                include_oidc_identity_token=False,
            )
            self.image_id = image.object_id
            self.native_expires_at = time.time() + self.native_timeout
            return self.sandbox

        # RPC timeout leaves allocation_started set: a late native allocation is
        # found by its scoped name/tag, never treated as a successful absence.
        async with asyncio.timeout(min(self.options.sandbox_create_timeout_s or 30, remaining)):
            return await create()

    async def _verify_owner(self, sandbox, owner):
        if await sandbox.get_tags.aio() != {_OWNER_TAG: owner}:
            raise BackendControlError("Modal sandbox owner metadata changed")
        if await sandbox.poll.aio() is not None:
            raise BackendControlError("Modal sandbox is no longer running")

    async def verify_session(self, session):
        if (
            session.state.sandbox_id != self.sandbox.object_id
            or session.state.koder_owner != self.owner
        ):
            raise BackendControlError("Modal session belongs to another allocation")
        await self._verify_owner(self.sandbox, self.owner)
        return (
            PolicyEnforcement(
                "compute network",
                "backend",
                "Modal native outbound allowlist and phase replacement",
                requested=self.plan.network_path,
                effective=self.plan.network_path,
                executor="modal",
                evidence=("native create/update accepted; no native policy readback API",),
            ),
            PolicyEnforcement(
                "compute resources",
                "backend",
                "Modal creation-time CPU/memory hard limit pairs",
                effective={"cpu": self.options.cpu, "memory_mib": self.options.memory},
                executor="modal",
                evidence=(
                    "native create accepted; guest cgroup checks when explicit limits requested",
                ),
            ),
            PolicyEnforcement(
                "process domain",
                "backend",
                "Modal VM runtime with protected cgroup v2 membership and termination",
                effective={"runtime": "vm", "cgroup": process_domain_path(self.owner)},
                executor="modal",
            ),
            PolicyEnforcement(
                "native expiry",
                "backend",
                "Modal nonrenewable finite sandbox timeout",
                effective=self.native_timeout,
                executor="modal",
            ),
        )

    async def verify(self, workspace):
        return await self.verify_session(await workspace.start())

    def network_policy(self):
        phase = self.control.phase if self.control is not None else Phase.STARTING
        if phase not in {Phase.SETUP, Phase.RUN}:
            return {"outbound_cidr_allowlist": [], "outbound_domain_allowlist": []}
        stage = (
            self.plan.config.network.setup if phase == Phase.SETUP else self.plan.config.network.run
        )
        return native_network_policy(
            self.plan, stage, phase="setup" if phase == Phase.SETUP else "run"
        )

    async def _set_network(self, policy):
        await self.sandbox._experimental_set_outbound_network_policy.aio(**policy)

    async def control_updated(self, record):
        if self.sandbox is None or self._stopping:
            return
        if self._revoke_task is not None and self._revoke_task is not asyncio.current_task():
            await asyncio.shield(self._revoke_task)
            self._revoke_task = None
        async with self._update_lock:
            await self._verify_owner(self.sandbox, self.owner)
            await self._set_network(self.network_policy())

    async def _exec(self, argv, *, timeout=None, stdin=None):
        deadline = timeout or self.plan.config.limits.max_command_timeout_seconds
        async with asyncio.timeout(deadline + 2):
            process = await self.sandbox.exec.aio(
                *argv, env=dict(_CONTROL_ENV), timeout=max(1, math.floor(deadline)), text=False
            )
            if stdin is not None:
                await _write_process_stdin(process, stdin)
            stdout, stderr, code = await asyncio.gather(
                process.stdout.read.aio(), process.stderr.read.aio(), process.wait.aio()
            )
        return ExecResult(stdout=stdout or b"", stderr=stderr or b"", exit_code=code)

    async def _root_command(self, code):
        result = await self._exec(("/usr/bin/python3", "-I", "-c", code), timeout=10)
        if not result.ok():
            raise BackendControlError("Modal controlled guest operation failed")
        return result

    async def prepare_process_domain(self):
        path = process_domain_path(self.owner)
        await run_process_domain(self._root_command, action="create", path=path, provider="Modal")
        launcher = (
            "import ctypes,os,pwd,sys\n"
            f"u=pwd.getpwnam({WORKLOAD_USER!r})\n"
            "assert os.geteuid()==0\n"
            + join_source(path)
            + "assert ctypes.CDLL(None,use_errno=True).prctl(38,1,0,0,0)==0\n"
            "os.setgroups([u.pw_gid]);os.setgid(u.pw_gid);os.setuid(u.pw_uid)\n"
            "os.environ['HOME']=u.pw_dir\n"
            "os.execvp(sys.argv[1],sys.argv[1:])\n"
        )
        relay_launcher = (
            "import ctypes,os,pwd,sys\n"
            "u=pwd.getpwnam('koder-relay')\n"
            "assert os.geteuid()==0 and u.pw_uid!=0\n"
            "assert ctypes.CDLL(None,use_errno=True).prctl(38,1,0,0,0)==0\n"
            "os.setgroups([]);os.setgid(u.pw_gid);os.setuid(u.pw_uid)\n"
            "os.environ['HOME']='/nonexistent'\n"
            "os.execvp(sys.argv[1],sys.argv[1:])\n"
        )
        self.relay_launcher_path = "/root/koder-control/launch-relay.py"
        await self._root_command(
            "import os,pwd,subprocess\nfrom pathlib import Path\nassert os.geteuid()==0\n"
            f"try: pwd.getpwnam({WORKLOAD_USER!r})\n"
            f"except KeyError: subprocess.run(['useradd','--create-home','--shell','/bin/sh',{WORKLOAD_USER!r}],check=True)\n"
            "try: pwd.getpwnam('koder-relay')\n"
            "except KeyError: subprocess.run(['useradd','--system','--shell','/sbin/nologin','--home-dir','/nonexistent','koder-relay'],check=True)\n"
            f"p=Path({self.launcher_path!r});p.parent.mkdir(mode=0o700,exist_ok=True);p.write_text({launcher!r});p.chmod(0o700)\n"
            f"r=Path({self.relay_launcher_path!r});r.write_text({relay_launcher!r});r.chmod(0o700)\n"
        )
        probe = await self._exec(
            (
                "/usr/bin/python3",
                "-I",
                self.launcher_path,
                "/usr/bin/python3",
                "-I",
                "-c",
                "import os; assert os.geteuid()!=0",
            ),
            timeout=10,
        )
        if not probe.ok():
            raise BackendControlError("Modal image cannot enforce the workload identity")
        resources = self.plan.config.limits.resources
        checks = ["from pathlib import Path"]
        if resources.cpu is not None:
            checks += [
                "quota,period=Path('/sys/fs/cgroup/cpu.max').read_text().split()",
                f"assert quota != 'max' and int(quota)/int(period) <= {resources.cpu!r}",
            ]
        if resources.memory_mib is not None:
            checks += [
                "memory=Path('/sys/fs/cgroup/memory.max').read_text().strip()",
                f"assert memory != 'max' and int(memory) <= {resources.memory_mib * 1024 * 1024}",
            ]
        if len(checks) > 1:
            await self._root_command("\n".join(checks))

    async def seal(self, workspace):
        if self.sandbox is None:
            if self.allocation_started:
                raise BackendControlError(
                    "Modal allocation is unresolved; process stop cannot be confirmed"
                )
            return
        await self._verify_owner(self.sandbox, self.owner)
        await run_process_domain(
            self._root_command,
            action="seal",
            path=process_domain_path(self.owner),
            provider="Modal",
        )

    async def preparation_environment(self, workspace):
        await self.verify(workspace)
        result = await self._root_command(
            "import json,platform; print(json.dumps({'os':platform.system(),'architecture':platform.machine(),'python':platform.python_version()}))"
        )
        if len(result.stdout) > 4096:
            raise BackendControlError("Modal runtime identity exceeds its bound")
        measured = json.loads(result.stdout)
        if set(measured) != {"os", "architecture", "python"} or any(
            not isinstance(v, str) or not v for v in measured.values()
        ):
            raise BackendControlError("Modal runtime identity is incomplete")
        return {"kind": "modal-image-runtime-v1", "image_id": self.image_id, **measured}

    async def read_bounded(self, workspace, path, *, user, max_bytes, timeout):
        validate_bounded_read_limits(max_bytes, timeout)
        session = await workspace.start()
        inner = session._inner
        path = await inner._validate_path_access(path)
        result = await inner.exec(
            "/usr/bin/python3",
            "-I",
            "-c",
            "import sys; f=open(sys.argv[1],'rb'); sys.stdout.buffer.write(f.read(int(sys.argv[2])))",
            str(path),
            str(max_bytes),
            shell=False,
            user=user,
            timeout=timeout,
        )
        if not result.ok() or len(result.stdout) > max_bytes:
            raise BackendControlError("Modal bounded read failed")
        return result.stdout

    async def command_running(self, workspace, process_id):
        session = await workspace.start()
        entry = session._inner._pty_processes.get(process_id)
        return False if entry is None else await entry.process.poll.aio() is None

    async def apply_limits(self, new_plan):
        if new_plan.config.limits.resources != self.plan.config.limits.resources:
            raise BackendControlError("Modal resource changes require a new generation")
        if (
            new_plan.config.limits.workspace_ttl_seconds
            != self.plan.config.limits.workspace_ttl_seconds
        ):
            raise BackendControlError("Modal native lifetime changes require a new generation")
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
            raise BackendControlError("Modal recovery allocation belongs to another workspace")
        self.recovery_context = {**allocation["backend_context"], **allocation["resource_ids"]}
        state = record["sandbox_state"]
        if (
            not state.get("image_id")
            or self.image_id is not None
            and self.image_id != state["image_id"]
            or self.image_tag is not None
            and self.image_tag != state.get("image_tag")
            or self._image is not None
            and self._image.object_id != state["image_id"]
        ):
            raise BackendControlError("Modal recovery changed its immutable image or image source")
        self.image_id = state["image_id"]

    async def terminate(self, client, session):
        self._stopping = True
        if not self.allocation_started and self.sandbox is None:
            return StopResult("confirmed-deleted", "Modal-not-allocated")
        return await self.terminate_by_owner(
            self.owner,
            creation_settled=self.sandbox is not None,
            expected_context={**(await self.allocation_context()), **self.allocation_identity()},
        )

    async def terminate_by_owner(self, owner, *, creation_settled=False, expected_context=None):
        if not expected_context:
            return StopResult("unconfirmed", "Modal-missing-account-context")
        if self._context is None:
            self.recovery_context = expected_context
        context = await self.allocation_context()
        if (
            any(
                expected_context.get(key) != context[key]
                for key in ("server_url", "app_id", "app_name", "environment")
            )
            or expected_context.get("owner") != owner
            or expected_context.get("sandbox_name") != self.name_for(owner)
        ):
            return StopResult("unconfirmed", "Modal-owner-context-mismatch")
        try:
            async with asyncio.timeout(30):

                async def lookup():
                    return await modal.Sandbox.from_name.aio(
                        context["app_name"],
                        self.name_for(owner),
                        environment_name=context["environment"],
                        client=self.client,
                    )

                try:
                    sandbox = await lookup()
                except modal.exception.NotFoundError:
                    return StopResult(
                        "confirmed-deleted" if creation_settled else "unconfirmed",
                        "Modal-owned-allocation-absent",
                    )
                expected_id = expected_context.get("sandbox_id")
                if expected_id is not None and sandbox.object_id != expected_id:
                    return StopResult("unconfirmed", "Modal-owned-allocation-ID-mismatch")
                if (await sandbox.get_tags.aio()).get(_OWNER_TAG) != owner:
                    return StopResult("unconfirmed", "Modal-owner-metadata-mismatch")
                await sandbox.terminate.aio(wait=True)
                if await sandbox.poll.aio() is None:
                    return StopResult("unconfirmed", "Modal-termination-not-confirmed")
                try:
                    await lookup()
                except modal.exception.NotFoundError:
                    return StopResult("confirmed-deleted", "Modal-native-execution-termination")
                return StopResult("unconfirmed", "Modal-owned-name-still-running")
        except Exception:
            return StopResult("unconfirmed", "Modal-termination-failed")

    async def closed_result(self, workspace):
        return await self.terminate(None, None)

    async def aclose(self):
        if self._remove_revoker is not None:
            self._remove_revoker()
            self._remove_revoker = None
        if self._revoke_task is not None and self._revoke_task is not asyncio.current_task():
            await await_owned_task(self._revoke_task)

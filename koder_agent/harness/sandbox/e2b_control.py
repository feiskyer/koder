"""E2B owned compute with enforced egress and workspace-only recovery."""

from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import json
import math
import shlex
import time
import uuid
from contextvars import ContextVar
from fractions import Fraction
from pathlib import Path, PurePosixPath

from agents.extensions.sandbox.e2b.sandbox import (
    E2BSandboxClient,
    E2BSandboxSession,
    E2BSandboxSessionState,
    E2BSandboxTimeouts,
    E2BSandboxType,
    _import_sandbox_class,
)
from agents.sandbox.errors import WorkspaceArchiveReadError
from agents.sandbox.snapshot import resolve_snapshot

from koder_agent.utils.async_tasks import await_owned_task, run_sync_owned

from .backend_control import (
    BackendControlError,
    BackendExecutionIdentity,
    validate_bounded_read_limits,
)
from .command_environment import forced_proxy_trust_environment
from .control import Phase, StopResult
from .e2b_compat import account_aware_client
from .enforcement import PolicyEnforcement
from .process_domain import run_process_domain
from .snapshots import validate_workspace_archive

_OWNER_KEY = "koder_workspace_generation"
# Provider's base template whose privileged service and cgroup boundary were verified.
E2B_V1_TEMPLATE = "rki5dems9wqfm4r03t7g"


def select_template(sandbox_type, template):
    if sandbox_type not in (None, "e2b"):
        raise BackendControlError(
            "E2B version 1 requires the sandbox API; Code Interpreter needs separate controls"
        )
    if template in (None, "base"):
        return E2B_V1_TEMPLATE
    if not isinstance(template, str) or not template or template != template.strip():
        raise BackendControlError("E2B template must be its explicit provider identity")
    return template


_CONTROL_ENV = {
    "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
    "HOME": "/root",
    "LANG": "C.UTF-8",
    "PYTHONSAFEPATH": "1",
    "PYTHONNOUSERSITE": "1",
}
WORKLOAD_USER = "koder-workload"


# This program runs through envd as root inside the guest, never on the host.
# The first OUTPUT rule dispatches only the workload UID; envd/control traffic
# retains the template's rules. No loopback, DNS, UDP or IPv6 exception exists.
_PROXY_FIREWALL = """
import json,pwd,subprocess
from pathlib import Path

def run():
    uid = str(pwd.getpwnam(workload_user).pw_uid)
    if uid == '0':
        raise RuntimeError('root workload forbidden')
    chain = 'KODER_PROXY'
    jump = ['-A','OUTPUT','-m','owner','--uid-owner',uid,'-j',chain]
    for program in ('iptables','ip6tables'):
        binary = '/usr/sbin/' + program
        if not Path(binary).is_file():
            raise RuntimeError('guest template lacks ' + binary)
        def command(*args):
            result = subprocess.run([binary,'-w','2',*args],capture_output=True,text=True,timeout=4)
            if result.returncode:
                raise RuntimeError(program + ' owner/filter capability failed: ' + result.stderr[:512].strip())
            return result.stdout.strip().splitlines()
        rules = []
        if program == 'iptables':
            rules.append(['-A',chain,'-d',proxy_ip+'/32','-p','tcp','-m','tcp','--dport',str(proxy_port),'-j','ACCEPT'])
        rules.append(['-A',chain,'-j','DROP'])
        if action == 'install':
            command('-N',chain)
            for rule in rules:
                command(*rule)
            command('-I','OUTPUT','1',*jump[2:])
        actual = command('-S',chain)
        expected = ['-N ' + chain,*(' '.join(rule) for rule in rules)]
        if actual != expected:
            raise RuntimeError(program + ' proxy chain differs from the compiled boundary')
        output = command('-S','OUTPUT')
        if len(output) < 2 or output[1] != ' '.join(jump):
            raise RuntimeError(program + ' workload owner rule is not first in OUTPUT')
    return {'proxy': proxy_ip + ':' + str(proxy_port)}

try:
    print(json.dumps(run()))
except (OSError,RuntimeError,subprocess.SubprocessError) as error:
    print(json.dumps({'error': str(error)}))
"""


def resource_values(resources):
    """Translate workload caps to cgroup v2 values without rounding CPU up."""
    values = {}
    if resources.cpu is not None:
        cpu = Fraction(str(resources.cpu))
        period = min(1_000_000, max(100_000, math.ceil(1000 / cpu)))
        quota = math.floor(cpu * period)
        if quota < 1000:
            raise BackendControlError("E2B workload CPU limit must be at least 0.001 CPU")
        values["cpu.max"] = f"{quota} {period}"
    if resources.memory_mib is not None:
        values["memory.max"] = str(resources.memory_mib * 1024 * 1024)
        values["memory.swap.max"] = "0"
    if resources.pids is not None:
        values["pids.max"] = str(resources.pids)
    return values


# Runs only through the privileged guest transport, never against host cgroups.
# Keep the ownership/controller checks and all pre-write checks in one operation.
_CGROUP_RESOURCES = """
import json
from pathlib import Path

def owned(path):
    metadata = path.lstat()
    if path.is_symlink() or metadata.st_uid != 0 or metadata.st_mode & 0o022:
        raise RuntimeError('unsafe cgroup delegation: ' + str(path))

def read(path):
    owned(path)
    return path.read_text().strip()

def update(path, value):
    owned(path)
    path.write_text(value)

def run():
    parent = Path('/sys/fs/cgroup')
    group = Path(group_path)
    mounts = [line.split() for line in Path('/proc/self/mountinfo').read_text().splitlines()]
    if not any(item[3] == '/' and item[4] == str(parent)
               and item[item.index('-') + 1] == 'cgroup2'
               and 'rw' in item[5].split(',') for item in mounts):
        raise RuntimeError('workload limits require a writable cgroup v2 root mount')
    owned(parent)
    if group.parent != parent or read(parent / 'cgroup.type') != 'domain':
        raise RuntimeError('workload limits require an owned domain cgroup below the root')
    for name in ('cgroup.procs', 'cgroup.threads'):
        owned(parent / name)
    required = {name.split('.')[0] for name in desired}
    available = set(read(parent / 'cgroup.controllers').split())
    missing = required - available
    if missing:
        raise RuntimeError('unavailable cgroup v2 controllers: ' + ', '.join(sorted(missing)))
    if action == 'tighten':
        owned(group)
        events = dict(line.split() for line in read(group / 'cgroup.events').splitlines())
        if events.get('populated') != '0':
            raise RuntimeError('workload cgroup is not quiescent')
    enabled = set(read(parent / 'cgroup.subtree_control').split())
    if action != 'verify' and required - enabled:
        update(parent / 'cgroup.subtree_control', ' '.join('+' + name for name in sorted(required - enabled)))
        enabled = set(read(parent / 'cgroup.subtree_control').split())
    if not required <= enabled:
        raise RuntimeError('requested cgroup v2 controllers were not enabled')
    if action == 'create':
        group.mkdir(mode=0o755)
    owned(group)
    if read(group / 'cgroup.type') != 'domain':
        raise RuntimeError('workload cgroup is not a domain')
    for name in ('cgroup.kill', 'cgroup.procs', 'cgroup.threads', 'cgroup.subtree_control'):
        owned(group / name)
    if read(group / 'cgroup.subtree_control'):
        raise RuntimeError('workload cgroup must not delegate child controllers')
    if action != 'verify':
        events = dict(line.split() for line in read(group / 'cgroup.events').splitlines())
        if events.get('populated') != '0':
            raise RuntimeError('workload cgroup is not quiescent')
    current = {name: read(group / name) for name in desired}
    if action != 'verify':
        for name, value in desired.items():
            previous = current[name]
            if name == 'cpu.max':
                quota, period = previous.split()
                new_quota, new_period = value.split()
                wider = quota != 'max' and int(new_quota) * int(period) > int(quota) * int(new_period)
            else:
                wider = previous != 'max' and int(value) > int(previous)
            if wider:
                raise RuntimeError('resource update would widen effective ' + name)
        for name, value in desired.items():
            update(group / name, value)
    actual = {name: read(group / name) for name in desired}
    if actual != desired:
        changed = ', '.join(name for name in desired if actual[name] != desired[name])
        raise RuntimeError('workload cgroup readback mismatch: ' + changed)
    return actual

try:
    print(json.dumps({'limits': run()}))
except (OSError, RuntimeError, ValueError) as error:
    print(json.dumps({'error': str(error)}))
"""


class _RootAPI:
    def __init__(self, api):
        self.api = api

    def __getattr__(self, name):
        return getattr(self.api, name)

    async def run(self, *args, **kwargs):
        kwargs["user"] = kwargs.get("user") or "root"
        return await self.api.run(*args, **kwargs)

    async def create(self, **kwargs):
        return await self.api.create(**{**kwargs, "user": "root"})


class _ControlTransport:
    def __init__(self, sandbox):
        self.sandbox = sandbox
        self.commands = _RootAPI(sandbox.commands)
        self.pty = _RootAPI(sandbox.pty)
        self.file_user = ContextVar("e2b_file_user", default=None)
        self.files = _OwnedFiles(sandbox.files, self.file_user)

    def __getattr__(self, name):
        return getattr(self.sandbox, name)


class _OwnedFiles:
    def __init__(self, files, user):
        self.files, self.user = files, user

    def __getattr__(self, name):
        return getattr(self.files, name)

    async def write(self, *args, **kwargs):
        return await self.files.write(*args, **{**kwargs, "user": self.user.get() or "root"})

    async def make_dir(self, *args, **kwargs):
        return await self.files.make_dir(*args, **{**kwargs, "user": self.user.get() or "root"})

    async def read(self, *args, **kwargs):
        return await self.files.read(*args, **{**kwargs, "user": self.user.get() or WORKLOAD_USER})


class _ControlledE2BClient(account_aware_client(E2BSandboxClient)):
    """Keep SDK file/PTY semantics; replace its implicit provider lifecycle."""

    def __init__(self, original, adapter, options):
        super().__init__(
            instrumentation=original._instrumentation, dependencies=original._dependencies
        )
        self.adapter, self.options = adapter, options

    async def create(self, *, manifest, options, snapshot=None):
        self._validate_manifest_for_create(manifest)
        snapshot = resolve_snapshot(snapshot, str(uuid.uuid4()))
        if await snapshot.restorable(dependencies=self._dependencies):
            stream = await snapshot.restore(dependencies=self._dependencies)
            try:
                await run_sync_owned(validate_workspace_archive, stream)
            finally:
                stream.close()
        adapter = self.adapter
        await adapter.allocation_context()
        adapter.workload_environment = {
            "HOME": f"/home/{WORKLOAD_USER}",
            **(options.envs or {}),
            **(await manifest.environment.resolve()),
        }
        sandbox_class = _import_sandbox_class(E2BSandboxType(options.sandbox_type))
        adapter.allocation_started = True
        sandbox = await sandbox_class.create(
            template=options.template,
            timeout=adapter.lease_seconds(),
            metadata={**(options.metadata or {}), _OWNER_KEY: adapter.owner},
            envs=dict(_CONTROL_ENV),
            secure=True,
            allow_internet_access=False,
            network=adapter.native_network,
            lifecycle={"on_timeout": "kill", "auto_resume": False},
            idempotency_key=adapter.owner,
            request_timeout=20,
            retries=0,
        )
        adapter.sandbox = sandbox
        try:
            await adapter.prepare_process_domain()
            if adapter.forced_proxy:
                await adapter.prepare_proxy()
        except BaseException:
            await adapter.terminate(self, None)
            raise
        state = E2BSandboxSessionState(
            session_id=uuid.uuid4(),
            manifest=manifest,
            snapshot=snapshot,
            sandbox_id=sandbox.sandbox_id,
            sandbox_type=E2BSandboxType(options.sandbox_type),
            template=options.template,
            sandbox_timeout=adapter.lease_seconds(),
            metadata={**(options.metadata or {}), _OWNER_KEY: adapter.owner},
            base_envs={},
            secure=True,
            allow_internet_access=False,
            timeouts=options.timeouts or E2BSandboxTimeouts(),
            pause_on_exit=False,
            workspace_persistence="tar",
            on_timeout="kill",
            auto_resume=False,
        )
        transport = _ControlTransport(sandbox)
        inner = E2BSandboxSession.from_state(state, sandbox=transport)
        write = inner.write

        async def owned_write(path, data, *, user=None):
            token = transport.file_user.set(getattr(user, "name", user) or "root")
            try:
                await write(path, data, user=user)
            finally:
                transport.file_user.reset(token)

        inner.write = owned_write
        read = inner.read

        async def owned_read(path, *, user=None):
            token = transport.file_user.set(getattr(user, "name", user))
            try:
                return await read(path, user=user)
            finally:
                transport.file_user.reset(token)

        inner.read = owned_read
        mkdir = inner.mkdir

        async def owned_mkdir(path, *, parents=False, user=None):
            token = transport.file_user.set(getattr(user, "name", user))
            try:
                await mkdir(path, parents=parents, user=user)
            finally:
                transport.file_user.reset(token)

        inner.mkdir = owned_mkdir

        prepare_command = inner._prepare_exec_command

        def owned_command(*command, shell, user):
            username = getattr(user, "name", user)
            if username == WORKLOAD_USER:
                argv = prepare_command(*command, shell=shell, user=None)
                # `exec` also replaces the outer native PTY login shell. There
                # must be no privileged prompt after a workload exits.
                return ["exec", "/usr/bin/python3", "-I", adapter.launcher_path, *argv]
            if username not in {None, "root", "0"}:
                raise BackendControlError("E2B workload identity is not the owned user")
            return prepare_command(*command, shell=shell, user="root")

        inner._prepare_exec_command = owned_command

        async def control_environment():
            return dict(_CONTROL_ENV)

        hydrate = inner.hydrate_workspace
        persist = inner.persist_workspace

        async def validated_hydrate(data):
            await run_sync_owned(validate_workspace_archive, data)
            await hydrate(data)

        async def frozen_workspace():
            async with adapter._capture_lock:
                await adapter.freeze_workload(True)
                try:
                    return await persist()
                finally:
                    await adapter.freeze_workload(False)

        async def shutdown():
            result = await adapter.terminate(self, None)
            if result.status != "confirmed-deleted":
                raise BackendControlError("E2B shutdown was not confirmed")

        # SDK runtime helpers must never inherit workload HOME/PATH or loaders.
        inner._resolved_envs = control_environment
        inner.hydrate_workspace = validated_hydrate
        inner.persist_workspace = frozen_workspace
        inner._shutdown_backend = shutdown
        session = self._wrap_session(inner, instrumentation=self._instrumentation)
        try:
            await adapter.verify_session(session)
            adapter.start_lease()
        except BaseException:
            await adapter.terminate(self, session)
            raise
        return session

    async def resume(self, state):
        state.assert_path_grants_rebound()
        previous_owner = (state.metadata or {}).get(_OWNER_KEY)
        if not previous_owner or previous_owner == self.adapter.owner:
            raise BackendControlError("E2B recovery requires a saved, different generation")
        if state.workspace_persistence != "tar" or not await state.snapshot.restorable(
            dependencies=self._dependencies
        ):
            raise BackendControlError("E2B recovery requires a workspace tar snapshot")
        if state.template != self.options.template:
            raise BackendControlError("E2B recovery requires its original template identity")
        if self.adapter.recovery_context is None:
            raise BackendControlError("E2B recovery has no saved account context")
        result = await self.adapter.terminate_by_owner(
            previous_owner, creation_settled=True, expected_context=self.adapter.recovery_context
        )
        if result.status != "confirmed-deleted":
            raise BackendControlError("E2B recovery could not confirm old compute deletion")
        return await self.create(
            manifest=state.manifest,
            options=self.options.model_copy(update={"template": state.template}),
            snapshot=state.snapshot,
        )

    async def delete(self, session):
        result = await self.adapter.terminate(self, session)
        if result.status != "confirmed-deleted":
            raise BackendControlError("E2B deletion was not confirmed")
        return session


class E2BBackendControl:
    execution_identity = BackendExecutionIdentity(
        WORKLOAD_USER, "root", legacy_environment_setup_user="root"
    )

    def __init__(self, plan):
        self.plan = plan
        self.owner = uuid.uuid4().hex
        self.sandbox = None
        self.allocation_started = False
        self.workload_environment = {}
        self.control = None
        self.recovery_context = None
        self._context = None
        self._lease_task = None
        self._lease_wake = asyncio.Event()
        self._stopping = False
        self._capture_lock = asyncio.Lock()
        self._lease_lock = asyncio.Lock()
        self._native_window = 60
        self.launcher_path = "/root/koder-control/launch.py"
        self.template = E2B_V1_TEMPLATE
        self.forced_proxy = plan.network_path == "ForcedProxy"
        # The stdio relay needs no native network allowance at all.
        self.proxy_relay = self.forced_proxy and plan.config.network.proxy_route is None
        self.proxy_endpoint = None
        self._proxy_ca = None
        self._transport_verified = False
        self.proxy_ca_path = "/usr/local/share/koder-proxy/ca.pem"
        self.proxy_curl_home = "/usr/local/share/koder-proxy"

    @property
    def client_environment(self):
        if not self.forced_proxy:
            return {}
        return forced_proxy_trust_environment(self.proxy_ca_path, curl_home=self.proxy_curl_home)

    async def select_proxy_relay(self, client, options) -> bool:
        return self.proxy_relay

    async def proxy_host(self, client=None):
        if self.proxy_relay:
            return "127.0.0.1"
        route = self.plan.config.network.proxy_route
        if route is None:
            raise BackendControlError("E2B ForcedProxy requires network.proxyRoute")
        return route.advertised_address

    def configure_proxy(self, ip, port, public_ca=None):
        address = ipaddress.IPv4Address(ip)
        route = self.plan.config.network.proxy_route
        if self.proxy_relay:
            if self.allocation_started or str(address) != "127.0.0.1" or not 0 < int(port) < 65536:
                raise BackendControlError("the E2B stdio relay reaches only a host loopback proxy")
        elif (
            not self.forced_proxy
            or self.allocation_started
            or route is None
            or str(address) != route.advertised_address
            or address.is_unspecified
            or address.is_multicast
            or address.is_loopback
            or type(port) is not int
            or not 1 <= port <= 65535
        ):
            raise BackendControlError(
                "E2B proxy requires its explicit remote IPv4 endpoint before creation"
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
        self.proxy_endpoint = (str(address), port)
        self._proxy_ca = certificate

    @property
    def native_network(self):
        network = {"deny_out": ["0.0.0.0/0"]}
        if self.proxy_relay:
            network.update(dns_servers=[])
        elif self.forced_proxy:
            if self.proxy_endpoint is None:
                raise BackendControlError(
                    "E2B ForcedProxy requires its TLS proxy endpoint before creation"
                )
            # Official E2B allow rules take precedence over deny rules. The
            # guest owner firewall narrows this native IP allowance to TCP/port.
            network.update(allow_out=[self.proxy_endpoint[0] + "/32"], dns_servers=[])
        return network

    def check_required_capabilities(self, *, workspace_stdio=False):
        return None

    async def prepare_stdio(self, workspace, *, cwd, user=None, env=None):
        from .e2b_stdio import E2BStdioProcess

        if getattr(user, "name", user) not in {None, WORKLOAD_USER}:
            raise BackendControlError("E2B stdio requires the owned workload user")
        admission = self.control.capture()
        session = await workspace.start()
        await self._verified_info(session)
        path = await session._inner._validate_path_access(Path(cwd))
        self.control.recheck(admission)
        return E2BStdioProcess(self, session, cwd=str(path), env=dict(env or {}))

    async def prepare_relay_channel(self, workspace):
        """Launch the guest proxy relay as dedicated koder-relay outside workload cgroups."""
        from .e2b_stdio import E2BStdioProcess

        admission = self.control.capture()
        session = await workspace.start()
        await self._verified_info(session)
        self.control.recheck(admission)
        return E2BStdioProcess(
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

        self.template = select_template(options.sandbox_type, options.template)
        if self.forced_proxy and (self.proxy_endpoint is None or self._proxy_ca is None):
            raise BackendControlError(
                "E2B ForcedProxy requires its TLS proxy endpoint before creation"
            )
        for path, entry in manifest.iter_entries():
            if type(entry) not in {Dir, File, LocalFile, LocalDir}:
                raise BackendControlError(
                    f"active manifest entry {path} must be materialized before controlled SETUP"
                )
        root = PurePosixPath(manifest.root)
        if not (
            root == PurePosixPath("/workspace")
            or (
                root.is_relative_to("/home/user")
                and len(root.parts) >= 4
                and not root.parts[3].startswith(".")
                and ".." not in root.parts
            )
        ):
            raise BackendControlError(
                "E2B workspace root must be /workspace or a dedicated /home/user subdirectory"
            )
        if options.mcp or options.exposed_ports or options.workspace_persistence != "tar":
            raise BackendControlError("E2B version 1 requires tar persistence without MCP/ports")
        if options.timeout is not None:
            if options.timeout <= 0:
                raise BackendControlError("E2B native timeout must be positive")
            self._native_window = min(self._native_window, options.timeout)
        options = options.model_copy(
            update={
                "allow_internet_access": False,
                "secure": True,
                "pause_on_exit": False,
                "on_timeout": "kill",
                "auto_resume": False,
                "workspace_persistence": "tar",
                "template": self.template,
            }
        )
        return _ControlledE2BClient(client, self, options), options

    def bind_control(self, control):
        self.owner = control.identity.generation
        self.control = control
        self._lease_wake.set()

    async def prepare_recovery(self, record, *, data_root, allocations):
        from .recovery import load_allocation_generation

        previous_owner = (record["sandbox_state"].get("metadata") or {}).get(
            "koder_workspace_generation"
        )
        previous = next(
            (item for item in allocations if item["generation"] == previous_owner), None
        )
        if previous is None:
            previous = await run_sync_owned(load_allocation_generation, data_root, previous_owner)
        if (
            previous["session_id"] != self.control.identity.session_id
            or previous["node_id"] != self.control.identity.node_id
        ):
            raise BackendControlError("E2B recovery allocation has different ownership")
        self.recovery_context = previous["backend_context"]

    async def replacement_options(self, workspace, options):
        session = await workspace.start()
        return options.model_copy(update={"template": session.state.template})

    def lease_seconds(self):
        remaining = self._native_window
        if self.control is not None:
            deadline = self.control.remaining_lease_seconds()
            if deadline is not None:
                remaining = min(remaining, deadline)
        seconds = math.floor(remaining)
        if seconds < 1:
            raise BackendControlError("E2B workspace deadline has expired")
        return seconds

    def start_lease(self):
        if self.control is not None and self._lease_task is None:
            self._lease_task = asyncio.create_task(self._renew_lease(), name="e2b-native-lease")

    async def _renew_lease(self):
        try:
            while not self._stopping:
                remaining = self.control.remaining_lease_seconds()
                if remaining is not None and remaining <= 0:
                    return
                seconds = await self._apply_lease()
                self._lease_wake.clear()
                try:
                    await asyncio.wait_for(self._lease_wake.wait(), timeout=max(0.2, seconds / 3))
                except TimeoutError:
                    pass
        except asyncio.CancelledError:
            raise
        except Exception:
            if not self._stopping:
                await self.control.emergency_stop("native_lease_unconfirmed")

    async def _apply_lease(self):
        async with self._lease_lock:
            while True:
                seconds = self.lease_seconds()
                await self.sandbox.set_timeout(seconds, request_timeout=5, retries=0)
                if self.lease_seconds() + 1 < seconds:
                    continue
                info = await self.sandbox.get_info(request_timeout=5, retries=0)
                remaining = info.end_at.timestamp() - time.time()
                if remaining > seconds + 2 or remaining < 0:
                    raise BackendControlError("E2B native lease deadline was not confirmed")
                return seconds

    async def control_updated(self, record):
        remaining = self.control.remaining_lease_seconds()
        if self.sandbox is not None and not self._stopping and (remaining is None or remaining > 0):
            await self._apply_lease()
            self._lease_wake.set()

    def allocation_identity(self):
        return {} if self.sandbox is None else {"sandbox_id": self.sandbox.sandbox_id}

    def allocation_context_hint(self):
        return dict(self._context or {})

    async def allocation_context(self):
        from e2b.connection_config import ConnectionConfig

        config = ConnectionConfig()
        if config.debug or not config.api_key:
            raise BackendControlError("E2B version 1 requires an authenticated cloud context")
        context = {
            "domain": config.domain,
            "credential_fingerprint": hashlib.sha256(config.api_key.encode()).hexdigest(),
        }
        if self._context is not None and self._context != context:
            raise BackendControlError("E2B control account changed during allocation")
        self._context = context
        return dict(context)

    async def _verified_info(self, session):
        info = await self.sandbox.get_info(request_timeout=5, retries=0)
        network, lifecycle = info.network or {}, info.lifecycle or {}
        if (
            info.sandbox_id != session.state.sandbox_id
            or (info.metadata or {}).get(_OWNER_KEY) != self.owner
            or info.allow_internet_access is not False
            or network.get("deny_out") != ["0.0.0.0/0"]
            or network.get("allow_out", []) != self.native_network.get("allow_out", [])
            or network.get("egress_proxy")
            or network.get("rules")
            or (self.forced_proxy and network.get("dns_servers") != [])
            or lifecycle.get("on_timeout") != "kill"
            or lifecycle.get("auto_resume") is not False
            or str(info.state) != "running"
        ):
            raise BackendControlError("E2B network/lifecycle/ownership was not confirmed")
        if info.template_id != self.template:
            raise BackendControlError(
                "E2B returned a different template identity; use its exact ID"
            )
        session.state.template = info.template_id
        return info

    async def verify_session(self, session):
        info = await self._verified_info(session)
        if self.forced_proxy:
            if not self._transport_verified:
                raise BackendControlError(
                    "E2B guest TLS proxy authentication challenge was not confirmed"
                )
            await self._proxy_firewall("verify")
            await self._proxy_material("verify")
        limits = await self._resource_operation("verify", self.plan.config.limits.resources)
        return (
            PolicyEnforcement(
                "compute network",
                "backend",
                (
                    "E2B permits only the explicit TLS proxy for the owned workload UID"
                    if self.forced_proxy
                    else "E2B denies compute Internet egress; HTTP is delegated to host tools"
                ),
                requested=self.plan.network_path,
                effective=self.plan.network_path,
                executor="e2b",
                evidence=(
                    (
                        "native exact proxy IPv4 allowance with deny-all",
                        "iptables/ip6tables exact workload UID rules",
                        "TLS public CA and guest 407 challenge",
                    )
                    if self.forced_proxy and not self.proxy_relay
                    else (
                        "allow_internet_access=false",
                        "deny_out=0.0.0.0/0",
                        "stdio relay to one host loopback proxy",
                    )
                    if self.proxy_relay
                    else ("allow_internet_access=false", "deny_out=0.0.0.0/0")
                ),
            ),
            PolicyEnforcement(
                "compute resources",
                "backend",
                "Workload cgroup v2 caps; provider allocation is unchanged and is not a reservation",
                requested=resource_values(self.plan.config.limits.resources),
                effective={"scope": "workload cgroup", "path": self.cgroup_path, "limits": limits},
                executor="e2b",
                evidence=tuple(f"{name}={value}" for name, value in limits.items()),
            ),
            PolicyEnforcement(
                "provider allocation",
                "backend",
                "E2B template allocation reported by the provider",
                effective={"cpu": info.cpu_count, "memory_mib": info.memory_mb},
                executor="e2b",
            ),
            PolicyEnforcement(
                "native expiry",
                "backend",
                "E2B native kill lease, auto-resume disabled",
                effective=info.end_at.isoformat(),
                executor="e2b",
            ),
        )

    async def verify(self, workspace):
        return await self.verify_session(await workspace.start())

    async def preparation_environment(self, workspace):
        info = await self._verified_info(await workspace.start())
        if not isinstance(info.envd_version, str) or not info.envd_version:
            raise BackendControlError("E2B preparation service version is unavailable")
        code = (
            "import hashlib,json,platform\n"
            "from pathlib import Path\n"
            "def digest(path,limit):\n"
            " with Path(path).open('rb') as stream:data=stream.read(limit+1)\n"
            " if len(data)>limit:raise ValueError('runtime identity file exceeds limit')\n"
            " return hashlib.sha256(data).hexdigest()\n"
            "print(json.dumps({'os':platform.system(),'architecture':platform.machine(),"
            "'os_release_sha256':digest('/etc/os-release',65536),"
            "'python_version':platform.python_version(),"
            "'python_sha256':digest('/usr/bin/python3',33554432),"
            "'shell_sha256':digest('/bin/sh',33554432)}))"
        )
        result = await self._root_command(code)
        if len(result.stdout) > 4096:
            raise BackendControlError("E2B preparation runtime identity exceeds its limit")
        try:
            environment = json.loads(result.stdout)
        except (ValueError, TypeError):
            raise BackendControlError("E2B preparation runtime identity is invalid") from None
        fields = {
            "os",
            "architecture",
            "os_release_sha256",
            "python_version",
            "python_sha256",
            "shell_sha256",
        }
        if (
            not isinstance(environment, dict)
            or set(environment) != fields
            or any(not isinstance(value, str) or not value for value in environment.values())
            or any(
                len(environment[field]) != 64
                or any(char not in "0123456789abcdef" for char in environment[field])
                for field in ("os_release_sha256", "python_sha256", "shell_sha256")
            )
        ):
            raise BackendControlError("E2B preparation runtime identity is incomplete")
        return {
            "kind": "e2b-template-runtime-v1",
            "template_id": info.template_id,
            "envd_version": info.envd_version,
            **environment,
        }

    async def read_bounded(self, workspace, path, *, user, max_bytes, timeout):
        """Keep SDK path validation and native stream reads on the owned UID.

        The SDK may receive a complete transport chunk before slicing the
        returned prefix; this limit is not an exact network-byte quota.
        """
        validate_bounded_read_limits(max_bytes, timeout)
        if getattr(user, "name", user) not in (None, WORKLOAD_USER):
            raise BackendControlError("E2B bounded read user must be koder-workload")
        path = Path(path)

        async def read():
            try:
                async with asyncio.timeout(timeout):
                    session = await workspace.start()
                    await self.verify_session(session)
                    transport = session._inner._sandbox
                    if not isinstance(transport, _ControlTransport):
                        raise BackendControlError("E2B bounded read requires its owned transport")
                    token = transport.file_user.set(WORKLOAD_USER)
                    try:
                        return await session.read_bounded(path, max_bytes=max_bytes)
                    finally:
                        transport.file_user.reset(token)
            except TimeoutError:
                raise WorkspaceArchiveReadError(
                    path=path, context={"reason": "bounded_read_timeout"}, retryable=False
                ) from None

        return await await_owned_task(asyncio.create_task(read(), name="e2b-bounded-file-read"))

    async def seal(self, workspace):
        await run_process_domain(
            self._root_command, action="seal", path=self.cgroup_path, provider="E2B"
        )

    async def closed_result(self, workspace):
        return await self.terminate(None, None)

    async def checkpoint(self, workspace, store):
        await self.seal(workspace)
        session = await workspace.start()
        stream = await session.persist_workspace()
        try:
            await run_sync_owned(validate_workspace_archive, stream)
            snapshot = store.spec.build(uuid.uuid4().hex)
            await snapshot.persist(stream, dependencies=store.dependencies)
            return snapshot
        finally:
            stream.close()

    @property
    def cgroup_path(self):
        return f"/sys/fs/cgroup/koder-{self.owner}"

    async def _root_command(self, code):
        result = await self.sandbox.commands.run(
            "/usr/bin/python3 -I -c " + shlex.quote(code),
            user="root",
            envs=dict(_CONTROL_ENV),
            timeout=10,
            request_timeout=15,
        )
        if result.exit_code:
            raise BackendControlError("E2B trusted process-domain operation failed")
        return result

    async def _proxy_report(self, code, expected):
        result = await self._root_command(code)
        try:
            report = json.loads(result.stdout)
        except (TypeError, ValueError):
            raise BackendControlError("E2B proxy returned invalid enforcement evidence") from None
        if isinstance(report, dict) and isinstance(report.get("error"), str):
            raise BackendControlError("E2B ForcedProxy: " + report["error"])
        if report != expected:
            raise BackendControlError("E2B proxy did not confirm the requested boundary")

    async def _proxy_firewall(self, action):
        ip, port = self.proxy_endpoint
        await self._proxy_report(
            f"action={action!r}\nproxy_ip={ip!r}\nproxy_port={port!r}\n"
            f"workload_user={WORKLOAD_USER!r}\n" + _PROXY_FIREWALL,
            {"proxy": f"{ip}:{port}"},
        )

    async def _proxy_material(self, action):
        certificate = self._proxy_ca
        curlrc = f"proxy-cacert = {self.proxy_ca_path}\ncacert = {self.proxy_ca_path}\n".encode()
        expected = {"ca_sha256": hashlib.sha256(certificate).hexdigest()}
        code = (
            "import json,os\nfrom pathlib import Path\n"
            "def owned(path):\n"
            " for p in (path,*path.parents):\n"
            "  metadata=p.lstat()\n"
            "  if p.is_symlink() or metadata.st_uid != 0 or metadata.st_mode & 0o022:\n"
            "   raise RuntimeError('proxy control path is not root-owned: '+str(p))\n"
            "def run():\n"
            f" owned(Path({self.launcher_path!r}))\n"
            f" directory=Path({self.proxy_curl_home!r})\n"
            " owned(directory.parent)\n"
            + (" directory.mkdir(mode=0o755)\n" if action == "install" else "")
            + " owned(directory)\n"
            f" for path,content in ((Path({self.proxy_ca_path!r}),{certificate!r}),"
            f"(directory/'.curlrc',{curlrc!r})):\n"
            + (
                "  fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o444)\n"
                "  with os.fdopen(fd,'wb') as stream:stream.write(content)\n"
                if action == "install"
                else ""
            )
            + "  owned(path)\n"
            "  with path.open('rb') as stream:actual=stream.read(len(content)+1)\n"
            "  if actual != content:raise RuntimeError('proxy public trust material differs')\n"
            f" return {expected!r}\n"
            "try:print(json.dumps(run()))\n"
            "except (OSError,RuntimeError) as error:print(json.dumps({'error':str(error)}))\n"
        )
        await self._proxy_report(code, expected)

    async def prepare_proxy(self):
        if self.proxy_relay:
            # No interface reaches the host; only the public CA and curl trust are needed.
            await self._proxy_material("install")
            self._transport_verified = True
            return
        await self._proxy_firewall("install")
        await self._proxy_material("install")
        ip, port = self.proxy_endpoint
        # No proxy authentication is sent: the guest must trust this generation's
        # public CA and receive the proxy's unauthenticated 407 challenge.
        command = [
            "/usr/bin/python3",
            "-I",
            self.launcher_path,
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
        ]
        await self._proxy_report(
            "import json,subprocess\n"
            "try:\n"
            f" result=subprocess.run({command!r},env={_CONTROL_ENV!r},capture_output=True,text=True,timeout=5)\n"
            " if result.returncode or result.stdout.strip() != '407':\n"
            "  raise RuntimeError('guest could not verify the TLS proxy authentication challenge')\n"
            " print(json.dumps({'challenge':407}))\n"
            "except (OSError,RuntimeError,subprocess.SubprocessError) as error:\n"
            " print(json.dumps({'error':str(error)}))\n",
            {"challenge": 407},
        )
        self._transport_verified = True

    async def _resource_operation(self, action, resources):
        desired = resource_values(resources)
        result = await self._root_command(
            f"group_path={self.cgroup_path!r}\naction={action!r}\ndesired={desired!r}\n"
            + _CGROUP_RESOURCES
        )
        try:
            report = json.loads(result.stdout)
        except (ValueError, TypeError):
            raise BackendControlError(
                "E2B workload cgroup returned invalid limit evidence"
            ) from None
        if isinstance(report, dict) and isinstance(report.get("error"), str):
            raise BackendControlError("E2B workload cgroup: " + report["error"])
        if report != {"limits": desired}:
            raise BackendControlError("E2B workload cgroup did not confirm requested limits")
        return report["limits"]

    async def freeze_workload(self, frozen):
        code = (
            "from pathlib import Path;import time;"
            f"p=Path({self.cgroup_path!r});"
            f"(p/'cgroup.freeze').write_text({str(int(frozen))!r});"
            "deadline=time.monotonic()+5;"
            f"exec(\"while 'frozen {int(frozen)}' not in (p/'cgroup.events').read_text():\\n"
            " if time.monotonic()>=deadline: raise RuntimeError('freeze_not_confirmed')\\n"
            ' time.sleep(.02)")'
        )
        await self._root_command(code)

    async def prepare_process_domain(self):
        # pids.max limits fork/clone, but does not reject cgroup migration.
        # Check after joining before admitting workload exec. cpu.max covers
        # fair-class tasks, so do not inherit a privileged realtime scheduler.
        launcher = (
            "import ctypes,os,pwd,resource,sys\n"
            f"account=pwd.getpwnam({WORKLOAD_USER!r})\n"
            f"with open({self.cgroup_path + '/cgroup.procs'!r},'w') as f:f.write(str(os.getpid()))\n"
            f"group={self.cgroup_path!r}\n"
            "try:\n"
            " with open(group+'/pids.max') as f:maximum=f.read().strip()\n"
            "except FileNotFoundError:maximum='max'\n"
            "if maximum != 'max':\n"
            " with open(group+'/pids.current') as f:current=int(f.read())\n"
            " if current>int(maximum):raise RuntimeError('workload PID limit reached')\n"
            "if account.pw_uid == 0: raise RuntimeError('root workload forbidden')\n"
            "os.sched_setscheduler(0,os.SCHED_OTHER,os.sched_param(0))\n"
            "resource.setrlimit(resource.RLIMIT_RTPRIO,(0,0))\n"
            "if ctypes.CDLL(None,use_errno=True).prctl(38,1,0,0,0): raise OSError('no_new_privs')\n"
            "os.setgroups([]);os.setgid(account.pw_gid);os.setuid(account.pw_uid)\n"
            "os.execvp(sys.argv[1],sys.argv[1:])\n"
        )
        relay_launcher = (
            "import ctypes,os,pwd,sys\n"
            "account=pwd.getpwnam('koder-relay')\n"
            "if account.pw_uid == 0: raise RuntimeError('root relay forbidden')\n"
            "if ctypes.CDLL(None,use_errno=True).prctl(38,1,0,0,0): raise OSError('no_new_privs')\n"
            "os.setgroups([]);os.setgid(account.pw_gid);os.setuid(account.pw_uid)\n"
            "os.environ['HOME']='/nonexistent'\n"
            "os.execvp(sys.argv[1],sys.argv[1:])\n"
        )
        self.relay_launcher_path = "/root/koder-control/launch-relay.py"
        code = (
            "from pathlib import Path;import pwd,subprocess;"
            f"name={WORKLOAD_USER!r};"
            "exec(\"try:pwd.getpwnam(name)\\nexcept KeyError:subprocess.run(['/usr/sbin/useradd','--create-home','--shell','/bin/sh',name],check=True)\");"
            "exec(\"try:pwd.getpwnam('koder-relay')\\nexcept KeyError:subprocess.run(['/usr/sbin/useradd','--system','--shell','/sbin/nologin','--home-dir','/nonexistent','koder-relay'],check=True)\");"
            "uid=pwd.getpwnam(name).pw_uid;ruid=pwd.getpwnam('koder-relay').pw_uid;assert uid != 0 and ruid != 0 and ruid != uid;"
            "exec(\"for status in Path('/proc').glob('[0-9]*/status'):\\n"
            " try: lines=status.read_bytes().splitlines()\\n"
            " except FileNotFoundError: continue\\n"
            " for line in lines:\\n"
            "  if line.startswith(b'Uid:') and uid in map(int,line.split()[1:]):\\n"
            "   raise RuntimeError('workload_user_has_existing_processes')\")"
        )
        await self._root_command(code)
        await self._resource_operation("create", self.plan.config.limits.resources)
        await run_process_domain(
            self._root_command, action="preflight", path=self.cgroup_path, provider="E2B"
        )
        await self._root_command(
            "from pathlib import Path;"
            f"p=Path({self.launcher_path!r});p.parent.mkdir(mode=0o700,exist_ok=True);"
            f"p.write_text({launcher!r});p.chmod(0o700);"
            f"r=Path({self.relay_launcher_path!r});r.write_text({relay_launcher!r});r.chmod(0o700)"
        )

    async def command_running(self, workspace, process_id):
        session = await workspace.start()
        entry = session._inner._pty_processes.get(process_id)
        if entry is None:
            return False
        return not entry.output_closed.is_set()

    async def apply_limits(self, new_plan):
        if (
            new_plan.backend != self.plan.backend
            or new_plan.network_path != self.plan.network_path
            or new_plan.config.network.proxy_route != self.plan.config.network.proxy_route
        ):
            raise BackendControlError("changing E2B backend transport requires a new generation")
        old, resources = self.plan.config.limits.resources, new_plan.config.limits.resources
        for name in ("cpu", "memory_mib", "pids"):
            previous, desired = getattr(old, name), getattr(resources, name)
            if previous is not None and (desired is None or desired > previous):
                raise BackendControlError(f"resource update would widen {name}")
        if self.sandbox is None:
            raise BackendControlError("resource update requires a created E2B workspace")
        if self.control is None or self.control.phase != Phase.SEALING:
            raise BackendControlError("E2B resource update requires closed command admission")
        await self._resource_operation("tighten", resources)
        self.plan = new_plan
        self._lease_wake.set()

    async def terminate(self, client, session):
        from e2b import SandboxNotFoundException

        self._stopping = True
        self._lease_wake.set()
        if self.sandbox is None:
            return StopResult("unconfirmed", "E2B-resource-identity-unavailable")
        try:
            await self.allocation_context()
            await self.sandbox.kill(request_timeout=5, retries=0)
            try:
                await self.sandbox.get_info(request_timeout=5, retries=0)
            except SandboxNotFoundException:
                return StopResult("confirmed-deleted", "E2B-native-kill-confirmed")
        except SandboxNotFoundException:
            return StopResult("confirmed-deleted", "E2B-resource-absent")
        except Exception:
            pass
        return StopResult("unconfirmed", "E2B-native-kill-unconfirmed")

    async def terminate_by_owner(self, owner, *, creation_settled=False, expected_context=None):
        from e2b import AsyncSandbox, SandboxNotFoundException, SandboxQuery

        context = await self.allocation_context()
        if not expected_context or context != expected_context:
            return StopResult("unconfirmed", "E2B-account-context-mismatch")
        pages = AsyncSandbox.list(
            query=SandboxQuery(metadata={_OWNER_KEY: owner}), request_timeout=5, retries=0
        )
        observed = False
        while pages.has_next:
            for item in await pages.next_items():
                if (item.metadata or {}).get(_OWNER_KEY) != owner:
                    raise BackendControlError("E2B ownership lookup returned a different owner")
                observed = True
                await AsyncSandbox.kill(item.sandbox_id, request_timeout=5, retries=0)
                try:
                    await AsyncSandbox.get_info(item.sandbox_id, request_timeout=5, retries=0)
                except SandboxNotFoundException:
                    continue
                return StopResult("unconfirmed", "E2B-owned-resource-still-present")
        return StopResult(
            "confirmed-deleted" if observed or creation_settled else "unconfirmed",
            "E2B-owner-absent" if observed or creation_settled else "E2B-create-unsettled",
        )

    async def aclose(self):
        self._stopping = True
        self._lease_wake.set()
        task = self._lease_task
        if task is not None and task is not asyncio.current_task():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

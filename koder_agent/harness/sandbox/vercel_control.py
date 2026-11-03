"""Owned Vercel execution sessions with native network policy and bounded leases."""

from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import json
import math
import os
import tarfile
import time
import uuid
from contextvars import ContextVar
from dataclasses import replace
from datetime import timedelta
from pathlib import Path, PurePosixPath

from agents.extensions.sandbox.vercel._provider import (
    _RUNTIME_IMAGES,
    ProviderSandbox,
    _CommandResult,
)
from agents.extensions.sandbox.vercel.sandbox import (
    VercelSandboxClient,
    VercelSandboxSession,
    VercelSandboxSessionState,
    _resolve_manifest_root,
)
from agents.sandbox.entries import Dir, File, LocalDir, LocalFile
from agents.sandbox.errors import ExecTimeoutError
from agents.sandbox.snapshot import resolve_snapshot
from agents.sandbox.types import ExecResult
from agents.sandbox.util.tar_utils import validate_tarfile

from koder_agent.utils.async_tasks import await_owned_task, run_sync_owned

from .backend_control import (
    BackendControlError,
    BackendExecutionIdentity,
    validate_bounded_read_limits,
)
from .control import ExecutionPlan, Phase, StopResult
from .enforcement import PolicyEnforcement, sandbox_policy_digest
from .process_domain import join_source, process_domain_path, run_process_domain

WORKLOAD_USER = "koder-workload"
_OWNER_TAG = "koder_workspace_generation"
_CONTROL_ENV = {
    "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
    "HOME": "/root",
    "LANG": "C.UTF-8",
    "PYTHONSAFEPATH": "1",
    "PYTHONNOUSERSITE": "1",
}


def credential_provider_context(policy):
    """Resolve local account selectors before native-secret approval or Vault reads."""
    from vercel.oidc.credentials import get_credentials

    from .provider_options import resolve_environment_references
    from .registry import _vercel_scope

    scope = _vercel_scope()
    options = resolve_environment_references(policy.raw.get("clientOptions", {}))
    resolved = get_credentials(
        token=os.environ.get("VERCEL_TOKEN"),
        project_id=options.get("project_id", scope["project_id"]),
        team_id=options.get("team_id", scope["team_id"]),
    )
    return {"project_id": resolved.project_id, "team_id": resolved.team_id}


def native_credential_header_names(plan, stage, policy):
    from .authority import credential_grants

    phase = "setup" if stage is plan.config.network.setup else "run"
    names = {}
    for binding in plan.config.credentials:
        if binding.delivery != "provider_native":
            continue
        for granted_phase, host, position in credential_grants(binding, plan.authority_bounds):
            if granted_phase == phase and position == "auth" and host in policy.allow:
                names.setdefault(host, {"host"}).add(binding.auth.header.lower())
    return names


def _intersect_subnets(left, right):
    return tuple(
        dict.fromkeys(
            first if first.subnet_of(second) else second
            for first in left
            for second in right
            if first.version == second.version and first.overlaps(second)
        )
    )


def _subtract_subnets(networks, denied):
    for exclusion in denied:
        remaining = []
        for network in networks:
            if network.version != exclusion.version or not network.overlaps(exclusion):
                remaining.append(network)
            elif not network.subnet_of(exclusion):
                remaining.extend(network.address_exclude(exclusion))
        networks = tuple(remaining)
    return networks


def native_network_policy(plan, stage):
    """Compile only dimensions the native readback can confirm exactly."""
    from vercel.sandbox import NetworkPolicy, NetworkPolicySubnets

    from .authority import require_native_authority

    if plan.network_path == "HostToolsOnly" or stage.mode == "disabled":
        return NetworkPolicy.deny_all()
    if plan.network_path != "NativeRestricted":
        raise BackendControlError("Vercel supports HostToolsOnly or NativeRestricted networking")
    phase = "setup" if stage is plan.config.network.setup else "run"
    stages = (stage, *(getattr(bound.config.network, phase) for bound in plan.authority_bounds))
    if not require_native_authority(plan, phase):
        return NetworkPolicy.deny_all()
    if any(item.rules for item in stages):
        raise BackendControlError(
            "Vercel native policy cannot confirm Koder request budgets or fine-grained rules"
        )
    if any(item.mode == "enabled" and item.denied_hosts for item in stages):
        raise BackendControlError("Vercel allow-all cannot enforce a host deny list")
    restricted = tuple(item for item in stages if item.mode == "restricted")
    if not restricted:
        return NetworkPolicy.allow_all()
    denied_hosts = {host for item in restricted for host in item.denied_hosts}
    if denied_hosts and any(item.subnets and item.subnets.allow for item in restricted):
        raise BackendControlError("Vercel raw subnet grants cannot enforce a host deny list")
    hosts = set.intersection(*(set(item.allowed_hosts) for item in restricted)) - denied_hosts
    ranges = [
        tuple(ipaddress.ip_network(value) for value in item.subnets.allow) if item.subnets else ()
        for item in restricted
    ]
    denied = tuple(
        dict.fromkeys(
            ipaddress.ip_network(value)
            for item in restricted
            if item.subnets
            for value in item.subnets.deny
        )
    )
    allowed = ranges[0]
    for bounds in ranges[1:]:
        allowed = _intersect_subnets(allowed, bounds)
    # (domain OR CIDR) AND each ancestor can require a domain AND CIDR.
    # Native rules cannot express that cross term; never widen it to an OR.
    for host in set.union(*(set(item.allowed_hosts) for item in restricted)) - hosts - denied_hosts:
        cross = None
        for item, bounds in zip(restricted, ranges, strict=True):
            if host not in item.allowed_hosts:
                cross = bounds if cross is None else _intersect_subnets(cross, bounds)
        if _subtract_subnets(cross or (), (*allowed, *denied)):
            raise BackendControlError(
                "Vercel native policy cannot represent this domain/subnet authority intersection"
            )
    subnets = None
    if any(item.subnets is not None for item in restricted):
        subnets = NetworkPolicySubnets(
            allow=tuple(str(value) for value in allowed),
            deny=tuple(str(value) for value in denied),
        )
    return NetworkPolicy.custom({host: () for host in sorted(hosts)}, subnets=subnets)


def resource_options(resources):
    if resources.pids is not None:
        raise BackendControlError("Vercel has no per-sandbox PID limit")
    if resources.cpu is not None and not float(resources.cpu).is_integer():
        raise BackendControlError("Vercel CPU limits require integer vCPUs")
    return {
        **({"vcpus": int(resources.cpu)} if resources.cpu is not None else {}),
        **({"memory": resources.memory_mib} if resources.memory_mib is not None else {}),
    }


def prepare_vercel_plan(policy, config, prepared_plan=None):
    """Select native policy or deny-all host tools without changing legacy paths."""
    if policy.raw.get("runAs") not in (None, WORKLOAD_USER):
        raise BackendControlError("Vercel version 1 requires its owned koder-workload identity")
    if policy.raw.get("exposedPorts"):
        raise BackendControlError("Vercel controlled workspaces do not expose public ports")
    if config.network.transport == "proxy":
        raise BackendControlError("Vercel has no configured guest route to Koder ForcedProxy")
    if any(binding.kind == "sandbox_env" for binding in config.credentials):
        raise BackendControlError(
            "Vercel native networking does not provide phase credential injection"
        )
    if any(
        step.kind == "command" and step.network == "proxy"
        for step in (
            *config.bootstrap,
            *(step for package in config.capabilities for step in package.setup),
        )
    ):
        raise BackendControlError("Vercel cannot run a command requiring Koder ForcedProxy")
    if config.network.gateway_rules:
        raise BackendControlError("Vercel native networking cannot expose Koder gateway routes")
    for binding in config.credentials:
        if binding.delivery != "provider_native":
            continue
        if config.network.transport != "native":
            raise BackendControlError(
                "provider_native credentials require explicit native transport"
            )
        if binding.auth is None or binding.auth.type not in {"bearer", "basic", "header"}:
            raise BackendControlError(
                "Vercel native injection supports static bearer/basic/header credentials"
            )
        for phase in binding.phases:
            if getattr(config.network, phase).mode != "restricted":
                raise BackendControlError(
                    "Vercel native credentials require restricted phase networking"
                )
    path = (
        "HostToolsOnly"
        if config.network.transport == "host_tools"
        or config.network.transport == "auto"
        and config.network.setup.mode == config.network.run.mode == "disabled"
        else "NativeRestricted"
    )
    if prepared_plan is not None:
        path = prepared_plan.network_path
    plan = (
        replace(prepared_plan, config=config, network_path=path)
        if prepared_plan is not None
        else ExecutionPlan("vercel", sandbox_policy_digest(policy), config, path)
    )
    adapter = VercelBackendControl(plan)
    adapter.check_required_capabilities()
    return plan, adapter


def _validate_archive(stream):
    stream.seek(0)
    with tarfile.open(fileobj=stream, mode="r:*") as archive:
        validate_tarfile(archive, allow_external_symlink_targets=False)
        if any(member.mode & 0o6000 for member in archive.getmembers()):
            raise BackendControlError("Vercel workspace archives cannot contain setuid files")
    stream.seek(0)


class _ControlledProvider(ProviderSandbox):
    def __init__(self, client, sandbox, adapter):
        super().__init__(client, sandbox)
        self.adapter = adapter
        self.file_user = ContextVar("vercel_file_user", default="root")

    async def run_command(
        self, command, args=None, *, cwd=None, env=None, sudo=False, timeout=None
    ):
        process = None
        try:
            async with asyncio.timeout(timeout):
                process = await self._session.create_process(
                    command, args, cwd=cwd, env=dict(_CONTROL_ENV), sudo=True, kill_after=timeout
                )
                stdout, stderr = await process.communicate()
        except BaseException:
            try:
                if process is not None:
                    await await_owned_task(asyncio.create_task(process.kill()))
            finally:
                await await_owned_task(asyncio.create_task(self.adapter.seal(None)))
            raise
        return _CommandResult(process.returncode, stdout or "", stderr or "")

    async def read_file(self, path):
        from vercel.sandbox import SandboxPathNotFoundError

        try:
            return await self._session.as_user(self.file_user.get()).fs.read_bytes(path)
        except SandboxPathNotFoundError:
            return None

    async def iter_file(self, path, *, chunk_size):
        async def chunks():
            async with self._session.as_user(self.file_user.get()).fs.open(path, "rb") as reader:
                while data := await reader.read(chunk_size):
                    yield data

        return chunks()

    async def write_files(self, files):
        async with self._session.as_user(self.file_user.get()).fs.batch() as batch:
            for item in files:
                batch.write_bytes(item["path"], item["content"])


class _ControlledSession(VercelSandboxSession):
    def should_provision_manifest_accounts_on_resume(self):
        if self.state.manifest.groups or any(
            user.name != WORKLOAD_USER for user in self.state.manifest.users
        ):
            raise BackendControlError(
                "Vercel controlled manifests require the owned workload account"
            )
        return False

    def _user(self, user):
        name = getattr(user, "name", user) or "root"
        if name not in {"root", "0", WORKLOAD_USER}:
            raise BackendControlError("Vercel operation selected an unowned execution identity")
        return "root" if name == "0" else name

    def _reject_user_arg(self, *, op, user):
        self._user(user)

    def _prepare_exec_command(self, *command, shell, user):
        argv = super()._prepare_exec_command(*command, shell=shell, user=None)
        if self._user(user) == WORKLOAD_USER:
            return ["/usr/bin/python3", "-I", self._sandbox.adapter.launcher_path, *argv]
        return argv

    async def _ensure_sandbox(self, *, source=None):
        if self._sandbox is None or source is not None:
            raise BackendControlError("Vercel compute requires an explicit controlled allocation")
        return self._sandbox

    async def _exec_internal(self, *command, timeout=None):
        try:
            result = await self._sandbox.run_command(
                str(command[0]),
                [str(value) for value in command[1:]],
                cwd=self.state.manifest.root,
                timeout=timeout,
            )
            return ExecResult(
                stdout=(await result.stdout()).encode(),
                stderr=(await result.stderr()).encode(),
                exit_code=result.exit_code,
            )
        except TimeoutError as error:
            raise ExecTimeoutError(command=list(command), timeout_s=timeout, cause=error) from error

    async def read(self, path, *, user=None):
        token = self._sandbox.file_user.set(self._user(user))
        try:
            return await super().read(path, user=user)
        finally:
            self._sandbox.file_user.reset(token)

    async def write(self, path, data, *, user=None):
        token = self._sandbox.file_user.set(self._user(user))
        try:
            await super().write(path, data, user=user)
        finally:
            self._sandbox.file_user.reset(token)

    async def _stop_attached_sandbox(self):
        result = await self._sandbox.adapter.terminate(None, None)
        if result.status != "confirmed-deleted":
            raise BackendControlError("Vercel shutdown was not confirmed")


class _ControlledVercelClient(VercelSandboxClient):
    def __init__(self, original, adapter, options):
        super().__init__(
            token=original._token,
            project_id=options.project_id or original._project_id,
            team_id=options.team_id or original._team_id,
            instrumentation=original._instrumentation,
            dependencies=original._dependencies,
        )
        self.adapter, self.options = adapter, options

    async def create(self, *, manifest, options, snapshot=None):
        manifest = _resolve_manifest_root(manifest)
        self._validate_manifest_for_create(manifest)
        snapshot = resolve_snapshot(snapshot, uuid.uuid4().hex)
        if await snapshot.restorable(dependencies=self._dependencies):
            stream = await snapshot.restore(dependencies=self._dependencies)
            try:
                await run_sync_owned(_validate_archive, stream)
            finally:
                stream.close()
        adapter = self.adapter
        adapter.workload_environment = {
            "HOME": f"/home/{WORKLOAD_USER}",
            **(options.env or {}),
            **(await manifest.environment.resolve()),
        }
        await adapter.allocation_context()
        provider = await adapter.allocate(options)
        try:
            await adapter.prepare_process_domain()
            state = VercelSandboxSessionState(
                session_id=uuid.uuid4(),
                manifest=manifest,
                snapshot=snapshot,
                sandbox_id=provider.sandbox_id,
                sandbox_name=provider.sandbox_name,
                project_id=adapter._context["project_id"],
                team_id=adapter._context["team_id"],
                runtime=options.runtime,
                resources=options.resources,
                timeout_ms=adapter.lease_seconds() * 1000,
                env={},
                network_policy="deny-all",
                workspace_persistence="tar",
            )
            inner = _ControlledSession.from_state(state, sandbox=provider, token=self._token)
            session = self._wrap_session(inner, instrumentation=self._instrumentation)
            await adapter.verify_session(session)
            adapter.start_lease()
            return session
        except BaseException:
            await adapter.terminate(self, None)
            raise

    async def resume(self, state):
        state.assert_path_grants_rebound()
        adapter = self.adapter
        context = adapter.recovery_context
        if (
            not context
            or context["sandbox_name"] != state.sandbox_name
            or context.get("sandbox_id") != state.sandbox_id
            or state.workspace_persistence != "tar"
            or not await state.snapshot.restorable(dependencies=self._dependencies)
        ):
            raise BackendControlError("Vercel recovery requires its owned workspace tar receipt")
        result = await adapter.terminate_by_owner(
            context["owner"], creation_settled=True, expected_context=context
        )
        if result.status != "confirmed-deleted":
            raise BackendControlError("Vercel recovery could not confirm old resource deletion")
        return await self.create(
            manifest=state.manifest, options=self.options, snapshot=state.snapshot
        )

    async def delete(self, session):
        result = await self.adapter.terminate(self, session)
        if result.status != "confirmed-deleted":
            raise BackendControlError("Vercel deletion was not confirmed")
        return session


class VercelBackendControl:
    client_environment = {}
    execution_identity = BackendExecutionIdentity(WORKLOAD_USER, "root")

    def __init__(self, plan):
        self.plan, self.owner = plan, uuid.uuid4().hex
        self.control = self.client = self.sandbox = self.original = None
        self.allocation_started = False
        self.workload_environment = {}
        self._context = self.recovery_context = None
        self._project_id = self._team_id = None
        self.options = None
        self._native_window = 60
        self._lease_task = None
        self._lease_wake = asyncio.Event()
        self._update_lock = asyncio.Lock()
        self._revoke_task = None
        self._remove_revoker = None
        self._stopping = False
        self.launcher_path = "/root/koder-control/launch.py"

    @staticmethod
    def name_for(owner):
        return "koder-" + hashlib.sha256(owner.encode()).hexdigest()[:32]

    def check_required_capabilities(self, *, workspace_stdio=False):
        if self.plan.network_path not in {"HostToolsOnly", "NativeRestricted"}:
            raise BackendControlError("Vercel network path is unsupported")
        resource_options(self.plan.config.limits.resources)
        for stage in (self.plan.config.network.setup, self.plan.config.network.run):
            native_network_policy(self.plan, stage)

    async def prepare_stdio(self, workspace, *, cwd, user=None, env=None):
        from .vercel_stdio import VercelStdioProcess

        if getattr(user, "name", user) not in {None, WORKLOAD_USER}:
            raise BackendControlError("Vercel stdio requires the owned workload user")
        admission = self.control.capture()
        session = await workspace.start()
        await self.verify_session(session)
        path = await session._inner._validate_path_access(Path(cwd))
        self.control.recheck(admission)
        return VercelStdioProcess(self, session, cwd=str(path), env=dict(env or {}))

    def configure(self, client, options, manifest):
        self.check_required_capabilities()
        if any(
            type(entry) not in {Dir, File, LocalDir, LocalFile}
            for _, entry in manifest.iter_entries()
        ):
            raise BackendControlError(
                "Vercel active manifest entries require controlled materialization"
            )
        root = PurePosixPath(_resolve_manifest_root(manifest).root)
        if not root.is_relative_to("/vercel/sandbox") or ".." in root.parts:
            raise BackendControlError("Vercel workspace must remain under /vercel/sandbox")
        if (
            options.exposed_ports
            or options.workspace_persistence != "tar"
            or options.allow_s3_credential_exposure
        ):
            raise BackendControlError(
                "Vercel control requires tar persistence without mounts or ports"
            )
        if options.network_policy not in (None, "deny-all"):
            raise BackendControlError("Vercel native policy must come from the execution plan")
        if options.timeout_ms is not None:
            if options.timeout_ms < 1000:
                raise BackendControlError("Vercel native timeout must be at least one second")
            self._native_window = min(self._native_window, options.timeout_ms // 1000)
        resources = resource_options(self.plan.config.limits.resources)
        if options.resources and options.resources != resources:
            raise BackendControlError("Vercel resource options must match the execution plan")
        if (options.runtime or "node24") not in _RUNTIME_IMAGES:
            raise BackendControlError("Vercel runtime is not supported by the installed SDK")
        self.options = options.model_copy(
            update={"resources": resources or None, "network_policy": "deny-all"}
        )
        self.original = client
        self._project_id = options.project_id or client._project_id
        self._team_id = options.team_id or client._team_id
        return _ControlledVercelClient(client, self, self.options), self.options

    def bind_control(self, control):
        self.control, self.owner = control, control.identity.generation
        self._remove_revoker = control.add_revoker(self._revoke)

    def _revoke(self):
        if self.sandbox is None or self._stopping:
            return
        if self._revoke_task is None or self._revoke_task.done():
            self._revoke_task = asyncio.create_task(
                self._close_native_access(), name="vercel-revoke"
            )
            self._revoke_task.add_done_callback(
                lambda task: None if task.cancelled() else task.exception()
            )

    async def _close_native_access(self):
        from vercel.sandbox import NetworkPolicy

        try:
            async with self._update_lock:
                await await_owned_task(
                    asyncio.create_task(
                        self.sandbox._session.update_network_policy(NetworkPolicy.deny_all()),
                        name="vercel-owned-deny",
                    )
                )
                await self.sandbox._session.refresh()
                actual = self.sandbox._session.network_policy
                if actual is None or actual.mode != "deny-all" or actual.injection_rules:
                    raise BackendControlError("Vercel native revocation was not confirmed")
                await self.seal(None)
        except BaseException:
            await self.terminate(None, None)
            raise

    async def allocation_context(self):
        from vercel.oidc.credentials import get_credentials
        from vercel.sandbox import SandboxClient, SandboxCredentials, SandboxServiceOptions

        resolved = get_credentials(
            token=self.original._token if self.original else None,
            project_id=self._project_id,
            team_id=self._team_id,
        )
        context = {
            "project_id": resolved.project_id,
            "team_id": resolved.team_id,
            "credential_fingerprint": hashlib.sha256(resolved.token.encode()).hexdigest(),
        }
        if self._context is not None and self._context != context:
            raise BackendControlError("Vercel account changed during the owned allocation")
        if self.client is None:

            async def credentials():
                return SandboxCredentials(
                    token=resolved.token, project_id=resolved.project_id, team_id=resolved.team_id
                )

            self.client = SandboxClient.create(
                options=SandboxServiceOptions(credentials_factory=credentials)
            )
        self._context = context
        return {
            **context,
            "owner": self.owner,
            "sandbox_name": self.name_for(self.owner),
        }

    def allocation_identity(self):
        return {} if self.sandbox is None else {"sandbox_id": self.sandbox.sandbox_id}

    def allocation_context_hint(self):
        if self._context is None:
            return {}
        return {
            **self._context,
            "owner": self.owner,
            "sandbox_name": self.name_for(self.owner),
        }

    async def allocate(self, options):
        from vercel.sandbox import SandboxResources

        if self._stopping:
            raise BackendControlError("Vercel allocation was revoked before creation")

        async def create():
            self.allocation_started = True
            async with asyncio.timeout(min(45, self.lease_seconds())):
                native = await self.client.create_sandbox(
                    name=self.name_for(self.owner),
                    image=_RUNTIME_IMAGES[options.runtime or "node24"],
                    execution_time_limit=timedelta(seconds=self.lease_seconds()),
                    resources=SandboxResources(**(options.resources or {})),
                    persistent=False,
                    network_policy=self.network_policy(),
                    env=dict(_CONTROL_ENV),
                    tags={_OWNER_TAG: self.owner},
                    destroy=False,
                )
            self.sandbox = _ControlledProvider(self.client, native, self)
            return self.sandbox

        return await await_owned_task(asyncio.create_task(create(), name="vercel-owned-create"))

    def network_policy(self):
        from vercel.sandbox import NetworkPolicy

        phase = self.control.phase if self.control is not None else Phase.STARTING
        if phase not in {Phase.RUN, Phase.SETUP}:
            return NetworkPolicy.deny_all()
        if (
            phase == Phase.RUN
            and any(
                binding.delivery == "provider_native" for binding in self.plan.config.credentials
            )
            and not self.control._run_committed
        ):
            # RUN is persisted before admission commits. The existing subsequent
            # phase-access save installs credentials once capture() is valid.
            return NetworkPolicy.deny_all()
        stage = (
            self.plan.config.network.setup if phase == Phase.SETUP else self.plan.config.network.run
        )
        return native_network_policy(self.plan, stage)

    def lease_seconds(self):
        remaining = self._native_window
        if self.control is not None:
            lease = self.control.remaining_lease_seconds()
            if lease is not None:
                remaining = min(remaining, lease)
        seconds = math.floor(remaining)
        if seconds < 1:
            raise BackendControlError("Vercel workspace deadline expired")
        return seconds

    async def _verify_native(self):
        native, execution = self.sandbox._sandbox, self.sandbox._session
        await execution.refresh()
        current = await self.client.get_sandbox(name=self.name_for(self.owner))
        if (
            current.name != self.name_for(self.owner)
            or (current.tags or {}).get(_OWNER_TAG) != self.owner
            or current.project_id != self._context["project_id"]
            or current.image != _RUNTIME_IMAGES[self.options.runtime or "node24"]
            or current.current_session_id != execution.id
            or str(execution.status) != "running"
            or current.persistent is not False
            or any(not route.system for route in current.routes)
        ):
            raise BackendControlError("Vercel execution ownership/lifecycle was not confirmed")
        expected, actual = self.network_policy(), execution.network_policy
        phase = self.control.phase if self.control is not None else Phase.STARTING
        stage = (
            self.plan.config.network.setup if phase == Phase.SETUP else self.plan.config.network.run
        )
        expected_headers = native_credential_header_names(self.plan, stage, expected)
        if (
            actual is None
            or actual.mode != expected.mode
            or set(actual.allowed_domains) != set(expected.allow)
            or actual.subnets != expected.subnets
            or sorted(
                (
                    rule.domain,
                    tuple(sorted(name.lower() for name in rule.header_names)),
                    rule.match_dimensions,
                )
                for rule in actual.injection_rules
            )
            != sorted((host, tuple(sorted(names)), ()) for host, names in expected_headers.items())
            or actual.forward_rules
            or actual.response_rules
        ):
            raise BackendControlError("Vercel native network policy was not confirmed")
        resources = resource_options(self.plan.config.limits.resources)
        if any(getattr(execution, key) != value for key, value in resources.items()):
            raise BackendControlError("Vercel resource limits were not confirmed")
        if execution.started_at is None or execution.execution_time_limit is None:
            raise BackendControlError("Vercel native expiry is missing")
        end = execution.started_at / 1000 + execution.execution_time_limit.total_seconds()
        if not time.time() < end <= time.time() + self.lease_seconds() + 2:
            raise BackendControlError("Vercel native expiry exceeds its owned lease")
        return native, execution

    async def verify_session(self, session):
        if session.state.sandbox_id != self.sandbox.sandbox_id:
            raise BackendControlError("Vercel workspace has a different execution session")
        _, execution = await self._verify_native()
        return (
            PolicyEnforcement(
                "compute network",
                "backend",
                "Vercel execution-scoped native policy",
                requested=self.plan.network_path,
                effective=self.plan.network_path,
                executor="vercel",
                evidence=("native policy readback",)
                + (
                    (
                        "header injection: update acknowledgment and redacted names; values are not returned",
                    )
                    if execution.network_policy.injection_rules
                    else ()
                ),
            ),
            PolicyEnforcement(
                "compute resources",
                "backend",
                "Vercel creation-time vCPU and memory",
                effective={"cpu": execution.vcpus, "memory_mib": execution.memory},
                executor="vercel",
            ),
            PolicyEnforcement(
                "native expiry",
                "backend",
                "Vercel finite execution lease",
                effective=execution.execution_time_limit.total_seconds(),
                executor="vercel",
            ),
        )

    async def verify(self, workspace):
        return await self.verify_session(await workspace.start())

    async def control_updated(self, record):
        if self.sandbox is None or self._stopping:
            return
        if self._revoke_task is not None and self._revoke_task is not asyncio.current_task():
            await asyncio.shield(self._revoke_task)
            self._revoke_task = None
        try:
            async with self._update_lock:
                policy = self.network_policy()
                phase = self.control.phase if self.control is not None else Phase.STARTING
                stage = (
                    self.plan.config.network.setup
                    if phase == Phase.SETUP
                    else self.plan.config.network.run
                )
                names = native_credential_header_names(self.plan, stage, policy)
                access = None
                if names:
                    from vercel.sandbox import (
                        NetworkPolicy,
                        NetworkPolicyRule,
                        NetworkPolicyTransform,
                    )

                    from .credential_approval import require_provider_credential_consent

                    require_provider_credential_consent(self.control, self._context)
                    headers, access = await self.control._registry.egress.native_credential_headers(
                        self.control
                    )
                    policy = NetworkPolicy.custom(
                        {
                            host: (
                                NetworkPolicyRule(
                                    transform=(NetworkPolicyTransform(headers=headers[host]),)
                                ),
                            )
                            if host in names
                            else rules
                            for host, rules in policy.allow.items()
                        },
                        subnets=policy.subnets,
                    )
                    self.control.recheck(access.admission)
                try:
                    await await_owned_task(
                        asyncio.create_task(
                            self.sandbox._session.update_network_policy(policy),
                            name="vercel-owned-policy",
                        )
                    )
                finally:
                    # Authored headers exist only across the awaited provider mutation.
                    del policy
                    if access is not None:
                        headers.clear()
                if access is not None:
                    self.control.recheck(access.admission)
                    await self.control._registry.egress.prepare_phase_access(self.control)
                    self.control.recheck(access.admission)
                await self._apply_lease()
                await self._verify_native()
        except BaseException as error:
            if self.control is not None:
                self.control.revoke_access("native_policy_unconfirmed")
            stopped = None
            try:
                stopped = await await_owned_task(
                    asyncio.create_task(self.terminate(None, None), name="vercel-policy-stop")
                )
            except Exception:
                # Account/ownership failures must stay locked and must not
                # expose an SDK exception containing the submitted headers.
                pass
            if isinstance(error, asyncio.CancelledError):
                raise
            raise BackendControlError(
                "Vercel native policy update was not confirmed; "
                + (
                    "compute deleted"
                    if stopped and stopped.status == "confirmed-deleted"
                    else "compute stop unconfirmed"
                )
            ) from None
        self._lease_wake.set()

    async def _apply_lease(self):
        execution = self.sandbox._session
        await execution.refresh()
        if execution.started_at is None or execution.execution_time_limit is None:
            raise BackendControlError("Vercel native lease has no start/expiry receipt")
        started = execution.started_at / 1000
        end = started + execution.execution_time_limit.total_seconds()
        desired = time.time() + self.lease_seconds()
        if end > desired + 2:
            # Vercel only extends a running lease; it cannot safely shorten it.
            await execution.stop()
            raise BackendControlError("Vercel stopped because its native lease cannot be shortened")
        increase = math.floor(desired - end)
        if increase >= 1:
            await execution.extend_execution_time_limit(timedelta(seconds=increase))
            await execution.refresh()
            end = started + execution.execution_time_limit.total_seconds()
        if end > desired + 2 or end <= time.time():
            raise BackendControlError("Vercel native expiry was not confirmed")

    def start_lease(self):
        if self.control is not None and self._lease_task is None:
            self._lease_task = asyncio.create_task(self._renew_lease(), name="vercel-native-lease")

    async def _renew_lease(self):
        try:
            while not self._stopping:
                async with self._update_lock:
                    await self._apply_lease()
                self._lease_wake.clear()
                try:
                    await asyncio.wait_for(
                        self._lease_wake.wait(), timeout=max(0.2, self.lease_seconds() / 3)
                    )
                except TimeoutError:
                    pass
        except asyncio.CancelledError:
            raise
        except Exception:
            if not self._stopping:
                await self.control.emergency_stop("native_lease_unconfirmed")

    async def _root_command(self, code):
        result = await self.sandbox._session.run_process(
            "/usr/bin/python3",
            ["-I", "-c", code],
            sudo=True,
            env=dict(_CONTROL_ENV),
            kill_after=10,
            capture_output=True,
            check=False,
        )
        if result.returncode:
            raise BackendControlError("Vercel trusted process-domain operation failed")
        return result

    async def prepare_process_domain(self):
        path = process_domain_path(self.owner)
        await run_process_domain(self._root_command, action="create", path=path, provider="Vercel")
        launcher = (
            "import ctypes,os,pwd,sys\n"
            f"account=pwd.getpwnam({WORKLOAD_USER!r})\n"
            "if account.pw_uid == 0: raise RuntimeError('root workload forbidden')\n"
            + join_source(path)
            + "if ctypes.CDLL(None,use_errno=True).prctl(38,1,0,0,0): raise OSError('no_new_privs')\n"
            "os.setgroups([]);os.setgid(account.pw_gid);os.setuid(account.pw_uid)\n"
            "os.execvp(sys.argv[1],sys.argv[1:])\n"
        )
        await self._root_command(
            "from pathlib import Path;import os,pwd,signal,subprocess;"
            "assert hasattr(os,'pidfd_open') and hasattr(signal,'pidfd_send_signal');"
            f"name={WORKLOAD_USER!r};"
            "exec(\"try:pwd.getpwnam(name)\\nexcept KeyError:subprocess.run(['/usr/sbin/useradd','--create-home','--shell','/bin/sh',name],check=True)\");"
            "assert pwd.getpwnam(name).pw_uid != 0;"
            f"p=Path({self.launcher_path!r});p.parent.mkdir(mode=0o700,exist_ok=True);"
            f"p.write_text({launcher!r});p.chmod(0o700)"
        )

    async def seal(self, workspace):
        await run_process_domain(
            self._root_command,
            action="seal",
            path=process_domain_path(self.owner),
            provider="Vercel",
        )

    async def preparation_environment(self, workspace):
        _, execution = await self._verify_native()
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
            raise BackendControlError("Vercel preparation environment was not confirmed")
        return {
            **environment,
            "image": self.sandbox._sandbox.image,
            "workload_user": WORKLOAD_USER,
            "provider": "vercel",
            "cpu": str(execution.vcpus),
            "memory": str(execution.memory),
        }

    async def read_bounded(self, workspace, path, *, user, max_bytes, timeout):
        validate_bounded_read_limits(max_bytes, timeout)
        async with asyncio.timeout(timeout):
            session = await workspace.start()
            await self.verify_session(session)
            token = self.sandbox.file_user.set(session._inner._user(user))
            try:
                return await session.read_bounded(path, max_bytes=max_bytes)
            finally:
                self.sandbox.file_user.reset(token)

    async def command_running(self, workspace, process_id):
        session = await workspace.start()
        await self.verify_session(session)
        process = await self.sandbox._session.get_process(process_id=str(process_id))
        return process.returncode is None

    async def apply_limits(self, new_plan):
        if new_plan.config.limits.resources != self.plan.config.limits.resources:
            raise BackendControlError("Vercel resource changes require a new controlled allocation")
        native_network_policy(new_plan, new_plan.config.network.run)
        native_network_policy(new_plan, new_plan.config.network.setup)
        self.plan = new_plan
        if self.sandbox is not None:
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
            raise BackendControlError("Vercel recovery allocation belongs to another workspace")
        self.recovery_context = {**allocation["backend_context"], **allocation["resource_ids"]}

    async def terminate(self, client, session):
        self._stopping = True
        self._lease_wake.set()
        if not self.allocation_started and self.sandbox is None:
            return StopResult("confirmed-deleted", "Vercel-not-allocated")
        context = {**(await self.allocation_context()), **self.allocation_identity()}
        return await self.terminate_by_owner(
            self.owner, creation_settled=self.sandbox is not None, expected_context=context
        )

    async def terminate_by_owner(self, owner, *, creation_settled=False, expected_context=None):
        from vercel.sandbox import SandboxApiError

        if self._context is None and expected_context:
            self._project_id = expected_context.get("project_id")
            self._team_id = expected_context.get("team_id")
        context = await self.allocation_context()
        if not expected_context or any(
            expected_context.get(key) != context[key]
            for key in ("project_id", "team_id", "credential_fingerprint")
        ):
            return StopResult("unconfirmed", "Vercel-account-context-mismatch")
        name = self.name_for(owner)
        if expected_context.get("sandbox_name") != name or expected_context.get("owner") != owner:
            return StopResult("unconfirmed", "Vercel-owner-context-mismatch")
        try:
            native = await self.client.get_sandbox(name=name)
            if (
                native.name != name
                or native.project_id != context["project_id"]
                or (native.tags or {}).get(_OWNER_TAG) != owner
            ):
                return StopResult("unconfirmed", "Vercel-resource-owner-mismatch")
            if expected_context.get("sandbox_id") not in (None, native.current_session_id):
                return StopResult("unconfirmed", "Vercel-execution-changed")
            execution = native.current_session
            if execution is not None:
                await execution.stop()
                await execution.refresh()
                if str(execution.status) not in {"stopped", "failed", "aborted"}:
                    return StopResult("unconfirmed", "Vercel-execution-stop-unconfirmed")
            await native.destroy(delete_orphan_snapshots=False)
            try:
                await self.client.get_sandbox(name=name)
            except SandboxApiError as error:
                if error.status_code == 404:
                    return StopResult("confirmed-deleted", "Vercel-owned-resource-deleted")
                raise
            return StopResult("unconfirmed", "Vercel-named-resource-still-present")
        except SandboxApiError as error:
            if error.status_code == 404 and creation_settled:
                return StopResult("confirmed-deleted", "Vercel-owned-resource-absent")
            return StopResult("unconfirmed", "Vercel-allocation-or-delete-unconfirmed")
        except Exception:
            return StopResult("unconfirmed", "Vercel-delete-unconfirmed")

    async def closed_result(self, workspace):
        return await self.terminate(None, None)

    async def aclose(self):
        self._stopping = True
        self._lease_wake.set()
        task = self._lease_task
        if task is not None and task is not asyncio.current_task():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        if self._remove_revoker is not None:
            self._remove_revoker()
            self._remove_revoker = None
        if self._revoke_task is not None and self._revoke_task is not asyncio.current_task():
            await asyncio.gather(self._revoke_task, return_exceptions=True)
        if self.client is not None:
            await self.client.aclose()

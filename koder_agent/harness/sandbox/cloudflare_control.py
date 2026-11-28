"""Owned Cloudflare containers through the upgraded existing bridge protocol."""

from __future__ import annotations

import asyncio
import hashlib
import io
import math
import os
import shlex
import struct
import tarfile
import tempfile
import time
import uuid
from contextvars import ContextVar
from dataclasses import replace
from urllib.parse import urlsplit

import httpx
from agents.extensions.sandbox.cloudflare.sandbox import (
    CloudflareSandboxClient,
    CloudflareSandboxSession,
    CloudflareSandboxSessionState,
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

from .backend_control import (
    BackendControlError,
    BackendExecutionIdentity,
    validate_bounded_read_limits,
)
from .control import ExecutionPlan, StopResult
from .enforcement import PolicyEnforcement, sandbox_policy_digest

PROTOCOL = "koder-control-v1"
WORKLOAD_USER = "koder-workload"
_PREFIX = "/koder-control/v1"
_CONTROL_ENV = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": "/root", "LANG": "C.UTF-8"}
_PROCESS_OPEN_TIMEOUT = 20


def prepare_cloudflare_plan(policy, config, prepared_plan=None):
    if policy.raw.get("runAs") not in (None, WORKLOAD_USER):
        raise BackendControlError("Cloudflare v1 requires the owned workload identity")
    if config.network.transport == "native":
        raise BackendControlError("Cloudflare controlled bridge has no native L7 network policy")
    if config.limits.require_native_expiry:
        raise BackendControlError("Cloudflare DO alarm expiry is not a hard native absolute TTL")
    if policy.raw.get("exposedPorts") or config.network.gateway_rules:
        raise BackendControlError(
            "Cloudflare controlled workspaces do not expose ports or gateways"
        )
    if config.limits.resources.pids is not None:
        raise BackendControlError("Cloudflare fixed deployment has no configurable PID limit")
    steps = (
        *config.bootstrap,
        *(step for package in config.capabilities for step in package.setup),
    )
    needs_proxy = any(binding.kind == "sandbox_env" for binding in config.credentials) or any(
        step.kind == "command" and step.network == "proxy" for step in steps
    )
    if config.network.transport == "proxy_relay":
        path = "ForcedProxy"
    elif config.network.transport == "proxy":
        raise BackendControlError(
            "Cloudflare controlled bridge uses proxy_relay (not direct proxy) for ForcedProxy"
        )
    elif config.network.transport == "auto" and needs_proxy:
        path = "ForcedProxy"
    else:
        path = "HostToolsOnly"
    if prepared_plan is not None:
        if prepared_plan.network_path not in {"HostToolsOnly", "ForcedProxy"}:
            raise BackendControlError("Cloudflare cannot implement the constrained network path")
        path = prepared_plan.network_path
    if path == "HostToolsOnly" and needs_proxy:
        raise BackendControlError(
            "Cloudflare HostToolsOnly cannot run proxy-networked commands or sandbox_env credentials"
        )
    plan = (
        replace(prepared_plan, config=config, network_path=path)
        if prepared_plan is not None
        else ExecutionPlan("cloudflare", sandbox_policy_digest(policy), config, path)
    )
    return plan, CloudflareBackendControl(plan)


def _validate_archive(stream):
    stream.seek(0)
    with tarfile.open(fileobj=stream, mode="r:*") as archive:
        validate_tarfile(archive, allow_external_symlink_targets=False)
        if any(item.mode & 0o6000 for item in archive.getmembers()):
            raise BackendControlError("Cloudflare workspace archive contains setuid entries")
    stream.seek(0)


class CloudflareStdioProcess:
    """The bridge preserves byte channels; an ambiguous start is never replayed."""

    def __init__(self, adapter, *, cwd, user, env, timeout):
        self.adapter, self.cwd, self.user = adapter, str(cwd), user
        self.env, self.timeout = dict(env or {}), timeout
        self.response = self.process_id = self._reader = None
        self._buffer = bytearray()
        self._pending = None
        self._exit = None
        self._status_exit = None
        self._dispatched = False
        self._remote_closed = False
        self._closed = False
        self._eof_task = None
        self._read_task = None
        self._opening_task = None
        self.stamp = None

    async def start(self, argv):
        if self._dispatched or self.response is not None or self._closed:
            raise BackendControlError("Cloudflare process start cannot be replayed")
        self.stamp = self.adapter._control_stamp()
        await self.adapter._verify_native()
        self.adapter._check_stamp(self.stamp)
        if self._closed:
            raise BackendControlError("Cloudflare process was closed before launch")
        body = {
            "argv": argv,
            "cwd": self.cwd,
            "user": self.user,
            "env": self.env,
            "timeout": self.timeout,
            "control": self.stamp,
        }
        if self.user == "workload" and getattr(self.adapter, "forced_proxy", False):
            from urllib.parse import urlsplit

            for key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
                raw_proxy = self.env.get(key)
                if raw_proxy:
                    parsed = urlsplit(raw_proxy)
                    if parsed.hostname == "127.0.0.1" and parsed.port:
                        body["relay_port"] = int(parsed.port)
                        break
        request = self.adapter.http.build_request(
            "POST",
            self.adapter.path("processes"),
            json=body,
            headers={"X-Koder-Owner": self.adapter.owner},
            timeout=httpx.Timeout(
                self.timeout + 10 if self.timeout is not None else None,
                connect=10,
                write=15,
                pool=10,
            ),
            extensions={"trace": self._trace()},
        )

        async def open_response():
            # The owned join cannot outlive its own header-opening deadline.
            async with asyncio.timeout(_PROCESS_OPEN_TIMEOUT):
                self.adapter._check_stamp(self.stamp)
                if self._closed:
                    raise BackendControlError("Cloudflare process was closed before launch")
                self._dispatched = True
                return await self.adapter.http.send(request, stream=True)

        task = asyncio.create_task(open_response())
        self._opening_task = task
        try:
            self.response = await await_owned_task(task)
        finally:
            if task.done() and not task.cancelled() and task.exception() is None:
                self.response = task.result()
                self._adopt_response()
            self._opening_task = None
        if self._closed:
            raise BackendControlError("Cloudflare process was revoked during launch")
        error = self._adopt_response()
        if error is not None:
            raise BackendControlError(error)

    def _trace(self):
        async def check(name, _info):
            if name.endswith(("send_request_headers.started", "send_request_body.started")):
                if self._closed:
                    raise BackendControlError("Cloudflare process was closed before sending")
                self.adapter._check_stamp(self.stamp)

        return check

    def _adopt_response(self):
        if self.response is None or self.response.status_code != 200:
            return "Cloudflare native process launch was not confirmed"
        if self.response.headers.get("X-Koder-Protocol") != PROTOCOL:
            return "Cloudflare process stream protocol changed"
        if self.response.headers.get("X-Koder-Namespace") != self.adapter._context["namespace"]:
            return "Cloudflare process namespace changed"
        self.process_id = self.response.headers.get("X-Koder-Process")
        if not self.process_id or not all(c in "0123456789abcdef-" for c in self.process_id):
            self.process_id = None
            return "Cloudflare process stream has no owned handle"
        if self._reader is None:
            self._reader = self.response.aiter_bytes().__aiter__()
        return None

    async def _exact(self, size):
        while len(self._buffer) < size:
            try:
                self._buffer.extend(await anext(self._reader))
            except StopAsyncIteration:
                raise BackendControlError(
                    "Cloudflare process stream ended without a complete exit"
                ) from None
            if len(self._buffer) > 131_082:
                raise BackendControlError("Cloudflare process stream frame exceeds its limit")
        result = bytes(self._buffer[:size])
        del self._buffer[:size]
        return result

    async def read(self, max_bytes):
        if max_bytes <= 0:
            raise ValueError("process read limit must be positive")
        if self._pending is not None:
            channel, data = self._pending
        elif self._exit is not None:
            return None
        else:
            self._read_task = asyncio.current_task()
            try:
                channel, size = struct.unpack(">BI", await self._exact(5))
                if size > 65536 or channel not in {1, 2, 3}:
                    raise BackendControlError("invalid Cloudflare process frame")
                data = await self._exact(size)
                if channel == 3:
                    if size != 4:
                        raise BackendControlError("invalid Cloudflare process exit")
                    self._exit = struct.unpack(">i", data)[0]
                    return None
            finally:
                self._read_task = None
        self._pending = (channel, data[max_bytes:]) if len(data) > max_bytes else None
        return ("stdout" if channel == 1 else "stderr", data[:max_bytes])

    async def write(self, value):
        if self._closed or self._eof_task is not None or self.process_id is None:
            raise BackendControlError("Cloudflare process stdin is closed")
        for offset in range(0, len(value), 262144):
            self.adapter._check_stamp(self.stamp)
            await self.adapter._request(
                "POST",
                f"processes/{self.process_id}/stdin",
                content=value[offset : offset + 262144],
                extensions={"trace": self._trace()},
            )

    def close_stdin(self):
        if self._eof_task is None and self.process_id is not None:
            self._eof_task = asyncio.create_task(
                self.adapter._request("DELETE", f"processes/{self.process_id}/stdin")
            )

    def revoke(self):
        self._closed = True
        if self._opening_task is not None and not self._opening_task.done():
            self._opening_task.cancel()
        if self._read_task is not None:
            self._read_task.cancel()

    async def wait(self):
        if self._eof_task is not None:
            # A killed old-epoch process may reject EOF but still has a known exit.
            await asyncio.gather(self._eof_task, return_exceptions=True)
        if self._exit is not None:
            return self._exit
        if self.process_id is None:
            if self._dispatched and not await self._instance_closed():
                raise BackendControlError("Cloudflare process launch outcome is unknown")
            return None
        while self._status_exit is None:
            try:
                result = await self.adapter._request("GET", f"processes/{self.process_id}")
            except BackendControlError:
                if await self._instance_closed():
                    return None
                raise
            code = result.get("exit_code")
            if code is not None:
                if type(code) is not int:
                    raise BackendControlError("invalid Cloudflare process status")
                self._status_exit = code
                break
            await asyncio.sleep(0.05)
        return self._status_exit

    async def _instance_closed(self):
        if self._remote_closed:
            return True
        value = await self.adapter._inspect()
        self.adapter._validate_receipt(value, running=False)
        self._remote_closed = value.get("phase") == "closed" and value.get("running") is False
        return self._remote_closed

    async def aclose(self):
        self.revoke()
        if self._eof_task is not None:
            await asyncio.gather(self._eof_task, return_exceptions=True)
        try:
            if self._remote_closed:
                pass
            elif self.process_id is not None:
                try:
                    await self.adapter._request("DELETE", f"processes/{self.process_id}")
                    self._remote_closed = True
                except BackendControlError:
                    if not await self._instance_closed():
                        raise
            elif self._dispatched and not await self._instance_closed():
                # No exact handle exists: a seal at a newer epoch is not proof
                # that an unknown old launch has been retired.
                raise BackendControlError("Cloudflare unknown launch still requires owner cleanup")
        finally:
            if self.response is not None:
                await self.response.aclose()


class _ControlledState(CloudflareSandboxSessionState):
    koder_owner: str
    koder_boot: str
    koder_deployment: str


class _ControlledSession(CloudflareSandboxSession):
    def __init__(self, *, adapter, state):
        super().__init__(state=state)
        self.adapter = adapter
        self._command_user = ContextVar("cloudflare_command_user", default="root")

    @staticmethod
    def _user(user):
        name = getattr(user, "name", user) or "root"
        if name not in {"root", "0", WORKLOAD_USER}:
            raise BackendControlError("Cloudflare operation selected an unowned identity")
        return "workload" if name == WORKLOAD_USER else "root"

    def should_provision_manifest_accounts_on_resume(self):
        if self.state.manifest.groups or any(
            user.name != WORKLOAD_USER for user in self.state.manifest.users
        ):
            raise BackendControlError("Cloudflare manifest requires the owned workload account")
        return False

    async def exec(self, *command, shell=True, user=None, timeout=None):
        token = self._command_user.set(self._user(user))
        try:
            return await super().exec(*command, shell=shell, user=None, timeout=timeout)
        finally:
            self._command_user.reset(token)

    async def _exec_internal(self, *command, timeout=None):
        try:
            return await self.adapter._exec(
                list(map(str, command)),
                user=self._command_user.get(),
                cwd=self.state.manifest.root,
                timeout=timeout,
            )
        except TimeoutError as error:
            raise ExecTimeoutError(command=command, timeout_s=timeout, cause=error) from error

    async def running(self):
        return (await self.adapter._inspect())["running"]

    async def _shutdown_backend(self):
        result = await self.adapter.terminate(None, None)
        if result.status != "confirmed-deleted":
            raise BackendControlError("Cloudflare native deletion is unconfirmed")

    async def _after_shutdown(self):
        return None

    def supports_pty(self):
        return False

    async def _resolve_exposed_port(self, port):
        raise BackendControlError("Cloudflare controlled workspaces do not expose ports")

    async def pty_exec_start(self, *args, **kwargs):
        raise BackendControlError("Cloudflare controlled transport is non-PTY")

    async def read(self, path, *, user=None):
        path = await self._validate_path_access(path)
        return await self.adapter._read_stream(
            ["cat", "--", str(path)], user=self._user(user), cwd=self.state.manifest.root
        )

    async def _read_bounded(self, path, *, max_bytes):
        return await self.adapter._read_prefix(
            self,
            path,
            user=None,
            max_bytes=max_bytes,
            timeout=self.adapter.plan.config.limits.inputs.timeout_seconds,
        )

    async def write(self, path, data, *, user=None):
        path = await self._validate_path_access(path, for_write=True)
        await self.mkdir(path.parent, parents=True, user=user)
        result = await self.adapter._exec(
            ["sh", "-c", 'cat > "$1"', "koder-write", str(path)],
            user=self._user(user),
            cwd=self.state.manifest.root,
            stdin=data,
        )
        if not result.ok():
            raise WorkspaceArchiveWriteError(path=path)

    async def _persist_workspace_via_http(self):
        stream = await self.adapter._read_stream(
            [
                "tar",
                *(arg for part in self._tar_exclude_args() for arg in shlex.split(part)),
                "-C",
                self.state.manifest.root,
                "-cf",
                "-",
                ".",
            ],
            user="root",
            cwd="/",
        )
        try:
            await run_sync_owned(_validate_archive, stream)
            return stream
        except BaseException:
            stream.close()
            raise

    async def _hydrate_workspace_via_http(self, data):
        await run_sync_owned(_validate_archive, data)
        await self._exec_internal("mkdir", "-p", self.state.manifest.root)
        result = await self.adapter._exec(
            ["tar", "-C", self.state.manifest.root, "-xf", "-"], user="root", cwd="/", stdin=data
        )
        if not result.ok():
            raise WorkspaceArchiveWriteError(path=self.state.manifest.root)

    async def _restore_snapshot_and_reapply_ephemeral_on_resume(self):
        # Fresh owned containers never take the legacy bridge's reconnect path.
        return await BaseSandboxSession._restore_snapshot_and_reapply_ephemeral_on_resume(self)


class _ControlledCloudflareClient(CloudflareSandboxClient):
    def __init__(self, original, adapter, options):
        super().__init__(
            instrumentation=original._instrumentation, dependencies=original._dependencies
        )
        self.adapter, self.options = adapter, options

    def deserialize_session_state(self, payload):
        return _ControlledState.model_validate(payload)

    async def create(self, *, manifest, options, snapshot=None):
        self._validate_manifest_for_create(manifest)
        self.adapter.validate_manifest(manifest)
        snapshot = resolve_snapshot(snapshot, uuid.uuid4().hex)
        if await snapshot.restorable(dependencies=self._dependencies):
            stream = await snapshot.restore(dependencies=self._dependencies)
            try:
                await run_sync_owned(_validate_archive, stream)
            finally:
                stream.close()
        self.adapter.workload_environment = {
            "HOME": "/home/koder-workload",
            **(await manifest.environment.resolve()),
        }
        receipt = await self.adapter.allocate()
        state = _ControlledState(
            session_id=uuid.uuid4(),
            manifest=manifest,
            snapshot=snapshot,
            worker_url=self.options.worker_url,
            sandbox_id=self.adapter.name_for(self.adapter.owner),
            koder_owner=self.adapter.owner,
            koder_boot=receipt["boot"],
            koder_deployment=receipt["deployment"],
        )
        return self._wrap_session(
            _ControlledSession(adapter=self.adapter, state=state),
            instrumentation=self._instrumentation,
        )

    async def resume(self, state):
        state.assert_path_grants_rebound()
        if (
            not isinstance(state, _ControlledState)
            or state.koder_owner == self.adapter.owner
            or not await state.snapshot.restorable(dependencies=self._dependencies)
        ):
            raise BackendControlError("Cloudflare recovery requires a prior owned workspace tar")
        if state.worker_url != self.options.worker_url:
            raise BackendControlError("Cloudflare recovery changed its bridge identity")
        result = await self.adapter.terminate_by_owner(
            state.koder_owner, creation_settled=True, expected_context=self.adapter.recovery_context
        )
        if result.status != "confirmed-deleted":
            raise BackendControlError("Cloudflare recovery could not confirm prior deletion")
        return await self.create(
            manifest=state.manifest, options=self.options, snapshot=state.snapshot
        )

    async def delete(self, session):
        result = await self.adapter.terminate(None, session)
        if result.status != "confirmed-deleted":
            raise BackendControlError("Cloudflare deletion was not confirmed")
        return session


class CloudflareBackendControl:
    execution_identity = BackendExecutionIdentity(WORKLOAD_USER, "root")

    def __init__(self, plan):
        self.plan, self.owner = plan, uuid.uuid4().hex
        self.control = self.http = self.options = None
        self._context = self.recovery_context = self.receipt = None
        self.allocation_started = False
        self.forced_proxy = plan.network_path == "ForcedProxy"
        self.proxy_relay = self.forced_proxy
        self.proxy_ca_path = "/tmp/koder-proxy-ca.pem"
        self.proxy_curl_home = "/tmp/koder-proxy-client"
        self._proxy_ca: bytes | None = None
        self._proxy_ca_installed = False
        self.workload_environment = {}
        self._lease_task = self._revoke_task = self._remove_revoker = None
        self._stopping = False
        self._stamp_key = None
        self._stamp_sequence = 0
        self._revocations = set()

    @property
    def client_environment(self) -> dict[str, str]:
        if not self.forced_proxy:
            return {}
        from .command_environment import forced_proxy_trust_environment

        return forced_proxy_trust_environment(self.proxy_ca_path, curl_home=self.proxy_curl_home)

    async def select_proxy_relay(self, client, options) -> bool:
        return self.proxy_relay

    async def proxy_host(self, client=None) -> str:
        return "127.0.0.1"

    def configure_proxy(self, ip, port, public_ca=None) -> None:
        from pathlib import Path

        if ip != "127.0.0.1" or not 0 < int(port) < 65536 or public_ca is None:
            raise BackendControlError("Cloudflare relays only to a host loopback proxy")
        certificate = Path(public_ca).read_bytes()[:65537]
        if len(certificate) > 65536 or b"PRIVATE KEY" in certificate:
            raise BackendControlError("proxy CA must be a bounded public certificate")
        self._proxy_ca = certificate

    def _control_stamp(self):
        control = self.control
        key = (
            id(control),
            control.identity if control is not None else self.owner,
            id(control.plan if control is not None else self.plan),
            control.epoch if control is not None else 0,
            str(control.phase) if control is not None else "STARTING",
        )
        if key != self._stamp_key:
            self._stamp_key = key
            self._stamp_sequence += 1
        return {"sequence": self._stamp_sequence, "epoch": key[3], "phase": key[4]}

    def _check_stamp(self, stamp):
        if stamp != self._control_stamp():
            raise BackendControlError("Cloudflare operation authority changed before sending")

    def _trace(self, stamp):
        async def check(name, _info):
            if name.endswith(("send_request_headers.started", "send_request_body.started")):
                self._check_stamp(stamp)

        return check

    @staticmethod
    def name_for(owner):
        return "koder-" + hashlib.sha256(owner.encode()).hexdigest()[:32]

    def check_required_capabilities(self, *, workspace_stdio=False):
        if self.plan.network_path not in {"HostToolsOnly", "ForcedProxy"}:
            raise BackendControlError(
                "Cloudflare bridge supports HostToolsOnly or relayed ForcedProxy"
            )
        if self.plan.config.limits.require_native_expiry:
            raise BackendControlError("Cloudflare alarm expiry is not hard native TTL")

    @staticmethod
    def validate_manifest(manifest):
        if (
            manifest.root != "/workspace"
            or manifest.groups
            or any(user.name != WORKLOAD_USER for user in manifest.users)
        ):
            raise BackendControlError(
                "Cloudflare control requires /workspace and its owned workload account"
            )
        if any(
            type(entry) not in {Dir, File, LocalDir, LocalFile}
            for _, entry in manifest.iter_entries()
        ):
            raise BackendControlError(
                "Cloudflare active manifest entries require controlled materialization"
            )

    def configure(self, client, options, manifest):
        self.check_required_capabilities()
        parsed = urlsplit(options.worker_url)
        if (
            parsed.scheme != "https"
            or not parsed.hostname
            or parsed.username
            or parsed.password
            or parsed.query
            or parsed.fragment
        ):
            raise BackendControlError(
                "Cloudflare control requires an HTTPS Worker URL without credentials"
            )
        self.validate_manifest(manifest)
        if options.exposed_ports:
            raise BackendControlError(
                "Cloudflare control requires /workspace without exposed ports"
            )
        key = options.api_key or os.environ.get("CLOUDFLARE_SANDBOX_API_KEY")
        if not key:
            raise BackendControlError("Cloudflare controlled bridge requires its API key")
        self.options = options.model_copy(
            update={"worker_url": options.worker_url.rstrip("/"), "api_key": key}
        )
        self._context = {
            "worker_url": self.options.worker_url,
            "credential_fingerprint": hashlib.sha256(key.encode()).hexdigest(),
        }
        self.http = httpx.AsyncClient(
            base_url=self.options.worker_url,
            headers={"Authorization": "Bearer " + key},
            trust_env=False,
            follow_redirects=False,
            timeout=15,
        )
        return _ControlledCloudflareClient(client, self, self.options), self.options

    def bind_control(self, control):
        self.control = control
        self.owner = control.identity.generation
        self._remove_revoker = control.add_revoker(self._revoke)

    def _revoke(self):
        if self.receipt is not None and not self._stopping:
            self._revoke_task = asyncio.create_task(
                self._seal_stamp(self._control_stamp(), stale_ok=True)
            )
            self._revocations.add(self._revoke_task)

            def settled(task):
                self._revocations.discard(task)
                if not task.cancelled():
                    task.exception()

            self._revoke_task.add_done_callback(settled)

    def path(self, suffix="", *, owner=None):
        return f"{_PREFIX}/sandboxes/{self.name_for(owner or self.owner)}" + (
            "/" + suffix if suffix else ""
        )

    async def _request(self, method, suffix="", *, owner=None, **kwargs):
        response = await self.http.request(
            method,
            self.path(suffix, owner=owner),
            headers={"X-Koder-Owner": owner or self.owner},
            **kwargs,
        )
        if response.headers.get("X-Koder-Namespace") != self._context["namespace"]:
            raise BackendControlError("Cloudflare bridge namespace changed")
        if response.status_code == 204:
            return None
        if response.status_code != 200:
            raise BackendControlError(
                f"Cloudflare controlled request failed (HTTP {response.status_code})"
            )
        value = response.json()
        if not isinstance(value, dict):
            raise BackendControlError("Cloudflare control response is invalid")
        return value

    async def allocation_context(self):
        if self._context is None:
            raise BackendControlError("Cloudflare control has no configured bridge identity")
        if "deployment" not in self._context:
            response = await self.http.get(_PREFIX + "/capabilities")
            if response.status_code != 200:
                raise BackendControlError("Cloudflare bridge upgrade is required")
            value = response.json()
            if (
                value.get("protocol") != PROTOCOL
                or value.get("scheduling") != "default"
                or value.get("network") not in {"host_tools", "relayed_proxy"}
                or (self.forced_proxy and value.get("relay") is not True)
                or value.get("stdio") is not True
                or value.get("expiry") != "durable-object-alarm"
                or not isinstance(value.get("deployment"), str)
                or not value["deployment"]
                or not isinstance(value.get("namespace"), str)
                or not value["namespace"]
            ):
                raise BackendControlError("Cloudflare bridge control contract is not supported")
            fixed = value.get("resources", {})
            desired = self.plan.config.limits.resources
            if desired.pids is not None or any(
                requested is not None and fixed.get(name) != requested
                for name, requested in (("cpu", desired.cpu), ("memory_mib", desired.memory_mib))
            ):
                raise BackendControlError("Cloudflare resource limit differs from fixed deployment")
            self._context["deployment"] = value["deployment"]
            self._context["namespace"] = value["namespace"]
        return {**self._context, "owner": self.owner, "sandbox_name": self.name_for(self.owner)}

    def allocation_context_hint(self):
        return (
            {
                **self._context,
                "owner": self.owner,
                "sandbox_name": self.name_for(self.owner),
                **({"boot": self.receipt["boot"]} if self.receipt else {}),
            }
            if self._context is not None
            else {}
        )

    def allocation_identity(self):
        if not self.allocation_started:
            return {}
        result = {"owner": self.owner, "sandbox_name": self.name_for(self.owner)}
        if self.receipt:
            result["boot"] = self.receipt["boot"]
        return result

    def _expiry(self):
        remaining = self.control.remaining_lease_seconds() if self.control is not None else None
        remaining = min(60, remaining) if remaining is not None else 60
        if remaining < 1:
            raise BackendControlError("Cloudflare workspace deadline expired")
        return math.floor((time.time() + remaining) * 1000)

    async def allocate(self):
        await self.allocation_context()
        if self.allocation_started:
            raise BackendControlError("Cloudflare allocation cannot be automatically replayed")
        self.allocation_started = True
        resources = self.plan.config.limits.resources
        absolute = self.control.absolute_expires_at if self.control is not None else None
        task = asyncio.create_task(
            self._request(
                "POST",
                "create",
                json={
                    "expires_at": self._expiry(),
                    "absolute_expires_at": math.floor(absolute * 1000) if absolute else None,
                    "resources": {
                        "cpu": resources.cpu,
                        "memory_mib": resources.memory_mib,
                        "pids": resources.pids,
                    },
                    "control": self._control_stamp(),
                },
            )
        )
        try:
            value = await await_owned_task(task)
            self._validate_receipt(value)
            self.receipt = value
            self._lease_task = asyncio.create_task(self._renew(), name="cloudflare-native-lease")
            return value
        finally:
            if task.done() and not task.cancelled() and task.exception() is None:
                value = task.result()
                if value.get("owner") == self.owner and isinstance(value.get("boot"), str):
                    self.receipt = value

    def _validate_receipt(self, value, *, owner=None, boot=None, running=True, deployment=None):
        if (
            value.get("protocol") != PROTOCOL
            or value.get("owner") != (owner or self.owner)
            or value.get("deployment") != (deployment or self._context["deployment"])
        ):
            raise BackendControlError("Cloudflare native owner/deployment changed")
        expected_boot = boot or (self.receipt or {}).get("boot")
        if expected_boot is not None and value.get("boot") != expected_boot:
            raise BackendControlError("Cloudflare native instance identity changed")
        if running and (
            value.get("phase") != "running"
            or value.get("running") is not True
            or type(value.get("expires_at")) is not int
            or value["expires_at"] <= time.time() * 1000
        ):
            raise BackendControlError("Cloudflare native lease or instance is not running")
        if running:
            runtime = value.get("runtime", {})
            allowed_net = (
                {"socketpair-only", "relayed-proxy"} if self.forced_proxy else {"socketpair-only"}
            )
            if (
                runtime.get("network") not in allowed_net
                or runtime.get("process_domain") != "cgroup-v2"
                or runtime.get("seccomp") != "2"
                or runtime.get("no_new_privs") != "1"
                or runtime.get("capabilities") != "0"
                or runtime.get("architecture") not in {"x86_64", "aarch64"}
            ):
                raise BackendControlError("Cloudflare workload network boundary was not confirmed")

    async def _inspect(self, *, owner=None):
        return await self._request("GET", owner=owner)

    async def _verify_native(self):
        value = await self._inspect()
        self._validate_receipt(value)
        return value

    async def _install_proxy_ca(self) -> None:
        import base64

        if not self._proxy_ca:
            return
        code = (
            "import base64, os, sys\n"
            "def put(path, data):\n"
            "    os.makedirs(os.path.dirname(path), exist_ok=True)\n"
            "    try: os.unlink(path)\n"
            "    except FileNotFoundError: pass\n"
            "    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o644)\n"
            "    with os.fdopen(fd, 'wb') as h: h.write(data)\n"
            "put(sys.argv[1], base64.b64decode(sys.argv[2]))\n"
            "put(os.path.join(sys.argv[3], '.curlrc'), ('cacert = \"' + sys.argv[1] + '\"\\n').encode())\n"
        )
        process = CloudflareStdioProcess(self, cwd="/", user="root", env={}, timeout=30)
        try:
            await process.start(
                [
                    "python3",
                    "-I",
                    "-c",
                    code,
                    self.proxy_ca_path,
                    base64.b64encode(self._proxy_ca).decode("ascii"),
                    self.proxy_curl_home,
                ]
            )
            exit_code = await process.wait()
            if exit_code != 0:
                raise BackendControlError("Cloudflare proxy CA installation failed")
            self._proxy_ca_installed = True
        finally:
            await process.aclose()

    async def verify(self, workspace):
        value = await self._verify_native()
        if self.forced_proxy and self._proxy_ca and not self._proxy_ca_installed:
            await self._install_proxy_ca()
        return (
            PolicyEnforcement(
                "compute network",
                "backend",
                (
                    "native Internet-off with seccomp USER_NOTIF relay to koder-relay (UID 10002)"
                    if self.forced_proxy
                    else "native Internet-off and inherited socketpair-only seccomp; default scheduling"
                ),
                effective="ForcedProxy (stdio-relay)" if self.forced_proxy else "HostToolsOnly",
            ),
            PolicyEnforcement(
                "independent alarm lease",
                "backend",
                "same Durable Object alarm; not a hard native TTL",
                effective=value["expires_at"],
            ),
            PolicyEnforcement(
                "compute resources",
                "backend",
                "fixed deployment cgroup limits measured before inputs",
                effective=value["resources"],
            ),
        )

    async def _renew(self):
        try:
            while not self._stopping:
                await asyncio.sleep(20)
                if self._stopping:
                    return
                if self.control is not None and self.control.remaining_lease_seconds() == 0:
                    return
                value = await self._request(
                    "POST",
                    "lease",
                    json={"expires_at": self._expiry(), "control": self._control_stamp()},
                )
                self._validate_receipt(value)
                self.receipt = value
        except asyncio.CancelledError:
            raise
        except Exception:
            if self.control is not None:
                await self.control.emergency_stop("native_expiry_unconfirmed")

    async def control_updated(self, record):
        if self._stopping or self.receipt is None:
            return
        if self.control is not None and self.control.remaining_lease_seconds() == 0:
            return
        value = await self._request(
            "POST", "lease", json={"expires_at": self._expiry(), "control": self._control_stamp()}
        )
        self._validate_receipt(value)
        self.receipt = value

    async def seal(self, workspace):
        return await self._seal_stamp(self._control_stamp())

    async def _seal_stamp(self, stamp, *, stale_ok=False):
        if self.receipt is None:
            if self.allocation_started:
                raise BackendControlError("Cloudflare allocation is unsettled")
            return
        if stale_ok and stamp != self._control_stamp():
            return
        try:
            result = await self._request(
                "POST", "seal", json={"control": stamp}, extensions={"trace": self._trace(stamp)}
            )
        except Exception:
            if stale_ok and stamp != self._control_stamp():
                return
            raise
        if stale_ok and result.get("stale") is True:
            return
        if result.get("stopped") is not True:
            raise BackendControlError("Cloudflare workload stop is unconfirmed")

    async def apply_limits(self, new_plan):
        if (
            new_plan.backend != self.plan.backend
            or new_plan.network_path != self.plan.network_path
            or new_plan.config.limits.resources != self.plan.config.limits.resources
        ):
            raise BackendControlError(
                "Cloudflare resource or network path changes require new allocation"
            )
        self.plan = new_plan
        await self.control_updated({})

    async def prepare_stdio(self, workspace, *, cwd, user=None, env=None):
        await workspace.start()
        return CloudflareStdioProcess(
            self,
            cwd=cwd,
            user=_ControlledSession._user(user),
            env=env or self.workload_environment,
            timeout=None,
        )

    async def prepare_relay_channel(self, workspace):
        """Launch GUEST_RELAY under dedicated koder-relay (UID 10002) outside workload cgroup."""
        await workspace.start()
        return CloudflareStdioProcess(
            self,
            cwd="/",
            user="relay",
            env={},
            timeout=None,
        )

    async def _consume(self, process, output, *, limit=None):
        stderr = bytearray()
        while (item := await process.read(65536)) is not None:
            channel, data = item
            if channel == "stdout":
                if limit is not None and output.tell() + len(data) > limit:
                    raise BackendControlError(
                        "Cloudflare command output exceeds its acquisition limit"
                    )
                output.write(data)
            elif len(stderr) < 65536:
                stderr.extend(data[: 65536 - len(stderr)])
        return await process.wait(), bytes(stderr)

    async def _execute(self, argv, *, user, cwd, timeout, stdin, output, limit=None):
        process = CloudflareStdioProcess(
            self,
            cwd=cwd,
            user=user,
            env=self.workload_environment if user == "workload" else _CONTROL_ENV,
            timeout=timeout,
        )
        try:
            async with asyncio.timeout(timeout + 2):
                await process.start(argv)

                async def feed():
                    if stdin is not None:
                        while chunk := stdin.read(262144):
                            await process.write(chunk)
                    process.close_stdin()

                feed_task = asyncio.create_task(feed())
                try:
                    result = await self._consume(process, output, limit=limit)
                    await feed_task
                    return result
                finally:
                    if not feed_task.done():
                        feed_task.cancel()
                    await asyncio.gather(feed_task, return_exceptions=True)
        except BaseException:
            await await_owned_task(
                asyncio.create_task(self._seal_stamp(process.stamp, stale_ok=True))
            )
            raise
        finally:
            await await_owned_task(asyncio.create_task(process.aclose()))

    async def _exec(self, argv, *, user="root", cwd="/workspace", timeout=None, stdin=None):
        timeout = timeout or self.plan.config.limits.max_command_timeout_seconds
        output = io.BytesIO()
        code, stderr = await self._execute(
            argv,
            user=user,
            cwd=cwd,
            timeout=timeout,
            stdin=stdin,
            output=output,
            limit=64 * 1024 * 1024,
        )
        return ExecResult(stdout=output.getvalue(), stderr=stderr, exit_code=code)

    async def _read_stream(self, argv, *, user, cwd):
        output = tempfile.SpooledTemporaryFile(max_size=1024 * 1024, mode="w+b")
        try:
            code, _ = await self._execute(
                argv,
                user=user,
                cwd=cwd,
                timeout=self.plan.config.limits.inputs.timeout_seconds,
                stdin=None,
                output=output,
            )
            if code != 0:
                raise WorkspaceArchiveReadError(path=cwd)
            output.seek(0)
            return output
        except BaseException:
            output.close()
            raise

    async def read_bounded(self, workspace, path, *, user, max_bytes, timeout):
        validate_bounded_read_limits(max_bytes, timeout)
        session = await workspace.start()
        return await self._read_prefix(
            session._inner, path, user=user, max_bytes=max_bytes, timeout=timeout
        )

    async def _read_prefix(self, session, path, *, user, max_bytes, timeout):
        validate_bounded_read_limits(max_bytes, timeout)
        path = await session._validate_path_access(path)
        result = await self._exec(
            [
                "python3",
                "-I",
                "-c",
                "import sys; f=open(sys.argv[1],'rb'); sys.stdout.buffer.write(f.read(int(sys.argv[2])))",
                str(path),
                str(max_bytes),
            ],
            user=_ControlledSession._user(user),
            timeout=timeout,
        )
        if not result.ok() or len(result.stdout) > max_bytes:
            raise BackendControlError("Cloudflare bounded read failed")
        return result.stdout

    async def preparation_environment(self, workspace):
        value = await self._verify_native()
        return {"kind": PROTOCOL, "deployment": value["deployment"], **value["runtime"]}

    async def command_running(self, workspace, process_id):
        result = await self._request("GET", f"processes/{process_id}")
        return result.get("exit_code") is None

    async def prepare_recovery(self, record, *, data_root, allocations):
        from .recovery import load_allocation_generation

        generation = record["control"]["identity"]["generation"]
        allocation = next((item for item in allocations if item["generation"] == generation), None)
        if allocation is None:
            allocation = await run_sync_owned(load_allocation_generation, data_root, generation)
        if (
            allocation["session_id"] != self.control.identity.session_id
            or allocation["node_id"] != self.control.identity.node_id
        ):
            raise BackendControlError("Cloudflare recovery belongs to another workspace")
        self.recovery_context = {**allocation["backend_context"], **allocation["resource_ids"]}

    async def terminate(self, client, session):
        self._stopping = True
        if not self.allocation_started:
            return StopResult("confirmed-deleted", "Cloudflare-not-allocated")
        return await self.terminate_by_owner(
            self.owner,
            creation_settled=self.receipt is not None,
            expected_context={**(await self.allocation_context()), **self.allocation_identity()},
        )

    async def terminate_by_owner(self, owner, *, creation_settled=False, expected_context=None):
        try:
            if self.http is None and expected_context is not None:
                key = os.environ.get("CLOUDFLARE_SANDBOX_API_KEY")
                url = expected_context.get("worker_url", "")
                parsed = urlsplit(url)
                if (
                    not key
                    or hashlib.sha256(key.encode()).hexdigest()
                    != expected_context.get("credential_fingerprint")
                    or parsed.scheme != "https"
                    or not parsed.hostname
                    or parsed.username
                    or parsed.password
                    or parsed.query
                    or parsed.fragment
                ):
                    return StopResult("unconfirmed", "Cloudflare-cleanup-credentials-unavailable")
                self._context = {
                    "worker_url": url,
                    "credential_fingerprint": expected_context["credential_fingerprint"],
                }
                self.http = httpx.AsyncClient(
                    base_url=url,
                    headers={"Authorization": "Bearer " + key},
                    trust_env=False,
                    follow_redirects=False,
                    timeout=15,
                )
            context = await self.allocation_context()
            if (
                not expected_context
                or any(
                    expected_context.get(key) != context[key]
                    for key in ("worker_url", "credential_fingerprint", "namespace")
                )
                or expected_context.get("owner") != owner
                or expected_context.get("sandbox_name") != self.name_for(owner)
            ):
                return StopResult("unconfirmed", "Cloudflare-owner-context-mismatch")
            before = await self._inspect(owner=owner)
            if before.get("phase") != "absent":
                self._validate_receipt(
                    before,
                    owner=owner,
                    boot=expected_context.get("boot"),
                    running=False,
                    deployment=expected_context.get("deployment"),
                )
            result = await self._request("DELETE", owner=owner)
            self._validate_receipt(
                result,
                owner=owner,
                boot=expected_context.get("boot"),
                running=False,
                deployment=expected_context.get("deployment"),
            )
            if result.get("phase") == "closed" and result.get("running") is False:
                return StopResult(
                    "confirmed-deleted", "Cloudflare-owned-container-deleted-and-tombstoned"
                )
        except Exception:
            pass
        return StopResult("unconfirmed", "Cloudflare-native-deletion-unconfirmed")

    async def closed_result(self, workspace):
        return await self.terminate(None, None)

    async def aclose(self):
        self._stopping = True
        if self._remove_revoker:
            self._remove_revoker()
            self._remove_revoker = None
        if self._lease_task is not None and self._lease_task is not asyncio.current_task():
            self._lease_task.cancel()
            await asyncio.gather(self._lease_task, return_exceptions=True)
        pending = self._revocations - {asyncio.current_task()}
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        if self.http is not None:
            await self.http.aclose()

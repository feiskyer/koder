"""Version 1 controls for Apple ``container`` workspaces (one VM per container).

Compute always starts with ``--network none`` and ``--cap-drop ALL``. A forced
proxy is reached only through the stdio relay; nothing attaches a network.
Read-only reference mounts are checked on the host before creation, and owned
containers are found again by their owner label for confirmed deletion.
"""

from __future__ import annotations

import asyncio
import base64
import json
import math
import stat
import uuid
from contextlib import suppress
from pathlib import Path, PurePosixPath

from .apple_container_sdk import (
    OWNER_LABEL,
    AppleContainerSandboxSession,
    container_status,
    run_container,
)
from .backend_control import BackendControlError, BackendExecutionIdentity
from .command_environment import forced_proxy_trust_environment
from .control import ExecutionPlan, StopResult
from .enforcement import PolicyEnforcement
from .guest_cgroup import WORKLOAD_CGROUP, cgroup_values, joined

_SENSITIVE = (".ssh", ".aws", ".koder", ".gnupg", ".config/gcloud", "Library/Keychains")
_LAUNCH = (
    'python3 -I -c "import os,sys\n'
    "try: os.setsid()\n"
    "except PermissionError: pass\n"
    "fd=os.open(sys.argv[1],os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)\n"
    "os.write(fd,(str(os.getpid())+chr(10)).encode()); os.close(fd)\n"
    'os.execvp(sys.argv[2],sys.argv[2:])" "$0" "$@"'
)
_RECLAIM = (
    'p=$(cat -- "$0" 2>/dev/null); rm -f -- "$0"; '
    'case $p in ""|*[!0-9]*) exit 0;; esac; '
    'kill -TERM -"$p" 2>/dev/null || true; sleep 0.5; '
    'kill -KILL -"$p" 2>/dev/null || true; exit 0'
)


def prepare_apple_container_plan(policy, config, prepared_plan):
    if config.network.transport == "native":
        raise BackendControlError("Apple container has no native L7 policy; use the forced proxy")
    if config.network.proxy_route is not None:
        raise BackendControlError("Apple container compute has no network for a proxyRoute")
    if config.network.gateway_rules:
        raise BackendControlError(
            "Apple container proxy_relay transport does not support gatewayRules"
        )
    if config.limits.require_native_expiry:
        raise BackendControlError("Apple container has no native expiry independent of Koder")
    # limits.resources size the VM and an exact guest cgroup (see configure).
    steps = (
        *config.bootstrap,
        *(step for package in config.capabilities for step in package.setup),
    )
    from .git_materialization import declared_git_sources

    needs_proxy = (
        bool(tuple(declared_git_sources(policy.raw)))
        or any(step.kind == "command" and step.network == "proxy" for step in steps)
        or any(binding.kind == "sandbox_env" for binding in config.credentials)
    )
    path = (
        "ForcedProxy"
        if config.network.transport in {"proxy", "proxy_relay"}
        or (config.network.transport == "auto" and needs_proxy)
        else "HostToolsOnly"
    )
    if prepared_plan is not None:
        path = prepared_plan.network_path
    if path == "HostToolsOnly" and needs_proxy:
        raise BackendControlError("HostToolsOnly cannot run a bootstrap command requiring proxy")
    if policy.raw.get("exposedPorts"):
        raise BackendControlError("Apple container workspaces cannot publish ports")
    from dataclasses import replace

    from .enforcement import sandbox_policy_digest

    plan = (
        replace(prepared_plan, config=config, network_path=path)
        if prepared_plan is not None
        else ExecutionPlan("apple-container", sandbox_policy_digest(policy), config, path)
    )
    return plan, AppleContainerBackendControl(plan)


def validate_read_only_mounts(mounts: dict[str, str], *, home: Path | None = None) -> dict:
    """Resolve each host source; reject secrets, overlaps and hard-link aliases."""
    home = (home or Path.home()).resolve()
    resolved, identities, targets = {}, set(), []
    for source, target in mounts.items():
        guest = PurePosixPath(target)
        if not guest.is_absolute() or ".." in guest.parts or str(guest) in {"/", "/workspace"}:
            raise BackendControlError("read-only mount targets must be absolute guest paths")
        if any(guest.is_relative_to(other) or other.is_relative_to(guest) for other in targets):
            raise BackendControlError("read-only mount targets must not overlap")
        targets.append(guest)
        path = Path(source).expanduser().resolve(strict=True)
        for sensitive in _SENSITIVE:
            danger = home / sensitive
            if path == home or path.is_relative_to(danger) or danger.is_relative_to(path):
                raise BackendControlError("read-only mounts cannot expose credential directories")
        info = path.stat()
        if not stat.S_ISDIR(info.st_mode) and info.st_nlink > 1:
            raise BackendControlError("read-only file mounts must not have hard-link aliases")
        identity = (info.st_dev, info.st_ino)
        if identity in identities or any(
            path.is_relative_to(other) or other.is_relative_to(path) for other in resolved
        ):
            raise BackendControlError("read-only mount sources must not overlap or alias")
        identities.add(identity)
        resolved[path] = str(guest)
    return {str(path): target for path, target in resolved.items()}


class AppleContainerStdioProcess:
    """``container exec --interactive``: separate streams, real EOF, PGID reclaim."""

    def __init__(self, binary, container_id, *, cwd, user=None, env=None, quotas=None):
        self.binary, self.container_id = binary, container_id
        self.quotas = dict(quotas or {})
        self.cwd, self.user, self.env = cwd, user, dict(env or {})
        self.pid_file = f"/tmp/.koder-stdio-{uuid.uuid4().hex}.pid"
        self.process = None
        self._queue: asyncio.Queue = asyncio.Queue(32)
        self._pending: tuple[str, bytes] | None = None
        self._ended = 0
        self._pumps = []
        self._revoked = asyncio.Event()
        self._reclaim: asyncio.Task | None = None

    async def start(self, argv) -> None:
        if self.process is not None:
            raise RuntimeError("Apple container stdio process cannot be restarted")
        command = [
            "exec",
            "--interactive",
            *(["--user", self.user] if self.user else []),
            "--workdir",
            self.cwd,
            *(
                argument
                for key, value in sorted(self.env.items())
                for argument in ("--env", f"{key}={value}")
            ),
            self.container_id,
            "/bin/sh",
            "-c",
            _LAUNCH,
            self.pid_file,
            *joined(argv, self.quotas, user=self.user),
        ]
        self.process = await asyncio.create_subprocess_exec(
            self.binary,
            *command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        self._pumps = [
            asyncio.create_task(self._pump("stdout", self.process.stdout)),
            asyncio.create_task(self._pump("stderr", self.process.stderr)),
        ]

    async def _pump(self, channel, stream):
        while chunk := await stream.read(65536):
            await self._queue.put((channel, chunk))
        await self._queue.put(None)

    async def read(self, max_bytes):
        if max_bytes <= 0:
            raise ValueError("max_bytes must be positive")
        if self._revoked.is_set():
            return None
        if self._pending is not None:
            channel, data = self._pending
            self._pending = (channel, data[max_bytes:]) if len(data) > max_bytes else None
            return channel, data[:max_bytes]
        while not self._revoked.is_set() and self._ended < 2:
            getter = asyncio.ensure_future(self._queue.get())
            revoked = asyncio.ensure_future(self._revoked.wait())
            done, _ = await asyncio.wait({getter, revoked}, return_when=asyncio.FIRST_COMPLETED)
            revoked.cancel()
            if getter not in done:
                getter.cancel()
                return None
            item = getter.result()
            if item is not None:
                channel, data = item
                if len(data) > max_bytes:
                    self._pending = (channel, data[max_bytes:])
                return channel, data[:max_bytes]
            self._ended += 1
        return None

    async def write(self, value):
        self.process.stdin.write(value)
        await self.process.stdin.drain()

    def close_stdin(self):
        if self.process is not None and not self.process.stdin.is_closing():
            self.process.stdin.close()

    def revoke(self):
        """Wake pending reads now; kill the command's process group after a grace."""
        self._revoked.set()
        if self.process is not None and self._reclaim is None:
            with suppress(RuntimeError):
                self._reclaim = asyncio.get_running_loop().create_task(self._kill_group())

    async def _kill_group(self):
        await asyncio.sleep(1.0)
        await run_container(
            self.binary,
            "exec",
            *(["--user", self.user] if self.user else []),
            self.container_id,
            "/bin/sh",
            "-c",
            _RECLAIM,
            self.pid_file,
            timeout=30,
        )
        with suppress(ProcessLookupError):
            self.process.kill()

    async def wait(self):
        return None if self.process is None else await self.process.wait()

    async def aclose(self):
        self.revoke()
        if self._reclaim is not None:
            with suppress(Exception):
                await self._reclaim
        if self.process is not None and self.process.returncode is None:
            self.process.kill()
            await self.process.wait()
        for task in self._pumps:
            task.cancel()
        await asyncio.gather(*self._pumps, return_exceptions=True)


class AppleContainerBackendControl:
    execution_identity = BackendExecutionIdentity()
    workload_environment: dict[str, str] = {}
    prefers_in_place_seal = True

    def __init__(self, plan: ExecutionPlan):
        self.plan, self.owner = plan, uuid.uuid4().hex
        self.control = None
        self.allocation_started = False
        self.forced_proxy = plan.network_path == "ForcedProxy"
        # Compute has no network interface, so the only proxy route is the relay.
        self.proxy_relay = self.forced_proxy
        self.proxy_ca_path = "/tmp/koder-proxy-ca.pem"
        self.proxy_curl_home = "/tmp/koder-proxy-client"
        self._proxy_ca: bytes | None = None
        self.binary = "container"
        self.options = None

    @property
    def client_environment(self) -> dict[str, str]:
        if not self.forced_proxy:
            return {}
        return forced_proxy_trust_environment(self.proxy_ca_path, curl_home=self.proxy_curl_home)

    def bind_control(self, control):
        self.control, self.owner = control, control.identity.generation

    def check_required_capabilities(self, *, workspace_stdio=False):
        return None

    async def select_proxy_relay(self, client, options) -> bool:
        return self.proxy_relay

    async def proxy_host(self, client=None) -> str:
        return "127.0.0.1"

    def configure_proxy(self, ip, port, public_ca=None) -> None:
        if ip != "127.0.0.1" or not 0 < int(port) < 65536 or public_ca is None:
            raise BackendControlError("Apple container relays only to a host loopback proxy")
        certificate = Path(public_ca).read_bytes()[:65537]
        if len(certificate) > 65536 or b"PRIVATE KEY" in certificate:
            raise BackendControlError("proxy CA must be a bounded public certificate")
        self._proxy_ca = certificate

    def configure(self, client, options, manifest):
        root = PurePosixPath(manifest.root)
        if not root.is_absolute() or root.is_relative_to("/koder-runtime") or str(root) == "/":
            raise BackendControlError("workspace root must be an owned absolute guest directory")
        mounts = validate_read_only_mounts(options.read_only_mounts)
        self.binary = options.container_bin
        resources = self.plan.config.limits.resources
        quotas = {
            name: value
            for name, value in (
                ("cpu", resources.cpu),
                ("memory_mib", resources.memory_mib),
                ("pids", resources.pids),
            )
            if value is not None
        }
        update = {
            "read_only_mounts": mounts,
            "labels": {**options.labels, OWNER_LABEL: self.owner},
            "workload_quotas": quotas,
        }
        # The VM is sized around the exact guest quotas: whole CPUs, plus memory
        # headroom for the guest kernel and init outside the workload cgroup.
        if "cpu" in quotas:
            update["cpus"] = float(max(1, math.ceil(float(quotas["cpu"]))))
        if "memory_mib" in quotas:
            update["memory_mib"] = max(options.memory_mib, int(quotas["memory_mib"]) + 256)
        self.options = options.model_copy(update=update)
        self.allocation_started = True
        return _ControlledClient(client, self), self.options

    async def prepare_recovery(self, record, *, data_root, allocations):
        return None

    def allocation_identity(self) -> dict[str, str]:
        return {"owner": self.owner}

    def allocation_context_hint(self) -> dict[str, str]:
        return {}

    async def allocation_context(self) -> dict[str, str]:
        return {}

    async def control_updated(self, record) -> None:
        return None

    async def start_session(self, session) -> None:
        if self.forced_proxy:
            await self._install_proxy_ca(session._inner)

    async def _install_proxy_ca(self, inner: AppleContainerSandboxSession) -> None:
        assert self._proxy_ca is not None
        code = (
            "import base64,os,sys\n"
            "def put(path,data):\n"
            # Root has no CAP_DAC_OVERRIDE here; replace rather than rewrite read-only files.
            " try:os.unlink(path)\n"
            " except FileNotFoundError:pass\n"
            " fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o444)\n"
            " os.write(fd,data);os.close(fd)\n"
            "put(sys.argv[1],base64.b64decode(sys.argv[2]))\n"
            "os.makedirs(sys.argv[3],mode=0o755,exist_ok=True)\n"
            "put(sys.argv[3]+'/.curlrc',('cacert = '+sys.argv[1]+'\\n').encode())\n"
        )
        result = await inner._exec_as(
            [
                "python3",
                "-I",
                "-c",
                code,
                self.proxy_ca_path,
                base64.b64encode(self._proxy_ca).decode(),
                self.proxy_curl_home,
            ],
            timeout=30,
            user=None,
        )
        if result.exit_code != 0:
            raise BackendControlError("could not install the public proxy CA (guest needs python3)")

    async def _inspect(self, container_id):
        code, stdout, _ = await run_container(self.binary, "inspect", container_id, timeout=10)
        if code != 0:
            return None
        value = json.loads(stdout or b"[]")
        return (value[0] if isinstance(value, list) and value else value) or None

    async def verify(self, workspace) -> tuple[PolicyEnforcement, ...]:
        session = await workspace.start()
        inner = session._inner
        info = await self._inspect(inner.state.container_id)
        if info is None or container_status(json.dumps([info]).encode()) != "running":
            raise BackendControlError("Apple container compute is not running")
        configuration = info.get("configuration", info)
        networks = configuration.get("networks") or []
        if networks:
            raise BackendControlError("Apple container compute has a network attachment")
        labels = configuration.get("labels") or {}
        if labels.get(OWNER_LABEL) != self.owner:
            raise BackendControlError("Apple container owner label was not confirmed")
        resources = configuration.get("resources") or {}
        expected_cpus = self.options.cpus if self.options else None
        if expected_cpus is not None and resources.get("cpus") not in (None, expected_cpus):
            raise BackendControlError("Apple container CPU allocation was not confirmed")
        expected_memory = self.options.memory_mib * 1024 * 1024 if self.options else None
        if expected_memory is not None and resources.get("memoryInBytes") not in (
            None,
            expected_memory,
        ):
            raise BackendControlError("Apple container memory allocation was not confirmed")
        enforcement = []
        quotas = inner.workload_quotas
        if quotas:
            code, stdout, _ = await run_container(
                self.binary,
                "exec",
                inner.state.container_id,
                "/bin/sh",
                "-c",
                'cd "$1" && cat memory.max pids.max cpu.max',
                "koder-readback",
                WORKLOAD_CGROUP,
                timeout=10,
            )
            memory, pids, cpu = cgroup_values(quotas)
            observed = stdout.decode("ascii", "replace").split("\n") if code == 0 else []
            expected = [memory or "max", pids or "max", (cpu + " 100000") if cpu else "max 100000"]
            if observed[:3] != expected:
                raise BackendControlError("Apple container guest cgroup quotas were not confirmed")
            enforcement.append(
                PolicyEnforcement(
                    "compute resources",
                    "backend",
                    "VM CPU/RAM sizing plus a guest cgroup v2 quota for every workload command",
                    requested=", ".join(f"{key}={value}" for key, value in sorted(quotas.items())),
                    effective=", ".join(observed[:3]),
                    executor="apple-container",
                    evidence=("container inspect resources", "guest cgroup koder-workload"),
                )
            )
        return (
            *enforcement,
            PolicyEnforcement(
                "compute network",
                "backend",
                "Apple container VM has no network; HTTP(S) reaches one host proxy over stdio"
                if self.forced_proxy
                else "Apple container VM has no network attachment",
                requested="forced-proxy" if self.forced_proxy else "deny-all",
                effective="forced-proxy (stdio-relay)" if self.forced_proxy else "none",
                executor="apple-container",
                evidence=("run --network none", "inspect networks=[]", "owner label"),
            ),
            PolicyEnforcement(
                "process isolation",
                "backend",
                "each container runs in its own lightweight VM with capabilities dropped",
                requested="vm",
                effective="vm",
                executor="apple-container",
                evidence=("Virtualization.framework VM per container", "--cap-drop ALL"),
            ),
        )

    async def seal(self, workspace):
        """Replace the SETUP process domain by restarting the container's VM."""
        session = await workspace.start()
        inner = session._inner
        for arguments in (
            ("stop", "--time", "2", inner.state.container_id),
            ("start", inner.state.container_id),
        ):
            code, _, _ = await run_container(self.binary, *arguments, timeout=60)
            if code != 0:
                raise BackendControlError("Apple container process domain did not restart")
        if not await inner.running():
            raise BackendControlError("Apple container did not restart after sealing")
        try:
            # A VM restart starts with a fresh cgroup tree.
            await inner.setup_workload_cgroup()
        except RuntimeError as error:
            raise BackendControlError(str(error)) from None
        if self.forced_proxy:
            await self._install_proxy_ca(inner)
        return await self.verify(workspace)

    async def apply_limits(self, new_plan: ExecutionPlan) -> None:
        if new_plan.config.limits.resources != self.plan.config.limits.resources:
            raise BackendControlError("Apple container resources change only with a new generation")
        self.plan = new_plan

    async def command_running(self, workspace, process_id) -> bool | None:
        return None

    async def prepare_stdio(self, workspace, *, cwd, user=None, env=None):
        session = await workspace.start()
        root = PurePosixPath(session.state.manifest.root)
        target = PurePosixPath(cwd)
        target = target if target.is_absolute() else root / target
        if ".." in target.parts or not target.is_relative_to(root) or "\0" in str(target):
            raise BackendControlError("workspace stdio cwd must stay inside its owned workspace")
        return AppleContainerStdioProcess(
            self.binary,
            session.state.container_id,
            cwd=str(target),
            user=getattr(user, "name", user),
            env=env,
            quotas=session._inner.workload_quotas,
        )

    async def prepare_relay_channel(self, workspace):
        """Launch the guest proxy relay under a dedicated non-root UID outside workload cgroups."""
        session = await workspace.start()
        workload_user = str(getattr(self.plan.config, "run_as", None) or "")
        relay_uid = "10003:10003" if workload_user.startswith("10002") else "10002:10002"
        return AppleContainerStdioProcess(
            self.binary,
            session.state.container_id,
            cwd="/",
            user=relay_uid,
            env={},
            quotas={},
        )

    async def read_bounded(self, workspace, path, *, user, max_bytes, timeout):
        from .backend_control import validate_bounded_read_limits
        from .guest_file_io import (
            EXIT_NOT_FOUND,
            EXIT_NOT_REGULAR,
            EXIT_SYMLINK_OR_ESCAPE,
            anchor_root_for,
            read_command,
        )

        validate_bounded_read_limits(max_bytes, timeout)
        session = await workspace.start()
        inner = session._inner
        target = await inner._validate_path_access(path)
        root = anchor_root_for(
            target,
            inner.state.manifest.root,
            getattr(inner.state, "extra_path_grants", ()),
        )
        result = await inner._exec_as(
            read_command(root, target, max_bytes=max_bytes),
            timeout=timeout,
            user=getattr(user, "name", user),
        )
        if result.exit_code == EXIT_NOT_FOUND:
            from agents.sandbox.errors import WorkspaceReadNotFoundError

            raise WorkspaceReadNotFoundError(path=target)
        if result.exit_code in (EXIT_SYMLINK_OR_ESCAPE, EXIT_NOT_REGULAR):
            raise PermissionError(f"refused symlink or non-regular path: {target}")
        if result.exit_code != 0:
            from agents.sandbox.errors import WorkspaceReadNotFoundError

            raise WorkspaceReadNotFoundError(path=target)
        return result.stdout[:max_bytes]

    async def preparation_environment(self, workspace) -> dict[str, str]:
        """PreparationEnvironmentBackend: guest OS/arch/image fingerprint."""
        session = await workspace.start()
        inner = session._inner
        result = await inner._exec_as(
            [
                "python3",
                "-I",
                "-c",
                "import json,platform,sys;print(json.dumps({'os':platform.system().lower(),'arch':platform.machine().lower(),'python':sys.version.split()[0]}))",
            ],
            timeout=30,
            user=None,
        )
        if result.exit_code != 0:
            raise BackendControlError("Apple container preparation environment probe failed")
        info = json.loads(result.stdout.decode("utf-8", "replace"))
        info["backend"] = "apple-container"
        info["image"] = inner.state.image
        if inner.state.image_digest:
            info["image_digest"] = inner.state.image_digest
        return {str(k): str(v) for k, v in info.items() if v}

    async def workspace_metadata(self, session, path: Path, *, user=None) -> tuple[str, int] | None:
        """WorkspaceFileOperationsBackend: lstat type and mode without following symlinks."""
        inner = session._inner
        target = await inner._validate_path_access(path)
        code = (
            "import os,stat,sys\n"
            "try: st=os.lstat(sys.argv[1])\n"
            "except FileNotFoundError: sys.exit(44)\n"
            "k='d' if stat.S_ISDIR(st.st_mode) else 'l' if stat.S_ISLNK(st.st_mode) else '-' if stat.S_ISREG(st.st_mode) else '?'\n"
            "print(f'{k} {stat.S_IMODE(st.st_mode)}')\n"
        )
        res = await inner._exec_as(
            ["python3", "-I", "-c", code, str(target)], timeout=30, user=getattr(user, "name", user)
        )
        if res.exit_code == 44:
            return None
        if res.exit_code != 0:
            raise BackendControlError("Apple container metadata probe failed")
        kind, mode_s = res.stdout.decode().strip().split(" ", 1)
        return kind, int(mode_s) & 0o777

    async def chmod_workspace(self, session, path: Path, mode: int, *, user=None) -> None:
        inner = session._inner
        target = await inner._validate_path_access(path, for_write=True)
        res = await inner._exec_as(
            [
                "python3",
                "-I",
                "-c",
                (
                    "import os,stat,sys; "
                    "st=os.lstat(sys.argv[1]); "
                    "sys.exit(45) if stat.S_ISLNK(st.st_mode) else None; "
                    "os.chmod(sys.argv[1], int(sys.argv[2]))"
                ),
                str(target),
                str(int(mode) & 0o777),
            ],
            timeout=30,
            user=getattr(user, "name", user),
        )
        if res.exit_code == 45:
            raise PermissionError(f"refused chmod on symlink: {target}")
        if res.exit_code != 0:
            raise BackendControlError("Apple container chmod failed")

    async def remove_empty_directory(self, session, path: Path, *, user=None) -> None:
        inner = session._inner
        target = await inner._validate_path_access(path, for_write=True)
        res = await inner._exec_as(
            ["python3", "-I", "-c", "import os,sys; os.rmdir(sys.argv[1])", str(target)],
            timeout=30,
            user=getattr(user, "name", user),
        )
        if res.exit_code != 0:
            raise BackendControlError("Apple container rmdir failed")

    def _run_as_user(self):
        from agents.sandbox.types import User

        run_as = getattr(self.plan.config, "run_as", None)
        return User(name=run_as) if run_as else None

    async def prepare_command_environment(
        self, session, command: str, values
    ) -> tuple[str, Path | None]:
        from .command_environment import prepare_command_environment as _prepare_env

        return await _prepare_env(
            session,
            command,
            values,
            user=self._run_as_user(),
            directory=Path(".koder-env"),
            setup_user=None,
            backend=None,
        )

    async def cleanup_command_environment(self, session, path: Path | None) -> None:
        from .command_environment import cleanup_environment_file

        await cleanup_environment_file(session, path, user=self._run_as_user(), backend=None)

    async def checkpoint(self, workspace, store):
        """SetupReplacementControl: persist workspace snapshot before compute replacement."""
        session = await workspace.start()
        return await store.checkpoint(session)

    async def replacement_options(self, workspace, options):
        """SetupReplacementControl: return options for the replacement container."""
        return options

    async def closed_result(self, workspace) -> StopResult:
        return await self.terminate_by_owner(self.owner, creation_settled=True)

    async def terminate(self, client, session) -> StopResult:
        return await self.terminate_by_owner(self.owner, creation_settled=True)

    async def _owned(self, owner):
        code, stdout, _ = await run_container(
            self.binary, "ls", "--all", "--format", "json", timeout=15
        )
        if code != 0:
            return None
        items = json.loads(stdout or b"[]")
        owned = []
        for item in items if isinstance(items, list) else []:
            configuration = item.get("configuration", item)
            if (configuration.get("labels") or {}).get(OWNER_LABEL) == owner:
                owned.append(configuration.get("id") or item.get("id"))
        return owned

    async def terminate_by_owner(
        self, owner, *, creation_settled=False, expected_context=None
    ) -> StopResult:
        if (
            not isinstance(owner, str)
            or len(owner) != 32
            or not all(c in "0123456789abcdef" for c in owner)
        ):
            raise BackendControlError("Apple container cleanup requires an exact opaque owner")
        found = await self._owned(owner)
        if found is None:
            return StopResult("unconfirmed", "apple-container-list-failed")
        for container_id in found:
            await run_container(self.binary, "rm", "--force", container_id, timeout=30)
        remaining = await self._owned(owner)
        if remaining is None or remaining:
            return StopResult("unconfirmed", "apple-container-owned-resources-remain")
        if not creation_settled:
            return StopResult("unconfirmed", "apple-container-owner-create-unsettled")
        return StopResult("confirmed-deleted", "apple-container-owned-resources-absent")

    async def aclose(self) -> None:
        return None


class _ControlledClient:
    """Verify each new session before the SDK context is entered."""

    def __init__(self, client, adapter):
        self._client, self._adapter = client, adapter

    def __getattr__(self, name):
        return getattr(self._client, name)

    async def create(self, **kwargs):
        session = await self._client.create(**kwargs)
        try:
            await self._adapter.start_session(session)
        except BaseException:
            await self._adapter.terminate(self, session)
            raise
        return session

    async def resume(self, state):
        """Recover into a fresh owned container; the SDK restores the snapshot."""
        previous = state.run_options.get("labels", {}).get(OWNER_LABEL)
        if previous == self._adapter.owner:
            raise BackendControlError("Apple container recovery requires a new generation")
        if previous:
            await self._adapter.terminate_by_owner(previous, creation_settled=True)
        state.run_options = {
            **state.run_options,
            "labels": {**state.run_options.get("labels", {}), OWNER_LABEL: self._adapter.owner},
        }
        state.owner_id = self._adapter.owner
        session = await self._client.resume(state)
        try:
            await self._adapter.start_session(session)
        except BaseException:
            await self._adapter.terminate(self, session)
            raise
        return session

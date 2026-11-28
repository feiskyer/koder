"""Version 1 controls for Quicksand QEMU workspaces.

VMs boot with ``NetworkMode.NONE`` and need hardware acceleration unless
software emulation is explicitly allowed. A forced proxy uses only the stdio
relay. Workspace stdio runs behind a guest framer that base64-encodes each
output chunk, because Quicksand delivers command output as text.
"""

from __future__ import annotations

import asyncio
import base64
import json
import math
import shlex
import uuid
from contextlib import suppress
from dataclasses import replace
from pathlib import Path, PurePosixPath

from .backend_control import BackendControlError, BackendExecutionIdentity
from .command_environment import forced_proxy_trust_environment
from .control import ExecutionPlan, StopResult
from .enforcement import PolicyEnforcement, sandbox_policy_digest
from .guest_cgroup import READBACK, WORKLOAD_CGROUP, expected_readback, joined, quotas_for

# Runs in compute: own a new session, report its PID, frame output as lines.
_FRAMER = (
    "import base64,os,subprocess,sys,threading\n"
    "try:os.setsid()\n"
    "except OSError:pass\n"
    "print('P%d'%os.getpgrp(),flush=True)\n"
    "p=subprocess.Popen(sys.argv[1:],stdout=subprocess.PIPE,stderr=subprocess.PIPE)\n"
    "lock=threading.Lock()\n"
    "def pump(stream,tag):\n"
    " while True:\n"
    "  chunk=os.read(stream.fileno(),49152)\n"
    "  if not chunk:break\n"
    "  with lock:sys.stdout.write(tag+base64.b64encode(chunk).decode()+'\\n');sys.stdout.flush()\n"
    "threads=[threading.Thread(target=pump,args=(p.stdout,'O')),threading.Thread(target=pump,args=(p.stderr,'E'))]\n"
    "[t.start() for t in threads];[t.join() for t in threads]\n"
    "print('X%d'%p.wait(),flush=True)\n"
)


def prepare_quicksand_plan(policy, config, prepared_plan):
    if policy.raw.get("runAs") not in (None, WORKLOAD_USER):
        raise BackendControlError(f"Quicksand workspaces run only as {WORKLOAD_USER}")
    network = config.network
    if network.transport == "native" or network.proxy_route is not None:
        raise BackendControlError("Quicksand VMs have no network; use the stdio-relayed proxy")
    if network.gateway_rules:
        raise BackendControlError("Quicksand proxy_relay transport does not support gatewayRules")
    limits = config.limits
    if limits.require_native_expiry:
        raise BackendControlError("Quicksand has no native expiry independent of Koder")
    # limits.resources size the VM and an exact guest cgroup (see configure).
    if policy.raw.get("exposedPorts"):
        raise BackendControlError("Quicksand workspaces cannot publish ports")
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
        if network.transport in {"proxy", "proxy_relay"}
        or (network.transport == "auto" and needs_proxy)
        else "HostToolsOnly"
    )
    if prepared_plan is not None:
        path = prepared_plan.network_path
    if path == "HostToolsOnly" and needs_proxy:
        raise BackendControlError("HostToolsOnly cannot run a bootstrap command requiring proxy")
    plan = (
        replace(prepared_plan, config=config, network_path=path)
        if prepared_plan is not None
        else ExecutionPlan("quicksand", sandbox_policy_digest(policy), config, path)
    )
    return plan, QuicksandBackendControl(plan)


class QuicksandStdioProcess:
    """One guest command with separate byte streams, real stdin EOF and PGID kill."""

    def __init__(self, vm, *, cwd, user=None, env=None, quotas=None, launcher_path=None):
        self.vm, self.cwd, self.user, self.env = vm, cwd, user, dict(env or {})
        self.quotas = dict(quotas or {})
        self.launcher_path = launcher_path
        self._input_buf: list[bytes] = []
        self._input_ready = asyncio.Event()
        self._input_space = asyncio.Event()
        self._input_space.set()
        self._stdin_closed = False
        self._output: asyncio.Queue = asyncio.Queue()
        self._pending: tuple[str, bytes] | None = None
        self._text, self.pid, self.exit_code = "", None, None
        self._task: asyncio.Task | None = None
        self._done = asyncio.Event()
        self._revoked = asyncio.Event()
        self._reclaim: asyncio.Task | None = None

    async def _stdin(self):
        while True:
            if self._input_buf:
                chunk = self._input_buf.pop(0)
                if len(self._input_buf) < 64:
                    self._input_space.set()
                yield chunk
                continue
            if self._stdin_closed or self._revoked.is_set():
                return
            self._input_ready.clear()
            await self._input_ready.wait()

    def _on_stdout(self, text: str) -> None:
        self._text += text
        while "\n" in self._text:
            line, self._text = self._text.split("\n", 1)
            if line[:1] in {"O", "E"}:
                channel = "stdout" if line[0] == "O" else "stderr"
                self._output.put_nowait((channel, base64.b64decode(line[1:])))
            elif line[:1] == "P" and line[1:].isdigit():
                self.pid = int(line[1:])
            elif line[:1] == "X":
                with suppress(ValueError):
                    self.exit_code = int(line[1:])

    def _on_stderr(self, text: str) -> None:
        # Only the framer itself writes here (e.g. a missing python3); keep it visible.
        with suppress(asyncio.QueueFull):
            self._output.put_nowait(("stderr", text.encode()))

    async def start(self, argv) -> None:
        import shlex

        exports = "".join(
            f"export {key}={shlex.quote(value)}; " for key, value in sorted(self.env.items())
        )
        inner_argv = (
            ["/usr/bin/python3", "-I", self.launcher_path, *[str(part) for part in argv]]
            if self.launcher_path
            else joined(argv, self.quotas, user=self.user)
        )
        command = exports + shlex.join(["exec", "python3", "-I", "-c", _FRAMER, *inner_argv])

        async def run():
            try:
                result = await self.vm.execute(
                    command,
                    timeout=7 * 24 * 3600,
                    cwd=self.cwd,
                    user=self.user,
                    stdin=self._stdin(),
                    on_stdout=self._on_stdout,
                    on_stderr=self._on_stderr,
                )
                if self.exit_code is None:
                    self.exit_code = result.exit_code
            finally:
                self._done.set()
                with suppress(asyncio.QueueFull):
                    self._output.put_nowait(None)

        self._task = asyncio.create_task(run(), name="quicksand-stdio")

    async def read(self, max_bytes):
        if max_bytes <= 0:
            raise ValueError("max_bytes must be positive")
        if self._revoked.is_set():
            return None
        if self._pending is not None:
            channel, data = self._pending
            self._pending = (channel, data[max_bytes:]) if len(data) > max_bytes else None
            return channel, data[:max_bytes]
        while not self._revoked.is_set():
            getter = asyncio.ensure_future(self._output.get())
            revoked = asyncio.ensure_future(self._revoked.wait())
            done, _ = await asyncio.wait({getter, revoked}, return_when=asyncio.FIRST_COMPLETED)
            revoked.cancel()
            if getter not in done:
                getter.cancel()
                return None
            item = getter.result()
            if item is None:
                return None
            channel, data = item
            if len(data) > max_bytes:
                self._pending = (channel, data[max_bytes:])
            return channel, data[:max_bytes]
        return None

    async def write(self, value):
        data = bytes(value)
        while len(self._input_buf) >= 64 and not self._stdin_closed and not self._revoked.is_set():
            self._input_space.clear()
            await self._input_space.wait()
        if self._stdin_closed or self._revoked.is_set():
            raise ConnectionError("Quicksand stdio stdin is closed")
        self._input_buf.append(data)
        self._input_ready.set()

    def close_stdin(self):
        self._stdin_closed = True
        self._input_ready.set()
        self._input_space.set()

    def revoke(self):
        """Wake reads now, then kill the guest process group after a short grace."""
        self._revoked.set()
        self.close_stdin()
        if self._reclaim is None:
            with suppress(RuntimeError):
                self._reclaim = asyncio.get_running_loop().create_task(self._kill_group())

    async def _kill_group(self):
        await asyncio.sleep(1.0)
        if self.pid is not None and not self._done.is_set():
            with suppress(Exception):
                await self.vm.execute(f"kill -KILL -{self.pid} 2>/dev/null; true", timeout=10)

    async def wait(self):
        await self._done.wait()
        return self.exit_code

    async def aclose(self):
        self.revoke()
        if self._reclaim is not None:
            with suppress(Exception):
                await self._reclaim
        if self._task is not None and not self._task.done():
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)


WORKLOAD_USER = "koder-workload"
RELAY_USER = "koder-relay"
WORKLOAD_LAUNCHER_PATH = "/root/koder-control/launch.py"
RELAY_LAUNCHER_PATH = "/root/koder-control/launch-relay.py"
PROCESS_DOMAIN_PATH = "/root/koder-control/process_domain.py"
RPC_DAEMON_PATH = "/root/koder-control/quicksand_rpc.py"


def _workload_launcher_source(cgroup_path: str, user: str) -> str:
    return (
        "import ctypes, os, pwd, sys\n"
        "sys.path.insert(0, '/root/koder-control')\n"
        "import process_domain\n"
        f"group = {cgroup_path!r}\n"
        "if os.path.isdir(group):\n"
        "    process_domain.join(group)\n"
        "    try:\n"
        "        mx = open(os.path.join(group, 'pids.max')).read().strip()\n"
        "        cur = int(open(os.path.join(group, 'pids.current')).read().strip())\n"
        "        if mx != 'max' and cur > int(mx):\n"
        "            raise PermissionError('workload pids.max exceeded')\n"
        "    except FileNotFoundError:\n"
        "        pass\n"
        f"u = pwd.getpwnam({user!r})\n"
        "if u.pw_uid == 0:\n"
        "    raise PermissionError('workload identity must be non-root')\n"
        "libc = ctypes.CDLL(None, use_errno=True)\n"
        "if libc.prctl(38, 1, 0, 0, 0) != 0:\n"
        "    raise OSError(ctypes.get_errno(), 'PR_SET_NO_NEW_PRIVS failed')\n"
        "os.setgroups([])\n"
        "os.setgid(u.pw_gid)\n"
        "os.setuid(u.pw_uid)\n"
        "os.environ['HOME'] = u.pw_dir\n"
        "os.environ['USER'] = u.pw_name\n"
        "os.execvp(sys.argv[1], sys.argv[1:])\n"
    )


def _relay_launcher_source(relay_cgroup: str, user: str) -> str:
    return (
        "import ctypes, os, pwd, sys\n"
        f"group = {relay_cgroup!r}\n"
        "try:\n"
        "    if os.path.isdir(group):\n"
        "        with open(os.path.join(group, 'cgroup.procs'), 'wb') as h:\n"
        "            h.write(f'{os.getpid()}\\n'.encode())\n"
        "except OSError:\n"
        "    pass\n"
        f"u = pwd.getpwnam({user!r})\n"
        "if u.pw_uid == 0:\n"
        "    raise PermissionError('relay identity must be non-root')\n"
        "libc = ctypes.CDLL(None, use_errno=True)\n"
        "if libc.prctl(38, 1, 0, 0, 0) != 0:\n"
        "    raise OSError(ctypes.get_errno(), 'PR_SET_NO_NEW_PRIVS failed')\n"
        "os.setgroups([])\n"
        "os.setgid(u.pw_gid)\n"
        "os.setuid(u.pw_uid)\n"
        "os.environ['HOME'] = u.pw_dir or '/nonexistent'\n"
        "os.execvp(sys.argv[1], sys.argv[1:])\n"
    )


class QuicksandBackendControl:
    execution_identity = BackendExecutionIdentity(WORKLOAD_USER, "root")
    workload_environment: dict[str, str] = {"HOME": "/home/koder-workload"}

    def __init__(self, plan: ExecutionPlan):
        self.plan, self.owner = plan, uuid.uuid4().hex
        self.control = None
        self.allocation_started = False
        self.forced_proxy = plan.network_path == "ForcedProxy"
        self.proxy_relay = self.forced_proxy
        self.proxy_ca_path = "/tmp/koder-proxy-ca.pem"
        self.proxy_curl_home = "/tmp/koder-proxy-client"
        self._proxy_ca: bytes | None = None
        self._sessions = []
        self._in_place_seal_supported = False
        self._fast_checkpoints: dict[int, Path] = {}

    @property
    def prefers_in_place_seal(self) -> bool:
        return self._in_place_seal_supported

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
            raise BackendControlError("Quicksand relays only to a host loopback proxy")
        certificate = Path(public_ca).read_bytes()[:65537]
        if len(certificate) > 65536 or b"PRIVATE KEY" in certificate:
            raise BackendControlError("proxy CA must be a bounded public certificate")
        self._proxy_ca = certificate

    def configure(self, client, options, manifest):
        from .quicksand_platform import check_quicksand

        available, reason = check_quicksand(
            allow_software_emulation=options.allow_software_emulation
        )
        if not available:
            raise BackendControlError(f"Quicksand is unavailable: {reason}")
        root = PurePosixPath(manifest.root)
        if not root.is_absolute() or str(root) == "/":
            raise BackendControlError("workspace root must be an owned absolute guest directory")
        prepared = options.prepared_image or (
            options.image
            if Path(options.image).is_absolute() or options.image.startswith("/")
            else None
        )
        if prepared is not None:
            from .quicksand_images import ImagePreparationError, verify_prepared_image

            try:
                verify_prepared_image(prepared)
            except ImagePreparationError as error:
                raise BackendControlError(f"Quicksand prepared image refused: {error}") from None
        self.allocation_started = True
        quotas = quotas_for(self.plan.config.limits.resources)
        update = {"owner": self.owner, "workload_quotas": quotas}
        # The VM is sized around the exact guest quotas: whole CPUs, plus memory
        # headroom for the guest kernel and agent outside the workload cgroup.
        if "cpu" in quotas:
            update["cpus"] = max(options.cpus, math.ceil(float(quotas["cpu"])))
        if "memory_mib" in quotas:
            update["memory_mib"] = max(options.memory_mib, int(quotas["memory_mib"]) + 256)
        return _ControlledClient(client, self), options.model_copy(update=update)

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
        inner = session._inner
        self._sessions.append(inner)
        probe = await inner.run(["sh", "-c", "command -v python3 && command -v tar"], timeout=30)
        if probe.exit_code != 0:
            raise BackendControlError(
                "the Quicksand image needs python3 and tar; use image 'ubuntu' or a prepared image"
            )
        await self._prepare_process_domain(inner, str(session.state.manifest.root))
        if self.forced_proxy:
            await self._install_proxy_ca(inner)

    async def _root_command(self, inner, source: str, timeout: float = 30):
        return await inner.vm.execute(
            shlex.join(["/usr/bin/python3", "-I", "-c", source]),
            timeout=timeout,
        )

    async def _prepare_process_domain(self, inner, workspace_root: str) -> None:
        """Idempotently provision koder-workload/koder-relay, cgroup domain, and launchers."""
        from .guest_cgroup import CGROUP_SETUP, RELAY_CGROUP, cgroup_values
        from .process_domain import operation_source
        from .quicksand_images import ACCOUNTS

        # 1. Idempotently ensure koder-workload & koder-relay exist (even on stock ubuntu).
        acct_res = await inner.vm.execute(
            shlex.join(["/bin/sh", "-c", ACCOUNTS, "koder-accounts"]),
            timeout=30,
        )
        if acct_res.exit_code != 0:
            raise BackendControlError("Quicksand failed to provision workload and relay accounts")
        # 2. Ensure cgroup2 & koder-workload / koder-relay groups exist.
        cg_res = await inner.vm.execute(
            shlex.join(
                [
                    "/bin/sh",
                    "-c",
                    CGROUP_SETUP,
                    "koder-cgroup",
                    *cgroup_values(inner.workload_quotas),
                ]
            ),
            timeout=30,
        )
        # 3. Install /root/koder-control/{process_domain.py,launch.py,launch-relay.py,quicksand_rpc.py}.
        from .quicksand_rpc import GUEST_RPC_DAEMON, RPC_PORT, QuicksandRpcClient

        pd_source = Path(__file__).with_name("process_domain.py").read_text(encoding="utf-8")
        launch_src = _workload_launcher_source(WORKLOAD_CGROUP, WORKLOAD_USER)
        relay_src = _relay_launcher_source(RELAY_CGROUP, RELAY_USER)
        install_code = (
            "import base64, os, sys\n"
            "os.makedirs('/root/koder-control', mode=0o700, exist_ok=True)\n"
            "for path, mode, b64 in ("
            "(sys.argv[1], 0o500, sys.argv[2]),"
            "(sys.argv[3], 0o700, sys.argv[4]),"
            "(sys.argv[5], 0o700, sys.argv[6]),"
            "(sys.argv[7], 0o700, sys.argv[8]),"
            "):\n"
            "    with open(path, 'wb') as h: h.write(base64.b64decode(b64))\n"
            "    os.chmod(path, mode)\n"
        )
        inst = await inner.run(
            [
                "python3",
                "-I",
                "-c",
                install_code,
                PROCESS_DOMAIN_PATH,
                base64.b64encode(pd_source.encode()).decode(),
                WORKLOAD_LAUNCHER_PATH,
                base64.b64encode(launch_src.encode()).decode(),
                RELAY_LAUNCHER_PATH,
                base64.b64encode(relay_src.encode()).decode(),
                RPC_DAEMON_PATH,
                base64.b64encode(GUEST_RPC_DAEMON.encode()).decode(),
            ],
            timeout=30,
        )
        if inst.exit_code != 0:
            raise BackendControlError("Quicksand failed to install process-domain launchers")
        inner.workload_launcher_path = WORKLOAD_LAUNCHER_PATH
        inner.relay_launcher_path = RELAY_LAUNCHER_PATH
        # 3b. Best-effort attach binary RPC bus on io.koder.rpc.0 when exposed by QEMU.
        rpc_sock = getattr(inner.vm, "koder_rpc_socket", None)
        rpc_port = getattr(inner.vm, "koder_rpc_port", None)
        rpc_secret = getattr(inner.vm, "koder_rpc_secret", None)
        if rpc_sock or rpc_port is not None:
            env_prefix = f"KODER_RPC_SECRET={shlex.quote(rpc_secret.hex())} " if rpc_secret else ""
            rpc_launch = (
                f"for d in /sys/class/virtio-ports/*; do "
                f'[ "$(cat "$d/name" 2>/dev/null)" = {shlex.quote(RPC_PORT)} ] && p=/dev/$(basename "$d") && break; '
                "done; "
                f'[ -n "$p" ] && (exec 3<>"$p"; {env_prefix}nohup /usr/bin/python3 -I '
                f"{shlex.quote(RPC_DAEMON_PATH)} 3 >/dev/null 2>&1 &)"
            )
            with suppress(Exception):
                lr = await inner.vm.execute(shlex.join(["/bin/sh", "-c", rpc_launch]), timeout=15)
                if lr.exit_code == 0:
                    client = QuicksandRpcClient(
                        socket_path=rpc_sock, tcp_port=rpc_port, hmac_secret=rpc_secret
                    )
                    await asyncio.wait_for(client.connect(), timeout=5)
                    inner.rpc_client = client
        # 4. Ensure workspace root is owned by koder-workload.
        chown_res = await inner.vm.execute(
            shlex.join(
                [
                    "/bin/sh",
                    "-c",
                    'mkdir -p -- "$1" && chown -R koder-workload:koder-workload "$1"',
                    "koder-chown",
                    workspace_root,
                ]
            ),
            timeout=30,
        )
        if chown_res.exit_code != 0:
            raise BackendControlError("Quicksand failed to assign workspace ownership")
        # 5. Probe in-place process_domain.preflight for millisecond seal().
        # report_operation() prints JSON and exits 0 even on error, so parse stdout.
        self._in_place_seal_supported = False
        if cg_res.exit_code == 0:
            preflight_cmd = shlex.join(
                ["python3", "-I", "-c", operation_source("preflight", WORKLOAD_CGROUP)]
            )
            pf = await inner.vm.execute(preflight_cmd, timeout=30)
            if pf.exit_code == 0:
                try:
                    report = json.loads(
                        pf.stdout.decode("utf-8", "replace")
                        if isinstance(pf.stdout, (bytes, bytearray))
                        else str(pf.stdout or "")
                    )
                except ValueError:
                    report = None
                self._in_place_seal_supported = report == {
                    "path": WORKLOAD_CGROUP,
                    "populated": False,
                }

    async def _install_proxy_ca(self, inner) -> None:
        code = (
            "import base64,os,sys\n"
            "def put(path,data):\n"
            " try:os.unlink(path)\n"
            " except FileNotFoundError:pass\n"
            " fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o444)\n"
            " os.write(fd,data);os.close(fd)\n"
            "put(sys.argv[1],base64.b64decode(sys.argv[2]))\n"
            "os.makedirs(sys.argv[3],mode=0o755,exist_ok=True)\n"
            "put(sys.argv[3]+'/.curlrc',('cacert = '+sys.argv[1]+'\\n').encode())\n"
        )
        result = await inner.run(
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
        )
        if result.exit_code != 0:
            raise BackendControlError("could not install the public proxy CA")

    async def verify(self, workspace) -> tuple[PolicyEnforcement, ...]:
        from .quicksand_platform import HARDWARE_ACCELERATORS

        session = await workspace.start()
        inner = session._inner
        if not await inner.running():
            raise BackendControlError("Quicksand VM is not running")
        links = await inner.run(["sh", "-c", "ls /sys/class/net"], timeout=30)
        if links.exit_code != 0 or links.stdout.split() != [b"lo"]:
            raise BackendControlError("Quicksand VM has a network interface besides loopback")
        accelerator = inner.state.accelerator
        if accelerator not in HARDWARE_ACCELERATORS and not inner.state.run_options.get(
            "allow_software_emulation"
        ):
            raise BackendControlError("Quicksand VM runs without hardware acceleration")
        enforcement = []
        quotas = inner.workload_quotas
        if quotas:
            readback = await inner.vm.execute(
                shlex.join(["/bin/sh", "-c", READBACK, "koder-readback", WORKLOAD_CGROUP]),
                timeout=30,
            )
            observed = readback.stdout.split("\n")[:3] if readback.exit_code == 0 else []
            if observed != expected_readback(quotas):
                raise BackendControlError("Quicksand guest cgroup quotas were not confirmed")
            enforcement.append(
                PolicyEnforcement(
                    "compute resources",
                    "backend",
                    "VM CPU/RAM sizing plus a guest cgroup v2 quota for every workload command",
                    requested=", ".join(f"{key}={value}" for key, value in sorted(quotas.items())),
                    effective=", ".join(observed),
                    executor="quicksand",
                    evidence=("QEMU -smp/-m", "guest cgroup koder-workload"),
                )
            )
        return (
            *enforcement,
            PolicyEnforcement(
                "compute network",
                "backend",
                "Quicksand VM has only loopback; HTTP(S) reaches one host proxy over stdio"
                if self.forced_proxy
                else "Quicksand VM has only a loopback interface",
                requested="forced-proxy" if self.forced_proxy else "deny-all",
                effective=(
                    "forced-proxy (virtio-serial-relay)"
                    if getattr(inner.vm, "koder_control_socket", None)
                    else "forced-proxy (stdio-relay)"
                )
                if self.forced_proxy
                else "none",
                executor="quicksand",
                evidence=(
                    "NetworkMode.NONE",
                    "/sys/class/net == lo",
                    "virtio-serial io.koder.ctrl.0",
                ),
            ),
            PolicyEnforcement(
                "process isolation",
                "backend",
                f"QEMU hardware VM ({accelerator})",
                requested="vm",
                effective=f"vm ({accelerator})",
                executor="quicksand",
                evidence=("quicksand accelerator readback",),
            ),
        )

    async def seal(self, workspace):
        """Seal the SETUP process domain: in-place cgroup kill when supported, else VM restart."""
        session = await workspace.start()
        inner = session._inner
        if self._in_place_seal_supported:
            from .process_domain import run_process_domain

            await run_process_domain(
                lambda cmd, timeout=30: self._root_command(inner, cmd, timeout=timeout),
                action="seal",
                path=WORKLOAD_CGROUP,
                provider="Quicksand",
            )
        else:
            await inner.restart_process_domain()
            await self._prepare_process_domain(inner, str(session.state.manifest.root))
            if self.forced_proxy:
                await self._install_proxy_ca(inner)
        return await self.verify(workspace)

    async def apply_limits(self, new_plan: ExecutionPlan) -> None:
        if new_plan.config.limits.resources != self.plan.config.limits.resources:
            raise BackendControlError("Quicksand resources change only with a new generation")
        self.plan = new_plan

    async def command_running(self, workspace, process_id) -> bool | None:
        return None

    async def prepare_stdio(self, workspace, *, cwd, user=None, env=None):
        session = await workspace.start()
        inner = session._inner
        root = PurePosixPath(session.state.manifest.root)
        target = PurePosixPath(cwd)
        target = target if target.is_absolute() else root / target
        if ".." in target.parts or not target.is_relative_to(root):
            raise BackendControlError("workspace stdio cwd must stay inside its owned workspace")
        user_name = getattr(user, "name", user)
        use_launcher = inner.workload_launcher_path and user_name in (None, WORKLOAD_USER)
        return QuicksandStdioProcess(
            inner.vm,
            cwd=str(target),
            user=None if use_launcher else user_name,
            env=env,
            quotas={} if use_launcher else inner.workload_quotas,
            launcher_path=inner.workload_launcher_path if use_launcher else None,
        )

    async def prepare_relay_channel(self, workspace):
        """The dedicated virtio-serial bus for the proxy relay, running as koder-relay."""
        session = await workspace.start()
        inner = session._inner
        socket_path = getattr(inner.vm, "koder_control_socket", None)
        tcp_port = getattr(inner.vm, "koder_control_port", None)
        if socket_path or tcp_port is not None:
            return VirtioSerialChannel(
                inner.vm,
                socket_path,
                launcher_path=inner.relay_launcher_path,
                tcp_port=tcp_port,
            )
        return QuicksandStdioProcess(
            inner.vm,
            cwd="/",
            user=None if inner.relay_launcher_path else RELAY_USER,
            env={},
            quotas={},
            launcher_path=inner.relay_launcher_path,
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
        result = await inner.run(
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
        """PreparationEnvironmentBackend: guest OS/arch/python/image fingerprint."""
        session = await workspace.start()
        inner = session._inner
        result = await inner.run(
            [
                "python3",
                "-I",
                "-c",
                "import json,platform,sys;print(json.dumps({'os':platform.system().lower(),'arch':platform.machine().lower(),'python':sys.version.split()[0]}))",
            ],
            timeout=30,
        )
        if result.exit_code != 0:
            raise BackendControlError("Quicksand preparation environment probe failed")
        info = json.loads(result.stdout.decode("utf-8", "replace"))
        info["backend"] = "quicksand"
        info["image"] = inner.state.image
        if inner.state.prepared_image:
            info["prepared_image"] = inner.state.prepared_image
        return {str(k): str(v) for k, v in info.items() if v}

    async def workspace_metadata(self, session, path: Path, *, user=None) -> tuple[str, int] | None:
        inner = session._inner
        target = await inner._validate_path_access(path)
        code = (
            "import os,stat,sys\n"
            "try: st=os.lstat(sys.argv[1])\n"
            "except FileNotFoundError: sys.exit(44)\n"
            "k='d' if stat.S_ISDIR(st.st_mode) else 'l' if stat.S_ISLNK(st.st_mode) else '-' if stat.S_ISREG(st.st_mode) else '?'\n"
            "print(f'{k} {stat.S_IMODE(st.st_mode)}')\n"
        )
        res = await inner.run(
            ["python3", "-I", "-c", code, str(target)],
            timeout=30,
            user=getattr(user, "name", user),
        )
        if res.exit_code == 44:
            return None
        if res.exit_code != 0:
            raise BackendControlError("Quicksand metadata probe failed")
        kind, mode_s = res.stdout.decode().strip().split(" ", 1)
        return kind, int(mode_s) & 0o777

    async def chmod_workspace(self, session, path: Path, mode: int, *, user=None) -> None:
        inner = session._inner
        target = await inner._validate_path_access(path, for_write=True)
        res = await inner.run(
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
            raise BackendControlError("Quicksand chmod failed")

    async def remove_empty_directory(self, session, path: Path, *, user=None) -> None:
        inner = session._inner
        target = await inner._validate_path_access(path, for_write=True)
        res = await inner.run(
            ["python3", "-I", "-c", "import os,sys; os.rmdir(sys.argv[1])", str(target)],
            timeout=30,
            user=getattr(user, "name", user),
        )
        if res.exit_code != 0:
            raise BackendControlError("Quicksand rmdir failed")

    async def prepare_command_environment(
        self, session, command: str, values
    ) -> tuple[str, Path | None]:
        from agents.sandbox.types import User

        from .command_environment import prepare_command_environment as _prepare_env

        return await _prepare_env(
            session,
            command,
            values,
            user=User(name=WORKLOAD_USER),
            directory=Path(".koder-env"),
            setup_user="root",
            backend=None,
        )

    async def cleanup_command_environment(self, session, path: Path | None) -> None:
        from agents.sandbox.types import User

        from .command_environment import cleanup_environment_file

        await cleanup_environment_file(session, path, user=User(name=WORKLOAD_USER), backend=None)

    async def checkpoint(self, workspace, store):
        """SetupReplacementControl: persist workspace snapshot before compute replacement."""
        session = await workspace.start()
        return await store.checkpoint(session)

    async def replacement_options(self, workspace, options):
        return options

    async def record_fast_checkpoint(
        self, workspace, checkpoint_id: int, target_dir: Path
    ) -> Path | None:
        """Freeze an online qcow2 CoW overlay via QMP for fast /rewind ... code restore."""
        from .quicksand_sdk import qmp_snapshot_overlay

        session = await workspace.start()
        inner = session._inner
        if not (
            getattr(inner.vm, "koder_qmp_socket", None) or getattr(inner.vm, "koder_qmp_port", None)
        ):
            return None
        overlay_path = Path(target_dir) / f"checkpoint-{checkpoint_id}.qcow2"
        frozen = await qmp_snapshot_overlay(inner.vm, overlay_path)
        self._fast_checkpoints[int(checkpoint_id)] = frozen
        return frozen

    async def fast_rewind(self, workspace, checkpoint_id: int) -> list[str] | None:
        """Restore from a QMP-frozen CoW overlay when available; return None to fall back."""
        frozen = self._fast_checkpoints.get(int(checkpoint_id))
        if frozen is None or not frozen.is_file():
            return None
        session = await workspace.start()
        inner = session._inner
        if hasattr(inner, "restore_cow_overlay"):
            await inner.restore_cow_overlay(frozen)
            await self._prepare_process_domain(inner, str(session.state.manifest.root))
            if self.forced_proxy:
                await self._install_proxy_ca(inner)
            return [str(frozen.name)]
        return None

    async def _stop_all(self) -> StopResult:
        for inner in self._sessions:
            await inner.close_vm()
        running = [inner for inner in self._sessions if await inner.running()]
        if running:
            return StopResult("unconfirmed", "quicksand-vm-still-running")
        return StopResult("confirmed-deleted", "quicksand-vms-stopped")

    async def closed_result(self, workspace) -> StopResult:
        return await self._stop_all()

    async def terminate(self, client, session) -> StopResult:
        return await self._stop_all()

    async def terminate_by_owner(self, owner, *, creation_settled=False, expected_context=None):
        if not isinstance(owner, str) or len(owner) != 32 or set(owner) - set("0123456789abcdef"):
            raise BackendControlError("Quicksand cleanup requires an exact opaque owner")
        if owner == self.owner:
            result = await self._stop_all()
        else:
            # A crashed generation: its marked QEMU processes and VM directories only.
            result = await reclaim_owner_vms(owner)
        if not creation_settled and result.status == "confirmed-deleted":
            return StopResult("unconfirmed", "quicksand-owner-create-unsettled")
        return result

    async def aclose(self) -> None:
        await self._stop_all()


def owner_processes(owner: str, listing: str) -> list[int]:
    """QEMU processes whose command line carries exactly this generation's marker."""
    from .quicksand_sdk import owner_marker

    marker = owner_marker(owner)
    found = []
    for line in listing.splitlines():
        pid, _, command = line.strip().partition(" ")
        words = command.split()
        if (
            pid.isdigit()
            and words
            and Path(words[0]).name.startswith("qemu-system-")
            and any(a == "-name" and b == marker for a, b in zip(words, words[1:]))
        ):
            found.append(int(pid))
    return found


VM_RECORD = "koder-vm.json"


def _temp_root() -> Path:
    import sys
    import tempfile

    return Path(tempfile.gettempdir()) if sys.platform == "win32" else Path("/tmp")


def process_listing() -> str:
    import shutil
    import subprocess
    import sys

    if sys.platform == "win32":
        command = [
            "powershell",
            "-NoProfile",
            "-Command",
            'Get-CimInstance Win32_Process | ForEach-Object { "$($_.ProcessId) $($_.CommandLine)" }',
        ]
        return subprocess.run(command, capture_output=True, text=True, timeout=10).stdout
    command = [shutil.which("ps") or "/bin/ps", "-axww", "-o", "pid=,command="]
    return subprocess.run(command, capture_output=True, text=True, timeout=10).stdout


def process_start_time(pid: int) -> str | None:
    """The kernel's start time for ``pid``; a reused PID has a different one."""
    import shutil
    import subprocess
    import sys

    if sys.platform == "win32":
        command = [
            "powershell",
            "-NoProfile",
            "-Command",
            f"(Get-CimInstance Win32_Process -Filter 'ProcessId={int(pid)}').CreationDate",
        ]
        result = subprocess.run(command, capture_output=True, text=True, timeout=10)
        return result.stdout.strip() or None if result.returncode == 0 else None
    command = [shutil.which("ps") or "/bin/ps", "-o", "lstart=", "-p", str(pid)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=10)
    return result.stdout.strip() or None if result.returncode == 0 else None


def record_vm_identity(owner: str, directory) -> None:
    """Persist {pid, start_time, owner, overlay_dir} beside a VM's disk layers."""
    if not owner or directory is None:
        return
    pids = owner_processes(owner, process_listing())
    record = {
        "owner": owner,
        "overlay_dir": str(directory),
        "vms": [{"pid": pid, "start_time": process_start_time(pid)} for pid in pids],
    }
    (Path(directory) / VM_RECORD).write_text(json.dumps(record), encoding="utf-8")


def recorded_start_times(owner: str) -> dict[int, str]:
    from .quicksand_sdk import vm_directory_prefix

    times: dict[int, str] = {}
    for directory in _temp_root().glob(vm_directory_prefix(owner) + "*"):
        try:
            record = json.loads((directory / VM_RECORD).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if record.get("owner") != owner:
            continue
        for vm in record.get("vms", ()):
            if isinstance(vm.get("pid"), int) and isinstance(vm.get("start_time"), str):
                times[vm["pid"]] = vm["start_time"]
    return times


async def reclaim_owner_vms(owner: str, *, grace: float = 20.0) -> StopResult:
    import os
    import shutil
    import signal
    import subprocess
    import sys

    from .quicksand_sdk import vm_directory_prefix

    def listing() -> str:
        return process_listing()

    try:
        marked = owner_processes(owner, await asyncio.to_thread(listing))
        recorded = recorded_start_times(owner)
        # A recorded PID must still have its recorded start time (PID reuse guard).
        pids = [
            pid
            for pid in marked
            if pid not in recorded
            or await asyncio.to_thread(process_start_time, pid) == recorded[pid]
        ]
        if len(pids) != len(marked):
            return StopResult("unconfirmed", "quicksand-owner-vm-identity-mismatch")
        signals = (signal.SIGTERM,) if sys.platform == "win32" else (signal.SIGTERM, signal.SIGKILL)
        for number in signals:
            for pid in pids:
                with suppress(ProcessLookupError, PermissionError, OSError):
                    os.kill(pid, number)
            loop = asyncio.get_running_loop()
            deadline = loop.time() + (grace if number == signal.SIGTERM else 5)
            while pids and loop.time() < deadline:
                await asyncio.sleep(0.2)
                pids = owner_processes(owner, await asyncio.to_thread(listing))
            if not pids:
                break
    except (OSError, subprocess.SubprocessError):
        return StopResult("unconfirmed", "quicksand-process-list-failed")
    if pids:
        return StopResult("unconfirmed", "quicksand-owner-vm-still-running")
    for directory in _temp_root().glob(vm_directory_prefix(owner) + "*"):
        if directory.is_dir() and not directory.is_symlink():
            shutil.rmtree(directory, ignore_errors=True)
    return StopResult("confirmed-deleted", "quicksand-owner-vms-absent")


_CONTROL_LAUNCH = r"""
p=""
for d in /sys/class/virtio-ports/*; do [ "$(cat "$d/name")" = "$1" ] && p=/dev/$(basename "$d"); done
[ -n "$p" ] || exit 70
echo $$ > "$2"
shift 2
exec 3<>"$p"
exec "$@" <&3 >&3 2>/dev/null 3<&-
"""


class VirtioSerialChannel:
    """The relay's byte stream over the dedicated virtio-serial port io.koder.ctrl.0.

    The guest program's stdin and stdout are the port itself; the host side is the
    QEMU chardev socket, so relay frames never share the guest agent's channel.
    """

    def __init__(
        self,
        vm,
        socket_path,
        *,
        launcher_path: str | None = None,
        tcp_port: int | None = None,
    ):
        from .quicksand_sdk import CONTROL_PORT

        self.vm, self.socket_path, self.port = vm, socket_path, CONTROL_PORT
        self.launcher_path = launcher_path
        self.tcp_port = tcp_port
        self.pid_file = f"/run/koder-relay-{uuid.uuid4().hex}.pid"
        self._task: asyncio.Task | None = None
        self._reader = self._writer = None

    async def start(self, argv) -> None:
        launch_argv = (
            ["/usr/bin/python3", "-I", self.launcher_path, *[str(part) for part in argv]]
            if self.launcher_path
            else list(argv)
        )
        command = shlex.join(
            ["/bin/sh", "-c", _CONTROL_LAUNCH, "koder-ctrl", self.port, self.pid_file, *launch_argv]
        )
        self._task = asyncio.create_task(self.vm.execute(command, timeout=86400))
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 10
        while True:
            try:
                if self.tcp_port is not None:
                    self._reader, self._writer = await asyncio.open_connection(
                        "127.0.0.1", self.tcp_port
                    )
                else:
                    self._reader, self._writer = await asyncio.open_unix_connection(
                        self.socket_path
                    )
                return
            except OSError:
                if loop.time() > deadline or self._task.done():
                    raise ConnectionError("Quicksand control port is unavailable") from None
                await asyncio.sleep(0.1)

    async def read(self, max_bytes):
        data = await self._reader.read(max_bytes)
        return ("stdout", data) if data else None

    async def write(self, value) -> None:
        self._writer.write(value)
        await self._writer.drain()

    def revoke(self) -> None:
        if self._writer is not None and not self._writer.is_closing():
            self._writer.transport.abort()

    async def aclose(self) -> None:
        self.revoke()
        with suppress(Exception):
            # The guest end must not outlive this relay: the next one reopens the port.
            await self.vm.execute(
                shlex.join(
                    [
                        "/bin/sh",
                        "-c",
                        'kill -9 "$(cat "$1")" 2>/dev/null; rm -f "$1"',
                        "k",
                        self.pid_file,
                    ]
                ),
                timeout=10,
            )
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)


class _ControlledClient:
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
        # This generation's marker and quotas: reclaiming the previous generation
        # matches its own marker and must never hit the VM booted here.
        state.run_options = {
            **(state.run_options or {}),
            "owner": self._adapter.owner,
            "workload_quotas": quotas_for(self._adapter.plan.config.limits.resources),
        }
        session = await self._client.resume(state)
        try:
            await self._adapter.start_session(session)
        except BaseException:
            await self._adapter.terminate(self, session)
            raise
        return session

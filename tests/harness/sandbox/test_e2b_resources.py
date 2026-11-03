"""Execute emitted guest control scripts on an owned fake cgroup filesystem.

These checks exercise script decisions and SDK ordering, not kernel enforcement.
No real guest, host cgroup, /proc entry, or provider account is accessed.
"""

from __future__ import annotations

import ast
import builtins
import io
import shlex
import tarfile
from contextlib import contextmanager, redirect_stdout
from datetime import datetime, timezone
from pathlib import PurePosixPath
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from agents.extensions.sandbox.e2b import E2BSandboxClient, E2BSandboxClientOptions
from agents.sandbox import Manifest
from agents.sandbox.snapshot import LocalSnapshot

from koder_agent.harness.sandbox.backend_control import BackendControlError, prepare_backend_plan
from koder_agent.harness.sandbox.control import Phase, StopResult
from koder_agent.harness.sandbox.e2b_control import resource_values
from koder_agent.harness.sandbox.policy import SandboxPolicy


def configured(**resources):
    policy = SandboxPolicy.from_config(
        {
            "enabled": True,
            "executionMode": "workspace",
            "version": 1,
            "backend": "e2b",
            "limits": {"resources": resources},
        }
    )
    return prepare_backend_plan(policy, SimpleNamespace(backend="e2b"))


class GuestCgroups:
    def __init__(self, root):
        self.root = root
        self.writes = []
        self.scripts = []
        self.ignore_writes = set()
        self.unowned = set()
        self.unavailable_files = set()
        self.thread_pidfds = True
        self.thread_signals = []
        self.now = 0
        self.put("/proc/self/mountinfo", "1 0 0:1 / /sys/fs/cgroup rw - cgroup2 cgroup rw\n")
        for name, value in {
            "cgroup.controllers": "cpu memory pids",
            "cgroup.subtree_control": "",
            "cgroup.type": "domain",
            "cgroup.procs": "",
            "cgroup.threads": "",
        }.items():
            self.put("/sys/fs/cgroup/" + name, value)

    def host_path(self, path):
        relative = PurePosixPath(path).relative_to("/")
        assert ".." not in relative.parts
        return self.root / str(relative)

    def put(self, path, value):
        target = self.host_path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(value)

    def group_files(self, path):
        for name, value in {
            "cgroup.type": "domain",
            "cgroup.events": "populated 0\nfrozen 0\n",
            "cgroup.procs": "",
            "cgroup.threads": "",
            "cgroup.kill": "",
            "cgroup.freeze": "0",
            "cgroup.subtree_control": "",
        }.items():
            if name not in self.unavailable_files:
                self.put(str(path / name), value)
        self.controller_files(path)

    def controller_files(self, path):
        enabled = self.host_path("/sys/fs/cgroup/cgroup.subtree_control").read_text().split()
        for name, value in {
            "cpu.max": "max 100000",
            "memory.max": "max",
            "memory.swap.max": "max",
            "pids.max": "max",
            "pids.current": "0",
        }.items():
            target = path / name
            if (
                name.split(".")[0] in enabled
                and name not in self.unavailable_files
                and not self.host_path(str(target)).exists()
            ):
                self.put(str(target), value)

    def path(self, value):
        guest = self

        class Path:
            def __init__(self, value):
                self.value = PurePosixPath(value)

            def __str__(self):
                return str(self.value)

            def __eq__(self, other):
                return self.value == other.value

            def __truediv__(self, child):
                return Path(self.value / child)

            @property
            def parent(self):
                return Path(self.value.parent)

            @property
            def name(self):
                return self.value.name

            def lstat(self):
                metadata = guest.host_path(self.value).lstat()
                return SimpleNamespace(
                    st_uid=1000 if str(self) in guest.unowned else 0,
                    st_mode=metadata.st_mode,
                )

            def is_symlink(self):
                return guest.host_path(self.value).is_symlink()

            def read_text(self):
                return guest.host_path(self.value).read_text()

            def write_text(self, value):
                guest.writes.append((str(self), value))
                if str(self) in guest.ignore_writes:
                    return len(value)
                if self.name == "cgroup.freeze":
                    events = self.parent / "cgroup.events"
                    text = events.read_text()
                    text = text.replace("frozen 0", "frozen " + value).replace(
                        "frozen 1", "frozen " + value
                    )
                    guest.put(str(events), text)
                if str(self) == "/sys/fs/cgroup/cgroup.subtree_control":
                    enabled = set(self.read_text().split()) | {
                        part.removeprefix("+") for part in value.split()
                    }
                    value = " ".join(sorted(enabled))
                    guest.put(str(self), value)
                    for group in guest.host_path("/sys/fs/cgroup").glob("koder-*"):
                        guest.controller_files(PurePosixPath("/sys/fs/cgroup") / group.name)
                    return len(value)
                return guest.host_path(self.value).write_text(value)

            def mkdir(self, *, mode):
                guest.host_path(self.value).mkdir(mode=mode)
                guest.group_files(self.value)

        return Path(value)

    async def run(self, command, **kwargs):
        assert kwargs["user"] == "root"
        assert kwargs["envs"]["HOME"] == "/root"
        code = shlex.split(command)[-1]
        self.scripts.append(code)
        ast.parse(code)
        shared_domain = code.startswith("_koder_domain=")
        if not code.startswith("group_path=") and not shared_domain:
            # Account provisioning and launcher installation stay simulated.
            return SimpleNamespace(stdout="", exit_code=0)

        def guest_import(name, *args, **kwargs):
            if name == "pathlib":
                return SimpleNamespace(Path=self.path)
            if name == "os":

                def pidfd_open(tid, flags):
                    assert flags == 128
                    if not self.thread_pidfds:
                        raise OSError(22, "thread pidfds unsupported")
                    return tid

                return SimpleNamespace(
                    geteuid=lambda: 0,
                    getpid=lambda: 123,
                    pidfd_open=pidfd_open,
                    open=lambda path, flags: (path.lstat(), 1)[1],
                    close=lambda descriptor: None,
                    O_WRONLY=1,
                    O_CLOEXEC=2,
                    O_NOFOLLOW=4,
                    O_EXCL=128,
                )
            if name == "signal":

                def send(descriptor, sig):
                    if sig:
                        self.thread_signals.append(descriptor)
                        self.put(domain_path + "/cgroup.events", "populated 0\nfrozen 1\n")

                return SimpleNamespace(pidfd_send_signal=send, SIGKILL=9)
            if name == "select":
                return SimpleNamespace(
                    POLLIN=1,
                    poll=lambda: SimpleNamespace(register=lambda *args: None, poll=lambda _: []),
                )
            if name == "time":

                def sleep(seconds):
                    self.now += seconds

                return SimpleNamespace(monotonic=lambda: self.now, sleep=sleep)
            assert name in {"json", "hashlib", "stat", "sys", "__future__"}
            return builtins.__import__(name, *args, **kwargs)

        output = io.StringIO()
        with redirect_stdout(output):
            namespace = {
                "__name__": "synthetic_guest",
                "__builtins__": {**vars(builtins), "__import__": guest_import},
            }
            if shared_domain:
                tree = ast.parse(code)
                domain_path = ast.literal_eval(tree.body[2].value.args[1])
                exec(ast.literal_eval(tree.body[1].value.args[0]), namespace)
                exec(
                    compile(ast.Module(body=[tree.body[2]], type_ignores=[]), "domain.py", "exec"),
                    {"_koder_domain": namespace},
                )
            else:
                exec(code, namespace)
        return SimpleNamespace(stdout=output.getvalue(), exit_code=0)

    def attach(self, adapter):
        adapter.sandbox = SimpleNamespace(commands=SimpleNamespace(run=self.run))

    def limits(self, adapter):
        return {
            name: self.host_path(adapter.cgroup_path + "/" + name).read_text()
            for name in resource_values(adapter.plan.config.limits.resources)
        }


@pytest.fixture
def guest(tmp_path):
    return GuestCgroups(tmp_path / "guest")


@pytest.mark.asyncio
async def test_requested_caps_are_written_and_verified_before_launcher_publication(guest):
    plan, adapter = configured(cpu=0.123456, memoryMiB=128, pids=32)
    guest.attach(adapter)
    await adapter.prepare_process_domain()
    assert guest.limits(adapter) == {
        "cpu.max": "12345 100000",
        "memory.max": str(128 * 1024 * 1024),
        "memory.swap.max": "0",
        "pids.max": "32",
    }
    assert "workload_user_has_existing_processes" in guest.scripts[0]
    assert guest.scripts[1].startswith("group_path=")
    assert "['report_operation']('preflight'," in guest.scripts[2]
    launcher = next(
        node.args[0].value
        for node in ast.walk(ast.parse(guest.scripts[3]))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "write_text"
    )
    for current in (33, 32):
        events = []

        @contextmanager
        def guest_open(path, mode="r"):
            if path.endswith("/cgroup.procs"):
                assert mode == "w"
                stream = io.StringIO()
                yield stream
                events.append(("join", stream.getvalue()))
            else:
                assert mode == "r"
                value = "32" if path.endswith("/pids.max") else str(current)
                yield io.StringIO(value)

        modules = {
            "os": SimpleNamespace(
                getpid=lambda: 123,
                SCHED_OTHER=0,
                sched_param=lambda priority: priority,
                sched_setscheduler=lambda *args: events.append(("scheduler", args)),
                setgroups=lambda groups: events.append(("groups", groups)),
                setgid=lambda gid: events.append(("gid", gid)),
                setuid=lambda uid: events.append(("uid", uid)),
                execvp=lambda *args: events.append(("exec", args)),
            ),
            "pwd": SimpleNamespace(getpwnam=lambda name: SimpleNamespace(pw_uid=1000, pw_gid=1000)),
            "resource": SimpleNamespace(
                RLIMIT_RTPRIO=14,
                setrlimit=lambda *args: events.append(("rtprio", args)),
            ),
            "ctypes": SimpleNamespace(
                CDLL=lambda *args, **kwargs: SimpleNamespace(prctl=lambda *args: 0)
            ),
            "sys": SimpleNamespace(argv=[adapter.launcher_path, "workload"]),
        }
        namespace = {
            "__builtins__": {
                **vars(builtins),
                "__import__": lambda name, *args, **kwargs: modules[name],
                "open": guest_open,
            }
        }
        if current > 32:
            with pytest.raises(RuntimeError, match="PID limit reached"):
                exec(launcher, namespace)
            assert events == [("join", "123")]
        else:
            exec(launcher, namespace)
            assert events == [
                ("join", "123"),
                ("scheduler", (0, 0, 0)),
                ("rtprio", (14, (0, 0))),
                ("groups", []),
                ("gid", 1000),
                ("uid", 1000),
                ("exec", ("workload", ["workload"])),
            ]
    assert await adapter._resource_operation(
        "verify", plan.config.limits.resources
    ) == guest.limits(adapter)


def test_cpu_conversion_supports_small_bandwidth_without_exceeding_request():
    plan, _ = configured(cpu=0.001)
    assert resource_values(plan.config.limits.resources) == {"cpu.max": "1000 1000000"}
    with pytest.raises(BackendControlError, match="at least 0.001"):
        configured(cpu=0.0009)


@pytest.mark.asyncio
@pytest.mark.parametrize("controller", ["cpu", "memory", "pids"])
async def test_unavailable_requested_controller_fails_before_launcher(guest, controller):
    _, adapter = configured(cpu=1, memoryMiB=128, pids=32)
    guest.attach(adapter)
    guest.put(
        "/sys/fs/cgroup/cgroup.controllers", " ".join({"cpu", "memory", "pids"} - {controller})
    )
    with pytest.raises(BackendControlError, match="unavailable.*" + controller):
        await adapter.prepare_process_domain()
    assert len(guest.scripts) == 2
    assert guest.writes == []


@pytest.mark.asyncio
async def test_unsafe_delegation_or_non_cgroup_mount_never_writes_limits(guest):
    plan, adapter = configured(cpu=1)
    guest.attach(adapter)
    delegated = "/sys/fs/cgroup/cgroup.procs"
    guest.unowned.add(delegated)
    with pytest.raises(BackendControlError, match="unsafe cgroup delegation"):
        await adapter._resource_operation("create", plan.config.limits.resources)
    guest.unowned.clear()
    guest.put("/proc/self/mountinfo", "1 0 0:1 / /sys/fs/cgroup rw - tmpfs tmpfs rw\n")
    with pytest.raises(BackendControlError, match="cgroup v2 root mount"):
        await adapter._resource_operation("create", plan.config.limits.resources)
    assert guest.writes == []


@pytest.mark.asyncio
async def test_readback_mismatch_never_publishes_launcher_or_commits_plan(guest):
    plan, adapter = configured(cpu=1, memoryMiB=128)
    guest.attach(adapter)
    memory = adapter.cgroup_path + "/memory.max"
    guest.ignore_writes.add(memory)
    with pytest.raises(BackendControlError, match="readback mismatch: memory.max"):
        await adapter.prepare_process_domain()
    assert len(guest.scripts) == 2
    assert adapter.plan is plan


@pytest.mark.asyncio
async def test_missing_swap_interface_rejects_memory_limit_before_launcher(guest):
    _, adapter = configured(memoryMiB=128)
    guest.attach(adapter)
    guest.unavailable_files.add("memory.swap.max")
    with pytest.raises(BackendControlError, match="memory.swap.max"):
        await adapter.prepare_process_domain()
    assert len(guest.scripts) == 2
    assert not any(path.startswith(adapter.cgroup_path) for path, _ in guest.writes)


@pytest.mark.asyncio
async def test_quiescent_narrowing_checks_declared_and_actual_limits(guest):
    plan, adapter = configured(cpu=1, memoryMiB=128, pids=64)
    guest.attach(adapter)
    await adapter.prepare_process_domain()
    narrower, _ = configured(cpu=0.5, memoryMiB=64, pids=32)
    adapter.control = SimpleNamespace(phase=Phase.RUN)
    writes = list(guest.writes)
    with pytest.raises(BackendControlError, match="closed command admission"):
        await adapter.apply_limits(narrower)
    adapter.control.phase = Phase.SEALING
    guest.put(adapter.cgroup_path + "/cgroup.events", "populated 1\nfrozen 0\n")
    with pytest.raises(BackendControlError, match="not quiescent"):
        await adapter.apply_limits(narrower)
    assert guest.writes == writes
    guest.put(adapter.cgroup_path + "/cgroup.events", "populated 0\nfrozen 0\n")
    await adapter.apply_limits(narrower)
    assert adapter.plan is narrower
    assert guest.limits(adapter)["cpu.max"] == "50000 100000"
    assert guest.limits(adapter)["memory.max"] == str(64 * 1024 * 1024)
    assert guest.limits(adapter)["pids.max"] == "32"
    with pytest.raises(BackendControlError, match="widen cpu"):
        await adapter.apply_limits(plan)
    guest.put(adapter.cgroup_path + "/cpu.max", "10000 100000")
    tighter, _ = configured(cpu=0.25, memoryMiB=32, pids=16)
    writes = list(guest.writes)
    with pytest.raises(BackendControlError, match="widen effective cpu.max"):
        await adapter.apply_limits(tighter)
    assert guest.writes == writes
    assert adapter.plan is narrower


@pytest.mark.asyncio
async def test_tightening_can_enable_a_new_controller_but_requires_swap_boundary(guest):
    _, adapter = configured(pids=32)
    guest.attach(adapter)
    await adapter.prepare_process_domain()
    tighter, _ = configured(cpu=0.5, memoryMiB=128, pids=16)
    with pytest.raises(BackendControlError, match="closed command admission"):
        await adapter.apply_limits(tighter)
    adapter.control = SimpleNamespace(phase=Phase.SEALING)
    await adapter.apply_limits(tighter)
    assert guest.limits(adapter)["memory.swap.max"] == "0"
    guest.host_path(adapter.cgroup_path + "/memory.swap.max").unlink()
    with pytest.raises(BackendControlError, match="memory.swap.max"):
        await adapter._resource_operation("verify", tighter.config.limits.resources)


@pytest.mark.asyncio
async def test_effective_report_distinguishes_workload_caps_and_provider_allocation(guest):
    _, adapter = configured(cpu=0.5, memoryMiB=128, pids=32)
    guest.attach(adapter)
    await adapter.prepare_process_domain()
    adapter._verified_info = AsyncMock(
        return_value=SimpleNamespace(cpu_count=2, memory_mb=512, end_at=datetime.now(timezone.utc))
    )
    reports = await adapter.verify_session(Mock())
    resources = next(item for item in reports if item.restriction == "compute resources")
    allocation = next(item for item in reports if item.restriction == "provider allocation")
    assert resources.effective == {
        "scope": "workload cgroup",
        "path": adapter.cgroup_path,
        "limits": guest.limits(adapter),
    }
    assert allocation.effective == {"cpu": 2, "memory_mib": 512}
    guest.put(adapter.cgroup_path + "/pids.max", "max")
    with pytest.raises(BackendControlError, match="readback mismatch: pids.max"):
        await adapter.verify_session(Mock())


@pytest.mark.asyncio
@pytest.mark.parametrize("capability", ["memory", "freezer", "thread-pidfd"])
async def test_sdk_create_failure_deletes_compute_before_inputs_or_workload(
    guest, monkeypatch, capability
):
    import koder_agent.harness.sandbox.e2b_control as module

    _, adapter = configured(memoryMiB=128)
    adapter.allocation_context = AsyncMock(return_value={})
    adapter.terminate = AsyncMock(return_value=StopResult("confirmed-deleted", "fixture"))
    adapter.verify_session = AsyncMock()
    if capability == "memory":
        guest.put("/sys/fs/cgroup/cgroup.controllers", "cpu pids")
        reason = "unavailable.*memory"
    elif capability == "freezer":
        guest.unavailable_files.add("cgroup.freeze")
        reason = "E2B process domain: .*cgroup.freeze"
    else:
        guest.thread_pidfds = False
        reason = "E2B process domain: .*pidfd_open"
    native = SimpleNamespace(sandbox_id="synthetic", commands=SimpleNamespace(run=guest.run))
    create = AsyncMock(return_value=native)
    monkeypatch.setattr(module, "_import_sandbox_class", lambda _: SimpleNamespace(create=create))
    manifest = Manifest(root="/workspace")
    client, options = adapter.configure(
        E2BSandboxClient(), E2BSandboxClientOptions(sandbox_type="e2b"), manifest
    )
    with pytest.raises(BackendControlError, match=reason):
        await client.create(manifest=manifest, options=options)
    adapter.terminate.assert_awaited_once()
    adapter.verify_session.assert_not_awaited()
    assert len(guest.scripts) == (2 if capability == "memory" else 3)


@pytest.mark.asyncio
async def test_seal_uses_shared_frozen_thread_stop_without_recreating_or_changing_caps(guest):
    plan, adapter = configured(cpu=0.5, memoryMiB=128, pids=32)
    guest.attach(adapter)
    await adapter.prepare_process_domain()
    limits = guest.limits(adapter)
    guest.put(adapter.cgroup_path + "/cgroup.events", "populated 1\nfrozen 0\n")
    guest.put(adapter.cgroup_path + "/cgroup.procs", "300")
    guest.put(adapter.cgroup_path + "/cgroup.threads", "301")
    guest.put("/proc/301/cgroup", "0::/" + PurePosixPath(adapter.cgroup_path).name)
    await adapter.seal(None)
    assert guest.thread_signals == [301]
    assert (
        guest.host_path(adapter.cgroup_path + "/cgroup.events").read_text()
        == "populated 0\nfrozen 0\n"
    )
    assert guest.limits(adapter) == limits
    assert adapter.plan is plan


@pytest.mark.asyncio
async def test_sdk_restore_reapplies_current_caps_on_new_generation(guest, monkeypatch, tmp_path):
    import koder_agent.harness.sandbox.e2b_control as module

    _, adapter = configured(cpu=0.5, memoryMiB=64, pids=16)
    adapter.allocation_context = AsyncMock(return_value={})
    adapter.recovery_context = {"synthetic": "account"}
    adapter.terminate_by_owner = AsyncMock(return_value=StopResult("confirmed-deleted", "fixture"))
    adapter.verify_session = AsyncMock()
    adapter.start_lease = Mock()
    native = SimpleNamespace(
        sandbox_id="replacement",
        commands=SimpleNamespace(run=guest.run),
        pty=Mock(),
        files=Mock(),
    )
    create = AsyncMock(return_value=native)
    monkeypatch.setattr(module, "_import_sandbox_class", lambda _: SimpleNamespace(create=create))
    manifest = Manifest(root="/workspace")
    client, options = adapter.configure(
        E2BSandboxClient(), E2BSandboxClientOptions(sandbox_type="e2b"), manifest
    )
    archive = tmp_path / "workspace.tar"
    with tarfile.open(archive, "w"):
        pass
    snapshot = LocalSnapshot(id="workspace", base_path=tmp_path)
    state = SimpleNamespace(
        assert_path_grants_rebound=Mock(),
        metadata={"koder_workspace_generation": "previous-owner"},
        workspace_persistence="tar",
        snapshot=snapshot,
        template=options.template,
        manifest=manifest,
    )
    restored = await client.resume(state)
    assert restored.state.sandbox_id == "replacement"
    assert guest.limits(adapter) == resource_values(adapter.plan.config.limits.resources)
    assert create.call_args.kwargs["metadata"]["koder_workspace_generation"] == adapter.owner
    adapter.terminate_by_owner.assert_awaited_once_with(
        "previous-owner", creation_settled=True, expected_context=adapter.recovery_context
    )

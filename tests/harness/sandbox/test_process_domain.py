"""Guest cgroup operations under a synthetic kernel; never mutate host cgroups."""

from __future__ import annotations

import ast
import json
from pathlib import PurePosixPath
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from koder_agent.harness.sandbox import process_domain as pd
from koder_agent.harness.sandbox.backend_control import BackendControlError

ROOT = "/sys/fs/cgroup"
GROUP = pd.process_domain_path("fixture-generation")


class Kernel:
    def __init__(self):
        self.files = {
            "/proc/self/mountinfo": "1 0 0:1 / /sys/fs/cgroup rw,nosuid - cgroup2 cgroup rw\n",
            ROOT + "/cgroup.type": "domain\n",
            ROOT + "/cgroup.procs": "1\n",
            ROOT + "/cgroup.threads": "1\n",
        }
        self.directories = {"/sys", "/sys/fs", ROOT}
        self.modes = {}
        self.uids = {}
        self.denied = set()
        self.writes, self.opened = [], []
        self.population = ["populated 0\nfrozen 0\n"]
        self.frozen = 0
        self.freezer_confirms = True
        self.handles, self.signals, self.closed = {}, [], []
        self.dead_handles = set()
        self.next_handle = 500
        self.now = 0
        kernel = self

        class Path(PurePosixPath):
            def lstat(self):
                value = str(self)
                if value not in kernel.files and value not in kernel.directories:
                    raise FileNotFoundError(value)
                return SimpleNamespace(
                    st_uid=kernel.uids.get(value, 0),
                    st_mode=kernel.modes.get(
                        value, 0o40755 if value in kernel.directories else 0o100644
                    ),
                )

            def read_text(self):
                self.lstat()
                if self.name == "cgroup.events":
                    events = (
                        kernel.population.pop(0)
                        if len(kernel.population) > 1
                        else kernel.population[0]
                    )
                    return events.replace("frozen 0", f"frozen {kernel.frozen}")
                return kernel.files[str(self)]

            def write_text(self, value):
                self.lstat()
                if str(self) in kernel.denied:
                    raise PermissionError(str(self))
                kernel.writes.append((str(self), value))
                kernel.files[str(self)] = value
                if self.name == "cgroup.freeze" and kernel.freezer_confirms:
                    kernel.frozen = int(value)

            def mkdir(self, mode):
                if str(self) in kernel.directories:
                    raise FileExistsError(str(self))
                kernel.directories.add(str(self))
                kernel.modes[str(self)] = 0o40000 | mode
                for name, value in {
                    "cgroup.type": "domain",
                    "cgroup.events": "populated 0\nfrozen 0",
                    "cgroup.kill": "",
                    "cgroup.freeze": "0",
                    "cgroup.procs": "",
                    "cgroup.threads": "",
                    "cgroup.subtree_control": "",
                }.items():
                    kernel.files[str(self / name)] = value

        self.Path = Path

    def pidfd_open(self, tid, flags):
        assert flags == 128
        self.next_handle += 1
        self.handles[self.next_handle] = tid
        return self.next_handle

    def pidfd_send_signal(self, descriptor, sig):
        self.signals.append((self.handles[descriptor], sig))
        if sig == 9:
            assert self.frozen == 1
            self.population = ["populated 0\nfrozen 0"]

    def poll(self):
        kernel = self

        class Poll:
            def register(self, descriptor, events):
                self.descriptor = descriptor

            def poll(self, timeout):
                return [(self.descriptor, 1)] if self.descriptor in kernel.dead_handles else []

        return Poll()

    def open(self, path, flags):
        path.lstat()
        if str(path) in self.denied:
            raise PermissionError(str(path))
        self.opened.append((str(path), flags))
        return 42

    def sleep(self, seconds):
        self.now += seconds

    def guest(self, source=None):
        namespace = {"__name__": "guest_process_domain"}
        exec(compile(source or pd._guest_source(), "guest_process_domain.py", "exec"), namespace)
        namespace.update(
            Path=self.Path,
            os=SimpleNamespace(
                geteuid=lambda: 0,
                getpid=lambda: 101,
                open=self.open,
                close=self.closed.append,
                pidfd_open=self.pidfd_open,
                O_EXCL=128,
                O_WRONLY=1,
                O_CLOEXEC=2,
                O_NOFOLLOW=4,
            ),
            signal=SimpleNamespace(pidfd_send_signal=self.pidfd_send_signal, SIGKILL=9),
            select=SimpleNamespace(poll=self.poll, POLLIN=1),
            time=SimpleNamespace(monotonic=lambda: self.now, sleep=self.sleep),
        )
        return namespace


def emitted_operation(kernel, action, capsys):
    tree = ast.parse(pd.operation_source(action, GROUP))
    source = ast.literal_eval(tree.body[1].value.args[0])
    namespace = kernel.guest(source)
    exec(
        compile(ast.Module(body=[tree.body[2]], type_ignores=[]), "operation.py", "exec"),
        {"_koder_domain": namespace},
    )
    return json.loads(capsys.readouterr().out)


def test_emitted_create_exercises_writable_kill_and_requires_empty_readback(capsys):
    kernel = Kernel()
    assert emitted_operation(kernel, "create", capsys) == {"path": GROUP, "populated": False}
    assert kernel.modes[GROUP] == 0o40700
    assert kernel.writes == [
        (GROUP + "/cgroup.freeze", "1"),
        (GROUP + "/cgroup.freeze", "0"),
        (GROUP + "/cgroup.kill", "1"),
        (GROUP + "/cgroup.freeze", "0"),
    ]
    assert kernel.signals == [(101, 0)]
    assert {path for path, _ in kernel.opened} == {
        GROUP + "/cgroup.procs",
        GROUP + "/cgroup.threads",
        GROUP + "/cgroup.kill",
        GROUP + "/cgroup.freeze",
    }


@pytest.mark.parametrize(
    "fstype,flags,super_flags",
    [("cgroup", "rw", "rw"), ("cgroup2", "ro", "rw"), ("cgroup2", "rw", "ro")],
)
def test_create_refuses_non_cgroup2_or_readonly_guest_mount_before_mkdir(
    fstype, flags, super_flags, capsys
):
    kernel = Kernel()
    kernel.files["/proc/self/mountinfo"] = (
        f"1 0 0:1 / /sys/fs/cgroup {flags} - {fstype} cgroup {super_flags}\n"
    )
    assert emitted_operation(kernel, "create", capsys) == {
        "error": "workload process domain requires a writable cgroup v2 mount"
    }
    assert GROUP not in kernel.directories
    assert not kernel.writes


@pytest.mark.parametrize("target", [ROOT, ROOT + "/cgroup.procs", ROOT + "/cgroup.threads"])
def test_create_refuses_untrusted_parent_migration_targets(target, capsys):
    kernel = Kernel()
    kernel.modes[target] = 0o40777
    report = emitted_operation(kernel, "create", capsys)
    assert report == {"error": "unsafe cgroup ownership or delegation: " + target}
    assert GROUP not in kernel.directories


@pytest.mark.parametrize("name", ["cgroup.kill", "cgroup.procs", "cgroup.threads", "cgroup.freeze"])
def test_create_requires_actual_write_access_to_kernel_interfaces(name, capsys):
    kernel = Kernel()
    kernel.denied.add(GROUP + "/" + name)
    report = emitted_operation(kernel, "create", capsys)
    assert name in report["error"]
    assert not kernel.writes


@pytest.mark.parametrize("defect", ["missing-kill", "threaded", "delegated", "symlink", "owner"])
def test_seal_refuses_an_unusable_or_replaced_domain(defect, capsys):
    kernel = Kernel()
    kernel.Path(GROUP).mkdir(mode=0o700)
    if defect == "missing-kill":
        del kernel.files[GROUP + "/cgroup.kill"]
    elif defect == "threaded":
        kernel.files[GROUP + "/cgroup.type"] = "threaded"
    elif defect == "delegated":
        kernel.files[GROUP + "/cgroup.subtree_control"] = "pids"
    elif defect == "symlink":
        kernel.modes[GROUP] = 0o120777
    else:
        kernel.uids[GROUP + "/cgroup.procs"] = 1000
    assert "error" in emitted_operation(kernel, "seal", capsys)
    assert not kernel.writes


def test_seal_waits_for_recursive_population_when_direct_process_list_is_empty(capsys):
    kernel = Kernel()
    kernel.Path(GROUP).mkdir(mode=0o700)
    kernel.population = ["populated 1\nfrozen 0", "populated 1\nfrozen 0", "populated 0\nfrozen 0"]
    assert kernel.files[GROUP + "/cgroup.procs"] == ""
    assert emitted_operation(kernel, "seal", capsys) == {"path": GROUP, "populated": False}
    assert kernel.now == 0.04
    assert kernel.writes == [(GROUP + "/cgroup.kill", "1"), (GROUP + "/cgroup.freeze", "0")]


@pytest.mark.parametrize("events", ["populated 1\nfrozen 0", "frozen 0", "populated 2\nfrozen 0"])
def test_seal_cannot_report_quiescence_without_valid_empty_events(events, capsys):
    kernel = Kernel()
    kernel.Path(GROUP).mkdir(mode=0o700)
    kernel.population = [events]
    report = emitted_operation(kernel, "seal", capsys)
    assert "error" in report
    assert "populated" in report["error"]


def test_seal_freezes_and_signals_a_stable_live_thread_when_kernel_kill_misses_it(capsys):
    kernel = Kernel()
    kernel.Path(GROUP).mkdir(mode=0o700)
    kernel.population = ["populated 1\nfrozen 0"]
    kernel.files[GROUP + "/cgroup.procs"] = "201"
    kernel.files[GROUP + "/cgroup.threads"] = "202"
    kernel.files["/proc/202/cgroup"] = "0::/" + PurePosixPath(GROUP).name
    assert emitted_operation(kernel, "seal", capsys) == {"path": GROUP, "populated": False}
    assert kernel.signals == [(202, 9)]
    assert kernel.frozen == 0
    assert kernel.next_handle in kernel.closed


@pytest.mark.parametrize("reused", [False, True])
def test_thread_signal_never_targets_mismatched_membership_or_a_dead_pidfd(
    reused, monkeypatch, capsys
):
    kernel = Kernel()
    kernel.Path(GROUP).mkdir(mode=0o700)
    kernel.population = ["populated 1\nfrozen 0"]
    kernel.files[GROUP + "/cgroup.threads"] = "202"
    kernel.files["/proc/202/cgroup"] = (
        "0::/" + PurePosixPath(GROUP).name if reused else "0::/outside-the-owned-group"
    )
    if reused:
        original = kernel.Path.read_text

        def read_text(path):
            value = original(path)
            if str(path) == "/proc/202/cgroup":
                kernel.dead_handles.add(kernel.next_handle)
            return value

        monkeypatch.setattr(kernel.Path, "read_text", read_text)
    assert "error" in emitted_operation(kernel, "seal", capsys)
    assert not kernel.signals
    assert kernel.frozen == 1


def test_unconfirmed_freeze_cannot_signal_threads(capsys):
    kernel = Kernel()
    kernel.Path(GROUP).mkdir(mode=0o700)
    kernel.population = ["populated 1\nfrozen 0"]
    kernel.files[GROUP + "/cgroup.threads"] = "202"
    kernel.freezer_confirms = False
    assert emitted_operation(kernel, "seal", capsys) == {
        "error": "workload process domain freezer did not confirm frozen=1"
    }
    assert not kernel.signals


def test_create_refuses_missing_thread_pidfd_capability_before_any_workload(capsys):
    kernel = Kernel()

    def unsupported(tid, flags):
        raise OSError(22, "Invalid argument")

    kernel.pidfd_open = unsupported
    report = emitted_operation(kernel, "create", capsys)
    assert "requires pidfd_open(PIDFD_THREAD)" in report["error"]
    assert not kernel.writes


def test_join_emission_moves_the_launcher_and_checks_membership():
    kernel = Kernel()
    kernel.Path(GROUP).mkdir(mode=0o700)
    tree = ast.parse(pd.join_source(GROUP))
    source = ast.literal_eval(tree.body[1].value.args[0])
    namespace = kernel.guest(source)
    exec(
        compile(ast.Module(body=[tree.body[2]], type_ignores=[]), "join.py", "exec"),
        {"_koder_domain": namespace},
    )
    assert kernel.writes == [(GROUP + "/cgroup.procs", "101")]


def test_join_refuses_failed_membership_readback():
    kernel = Kernel()
    kernel.Path(GROUP).mkdir(mode=0o700)
    guest = kernel.guest()
    real_read = guest["_read"]
    guest["_read"] = lambda path: "" if path.name == "cgroup.procs" else real_read(path)
    with pytest.raises(RuntimeError, match="did not confirm launcher membership"):
        guest["join"](GROUP)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload,reason",
    [
        ({"error": "cgroup.kill is unavailable"}, "cgroup.kill is unavailable"),
        ({"path": GROUP, "populated": True}, "did not confirm quiescence"),
        ({"path": GROUP, "populated": 0}, "did not confirm quiescence"),
        ({"path": "/wrong", "populated": False}, "did not confirm quiescence"),
        ("invalid JSON", "invalid evidence"),
    ],
)
async def test_host_requires_exact_guest_evidence_and_preserves_capability_reason(payload, reason):
    stdout = payload if isinstance(payload, str) else json.dumps(payload)
    command = AsyncMock(return_value=SimpleNamespace(stdout=stdout.encode()))
    with pytest.raises(BackendControlError, match=reason):
        await pd.run_process_domain(command, action="seal", path=GROUP, provider="Fixture")


@pytest.mark.asyncio
async def test_host_accepts_only_confirmed_domain_result():
    command = AsyncMock(
        return_value=SimpleNamespace(stdout=json.dumps({"path": GROUP, "populated": False}))
    )
    await pd.run_process_domain(command, action="create", path=GROUP, provider="Fixture")
    compile(command.call_args.args[0], "guest-operation.py", "exec")

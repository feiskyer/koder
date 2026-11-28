"""Owned cgroup v2 process domains for privileged Linux guest transports.

The guest must expose a writable cgroup v2 mount at /sys/fs/cgroup, with a
root-owned domain parent and nondelegated membership files. The kernel must
support cgroup.kill and cgroup.events (including recursive populated state).
The cgroup freezer and thread pidfds are required for kernels whose cgroup.kill
misses live threads after their thread-group leader exits.
No controller enablement, host cgroup mutation, daemon, or UID scan is used.
Run these operations only inside the allocation. Create the domain before
materializing inputs; a failed seal never counts as confirmed quiescence.
"""

from __future__ import annotations

import hashlib
import json
import os
import select
import signal
import stat
import sys
import time
from pathlib import Path


def _owned(path: Path) -> None:
    metadata = path.lstat()
    if stat.S_ISLNK(metadata.st_mode) or metadata.st_uid != 0 or metadata.st_mode & 0o022:
        raise RuntimeError("unsafe cgroup ownership or delegation: " + str(path))


def _read(path: Path) -> str:
    _owned(path)
    return path.read_text().strip()


def _writable(path: Path) -> None:
    _owned(path)
    descriptor = os.open(path, os.O_WRONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
    os.close(descriptor)


def _parent(group_path: str) -> Path:
    if os.geteuid() != 0:
        raise RuntimeError("workload process domain requires a privileged guest transport")
    parent, group = Path("/sys/fs/cgroup"), Path(group_path)
    if group.parent != parent or not group.name.startswith("koder-") or group.name == "koder-":
        raise RuntimeError("workload process domain requires a dedicated koder subgroup")
    mounts = [line.split() for line in Path("/proc/self/mountinfo").read_text().splitlines()]
    if not any(
        item[4] == str(parent)
        and item[item.index("-") + 1] == "cgroup2"
        and "rw" in item[5].split(",")
        and "rw" in item[item.index("-") + 3].split(",")
        for item in mounts
    ):
        raise RuntimeError("workload process domain requires a writable cgroup v2 mount")
    for directory in (parent.parent.parent, parent.parent, parent):
        _owned(directory)
    # In a full VM (initial cgroup namespace), the root cgroup omits cgroup.type
    # (kernel CFTYPE_NOT_ON_ROOT) because root is always a domain cgroup.
    try:
        if _read(parent / "cgroup.type") != "domain":
            raise RuntimeError("workload process domain requires a domain cgroup parent")
    except FileNotFoundError:
        pass
    for name in ("cgroup.procs", "cgroup.threads"):
        _owned(parent / name)
    return group


def _group(group_path: str) -> Path:
    group = _parent(group_path)
    _owned(group)
    if _read(group / "cgroup.type") != "domain":
        raise RuntimeError("workload process domain is not a domain cgroup")
    for name in ("cgroup.procs", "cgroup.threads", "cgroup.kill", "cgroup.freeze"):
        _writable(group / name)
    if _read(group / "cgroup.subtree_control"):
        raise RuntimeError("workload process domain must not delegate child controllers")
    return group


def _events(group: Path) -> dict[str, str]:
    events = dict(line.split() for line in _read(group / "cgroup.events").splitlines())
    if events.get("populated") not in {"0", "1"}:
        raise RuntimeError("workload process domain has no valid populated readback")
    if events.get("frozen") not in {"0", "1"}:
        raise RuntimeError("workload process domain has no valid frozen readback")
    return events


def _populated(group: Path) -> bool:
    return _events(group)["populated"] == "1"


def _freeze(group: Path, frozen: bool, deadline: float) -> None:
    value = str(int(frozen))
    _writable(group / "cgroup.freeze")
    (group / "cgroup.freeze").write_text(value)
    while _events(group)["frozen"] != value:
        if time.monotonic() >= deadline:
            raise RuntimeError("workload process domain freezer did not confirm frozen=" + value)
        time.sleep(0.02)


def _open_thread(tid: int) -> int:
    if not hasattr(os, "pidfd_open") or not hasattr(signal, "pidfd_send_signal"):
        raise RuntimeError("workload process domain requires thread pidfd support")
    try:
        # Linux include/uapi/linux/pidfd.h defines PIDFD_THREAD as O_EXCL.
        # pidfd_send_signal(..., flags=0) retains that individual-thread scope.
        return os.pidfd_open(tid, os.O_EXCL)
    except ProcessLookupError:
        raise
    except OSError as error:
        raise RuntimeError(
            "workload process domain requires pidfd_open(PIDFD_THREAD): " + str(error)
        ) from error


def _thread_signal_capability() -> None:
    descriptor = _open_thread(os.getpid())
    try:
        signal.pidfd_send_signal(descriptor, 0)
    except OSError as error:
        raise RuntimeError(
            "workload process domain requires thread pidfd_send_signal: " + str(error)
        ) from error
    finally:
        os.close(descriptor)


def _kill_frozen_threads(group: Path) -> None:
    if _events(group)["frozen"] != "1":
        raise RuntimeError("workload process domain must be frozen before thread signaling")
    mounts = [line.split() for line in Path("/proc/self/mountinfo").read_text().splitlines()]
    mount_root = next(item[3] for item in mounts if item[4] == "/sys/fs/cgroup")
    expected = mount_root.rstrip("/") + "/" + group.name
    for tid in map(int, _read(group / "cgroup.threads").split()):
        try:
            descriptor = _open_thread(tid)
        except ProcessLookupError:
            continue
        try:
            poller = select.poll()
            poller.register(descriptor, select.POLLIN)
            if poller.poll(0):
                continue
            try:
                membership = Path(f"/proc/{tid}/cgroup").read_text().splitlines()
            except FileNotFoundError:
                continue
            if "0::" + expected not in membership:
                raise RuntimeError("thread no longer belongs to the owned process domain")
            # The numeric TID can be reused while /proc is read. Recheck the
            # pinned thread after membership, then signal only that stable fd.
            if not poller.poll(0):
                try:
                    signal.pidfd_send_signal(descriptor, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        finally:
            os.close(descriptor)


def verify(group_path: str) -> None:
    """Require a protected, quiescent existing guest domain."""
    if _populated(_group(group_path)):
        raise RuntimeError("workload process domain is not quiescent")


def preflight(group_path: str) -> None:
    """Verify stop capabilities on an existing, quiescent owned guest domain."""
    group = Path(group_path)
    verify(group_path)
    _thread_signal_capability()
    _freeze(group, True, time.monotonic() + 5)
    _freeze(group, False, time.monotonic() + 5)
    seal(group_path)


def create(group_path: str) -> None:
    """Create a fresh domain and exercise the kernel kill/readback capability."""
    group = _parent(group_path)
    group.mkdir(mode=0o700)
    preflight(group_path)


def join(group_path: str) -> None:
    """Called by the trusted launcher before NoNewPrivs, UID drop, or exec."""
    group = _group(group_path)
    pid = str(os.getpid())
    (group / "cgroup.procs").write_text(pid)
    if pid not in _read(group / "cgroup.procs").split():
        raise RuntimeError("workload process domain did not confirm launcher membership")


def seal(group_path: str) -> None:
    """Kill all descendant processes/threads and require recursive empty state."""
    group = _group(group_path)
    (group / "cgroup.kill").write_text("1")
    deadline = time.monotonic() + 5
    grace = time.monotonic() + 0.1
    while _populated(group) and time.monotonic() < grace:
        time.sleep(0.02)
    if _populated(group):
        # Linux da13e0e72a73 / crun#2351: cgroup.kill on older kernels misses
        # live threads when their leader has exited. Freeze closes the fork
        # window; root-only cgroup membership prevents untrusted migration.
        _freeze(group, True, deadline)
        _kill_frozen_threads(group)
    while _populated(group):
        if time.monotonic() >= deadline:
            raise RuntimeError("workload process domain remains populated after cgroup.kill")
        time.sleep(0.02)
    _freeze(group, False, deadline)


def report_operation(action: str, group_path: str) -> None:
    """Print the bounded result consumed by the owning host control."""
    try:
        {"create": create, "preflight": preflight, "verify": verify, "seal": seal}[action](
            group_path
        )
        print(json.dumps({"path": group_path, "populated": False}))
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        print(json.dumps({"error": str(error)}))


def process_domain_path(owner: str) -> str:
    return "/sys/fs/cgroup/koder-" + hashlib.sha256(owner.encode()).hexdigest()[:32]


def _guest_source() -> str:
    return Path(__file__).read_text()


def operation_source(action: str, path: str) -> str:
    """Emit a standalone operation for an existing privileged python -c call."""
    return (
        "_koder_domain={'__name__':'koder_process_domain'}\n"
        f"exec({_guest_source()!r},_koder_domain)\n"
        f"_koder_domain['report_operation']({action!r},{path!r})\n"
    )


def join_source(path: str) -> str:
    """Emit protected membership admission into an existing trusted launcher."""
    return (
        "_koder_domain={'__name__':'koder_process_domain'}\n"
        f"exec({_guest_source()!r},_koder_domain)\n"
        f"_koder_domain['join']({path!r})\n"
        "del _koder_domain\n"
    )


async def run_process_domain(root_command, *, action: str, path: str, provider: str) -> None:
    """Run through the adapter's existing guest transport, with exact evidence."""
    from .backend_control import BackendControlError

    result = await root_command(operation_source(action, path))
    try:
        report = json.loads(result.stdout)
    except (ValueError, TypeError):
        raise BackendControlError(provider + " process domain returned invalid evidence") from None
    if isinstance(report, dict) and isinstance(report.get("error"), str):
        raise BackendControlError(provider + " process domain: " + report["error"])
    if report != {"path": path, "populated": False} or report.get("populated") is not False:
        raise BackendControlError(provider + " process domain did not confirm quiescence")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in {"create", "preflight", "verify", "seal"}:
        raise SystemExit("usage: process_domain.py {create,preflight,verify,seal} CGROUP_PATH")
    report_operation(sys.argv[1], sys.argv[2])

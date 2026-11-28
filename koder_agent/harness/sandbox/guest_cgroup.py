"""Exact workload quotas inside a VM guest through one cgroup v2 child.

The VM itself bounds CPU and memory; ``koder-workload`` adds the exact CPU,
memory (no swap) and PID limits, and every workload command joins it before it
runs. The cgroup is rebuilt after each VM (re)start.
"""

from __future__ import annotations

WORKLOAD_CGROUP = "/sys/fs/cgroup/koder-workload"
RELAY_CGROUP = "/sys/fs/cgroup/koder-relay"
CGROUP_JOIN_SOCKET = "/run/koder-cgroup.sock"
# Moves the root cgroup's processes aside, enables the controllers and sizes the
# workload cgroup; arguments are memory bytes, PIDs and CPU quota per 100 ms.
CGROUP_SETUP = r"""
set -e
c=/sys/fs/cgroup
# Guests whose init leaves cgroup v2 unmounted (e.g. Alpine) get it mounted here.
grep -q " $c cgroup2 " /proc/mounts || mount -t cgroup2 none "$c"
mkdir -p "$c/koder-init" "$c/koder-workload" "$c/koder-relay"
for p in $(cat "$c/cgroup.procs"); do echo "$p" > "$c/koder-init/cgroup.procs" 2>/dev/null || true; done
echo "+cpu +pids +memory" > "$c/cgroup.subtree_control"
w="$c/koder-workload"
chmod 0700 "$w" 2>/dev/null || true
if [ -n "$1" ]; then echo "$1" > "$w/memory.max"; echo 0 > "$w/memory.swap.max" 2>/dev/null || true; fi
if [ -n "$2" ]; then echo "$2" > "$w/pids.max"; fi
if [ -n "$3" ]; then echo "$3 100000" > "$w/cpu.max"; fi
"""
CGROUP_JOIN = "echo $$ > " + WORKLOAD_CGROUP + '/cgroup.procs && exec "$@"'
# Root-owned SO_PEERCRED helper for --cap-drop ALL containers (e.g. apple-container):
# authenticates peer PID via kernel SO_PEERCRED and joins it to koder-workload without
# granting write permission on cgroup.procs or requiring CAP_SETUID.
CGROUP_JOIN_DAEMON = r"""
import os, socket, struct, sys
sock_path, group = sys.argv[1], sys.argv[2]
os.makedirs(os.path.dirname(sock_path), exist_ok=True)
try:
    os.unlink(sock_path)
except FileNotFoundError:
    pass
srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
srv.bind(sock_path)
os.chmod(sock_path, 0o666)
srv.listen(64)
SO_PEERCRED = getattr(socket, "SO_PEERCRED", 17)
while True:
    conn, _ = srv.accept()
    try:
        cred = conn.getsockopt(socket.SOL_SOCKET, SO_PEERCRED, struct.calcsize("3i"))
        pid, _uid, _gid = struct.unpack("3i", cred)
        with open(os.path.join(group, "cgroup.procs"), "wb") as handle:
            handle.write(f"{pid}\n".encode())
        conn.sendall(b"OK\n")
    except Exception:
        try:
            conn.sendall(b"ERR\n")
        except OSError:
            pass
    finally:
        conn.close()
""".strip()
CGROUP_JOIN_CLIENT = r"""
import os, socket, sys
s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
s.connect(sys.argv[1])
reply = s.recv(16)
s.close()
if reply != b"OK\n":
    sys.stderr.write("koder cgroup join refused\n")
    sys.exit(126)
os.execvp(sys.argv[2], sys.argv[2:])
""".strip()
READBACK = 'cd "$1" && cat memory.max pids.max cpu.max'


def quotas_for(resources) -> dict:
    """The configured ``limits.resources`` values, by guest quota name."""
    return {
        name: value
        for name, value in (
            ("cpu", resources.cpu),
            ("memory_mib", resources.memory_mib),
            ("pids", resources.pids),
        )
        if value is not None
    }


def cgroup_values(quotas: dict) -> list[str]:
    memory, pids, cpu = (quotas.get(name) for name in ("memory_mib", "pids", "cpu"))
    return [
        str(int(memory) * 1024 * 1024) if memory else "",
        str(int(pids)) if pids else "",
        str(round(float(cpu) * 100000)) if cpu else "",
    ]


def expected_readback(quotas: dict) -> list[str]:
    memory, pids, cpu = cgroup_values(quotas)
    return [memory or "max", pids or "max", (cpu + " 100000") if cpu else "max 100000"]


def joined(command, quotas: dict, *, user: str | None = None) -> list[str]:
    """Run ``command`` inside the workload cgroup when quotas are configured.

    When ``user`` is a non-root identity, connect to the root-owned SO_PEERCRED
    cgroup-join helper so ``cgroup.procs`` stays ``root:root 0644``.
    """
    command = [str(part) for part in command]
    if not quotas:
        return command
    if user is not None and user not in {"", "root", "0", "0:0"}:
        return ["python3", "-I", "-c", CGROUP_JOIN_CLIENT, CGROUP_JOIN_SOCKET, *command]
    return ["/bin/sh", "-c", CGROUP_JOIN, "koder-workload", *command]

"""Exact workload quotas inside a VM guest through one cgroup v2 child.

The VM itself bounds CPU and memory; ``koder-workload`` adds the exact CPU,
memory (no swap) and PID limits, and every workload command joins it before it
runs. The cgroup is rebuilt after each VM (re)start.
"""

from __future__ import annotations

WORKLOAD_CGROUP = "/sys/fs/cgroup/koder-workload"
# Moves the root cgroup's processes aside, enables the controllers and sizes the
# workload cgroup; arguments are memory bytes, PIDs and CPU quota per 100 ms.
CGROUP_SETUP = r"""
set -e
c=/sys/fs/cgroup
# Guests whose init leaves cgroup v2 unmounted (e.g. Alpine) get it mounted here.
grep -q " $c cgroup2 " /proc/mounts || mount -t cgroup2 none "$c"
mkdir -p "$c/koder-init" "$c/koder-workload"
for p in $(cat "$c/cgroup.procs"); do echo "$p" > "$c/koder-init/cgroup.procs" 2>/dev/null || true; done
echo "+cpu +pids +memory" > "$c/cgroup.subtree_control"
w="$c/koder-workload"
if [ -n "$1" ]; then echo "$1" > "$w/memory.max"; echo 0 > "$w/memory.swap.max" 2>/dev/null || true; fi
if [ -n "$2" ]; then echo "$2" > "$w/pids.max"; fi
if [ -n "$3" ]; then echo "$3 100000" > "$w/cpu.max"; fi
"""
CGROUP_JOIN = "echo $$ > " + WORKLOAD_CGROUP + '/cgroup.procs && exec "$@"'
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


def joined(command, quotas: dict) -> list[str]:
    """Run ``command`` inside the workload cgroup when quotas are configured."""
    command = [str(part) for part in command]
    return ["/bin/sh", "-c", CGROUP_JOIN, "koder-workload", *command] if quotas else command

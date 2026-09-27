"""J15 long-session memory budget: a plateau criterion over compactions.

Why not a slope over RSS: on macOS ``ps`` RSS excludes pages the kernel has
compressed, so a steady process shows a 100+ MiB sawtooth that follows system
memory pressure, not the application (J15-memory.md). The budget therefore
uses the kernel's physical footprint (``proc_pid_rusage`` ``phys_footprint``,
what Activity Monitor calls Memory), summed over the application process tree.
Linux has no compressor by default; ``VmRSS`` is used there.

Numbers are justified in .research/20260925-tui-p4-automation/J15-memory.md:
two 500-turn/82-compaction runs and one 300-turn gate run of the next renderer
on a synthetic 24 KiB/turn workload peaked at <= 364 MiB, their worst
post-compaction step over the rolling median of the previous 8 compactions was
<= 8 MiB, and after the first 24 compactions the late-window median rose by at
most ~9 MiB before flattening (the 500-turn runs ended below it). Those 24
compactions are warm-up: the UI presentation store fills to its 2M-character
cap (~turn 95) and the allocator's high-water mark creeps while it does; the
live Python heap measured with tracemalloc is flat after it.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import statistics
import subprocess
import sys
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

__all__ = ["Budget", "evaluate", "footprint_kib", "soak_samples", "tree_footprint_kib"]


@dataclass(frozen=True)
class Budget:
    ceiling_mib: float = 512  # fixed before measurement in the native sign-off
    window: int = 8  # compactions per rolling/baseline/late median
    step_mib: float = 24  # post-compaction value above the previous-window median
    warmup: int = 24  # compactions excluded while caches and allocator high-water fill
    growth_mib: float = 24  # late-window median above the post-warm-up baseline median
    min_compactions: int = 40  # warm-up + baseline + a disjoint late window


def post_compaction(samples: Iterable[Mapping]) -> list[float]:
    """MiB of the first sample observed after each new compaction count."""
    values, seen = [], 0
    for sample in samples:
        count = sample["compactions"]
        if count > seen:
            values.append(sample["footprint_kib"] / 1024)
            seen = count
    return values


def evaluate(samples: Iterable[Mapping], budget: Budget = Budget()) -> dict:
    """Return a verdict; ``passed`` is False unless every criterion was checked."""
    samples = list(samples)
    if not samples:
        return {"passed": False, "status": "insufficient", "failures": ["no samples"]}
    peak = max(sample["footprint_kib"] for sample in samples) / 1024
    post = post_compaction(samples)
    failures = []
    if peak > budget.ceiling_mib:
        failures.append(f"peak {peak:.1f} MiB exceeds ceiling {budget.ceiling_mib} MiB")
    steps = [
        post[index] - statistics.median(post[index - budget.window : index])
        for index in range(budget.window, len(post))
    ]
    worst_step = max(steps, default=None)
    if worst_step is not None and worst_step > budget.step_mib:
        index = budget.window + steps.index(worst_step)
        failures.append(
            f"compaction {index + 1} is {worst_step:.1f} MiB above the median of the previous "
            f"{budget.window} (limit {budget.step_mib} MiB)"
        )
    enough = len(post) >= budget.min_compactions
    growth = baseline = None
    if enough:
        baseline = statistics.median(post[budget.warmup : budget.warmup + budget.window])
        growth = statistics.median(post[-budget.window :]) - baseline
        if growth > budget.growth_mib:
            failures.append(
                f"last {budget.window} compactions' median is {growth:.1f} MiB above the "
                f"post-warm-up baseline (compactions {budget.warmup + 1}-"
                f"{budget.warmup + budget.window}; limit {budget.growth_mib} MiB)"
            )
    else:
        failures.append(f"only {len(post)} compactions; need {budget.min_compactions}")
    return {
        "passed": not failures,
        "status": "pass" if not failures else "fail" if enough else "insufficient",
        "failures": failures,
        "budget": asdict(budget),
        "compactions": len(post),
        "peak_mib": round(peak, 1),
        "worst_step_mib": None if worst_step is None else round(worst_step, 1),
        "baseline_mib": None if baseline is None else round(baseline, 1),
        "growth_mib": None if growth is None else round(growth, 1),
        "post_compaction_mib": [round(value, 1) for value in post],
    }


def footprint_kib(pid: int) -> int | None:
    """Physical footprint (macOS) or VmRSS (Linux) of one process, in KiB."""
    if sys.platform == "darwin":
        buffer = (ctypes.c_uint64 * 40)()  # >= sizeof(rusage_info_v2)
        library = ctypes.CDLL("/usr/lib/libproc.dylib")
        if library.proc_pid_rusage(pid, 2, ctypes.byref(buffer)) != 0:
            return None
        # rusage_info_v2: 16-byte uuid, then user, system, pkg_idle_wkups,
        # interrupt_wkups, pageins, wired_size, resident_size, phys_footprint.
        return buffer[2 + 7] // 1024
    try:
        with open(f"/proc/{pid}/status", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1])
    except OSError:
        return None
    return None


def tree_footprint_kib(root: int) -> tuple[int, int]:
    """Sum over ``root`` and its current descendants: (KiB, process count)."""
    listing = subprocess.run(
        ["/bin/ps", "-A", "-o", "pid=,ppid="],
        capture_output=True,
        text=True,
        timeout=5,
        env={"PATH": "/usr/bin:/bin", "LC_ALL": "C"},
        check=True,
    ).stdout
    parents = [tuple(map(int, line.split())) for line in listing.splitlines() if line.strip()]
    tree = {root}
    while True:
        added = {pid for pid, ppid in parents if ppid in tree} - tree
        if not added:
            break
        tree |= added
    sizes = [footprint_kib(pid) for pid in tree if pid != os.getpid()]
    return sum(size for size in sizes if size), len(sizes)


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def soak_samples(artifacts: Path) -> list[dict]:
    """Join a soak.py run's resources.jsonl with its exported provider ledger.

    A sample's compaction count is the number of compaction responses the
    provider had finished writing at that monotonic instant (same host clock).
    """
    events = _jsonl(artifacts / "export/provider/events.jsonl")
    compactions = {
        event["request_id"]
        for event in events
        if event.get("event") == "request" and event.get("kind") == "compaction"
    }
    served = sorted(
        event["at_monotonic_s"]
        for event in events
        if event.get("event") == "served" and event.get("request_id") in compactions
    )
    rows = []
    for record in _jsonl(artifacts / "resources.jsonl"):
        if record.get("status") != "observed" or not record.get("tree_footprint_kib"):
            continue
        at = record["at_monotonic_s"]
        rows.append(
            {
                "compactions": sum(1 for moment in served if moment <= at),
                "footprint_kib": record["tree_footprint_kib"],
            }
        )
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a soak.py artifact directory.")
    parser.add_argument("artifacts", type=Path, help="tui-soak-<run id> directory")
    options = parser.parse_args(argv)
    verdict = evaluate(soak_samples(options.artifacts))
    print(json.dumps(verdict, indent=2))
    return 0 if verdict["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

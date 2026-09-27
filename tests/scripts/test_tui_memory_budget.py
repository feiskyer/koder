"""J15 memory budget: the verdict passes recorded plateaus and rejects leaks."""

from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from scripts.tui_acceptance import memory_budget
from scripts.tui_acceptance.memory_budget import Budget, evaluate

# Post-compaction phys_footprint (MiB) of the next renderer, 500 turns x 24 KiB,
# run r500 in J15-memory.md: warm-up to c29, flat to c61, then macOS reclaimed.
RECORDED = [
    327.6, 330.1, 332.8, 334.9, 335.7, 337.1, 339.0, 340.7, 341.0, 342.9, 345.2, 347.8,
    348.0, 348.0, 348.0, 348.0, 348.6, 348.6, 348.6, 348.6, 348.6, 348.6, 348.6, 348.7,
    350.7, 350.7, 350.8, 352.0, 352.7, 352.7, 352.7, 352.7, 352.7, 352.7, 352.7, 352.7,
    352.7, 352.7, 352.7, 352.7, 352.7, 352.7, 352.7, 352.7, 352.7, 354.1, 354.1, 354.1,
    354.1, 354.1, 354.5, 354.5, 354.5, 354.5, 354.5, 354.5, 354.5, 354.6, 354.6, 354.6,
    354.6, 328.6, 328.6, 328.6, 328.6, 328.7, 332.6, 332.6, 332.6, 332.6, 332.6, 332.6,
    332.6, 332.6, 332.6, 338.5, 338.5, 338.5, 338.5, 338.5, 338.5, 338.5,
]  # fmt: skip


def samples(post_mib, *, between=5, noise=0.0):
    """Expand post-compaction values into per-turn samples (compaction count first)."""
    rows = [{"compactions": 0, "footprint_kib": int((post_mib[0] - 20) * 1024)}]
    for index, value in enumerate(post_mib, start=1):
        for turn in range(between):
            rows.append({"compactions": index, "footprint_kib": int((value + noise * turn) * 1024)})
    return rows


def test_recorded_long_session_passes_with_margin():
    verdict = evaluate(samples(RECORDED))
    assert verdict["passed"], verdict["failures"]
    assert verdict["compactions"] == 82
    assert verdict["peak_mib"] == pytest.approx(354.6, abs=0.1)
    assert verdict["worst_step_mib"] <= Budget().step_mib / 3
    assert verdict["growth_mib"] < 0  # macOS reclaimed ~26 MiB at compaction 62


def test_a_300_turn_prefix_of_the_recording_passes():
    verdict = evaluate(samples(RECORDED[:50]))
    assert verdict["passed"], verdict["failures"]
    assert 0 < verdict["growth_mib"] <= Budget().growth_mib / 4


def test_only_the_first_sample_after_each_compaction_counts():
    rows = samples([300.0] * 16, noise=50)  # growth between compactions, reset after
    assert memory_budget.post_compaction(rows) == [300.0] * 16
    assert evaluate(rows)["peak_mib"] == pytest.approx(500.0)


@pytest.mark.parametrize(("compactions", "per_compaction_mib"), [(82, 1.0), (82, 3.0), (50, 1.5)])
def test_linear_leak_on_top_of_the_recording_fails_growth(compactions, per_compaction_mib):
    leaking = [
        value + per_compaction_mib * index for index, value in enumerate(RECORDED[:compactions])
    ]
    verdict = evaluate(samples(leaking), Budget(ceiling_mib=4096))
    assert not verdict["passed"]
    assert any("post-warm-up baseline" in failure for failure in verdict["failures"])


def test_sudden_retention_after_one_compaction_fails_step():
    jumped = RECORDED[:40] + [value + 30 for value in RECORDED[40:]]
    verdict = evaluate(samples(jumped))
    assert any("above the median of the previous 8" in f for f in verdict["failures"])


def test_ceiling_is_absolute():
    verdict = evaluate(samples([value + 200 for value in RECORDED]))
    assert verdict["failures"] == ["peak 554.6 MiB exceeds ceiling 512 MiB"]


def test_too_few_compactions_is_insufficient_not_pass():
    verdict = evaluate(samples(RECORDED[:39]))
    assert verdict["status"] == "insufficient" and not verdict["passed"]
    assert evaluate([])["status"] == "insufficient"


@pytest.mark.skipif(sys.platform not in ("darwin", "linux"), reason="POSIX footprint")
def test_footprint_of_a_child_tree_is_measured():
    child = subprocess.Popen(
        [sys.executable, "-c", "import time; b = b'x' * (64 << 20); time.sleep(30)"],
        stdin=subprocess.DEVNULL,
    )
    try:
        deadline = 0
        while deadline < 100:
            own = memory_budget.footprint_kib(child.pid)
            if own and own > 60 * 1024:
                break
            deadline += 1
            subprocess.run(["/bin/sleep", "0.05"], check=True)
        assert own and own > 60 * 1024
        total, count = memory_budget.tree_footprint_kib(child.pid)
        assert count == 1 and total >= own * 0.9
        assert memory_budget.footprint_kib(os.getpid()) > 0
    finally:
        child.kill()
        child.wait(5)


def test_soak_artifacts_are_joined_by_monotonic_time(tmp_path):
    (tmp_path / "export/provider").mkdir(parents=True)
    events = [
        {"event": "request", "request_id": "000001", "kind": "user_turn", "at_monotonic_s": 1},
        {"event": "served", "request_id": "000001", "at_monotonic_s": 2},
        {"event": "request", "request_id": "000002", "kind": "compaction", "at_monotonic_s": 3},
        {"event": "served", "request_id": "000002", "at_monotonic_s": 4},
    ]
    (tmp_path / "export/provider/events.jsonl").write_text(
        "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
    )
    resources = [
        {"status": "observed", "at_monotonic_s": 1.5, "tree_footprint_kib": 1024},
        {"status": "unmeasured", "at_monotonic_s": 3.5},
        {"status": "observed", "at_monotonic_s": 4.5, "tree_footprint_kib": 2048},
        {"status": "observed", "at_monotonic_s": 5.5},  # legacy record without footprint
    ]
    (tmp_path / "resources.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in resources), encoding="utf-8"
    )
    assert memory_budget.soak_samples(tmp_path) == [
        {"compactions": 0, "footprint_kib": 1024},
        {"compactions": 1, "footprint_kib": 2048},
    ]


def test_soak_reports_an_unmeasured_budget_instead_of_raising(tmp_path):
    from scripts.tui_acceptance import soak

    verdict = soak.memory_verdict(tmp_path)
    assert verdict["status"] == "unmeasured" and not verdict["passed"]

"""Compile native code and inject lifecycle events; never open a real ES client."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "darwin", reason="requires the macOS SDK")


@pytest.fixture(scope="module")
def native_core(tmp_path_factory):
    root = Path(__file__).resolve().parents[3]
    native = root / "koder_agent/harness/sandbox/macos_native"
    harness = Path(__file__).with_name("macos_domain_core.mm")
    output = tmp_path_factory.mktemp("macos-domain") / "core"
    common = [
        "xcrun",
        "clang++",
        "-std=c++20",
        "-fblocks",
        "-mmacosx-version-min=27.0",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-I",
        str(native),
    ]
    # Compile the production path separately, so synthetic defines cannot hide
    # SDK API, availability, or warning failures in the real observer.
    subprocess.run(
        [*common, "-fsyntax-only", str(native / "domain.mm")],
        check=True,
        capture_output=True,
        text=True,
    )
    result = subprocess.run(
        [
            *common,
            "-DKODER_MACOS_DOMAIN_TESTING",
            str(native / "domain.mm"),
            str(harness),
            "-lEndpointSecurity",
            "-lproc",
            "-lbsm",
            "-o",
            str(output),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return output


@pytest.mark.parametrize(
    "scenario",
    [
        "suspended_spawn",
        "late_fork_and_exec",
        "exec_after_esrch",
        "esrch_is_not_exit",
        "global_gap",
        "type_gap",
        "domain_isolation",
        "spawn_error_retains_ownership",
        "missing_token_retains_pid",
        "old_exit_cannot_bind_spawn",
        "revoke_during_spawn",
        "changed_credentials",
        "stale_open_after_closure",
        "queued_spawn_after_reopen",
    ],
)
def test_native_descendant_core(native_core, scenario):
    result = subprocess.run(
        [str(native_core), scenario], capture_output=True, text=True, timeout=10
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip() == "PASS " + scenario

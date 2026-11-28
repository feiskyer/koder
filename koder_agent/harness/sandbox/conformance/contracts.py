"""Backend conformance contract identifiers, profiles and the JSON report schema.

A report conforms only when every contract of each selected profile has a
passing test and nothing was filtered, skipped or expected to fail. Skips
never stand in for a capability: a run with any of them is partial.
"""

from __future__ import annotations

import platform
import sys
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

REPORT_SCHEMA = "koder.sandbox.conformance/v1"
PROFILES = ("core", "stdio", "filesystem", "proxy", "proxy-tls", "resources")
DEFAULT_PROFILES = ("core",)
PROFILE_REQUIRES = MappingProxyType({"proxy-tls": ("proxy",)})
TLS_CLIENTS = ("python", "curl", "node")


@dataclass(frozen=True)
class Contract:
    id: str
    profile: str
    summary: str


CONTRACTS: Mapping[str, Contract] = MappingProxyType(
    {
        contract.id: contract
        for contract in (
            Contract("C-EXEC-01", "core", "Non-login POSIX sh -c execution keeps nonzero exits"),
            Contract("C-EXEC-02", "core", "stdout and stderr are separate byte-exact streams"),
            Contract("C-EXEC-03", "core", "Commands inherit no host environment implicitly"),
            Contract("C-EXEC-04", "core", "Working directories outside the workspace are rejected"),
            Contract("C-EXEC-05", "core", "A command timeout kills its entire process group"),
            Contract("C-STDIO-01", "stdio", "Output is readable before any input is written"),
            Contract("C-STDIO-02", "stdio", "Binary input over 32 KiB arrives intact and in order"),
            Contract(
                "C-STDIO-03", "stdio", "close_stdin() half-closes input without ending output"
            ),
            Contract(
                "C-STDIO-04",
                "stdio",
                "Workspace revocation wakes a blocked read within 500 ms and reclaims the process",
            ),
            Contract("C-FS-01", "filesystem", "Binary file round trips are byte-exact"),
            Contract("C-FS-02", "filesystem", "Executable modes survive import and restore"),
            Contract(
                "C-FS-03", "filesystem", "Bounded reads return a capped prefix or report absence"
            ),
            Contract("C-FS-04", "filesystem", "Writes into .git/hooks and .koder are rejected"),
            Contract(
                "C-FS-05", "filesystem", "Snapshot persistence and restore keep the B/H/W baseline"
            ),
            Contract("C-NET-01", "proxy", "Direct connections that bypass the proxy are blocked"),
            Contract(
                "C-NET-02",
                "proxy",
                "Allowed GET passes; other methods/paths are denied and audited",
            ),
            Contract("C-NET-03", "proxy", "Sealing SETUP closes its long-lived proxy streams"),
            Contract(
                "C-TLS-01", "proxy-tls", "Real TLS for Python urllib, curl and Node fetch clients"
            ),
            Contract(
                "C-TLS-02",
                "proxy-tls",
                "Placeholders are substituted exactly; forgeries are denied",
            ),
            Contract(
                "C-TLS-03", "proxy-tls", "A redirect to an unauthorized path is denied on re-entry"
            ),
            Contract(
                "C-TLS-04", "proxy-tls", "A real-secret echo is masked to equal length and audited"
            ),
            Contract("C-RES-01", "resources", "CPU, memory and PID quotas read back in the guest"),
            Contract("C-RES-02", "resources", "Stopping confirms deletion of the process domain"),
        )
    }
)


def resolve_profiles(selected: Iterable[str]) -> tuple[str, ...]:
    """Core always runs; profile dependencies are added, never silently dropped."""
    profiles = {"core", *selected}
    unknown = profiles - set(PROFILES)
    if unknown:
        raise ValueError("unknown conformance profile: " + ", ".join(sorted(unknown)))
    for profile in tuple(profiles):
        profiles.update(PROFILE_REQUIRES.get(profile, ()))
    return tuple(profile for profile in PROFILES if profile in profiles)


def contracts_for(profiles: Iterable[str]) -> tuple[str, ...]:
    selected = set(profiles)
    return tuple(key for key, contract in CONTRACTS.items() if contract.profile in selected)


def resolve_git_sha() -> str | None:
    """Return the repository HEAD commit SHA if available, else None."""
    import subprocess
    from pathlib import Path

    try:
        root = Path(__file__).resolve().parents[4]
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    sha = result.stdout.strip()
    return sha if result.returncode == 0 and sha else None


def conformance_validation_tier(backend: str, reports_dir=None) -> str | None:
    """Return a dynamic validation tier when a full conforming report exists for ``backend``."""
    import json
    import os
    from pathlib import Path

    raw_dir = reports_dir or os.environ.get("KODER_SANDBOX_CONFORMANCE_DIR")
    if not raw_dir:
        xdg_data = os.environ.get("XDG_DATA_HOME")
        base = Path(xdg_data) if xdg_data else Path.home() / ".local" / "share"
        raw_dir = base / "koder" / "sandbox-conformance"
    directory = Path(raw_dir)
    if not directory.is_dir():
        return None
    current_sha = resolve_git_sha()
    for path in sorted(directory.glob("*.json"), reverse=True):
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not (
            isinstance(report, dict)
            and report.get("schema") == REPORT_SCHEMA
            and report.get("backend") == backend
            and report.get("conforms") is True
            and report.get("partial_run") is False
        ):
            continue
        report_sha = report.get("git_sha")
        if current_sha and report_sha and report_sha != current_sha:
            continue
        profiles = report.get("profiles")
        if not isinstance(profiles, list) or "core" not in profiles:
            continue
        return "conformance-verified"
    return None


def build_report(
    *,
    backend: str,
    profiles: Iterable[str],
    tests: list[dict],
    exit_code: int,
    filtered: bool,
    deselected: int = 0,
    started_at: str,
    finished_at: str,
    target: Mapping[str, object] | None = None,
    git_sha: str | None = None,
) -> dict:
    profiles = tuple(profiles)
    required = contracts_for(profiles)
    outcomes: dict[str, set[str]] = {key: set() for key in required}
    for test in tests:
        for contract in test.get("contracts", ()):
            outcomes.setdefault(contract, set()).add(test["outcome"])
    status = {
        key: "passed"
        if values == {"passed"}
        else "failed"
        if "failed" in values
        else "missing"
        if not values
        else "partial"
        for key, values in outcomes.items()
    }
    unknown = sorted(set(outcomes) - set(CONTRACTS))
    partial = (
        filtered
        or not tests
        or any(test["outcome"] not in {"passed", "failed"} for test in tests)
        or any(status[key] in {"missing", "partial"} for key in required)
    )
    return {
        "schema": REPORT_SCHEMA,
        "git_sha": git_sha if git_sha is not None else resolve_git_sha(),
        "backend": backend,
        "profiles": list(profiles),
        "conforms": exit_code == 0
        and not partial
        and not unknown
        and all(status[key] == "passed" for key in required),
        "partial_run": partial,
        "exit_code": exit_code,
        "started_at": started_at,
        "finished_at": finished_at,
        "contracts": {key: status[key] for key in sorted(status)},
        "unknown_contracts": unknown,
        "tests": tests,
        "deselected": deselected,
        "target": dict(target or {}),
        "runtime": {
            "python": sys.version.split()[0],
            "implementation": sys.implementation.name,
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
    }

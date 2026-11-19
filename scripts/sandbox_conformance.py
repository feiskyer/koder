#!/usr/bin/env python3
"""Run the no-model sandbox backend conformance suite against one backend.

The suite runs through ``scripts/run_runtime_tests.py``: the installed Koder
interpreter (with a dependency parity check), a temporary HOME/XDG tree and
the isolated runner's guards. Contracts create real workspaces; only local
loopback fixtures and the backend's own control channel are used.

    python scripts/sandbox_conformance.py --backend docker \
        --profile stdio --profile proxy-tls --report /tmp/docker-conformance.json

A report conforms only for a complete selection: ``-k``/``-m`` filters, skips,
expected failures or a contract without a passing test make it partial.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from koder_agent.harness.sandbox.conformance.contracts import PROFILES, TLS_CLIENTS  # noqa: E402

HOSTED = frozenset({"cloudflare", "e2b", "modal", "vercel", "blaxel", "daytona"})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--backend", required=True, help="Backend id under test")
    parser.add_argument("--profile", action="append", default=[], choices=PROFILES)
    parser.add_argument("--report", type=Path, help="JSON conformance report path")
    parser.add_argument("--junitxml", type=Path, help="Optional JUnit XML result path")
    parser.add_argument("--image", help="clientOptions.image for container and VM backends")
    parser.add_argument("--tls-client", action="append", default=[], choices=TLS_CLIENTS)
    parser.add_argument("--deadline", type=float, default=60.0, help="Per-operation seconds")
    parser.add_argument(
        "--network-transport",
        choices=("proxy", "proxy_relay"),
        default="proxy",
        help="network.transport for proxy profiles",
    )
    parser.add_argument("--koder", help="Installed koder launcher (default: koder on PATH)")
    parser.add_argument("--runtime-python", help="Explicit application virtualenv interpreter")
    options, pytest_arguments = parser.parse_known_args(argv)
    if options.backend in HOSTED:
        parser.error(
            f"{options.backend} needs live provider credentials and remote access, which the "
            "isolated runner blocks; use its documented live acceptance driver"
        )
    if options.backend == "host-fake":
        parser.error("host-fake is the suite's self-test stand-in, not a backend")
    runtime = (
        ["--runtime-python", options.runtime_python]
        if options.runtime_python
        else ["--koder", options.koder or shutil.which("koder") or ""]
    )
    if runtime[-1] == "":
        parser.error("koder is not on PATH; select --koder or --runtime-python")
    command = [
        sys.executable,
        str(ROOT / "scripts" / "run_runtime_tests.py"),
        *runtime,
        "--test",
        str(ROOT / "tests" / "harness" / "sandbox" / "conformance"),
        "-p",
        "tests.harness.sandbox.conformance.plugin",
        "--sandbox-backend",
        options.backend,
        "--sandbox-deadline",
        str(options.deadline),
        "--sandbox-network-transport",
        options.network_transport,
    ]
    for profile in options.profile:
        command.extend(["--sandbox-profile", profile])
    for client in options.tls_client:
        command.extend(["--sandbox-tls-client", client])
    if options.image:
        command.extend(["--sandbox-image", options.image])
    if options.report:
        command.extend(["--sandbox-report", str(options.report.expanduser().resolve())])
    if options.junitxml:
        command.extend(["--junitxml", str(options.junitxml.expanduser().resolve())])
    return subprocess.run([*command, *pytest_arguments], check=False).returncode


if __name__ == "__main__":
    raise SystemExit(main())

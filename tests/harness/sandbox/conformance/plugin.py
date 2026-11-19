"""Pytest plugin for the no-model sandbox backend conformance suite.

Load it explicitly (``-p tests.harness.sandbox.conformance.plugin``), as
``scripts/sandbox_conformance.py`` does. Only ``sandbox_contract`` tests of
the selected profiles run; everything else is deselected and the JSON
report states whether the selection was complete.
"""

from __future__ import annotations

import itertools
import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from koder_agent.harness.sandbox.conformance.contracts import (
    CONTRACTS,
    PROFILES,
    TLS_CLIENTS,
    build_report,
    resolve_profiles,
)
from tests.harness.sandbox.conformance.targets import DEFECTS, Layout, TargetOptions, open_target

_STATE = "_koder_sandbox_conformance"


def pytest_addoption(parser):
    group = parser.getgroup("koder-sandbox-conformance")
    group.addoption("--sandbox-backend", help="Backend id under test")
    group.addoption(
        "--sandbox-profile",
        action="append",
        default=[],
        choices=PROFILES,
        help="Profile to require (repeatable); core always runs",
    )
    group.addoption("--sandbox-report", help="Write the JSON conformance report to this path")
    group.addoption("--sandbox-image", help="clientOptions.image for container and VM backends")
    group.addoption(
        "--sandbox-tls-client",
        action="append",
        default=[],
        choices=TLS_CLIENTS,
        help="proxy-tls guest client (repeatable; default: all)",
    )
    group.addoption("--sandbox-deadline", type=float, default=60.0, help="Per-operation seconds")
    group.addoption(
        "--sandbox-network-transport",
        choices=("proxy", "proxy_relay"),
        default="proxy",
        help="network.transport for proxy profiles (proxy lets the backend choose its route)",
    )
    group.addoption(
        "--sandbox-defect",
        choices=DEFECTS,
        help="Inject one defect into the host-fake backend (suite self-tests only)",
    )


def pytest_configure(config):
    config.addinivalue_line("markers", "sandbox_contract(id): backend conformance contract")
    backend = config.getoption("--sandbox-backend")
    if not backend:
        raise pytest.UsageError("--sandbox-backend is required for a conformance run")
    defect = config.getoption("--sandbox-defect")
    if defect and backend != "host-fake":
        raise pytest.UsageError("--sandbox-defect only applies to the host-fake self-test backend")
    if config.getoption("--sandbox-deadline") <= 0:
        raise pytest.UsageError("--sandbox-deadline must be positive")
    try:
        profiles = resolve_profiles(config.getoption("--sandbox-profile"))
    except ValueError as error:
        raise pytest.UsageError(str(error)) from None
    options = TargetOptions(
        backend=backend,
        profiles=profiles,
        image=config.getoption("--sandbox-image"),
        tls_clients=tuple(dict.fromkeys(config.getoption("--sandbox-tls-client") or TLS_CLIENTS)),
        deadline=config.getoption("--sandbox-deadline"),
        defect=defect,
        transport=config.getoption("--sandbox-network-transport"),
    )
    setattr(
        config,
        _STATE,
        SimpleNamespace(
            options=options,
            profiles=profiles,
            tests=[],
            deselected=0,
            started_at=datetime.now(UTC).isoformat(),
        ),
    )


def pytest_collection_modifyitems(config, items):
    state = getattr(config, _STATE)
    selected, deselected = [], []
    for item in items:
        marker = item.get_closest_marker("sandbox_contract")
        if marker is None:
            deselected.append(item)
            continue
        contract = CONTRACTS.get(marker.args[0])
        if contract is None:
            raise pytest.UsageError(f"{item.nodeid} names an unknown contract {marker.args[0]}")
        (selected if contract.profile in state.profiles else deselected).append(item)
    items[:] = selected
    if deselected:
        state.deselected += sum(
            1 for item in deselected if item.get_closest_marker("sandbox_contract")
        )
        config.hook.pytest_deselected(items=deselected)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    state = getattr(item.config, _STATE)
    if report.when != "call" and not (report.failed or report.skipped):
        return
    result = (
        ("xpassed" if report.passed else "xfailed")
        if hasattr(report, "wasxfail")
        else report.outcome
    )
    state.tests.append(
        {
            "id": item.nodeid,
            "phase": report.when,
            "outcome": result,
            "seconds": round(report.duration, 4),
            "contracts": [marker.args[0] for marker in item.iter_markers("sandbox_contract")],
            **({"failure": str(report.longrepr)[-4000:]} if report.failed else {}),
        }
    )


def pytest_sessionfinish(session, exitstatus):
    config = session.config
    state = getattr(config, _STATE, None)
    if state is None:
        return
    filtered = bool(
        config.getoption("-k") or config.getoption("-m") or config.getoption("--collect-only")
    )
    # A test may log setup and call phases; keep the decisive one per test.
    decisive = {}
    for test in state.tests:
        current = decisive.get(test["id"])
        if current is None or test["outcome"] != "passed":
            decisive[test["id"]] = test
    report = build_report(
        backend=state.options.backend,
        profiles=state.profiles,
        tests=list(decisive.values()),
        exit_code=int(exitstatus),
        filtered=filtered,
        deselected=state.deselected,
        started_at=state.started_at,
        finished_at=datetime.now(UTC).isoformat(),
        target=state.options.describe(),
    )
    path = config.getoption("--sandbox-report")
    if path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(report, indent=2) + "\n")


@pytest.fixture
def conformance(request):
    return getattr(request.config, _STATE).options


@pytest.fixture
def sandbox_target(request, tmp_path):
    """``async with sandbox_target(Layout(...)) as target`` opens one workspace."""
    options = getattr(request.config, _STATE).options
    counter = itertools.count()

    def factory(layout: Layout = Layout()):
        return open_target(options, tmp_path / f"target-{next(counter)}", layout)

    return factory

"""Contract tests run only through the explicit conformance plugin.

Ordinary test runs keep the suite's self-tests and deselect the contracts,
which need a selected real backend (scripts/sandbox_conformance.py).
"""

from __future__ import annotations

PLUGIN = "tests.harness.sandbox.conformance.plugin"


def pytest_configure(config):
    config.addinivalue_line("markers", "sandbox_contract(id): backend conformance contract")


def pytest_collection_modifyitems(config, items):
    if config.pluginmanager.hasplugin(PLUGIN):
        return
    contracts = [item for item in items if item.get_closest_marker("sandbox_contract")]
    if contracts:
        selected = set(map(id, contracts))
        items[:] = [item for item in items if id(item) not in selected]
        config.hook.pytest_deselected(items=contracts)

"""Pytest configuration for integration tests."""

import pytest


def pytest_configure(config):
    """Register custom markers."""
    config.addinivalue_line(
        "markers",
        "manual: marks tests as requiring manual user interaction (skipped by default)",
    )
    config.addinivalue_line(
        "markers",
        "soak: marks minutes-long real-terminal soak gates (skipped unless --soak)",
    )


def pytest_addoption(parser):
    """Add command line options."""
    parser.addoption(
        "--manual",
        action="store_true",
        default=False,
        help="Run manual integration tests that require user interaction",
    )
    parser.addoption(
        "--soak",
        action="store_true",
        default=False,
        help="Run minutes-long soak gates (e.g. the J15 long-session memory budget)",
    )
    parser.addoption(
        "--soak-turns",
        type=int,
        default=300,
        help="User turns for the J15 memory soak (300 is ~50 compactions)",
    )


def pytest_collection_modifyitems(config, items):
    """Skip explicitly marked manual/soak tests unless their option is provided."""
    if not config.getoption("--soak"):
        skip_soak = pytest.mark.skip(reason="Soak gate - use --soak to run")
        for item in items:
            if item.get_closest_marker("soak") is not None:
                item.add_marker(skip_soak)
    if config.getoption("--manual"):
        # --manual given: do not skip manual tests
        return

    skip_manual = pytest.mark.skip(reason="Manual test - use --manual to run")
    for item in items:
        # Parametrization IDs also appear in keywords. A command route named
        # "manual" must not opt a local regression into the live-test policy.
        if item.get_closest_marker("manual") is not None:
            item.add_marker(skip_manual)

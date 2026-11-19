"""Quicksand gates: translated interpreters and software emulation fail closed."""

from __future__ import annotations

from types import SimpleNamespace

from koder_agent.harness.sandbox import quicksand_platform
from koder_agent.harness.sandbox.quicksand_platform import accelerator_name, check_quicksand


def found(_name):
    return object()


def status(value):
    return lambda: SimpleNamespace(available=SimpleNamespace(value=value))


def test_missing_extra_names_the_install_command():
    available, reason = check_quicksand(find_spec=lambda _name: None)
    assert not available and "koder[quicksand]" in reason


def test_translated_interpreter_is_rejected(monkeypatch):
    monkeypatch.setattr(quicksand_platform, "hardware_architecture", lambda: "arm64")
    monkeypatch.setattr(quicksand_platform, "interpreter_architecture", lambda: "x86_64")
    available, reason = check_quicksand(find_spec=found, detect=status("hvf"))
    assert not available and "native arm64 Python" in reason


def test_hardware_acceleration_is_required_unless_emulation_is_explicit(monkeypatch):
    monkeypatch.setattr(quicksand_platform, "hardware_architecture", lambda: "arm64")
    monkeypatch.setattr(quicksand_platform, "interpreter_architecture", lambda: "arm64")
    for accelerator in ("hvf", "kvm", "whpx"):
        assert check_quicksand(find_spec=found, detect=status(accelerator)) == (True, None)
    available, reason = check_quicksand(find_spec=found, detect=status("tcg"))
    assert not available and "allowSoftwareEmulation" in reason
    available, reason = check_quicksand(
        find_spec=found, detect=status("tcg"), allow_software_emulation=True
    )
    assert available and "TCG" in reason


def test_rosetta_reports_apple_silicon_hardware(monkeypatch):
    monkeypatch.setattr(quicksand_platform.sys, "platform", "darwin")
    monkeypatch.setattr(quicksand_platform.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(
        quicksand_platform, "_sysctl", lambda name: "1" if name == "sysctl.proc_translated" else "0"
    )
    assert quicksand_platform.hardware_architecture() == "arm64"
    assert quicksand_platform.interpreter_architecture() == "x86_64"
    assert accelerator_name(SimpleNamespace(available=None)) is None

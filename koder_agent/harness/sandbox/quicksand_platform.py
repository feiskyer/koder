"""Quicksand host gates: native interpreter architecture and hardware acceleration.

A translated interpreter (Rosetta on Apple silicon, x64 emulation on Windows
on Arm) installs QEMU wheels for the wrong architecture, which then cannot
use HVF/WHPX and silently falls back to slow TCG emulation. Both conditions
fail closed unless software emulation is explicitly accepted.
"""

from __future__ import annotations

import importlib.util
import platform
import subprocess
import sys

HARDWARE_ACCELERATORS = frozenset({"hvf", "kvm", "whpx"})
INSTALL_HINT = "install the extra: uv tool install 'koder[quicksand]'"
_ALIASES = {"amd64": "x86_64", "x64": "x86_64", "aarch64": "arm64", "arm64": "arm64"}


def _normalize(machine: str) -> str:
    machine = machine.lower()
    return _ALIASES.get(machine, machine)


def _sysctl(name: str) -> str | None:
    try:
        result = subprocess.run(
            ["/usr/sbin/sysctl", "-n", name], capture_output=True, text=True, timeout=3
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def _windows_native_machine() -> str | None:
    try:
        import ctypes
        from ctypes import wintypes

        process, native = wintypes.USHORT(), wintypes.USHORT()
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetCurrentProcess()
        if not kernel32.IsWow64Process2(handle, ctypes.byref(process), ctypes.byref(native)):
            return None
    except (AttributeError, OSError):
        return None
    return {0xAA64: "arm64", 0x8664: "x86_64"}.get(native.value)


def interpreter_architecture() -> str:
    return _normalize(platform.machine())


def hardware_architecture() -> str:
    """The machine's native architecture, even when this interpreter is translated."""
    if sys.platform == "darwin" and (
        _sysctl("sysctl.proc_translated") == "1" or _sysctl("hw.optional.arm64") == "1"
    ):
        return "arm64"
    if sys.platform == "win32":
        native = _windows_native_machine()
        if native is not None:
            return native
    return interpreter_architecture()


def preferred_accelerator() -> str | None:
    """Detect native acceleration with absolute paths, independent of PATH."""
    if sys.platform == "darwin" and hardware_architecture() == interpreter_architecture():
        return "hvf" if _sysctl("kern.hv_support") == "1" else None
    if sys.platform.startswith("linux"):
        import os

        return "kvm" if os.access("/dev/kvm", os.R_OK | os.W_OK) else None
    return None


def accelerator_name(status) -> str | None:
    available = getattr(status, "available", status)
    value = getattr(available, "value", available)
    return str(value).lower() if value else None


def check_quicksand(
    *, allow_software_emulation: bool = False, detect=None, find_spec=importlib.util.find_spec
) -> tuple[bool, str | None]:
    """Return availability and the reason it is unavailable (or degraded)."""
    if find_spec("quicksand_core") is None:
        return False, f"quicksand is not installed; {INSTALL_HINT}"
    hardware, interpreter = hardware_architecture(), interpreter_architecture()
    if hardware != interpreter:
        return False, (
            f"this Python runs as {interpreter} on {hardware} hardware; use a native "
            f"{hardware} Python so Quicksand installs matching QEMU wheels and can use "
            "hardware acceleration"
        )
    if detect is None:
        from quicksand_core import detect_accelerator as detect
    accelerator = accelerator_name(detect()) or preferred_accelerator()
    if accelerator in HARDWARE_ACCELERATORS:
        return True, None
    if allow_software_emulation:
        return True, "software emulation (TCG) is explicitly allowed"
    return False, (
        "no hardware accelerator (HVF/KVM/WHPX) is available; set "
        "clientOptions.allowSoftwareEmulation to accept slow TCG emulation"
    )

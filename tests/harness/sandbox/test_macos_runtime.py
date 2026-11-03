"""Optional entry-point compilation and owned child startup, without ES/signing."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.run_runtime_tests import resolve_runtime_python


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS runtime build")
def test_embedded_runtime_exports_domain_abi_and_preserves_python_entry(tmp_path):
    builder = Path(__file__).parents[3] / "scripts/build_macos_runtime.py"
    bundle = tmp_path / "Synthetic Runtime.app"
    application_python = resolve_runtime_python(None, None)
    compiled = subprocess.run(
        [
            sys.executable,
            str(builder),
            "--runtime-python",
            application_python,
            "--output",
            str(bundle),
            "--bundle-id",
            "org.koder.tests.synthetic",
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr
    executable = bundle / "Contents/MacOS/python"
    code = (
        "import ctypes,json,sys;"
        "f=ctypes.CDLL(None).koder_macos_domain_abi_version;"
        "f.restype=ctypes.c_uint32;"
        "scope=ctypes.CDLL(None).koder_macos_runtime_scope_approved;"
        "from koder_agent.harness.sandbox.macos_process import check_native_runtime;"
        "from koder_agent.harness.sandbox.backend_control import BackendControlError\n"
        "try: check_native_runtime(); permitted=True\n"
        "except BackendControlError: permitted=False\n"
        "print(json.dumps([f(),sys.executable,sys.argv,sys.flags.isolated,scope(),permitted]))"
    )
    result = subprocess.run(
        [str(executable), "-I", "-c", code, "synthetic-argument"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout) == [
        1,
        str(executable),
        ["-c", "synthetic-argument"],
        1,
        0,
        False,
    ]
    opted_in = subprocess.run(
        [str(executable), "--koder-allow-process-setid-restriction", "-I", "-c", code],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert opted_in.returncode == 0, opted_in.stderr
    assert json.loads(opted_in.stdout)[-2:] == [1, True]
    cli = subprocess.run(
        [str(bundle / "Contents/MacOS/koder"), "--allow-process-setid-restriction", "--version"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert cli.returncode == 0, cli.stderr
    assert cli.stdout.strip()
    child = subprocess.run(
        [
            str(executable),
            "--koder-session",
            sys.executable,
            "-I",
            "-c",
            "import os,json;print(json.dumps([os.getpid(),os.getsid(0),os.getpgrp()]))",
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert child.returncode == 0, child.stderr
    pid, session, group = json.loads(child.stdout)
    assert pid == session == group

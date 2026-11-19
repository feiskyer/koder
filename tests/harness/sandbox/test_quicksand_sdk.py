"""Quicksand SDK framing: text-only execute output must round-trip any bytes."""

from __future__ import annotations

import base64

import pytest

from koder_agent.harness.sandbox.quicksand_sdk import (
    QuicksandError,
    QuicksandSandboxClientOptions,
    unwrap_output,
    wrap_command,
)


def test_wrapper_quotes_argv_and_keeps_the_exit_status():
    script = wrap_command(["printf", "%s", "a b;$(x)"])
    assert "'a b;$(x)'" in script and script.endswith("exit $c")
    assert '>"$o" 2>"$e"' in script


def test_framed_streams_decode_exactly():
    stdout, stderr = bytes(range(256)), b"err\x00"
    text = (
        base64.encodebytes(stdout).decode() + ":koder-stderr:\n" + base64.b64encode(stderr).decode()
    )
    assert unwrap_output(text) == (stdout, stderr)
    with pytest.raises(QuicksandError, match="framing"):
        unwrap_output("unframed")


def test_vms_default_to_hardware_acceleration_without_network_options():
    options = QuicksandSandboxClientOptions()
    assert options.accel == "auto" and not options.allow_software_emulation
    assert "network_mode" not in QuicksandSandboxClientOptions.model_fields


def test_vm_directories_stay_within_the_unix_socket_path_limit(monkeypatch, tmp_path):
    pytest.importorskip("quicksand_core")
    from quicksand_core import Sandbox

    from koder_agent.harness.sandbox.quicksand_sdk import _sandbox_class

    long_tmp = tmp_path / ("x" * 90)
    long_tmp.mkdir()
    monkeypatch.setenv("TMPDIR", str(long_tmp))
    cls = _sandbox_class()
    assert issubclass(cls, Sandbox) and callable(getattr(Sandbox, "_setup_disk", None))
    vm = cls.__new__(cls)
    vm._create_overlay = lambda: None
    vm._setup_disk()
    try:
        socket = vm._temp_dir / "agent.sock"
        assert len(str(socket)) < 104 and oct(vm._temp_dir.stat().st_mode & 0o777) == "0o700"
    finally:
        vm._temp_dir.rmdir()

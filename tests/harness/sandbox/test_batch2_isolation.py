"""Regression tests for Batch 2: P1 isolation, non-root Quicksand, O_NOFOLLOW, koder-relay."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from aiohttp.test_utils import TestClient, TestServer

from koder_agent.harness.sandbox.apple_container_control import (
    prepare_apple_container_plan,
)
from koder_agent.harness.sandbox.config import parse_sandbox_config
from koder_agent.harness.sandbox.docker_control import DockerBackendControl
from koder_agent.harness.sandbox.external_protocol.server import ExternalSandboxServer
from koder_agent.harness.sandbox.external_protocol.workspace import ExternalWorkspace
from koder_agent.harness.sandbox.guest_cgroup import (
    CGROUP_JOIN_CLIENT,
    CGROUP_JOIN_SOCKET,
    joined,
)
from koder_agent.harness.sandbox.guest_file_io import (
    EXIT_NOT_FOUND,
    EXIT_NOT_REGULAR,
    EXIT_SYMLINK_OR_ESCAPE,
    GUEST_READ_SCRIPT,
    GUEST_WRITE_SCRIPT,
)
from koder_agent.harness.sandbox.policy import SandboxPolicy
from koder_agent.harness.sandbox.quicksand_control import (
    RELAY_USER,
    WORKLOAD_USER,
    QuicksandBackendControl,
    prepare_quicksand_plan,
)


@pytest.mark.asyncio
async def test_p1_1_serve_splits_exec_and_export_tokens_and_rejects_identical(tmp_path: Path):
    from tests.harness.sandbox.external_protocol.test_external_server import LocalHost

    host = LocalHost(tmp_path)
    exported = []

    class _FakeRuntime:
        async def export(self, paths):
            exported.extend(paths)
            return paths

    host.runtime = _FakeRuntime()

    with pytest.raises(ValueError, match="distinct"):
        ExternalSandboxServer(host, token="same", export_token="same")

    server = ExternalSandboxServer(host, token="exec-tok", export_token="export-tok")
    async with TestClient(TestServer(server.app())) as client:
        # Exec token works on /health, fails on /koder/export
        r_health = await client.get("/health", headers={"Authorization": "Bearer exec-tok"})
        assert r_health.status == 200
        r_bad_export = await client.post(
            "/koder/export",
            headers={"Authorization": "Bearer exec-tok"},
            json={"paths": ["a.txt"]},
        )
        assert r_bad_export.status == 403

        # Export token works on /koder/export, fails on /health
        r_bad_health = await client.get("/health", headers={"Authorization": "Bearer export-tok"})
        assert r_bad_health.status == 403
        r_good_export = await client.post(
            "/koder/export",
            headers={"X-Koder-Export-Token": "export-tok"},
            json={"paths": ["a.txt"]},
        )
        assert r_good_export.status == 200
        assert (await r_good_export.json())["exported"] == ["a.txt"]
        assert exported == ["a.txt"]


@pytest.mark.asyncio
async def test_p1_1_external_workspace_cleans_temp_dir_on_aclose(tmp_path: Path):
    ws = ExternalWorkspace()
    state = tmp_path / "koder-external-test"
    state.mkdir()
    (state / "dummy.txt").write_text("x", encoding="utf-8")
    ws._state_dir = state
    import shutil

    ws._stack.callback(shutil.rmtree, state, ignore_errors=True)
    await ws.aclose()
    assert not state.exists()


def test_p1_2_apple_container_non_root_uses_peercred_cgroup_join():
    quotas = {"memory_mib": 256}
    root_cmd = joined(["echo", "hi"], quotas, user=None)
    assert root_cmd[:2] == ["/bin/sh", "-c"]
    non_root_cmd = joined(["echo", "hi"], quotas, user="1000:1000")
    assert non_root_cmd[:3] == ["python3", "-I", "-c"]
    assert CGROUP_JOIN_CLIENT in non_root_cmd[3]
    assert CGROUP_JOIN_SOCKET in non_root_cmd[4]
    assert non_root_cmd[5:] == ["echo", "hi"]


def test_p1_2_quicksand_default_non_root_identity_and_runas_policy():
    assert QuicksandBackendControl.execution_identity.default_user == WORKLOAD_USER
    assert QuicksandBackendControl.execution_identity.environment_setup_user == "root"
    assert QuicksandBackendControl.workload_environment["HOME"] == "/home/koder-workload"
    config = parse_sandbox_config({"version": 1, "enabled": True})
    policy = SandboxPolicy(raw={"runAs": "root"})
    with pytest.raises(Exception, match="koder-workload"):
        prepare_quicksand_plan(policy, config, None)


@pytest.mark.asyncio
async def test_p1_2_quicksand_in_place_seal_avoids_vm_restart(tmp_path: Path):
    config = parse_sandbox_config({"version": 1, "enabled": True})
    policy = SandboxPolicy(raw={})
    plan, ctrl = prepare_quicksand_plan(policy, config, None)
    ctrl._in_place_seal_supported = True
    sealed_cmds = []
    restarted = []

    class _FakeVM:
        is_running = True

        async def execute(self, cmd, **_kw):
            sealed_cmds.append(cmd)
            return SimpleNamespace(
                exit_code=0,
                stdout='{"path": "/sys/fs/cgroup/koder-workload", "populated": false}',
                stderr="",
            )

    class _FakeInner:
        vm = _FakeVM()
        workload_quotas = {}
        state = SimpleNamespace(accelerator="hvf", run_options={})

        async def running(self):
            return True

        async def run(self, cmd, **_kw):
            return SimpleNamespace(exit_code=0, stdout=b"lo\n", stderr=b"")

        async def restart_process_domain(self):
            restarted.append(True)

    session = SimpleNamespace(
        _inner=_FakeInner(), state=SimpleNamespace(manifest=SimpleNamespace(root="/workspace"))
    )

    class _FakeWS:
        async def start(self):
            return session

    await ctrl.seal(_FakeWS())
    assert not restarted
    assert any("seal" in cmd for cmd in sealed_cmds)


def test_p1_3_o_nofollow_scripts_reject_symlinks_escapes_and_non_regular(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("top-secret", encoding="utf-8")
    good = ws / "ok.txt"
    good.write_text("hello-world", encoding="utf-8")
    sym_file = ws / "link.txt"
    sym_file.symlink_to(outside)
    sym_dir = ws / "linkdir"
    sym_dir.symlink_to(tmp_path)
    subdir = ws / "sub"
    subdir.mkdir()

    def run_read(target, max_bytes=None):
        args = [sys.executable, "-I", "-c", GUEST_READ_SCRIPT, str(ws), str(target)]
        if max_bytes is not None:
            args.append(str(max_bytes))
        return subprocess.run(args, capture_output=True, check=False)

    def run_write(target, data: bytes):
        return subprocess.run(
            [sys.executable, "-I", "-c", GUEST_WRITE_SCRIPT, str(ws), str(target)],
            input=data,
            capture_output=True,
            check=False,
        )

    # Normal bounded & unbounded read
    r_ok = run_read(good, max_bytes=5)
    assert r_ok.returncode == 0 and r_ok.stdout == b"hello"
    # Missing file -> EXIT_NOT_FOUND
    assert run_read(ws / "missing.txt").returncode == EXIT_NOT_FOUND
    # Leaf symlink -> EXIT_SYMLINK_OR_ESCAPE
    assert run_read(sym_file).returncode == EXIT_SYMLINK_OR_ESCAPE
    # Parent symlink -> EXIT_SYMLINK_OR_ESCAPE
    assert run_read(sym_dir / "secret.txt").returncode == EXIT_SYMLINK_OR_ESCAPE
    # Directory -> EXIT_NOT_REGULAR
    assert run_read(subdir).returncode == EXIT_NOT_REGULAR
    # Write through leaf symlink or parent symlink -> EXIT_SYMLINK_OR_ESCAPE, outside untouched
    assert run_write(sym_file, b"pwned").returncode == EXIT_SYMLINK_OR_ESCAPE
    assert run_write(sym_dir / "secret.txt", b"pwned").returncode == EXIT_SYMLINK_OR_ESCAPE
    assert outside.read_text(encoding="utf-8") == "top-secret"
    # Normal nested write succeeds
    assert run_write(ws / "nested" / "new.txt", b"safe").returncode == 0
    assert (ws / "nested" / "new.txt").read_bytes() == b"safe"


@pytest.mark.asyncio
async def test_relay_channel_uses_dedicated_non_root_identity_across_backends():
    config = parse_sandbox_config(
        {"version": 1, "enabled": True, "network": {"transport": "proxy_relay"}}
    )
    policy = SandboxPolicy(raw={})

    # Apple Container: numeric UID distinct from workload, cwd="/", quotas={}
    _, ac_ctrl = prepare_apple_container_plan(policy, config, None)
    ac_ws = SimpleNamespace(
        start=lambda: _async_val(SimpleNamespace(state=SimpleNamespace(container_id="c1")))
    )
    ac_ch = await ac_ctrl.prepare_relay_channel(ac_ws)
    assert ac_ch.user == "10002:10002" and ac_ch.cwd == "/" and ac_ch.quotas == {}

    # Docker: numeric UID distinct from workload, cwd="/"
    dk_ctrl = DockerBackendControl(
        SimpleNamespace(
            backend="docker",
            policy_digest="d",
            config=config,
            network_path="ForcedProxy",
            authority_bounds=(),
        )
    )
    dk_ctrl.docker_client = SimpleNamespace(api=object())
    dk_ctrl.verify_session = lambda _s: _async_val(None)
    dk_ws = SimpleNamespace(
        start=lambda: _async_val(SimpleNamespace(state=SimpleNamespace(container_id="d1")))
    )
    dk_ch = await dk_ctrl.prepare_relay_channel(dk_ws)
    assert dk_ch.options["user"] == "10002:10002" and dk_ch.options["workdir"] == "/"

    # Quicksand: VirtioSerialChannel gets relay_launcher_path; fallback uses RELAY_USER
    _, qs_ctrl = prepare_quicksand_plan(policy, config, None)
    qs_inner = SimpleNamespace(
        vm=SimpleNamespace(koder_control_socket="/tmp/fake.sock"),
        relay_launcher_path="/root/koder-control/launch-relay.py",
    )
    qs_ws = SimpleNamespace(start=lambda: _async_val(SimpleNamespace(_inner=qs_inner)))
    qs_ch = await qs_ctrl.prepare_relay_channel(qs_ws)
    assert qs_ch.launcher_path == "/root/koder-control/launch-relay.py"

    qs_inner_no_sock = SimpleNamespace(vm=SimpleNamespace(), relay_launcher_path=None)
    qs_ws2 = SimpleNamespace(start=lambda: _async_val(SimpleNamespace(_inner=qs_inner_no_sock)))
    qs_ch2 = await qs_ctrl.prepare_relay_channel(qs_ws2)
    assert qs_ch2.user == RELAY_USER and qs_ch2.cwd == "/" and qs_ch2.quotas == {}


async def _async_val(value):
    return value

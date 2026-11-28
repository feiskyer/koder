"""Regression tests for Batch 3: Docker dual-mount alias, Quicksand RPC/QMP/Ubuntu/Windows, 4 Control protocols, gatewayRules, and Cloudflare relay."""

from __future__ import annotations

import asyncio
import io
import json
import os
import socket
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from koder_agent.harness.sandbox.apple_container_control import (
    _LAUNCH,
    _RECLAIM,
    prepare_apple_container_plan,
)
from koder_agent.harness.sandbox.apple_container_sdk import container_image_digest
from koder_agent.harness.sandbox.backend_control import (
    RELAY_BACKENDS,
    BackendControlError,
    CommandEnvironmentBackend,
    PreparationEnvironmentBackend,
    RelayProxyBackend,
    SetupReplacementControl,
    WorkspaceFileOperationsBackend,
    prepare_backend_plan,
)
from koder_agent.harness.sandbox.cloudflare_bridge.launcher import (
    SECCOMP_RET_USER_NOTIF,
    is_allowed_relay_sockaddr,
    relay_filter_program,
)
from koder_agent.harness.sandbox.cloudflare_control import (
    prepare_cloudflare_plan,
)
from koder_agent.harness.sandbox.config import parse_sandbox_config
from koder_agent.harness.sandbox.docker_control import DockerBackendControl
from koder_agent.harness.sandbox.policy import SandboxPolicy
from koder_agent.harness.sandbox.quicksand_control import (
    prepare_quicksand_plan,
)
from koder_agent.harness.sandbox.quicksand_images import (
    UBUNTU_APT_HOSTS,
    ImagePreparationError,
    ubuntu_apt_network_policy,
    validate_ubuntu_packages,
)
from koder_agent.harness.sandbox.quicksand_rpc import (
    GUEST_RPC_DAEMON,
    RPC_PORT,
    QuicksandRpcClient,
)
from koder_agent.harness.sandbox.quicksand_sdk import (
    CONTROL_PORT,
    build_control_bus_args,
    qmp_snapshot_overlay,
)


def test_docker_dual_volume_mount_alias_under_readonly_rootfs():
    config = parse_sandbox_config({"version": 1, "enabled": True})
    plan = SimpleNamespace(
        backend="docker",
        policy_digest="d",
        config=config,
        network_path="HostToolsOnly",
        authority_bounds=(),
    )
    ctrl = DockerBackendControl(plan)
    ctrl.workspace_root = "/workspace"

    # Reject protected paths
    for bad in ("/etc/foo", "/usr/local/proj", "/tmp", "/koder-runtime/x", "/workspace/sub"):
        with pytest.raises(BackendControlError):
            ctrl.set_preserved_alias_path(bad)

    ctrl.set_preserved_alias_path("/Users/alice/project")
    assert ctrl.volume_mount_pairs == (
        (ctrl.volume_name, "/workspace"),
        (ctrl.volume_name, "/Users/alice/project"),
        (ctrl.scratch_volume_name, "/koder-runtime"),
    )

    # constrain_create creates each unique volume once and mounts workspace volume twice with read_only=True
    created = []

    from koder_agent.harness.sandbox.docker_control import _OWNER_LABEL

    class _FakeVolumes:
        def get(self, name):
            return SimpleNamespace(attrs={"Labels": {_OWNER_LABEL: ctrl.owner}})

        def create(self, name, **_kw):
            created.append(name)
            return self.get(name)

    ctrl.docker_client = SimpleNamespace(volumes=_FakeVolumes())
    kwargs = ctrl.constrain_create({})
    assert kwargs["read_only"] is True
    targets = [(m["Source"], m["Target"]) for m in kwargs["mounts"]]
    assert targets == [
        (ctrl.volume_name, "/workspace"),
        (ctrl.volume_name, "/Users/alice/project"),
        (ctrl.scratch_volume_name, "/koder-runtime"),
    ]


@pytest.mark.asyncio
async def test_quicksand_rpc_daemon_exec_file_and_streaming_tar_roundtrip(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")
    (ws / "link.txt").symlink_to(outside)

    # Run GUEST_RPC_DAEMON on TCP loopback with HMAC handshake
    secret = os.urandom(32)
    daemon_code = (
        f"import socket, os, sys\n"
        f"s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)\n"
        f"s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)\n"
        f"s.bind(('127.0.0.1', 0))\n"
        f"p = s.getsockname()[1]\n"
        f"s.listen(1)\n"
        f"sys.stdout.write(str(p) + '\\n'); sys.stdout.flush()\n"
        f"conn, _ = s.accept()\n"
        f"sys.argv = ['rpc', str(conn.fileno())]\n"
        f"{GUEST_RPC_DAEMON}\n"
    )
    env = {**os.environ, "KODER_RPC_SECRET": secret.hex()}
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        "-c",
        daemon_code,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=env,
    )
    try:
        port_line = await asyncio.wait_for(proc.stdout.readline(), timeout=5)
        rpc_port = int(port_line.decode().strip())
        client = QuicksandRpcClient(tcp_port=rpc_port, hmac_secret=secret)
        await client.connect()
        try:
            # WRITE_FILE & READ_BOUNDED
            await client.write_file(str(ws), str(ws / "hello.txt"), b"hello-rpc-world")
            assert (
                await client.read_bounded(str(ws), str(ws / "hello.txt"), max_bytes=5) == b"hello"
            )
            # O_NOFOLLOW symlink refusal
            with pytest.raises(PermissionError):
                await client.read_bounded(str(ws), str(ws / "link.txt"))
            # Streaming TAR_OUT & TAR_IN
            buf = io.BytesIO()
            assert await client.tar_out(str(ws), buf) == 0
            buf.seek(0)
            dest = tmp_path / "restored"
            assert await client.tar_in(str(dest), buf) == 0
            assert (dest / "hello.txt").read_bytes() == b"hello-rpc-world"
            # EXEC
            rc, out, err = await client.exec_command(
                [sys.executable, "-c", "print('ok')"], cwd=str(ws)
            )
            assert rc == 0 and out.strip() == b"ok" and err == b""
        finally:
            await client.aclose()
    finally:
        proc.kill()
        await proc.wait()


@pytest.mark.asyncio
async def test_quicksand_qmp_online_snapshot_overlay_and_dual_port_windows_args(tmp_path: Path):
    # Verify dual-port POSIX and Windows QEMU args
    posix_args, posix_meta = build_control_bus_args("a" * 32, platform="linux")
    assert f"virtserialport,chardev=koderctrl,name={CONTROL_PORT}" in posix_args
    assert f"virtserialport,chardev=koderrpc,name={RPC_PORT}" in posix_args
    assert "-qmp" in posix_args and posix_meta["qmp_socket"] is not None

    win_args, win_meta = build_control_bus_args("b" * 32, platform="win32")
    assert 1 <= win_meta["control_port"] <= 65535
    assert 1 <= win_meta["rpc_port"] <= 65535
    assert 1 <= win_meta["qmp_port"] <= 65535
    assert isinstance(win_meta["rpc_secret"], bytes) and len(win_meta["rpc_secret"]) == 32
    assert any(f"host=127.0.0.1,port={win_meta['control_port']}" in a for a in win_args)
    assert any(f"host=127.0.0.1,port={win_meta['rpc_port']}" in a for a in win_args)
    assert any(f"tcp:127.0.0.1:{win_meta['qmp_port']}" in a for a in win_args)
    assert win_meta["control_socket"] is None

    # Verify QMP handshake + query-block + blockdev-snapshot-sync
    active_layer = tmp_path / "active.qcow2"
    active_layer.write_bytes(b"QCOW2-FAKE-DATA")
    seen_commands = []

    async def handle_qmp(reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        writer.write(b'{"QMP": {"version": {"qemu": {"major": 9}}}}\n')
        await writer.drain()
        while line := await reader.readline():
            msg = json.loads(line.decode())
            seen_commands.append(msg["execute"])
            if msg["execute"] == "qmp_capabilities":
                writer.write(b'{"return": {}}\n')
            elif msg["execute"] == "query-block":
                writer.write(
                    json.dumps(
                        {"return": [{"device": "drive0", "inserted": {"file": str(active_layer)}}]}
                    ).encode()
                    + b"\n"
                )
            elif msg["execute"] == "blockdev-snapshot-sync":
                writer.write(b'{"return": {}}\n')
            await writer.drain()
        writer.close()

    qmp_srv = await asyncio.start_server(handle_qmp, "127.0.0.1", 0)
    qmp_port = qmp_srv.sockets[0].getsockname()[1]
    try:
        fake_vm = SimpleNamespace(execute=lambda _c, **_k: _async_val(SimpleNamespace(exit_code=0)))
        out = await qmp_snapshot_overlay(fake_vm, tmp_path / "snap.qcow2", qmp_port=qmp_port)
        assert out.read_bytes() == b"QCOW2-FAKE-DATA"
        assert seen_commands == ["qmp_capabilities", "query-block", "blockdev-snapshot-sync"]
    finally:
        qmp_srv.close()
        await qmp_srv.wait_closed()


def test_ubuntu_apt_validation_and_restricted_policy():
    assert validate_ubuntu_packages(["curl", "git", "python3-pip"]) == [
        "curl",
        "git",
        "python3-pip",
    ]
    for bad in ("-rf", "curl; rm -rf /", "UPPER", ""):
        with pytest.raises(ImagePreparationError):
            validate_ubuntu_packages([bad])
    pol = ubuntu_apt_network_policy()
    assert set(pol["allowedHosts"]) == set(UBUNTU_APT_HOSTS)
    assert all(rule["methods"] == ["GET", "HEAD"] for rule in pol["rules"])


def test_four_control_protocols_apple_hardening_and_gateway_rules_early_rejection():
    config = parse_sandbox_config({"version": 1, "enabled": True})
    policy = SandboxPolicy(raw={})
    _, ac_ctrl = prepare_apple_container_plan(policy, config, None)
    _, qs_ctrl = prepare_quicksand_plan(policy, config, None)

    for ctrl in (ac_ctrl, qs_ctrl):
        assert isinstance(ctrl, PreparationEnvironmentBackend)
        assert isinstance(ctrl, WorkspaceFileOperationsBackend)
        assert isinstance(ctrl, CommandEnvironmentBackend)
        assert isinstance(ctrl, SetupReplacementControl)

    # Apple container setsid + SIGTERM->SIGKILL + image_digest extraction
    assert "os.setsid()" in _LAUNCH
    assert "kill -TERM" in _RECLAIM and "kill -KILL" in _RECLAIM
    assert container_image_digest(b'[{"imageDigest": "sha256:abc123"}]') == "sha256:abc123"

    # Early gatewayRules rejection in relay mode across Apple Container, Quicksand, Docker, E2B
    gw_cfg = parse_sandbox_config(
        {
            "version": 1,
            "enabled": True,
            "network": {
                "transport": "proxy",
                "mode": "restricted",
                "allowedHosts": ["api.example.com"],
                "rules": [{"id": "r1", "host": "api.example.com", "methods": ["GET"]}],
                "gatewayRules": ["r1"],
            },
        }
    )
    with pytest.raises(BackendControlError, match="gatewayRules"):
        prepare_apple_container_plan(policy, gw_cfg, None)
    with pytest.raises(BackendControlError, match="gatewayRules"):
        prepare_quicksand_plan(policy, gw_cfg, None)
    with pytest.raises(BackendControlError, match="gatewayRules"):
        prepare_backend_plan(
            SandboxPolicy(raw={}, enhancement=gw_cfg), SimpleNamespace(backend="e2b")
        )
    from dataclasses import replace

    relay_gw_cfg = replace(gw_cfg, network=replace(gw_cfg.network, transport="proxy_relay"))
    with pytest.raises(BackendControlError, match="gatewayRules"):
        prepare_backend_plan(
            SandboxPolicy(raw={}, enhancement=relay_gw_cfg), SimpleNamespace(backend="docker")
        )


def test_cloudflare_relayed_forced_proxy_plan_and_seccomp_bpf():
    assert "cloudflare" in RELAY_BACKENDS
    # BPF programs compile cleanly for x86_64 and aarch64
    for arch in ("x86_64", "aarch64"):
        prog_notif = relay_filter_program(arch, private_netns=False)
        prog_netns = relay_filter_program(arch, private_netns=True)
        assert any(k == SECCOMP_RET_USER_NOTIF for _, _, _, k in prog_notif)
        assert not any(k == SECCOMP_RET_USER_NOTIF for _, _, _, k in prog_netns)

    # Exact sockaddr_in verification
    good = struct.pack("=HH4s8x", socket.AF_INET, socket.htons(18080), b"\x7f\x00\x00\x01")
    wrong_port = struct.pack("=HH4s8x", socket.AF_INET, socket.htons(53), b"\x7f\x00\x00\x01")
    wrong_ip = struct.pack("=HH4s8x", socket.AF_INET, socket.htons(18080), b"\x08\x08\x08\x08")
    assert is_allowed_relay_sockaddr(good, 18080) is True
    assert is_allowed_relay_sockaddr(wrong_port, 18080) is False
    assert is_allowed_relay_sockaddr(wrong_ip, 18080) is False

    # Cloudflare plan supports proxy_relay -> ForcedProxy
    policy = SandboxPolicy(raw={})
    relay_cfg = parse_sandbox_config(
        {"version": 1, "enabled": True, "network": {"transport": "proxy_relay"}}
    )
    plan, ctrl = prepare_cloudflare_plan(policy, relay_cfg)
    assert plan.network_path == "ForcedProxy"
    assert isinstance(ctrl, RelayProxyBackend) and ctrl.proxy_relay is True


async def _async_val(v):
    return v

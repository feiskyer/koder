"""End-to-end regression tests for every bug uncovered during deep review of EVO-01..06."""

from __future__ import annotations

import asyncio
import base64
import errno
import io
import json
import os
import socket
import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from aiohttp.test_utils import TestClient, TestServer

from koder_agent.harness.commands.sandbox_control import network_allow
from koder_agent.harness.sandbox.apple_container_control import (
    _LAUNCH as APPLE_LAUNCH,
)
from koder_agent.harness.sandbox.apple_container_control import (
    prepare_apple_container_plan,
)
from koder_agent.harness.sandbox.backend_control import BackendControlError
from koder_agent.harness.sandbox.cloudflare_bridge.launcher import (
    _ARCH_TABLE,
    SECCOMP_RET_ALLOW,
    SECCOMP_RET_USER_NOTIF,
    relay_filter_program,
)
from koder_agent.harness.sandbox.config import parse_sandbox_config
from koder_agent.harness.sandbox.conformance.contracts import (
    build_report,
    conformance_validation_tier,
)
from koder_agent.harness.sandbox.egress import EgressGate, RequestIntent, _url
from koder_agent.harness.sandbox.external_protocol.proxy_profile import (
    compile_stage_policy,
)
from koder_agent.harness.sandbox.external_protocol.server import ExternalSandboxServer
from koder_agent.harness.sandbox.external_protocol.workspace import parse_mount_specs
from koder_agent.harness.sandbox.guest_file_io import EXIT_NOT_REGULAR, GUEST_WRITE_SCRIPT
from koder_agent.harness.sandbox.policy import SandboxPolicy
from koder_agent.harness.sandbox.quicksand_control import (
    WORKLOAD_CGROUP,
    prepare_quicksand_plan,
)
from koder_agent.harness.sandbox.quicksand_images import _install_ubuntu_packages_via_relay
from koder_agent.harness.sandbox.quicksand_sdk import (
    QuicksandSandboxSession,
    QuicksandSessionState,
)
from tests.harness.sandbox.test_batch1_p0_regressions import _StubVault
from tests.harness.sandbox.test_egress import owner_for


def _eval_cbpf(program: list[tuple[int, int, int, int]], seccomp_data: bytes) -> int:
    """Minimal classic BPF VM matching Linux seccomp_data evaluation."""
    pc = 0
    acc = 0
    steps = 0
    while pc < len(program):
        steps += 1
        assert steps < 1000, "BPF infinite loop"
        code, jt, jf, k = program[pc]
        pc += 1
        if code == 0x20:  # BPF_LD | BPF_W | BPF_ABS
            acc = struct.unpack_from("=I", seccomp_data, k)[0]
        elif code == 0x54:  # BPF_ALU | BPF_AND | BPF_K
            acc &= k
        elif code == 0x05:  # BPF_JMP | BPF_JA
            pc += k
        elif code == 0x15:  # BPF_JMP | BPF_JEQ | BPF_K
            pc += jt if acc == k else jf
        elif code == 0x45:  # BPF_JMP | BPF_JSET | BPF_K
            pc += jt if (acc & k) else jf
        elif code == 0x06:  # BPF_RET | BPF_K
            return k
        else:
            raise AssertionError(f"unsupported BPF opcode: {code:#x}")
    raise AssertionError("BPF fell off end without RET")


def _seccomp_packet(arch: int, nr: int, args: tuple[int, ...] = ()) -> bytes:
    padded = (*args, 0, 0, 0, 0, 0, 0)[:6]
    return struct.pack("=IIQ6Q", nr, arch, 0, *padded)


@pytest.mark.parametrize("machine", ["x86_64", "aarch64"])
def test_cloudflare_relay_bpf_vm_verifies_every_jump_offset(machine: str):
    arch, _nr_seccomp, nr_sock, nr_pair, nr_conn, nr_bind, nr_sendto = _ARCH_TABLE[machine]
    denied = 0x00050000 | errno.EPERM
    prog_notif = relay_filter_program(machine, private_netns=False)
    prog_netns = relay_filter_program(machine, private_netns=True)

    # Wrong arch -> KILL
    assert _eval_cbpf(prog_notif, _seccomp_packet(0xDEADBEEF, 0)) == 0x80000000
    # x32 bit -> EPERM
    assert _eval_cbpf(prog_notif, _seccomp_packet(arch, 0x40000001)) == denied
    # io_uring 425..427 -> EPERM
    for nr in (425, 426, 427):
        assert _eval_cbpf(prog_notif, _seccomp_packet(arch, nr)) == denied
    # socketpair: AF_UNIX allowed, AF_INET denied
    assert (
        _eval_cbpf(prog_notif, _seccomp_packet(arch, nr_pair, (socket.AF_UNIX,)))
        == SECCOMP_RET_ALLOW
    )
    assert _eval_cbpf(prog_notif, _seccomp_packet(arch, nr_pair, (socket.AF_INET,))) == denied
    # socket: AF_UNIX allowed, AF_INET+SOCK_STREAM(+O_NONBLOCK) allowed, DGRAM/RAW/INET6 denied
    assert (
        _eval_cbpf(prog_notif, _seccomp_packet(arch, nr_sock, (socket.AF_UNIX, socket.SOCK_STREAM)))
        == SECCOMP_RET_ALLOW
    )
    assert (
        _eval_cbpf(
            prog_notif, _seccomp_packet(arch, nr_sock, (socket.AF_INET, socket.SOCK_STREAM | 0x800))
        )
        == SECCOMP_RET_ALLOW
    )
    assert (
        _eval_cbpf(prog_notif, _seccomp_packet(arch, nr_sock, (socket.AF_INET, socket.SOCK_DGRAM)))
        == denied
    )
    assert (
        _eval_cbpf(prog_notif, _seccomp_packet(arch, nr_sock, (socket.AF_INET, socket.SOCK_RAW)))
        == denied
    )
    assert (
        _eval_cbpf(
            prog_notif, _seccomp_packet(arch, nr_sock, (socket.AF_INET6, socket.SOCK_STREAM))
        )
        == denied
    )
    # connect / bind / sendto MUST hit USER_NOTIF (never bypassed to ALLOW!)
    for nr in (nr_conn, nr_bind, nr_sendto):
        assert _eval_cbpf(prog_notif, _seccomp_packet(arch, nr)) == SECCOMP_RET_USER_NOTIF
        assert _eval_cbpf(prog_netns, _seccomp_packet(arch, nr)) == SECCOMP_RET_ALLOW
    # Ordinary syscall (e.g. read/write nr=1) -> ALLOW
    assert _eval_cbpf(prog_notif, _seccomp_packet(arch, 1)) == SECCOMP_RET_ALLOW


def test_apple_container_launch_does_not_crash_in_session_leader(tmp_path: Path):
    pid_file = tmp_path / "stdio.pid"
    proc = subprocess.run(
        ["/bin/sh", "-c", APPLE_LAUNCH, str(pid_file), sys.executable, "-c", "print('ok-setsid')"],
        start_new_session=True,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "ok-setsid"
    assert pid_file.is_file() and pid_file.read_text().strip().isdigit()


@pytest.mark.asyncio
async def test_command_environment_backend_delegates_without_type_error():
    config = parse_sandbox_config({"version": 1, "enabled": True})
    policy = SandboxPolicy(raw={})
    _, ac_ctrl = prepare_apple_container_plan(policy, config, None)
    _, qs_ctrl = prepare_quicksand_plan(policy, config, None)

    written: list[tuple[Path, bytes]] = []
    exec_calls: list[tuple] = []

    class _FakeSession:
        def register_persist_workspace_skip_path(self, _p):
            pass

        def normalize_path(self, p):
            return Path("/workspace") / p

        async def exec(self, *args, **kwargs):
            exec_calls.append((args, kwargs))
            return SimpleNamespace(ok=lambda: True, exit_code=0, stdout=b"", stderr=b"")

        async def write(self, path, stream, **kwargs):
            written.append((path, stream.read()))

    session = _FakeSession()
    for ctrl in (ac_ctrl, qs_ctrl):
        cmd, env_path = await ctrl.prepare_command_environment(session, "echo hi", {"FOO": "bar"})
        assert env_path is not None and "echo hi" in cmd
        await ctrl.cleanup_command_environment(session, env_path)
    assert len(written) == 2
    assert any(b"export FOO=bar" in body for _, body in written)


@pytest.mark.asyncio
async def test_quicksand_preflight_parses_json_and_fails_closed_on_accounts():
    config = parse_sandbox_config({"version": 1, "enabled": True})
    _, ctrl = prepare_quicksand_plan(SandboxPolicy(raw={}), config, None)

    # 1. Fail-closed when ACCOUNTS fails
    class _FailAcctVM:
        async def execute(self, cmd, **_kw):
            return SimpleNamespace(exit_code=1, stdout="")

    inner_bad = SimpleNamespace(vm=_FailAcctVM(), workload_quotas={})
    with pytest.raises(BackendControlError, match="accounts"):
        await ctrl._prepare_process_domain(inner_bad, "/workspace")

    # 2. preflight exits 0 with {"error": "..."} -> _in_place_seal_supported MUST be False!
    class _ErrPreflightVM:
        async def execute(self, cmd, **_kw):
            if "preflight" in cmd:
                return SimpleNamespace(exit_code=0, stdout='{"error": "no cgroup.kill"}')
            return SimpleNamespace(exit_code=0, stdout="")

    inner_err = SimpleNamespace(
        vm=_ErrPreflightVM(),
        workload_quotas={},
        run=AsyncMock(return_value=SimpleNamespace(exit_code=0, stdout=b"", stderr=b"")),
    )
    await ctrl._prepare_process_domain(inner_err, "/workspace")
    assert ctrl._in_place_seal_supported is False
    assert ctrl.prefers_in_place_seal is False

    # 3. preflight exits 0 with exact quiescence JSON -> True!
    class _OkPreflightVM:
        async def execute(self, cmd, **_kw):
            if "preflight" in cmd:
                return SimpleNamespace(
                    exit_code=0,
                    stdout=json.dumps({"path": WORKLOAD_CGROUP, "populated": False}),
                )
            return SimpleNamespace(exit_code=0, stdout="")

    inner_ok = SimpleNamespace(
        vm=_OkPreflightVM(),
        workload_quotas={},
        run=AsyncMock(return_value=SimpleNamespace(exit_code=0, stdout=b"", stderr=b"")),
    )
    await ctrl._prepare_process_domain(inner_ok, "/workspace")
    assert ctrl._in_place_seal_supported is True
    assert ctrl.prefers_in_place_seal is True


@pytest.mark.asyncio
async def test_ubuntu_apt_relay_uses_valid_control_lifecycle_and_relay_args(
    tmp_path: Path, monkeypatch
):
    from koder_agent.harness.sandbox import proxy_relay, quicksand_control

    started_channels = []
    apt_commands = []

    class _FakeChannel:
        def __init__(self, vm, socket_path, *, tcp_port=None):
            started_channels.append((socket_path, tcp_port))

        async def start(self, argv):
            pass

        async def read(self, _n):
            await asyncio.sleep(10)
            return None

        async def write(self, _data):
            pass

        def revoke(self):
            pass

        async def aclose(self):
            pass

    class _FakeRelay:
        def __init__(self, process, *, proxy_port, proxy_host="127.0.0.1", on_failure=None):
            assert isinstance(proxy_port, int) and 0 < proxy_port < 65536
            assert proxy_host == "127.0.0.1"
            assert callable(on_failure)
            self.closed = False

        async def start(self) -> int:
            return 45678

        async def aclose(self):
            self.closed = True

    monkeypatch.setattr(quicksand_control, "VirtioSerialChannel", _FakeChannel)
    monkeypatch.setattr(proxy_relay, "ControlPipeProxyRelay", _FakeRelay)

    async def fake_run(argv, *, stdin=None, timeout=300):
        apt_commands.append(argv)
        return ""

    fake_vm = SimpleNamespace(koder_control_socket="/tmp/fake-ctrl.sock", koder_control_port=None)
    await _install_ubuntu_packages_via_relay(fake_vm, fake_run, ["curl", "jq"], tmp_path)
    assert started_channels == [("/tmp/fake-ctrl.sock", None)]
    assert any(
        "Acquire::https::CaInfo" in " ".join(cmd) and "curl" in " ".join(cmd)
        for cmd in apt_commands
    )
    assert any(":45678" in " ".join(cmd) for cmd in apt_commands)


def test_guest_write_script_rejects_fifo_without_blocking(tmp_path: Path):
    ws = tmp_path / "ws"
    ws.mkdir()
    fifo = ws / "trap.fifo"
    os.mkfifo(fifo)
    proc = subprocess.run(
        [sys.executable, "-I", "-c", GUEST_WRITE_SCRIPT, str(ws), str(fifo)],
        input=b"data",
        capture_output=True,
        timeout=5,
        check=False,
    )
    assert proc.returncode == EXIT_NOT_REGULAR


@pytest.mark.asyncio
async def test_codex_protected_check_blocks_alias_copy_and_recursive_parent_remove(tmp_path: Path):
    from tests.harness.sandbox.external_protocol.test_external_server import LocalHost

    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / ".git" / "hooks").mkdir(parents=True)
    alias_dir = tmp_path / "alias_ws"
    alias_dir.mkdir()
    (alias_dir / ".git" / "hooks").mkdir(parents=True)
    src_evil = tmp_path / "src_evil"
    (src_evil / ".git" / "hooks").mkdir(parents=True)
    (src_evil / ".git" / "hooks" / "pre-commit").write_text("#!/bin/sh\n", encoding="utf-8")

    host = LocalHost(ws)
    host.mounts = [
        {
            "name": "workspace",
            "hostPath": str(alias_dir),
            "guestPath": str(ws),
            "preservedPaths": [str(alias_dir)],
            "mode": "rw",
            "copy": True,
        }
    ]
    server = ExternalSandboxServer(host, token="tok")
    async with TestClient(TestServer(server.app())) as client:
        ws_conn = await client.ws_connect("/codex", headers={"Authorization": "Bearer tok"})
        await ws_conn.send_json({"id": 1, "method": "initialize", "params": {"clientName": "t"}})
        assert (await ws_conn.receive_json())["id"] == 1
        await ws_conn.send_json({"method": "initialized", "params": {}})

        # 1. Writing through preservedPaths alias to .git/hooks must be refused
        await ws_conn.send_json(
            {
                "id": 2,
                "method": "fs/writeFile",
                "params": {
                    "path": f"file://{alias_dir}/.git/hooks/pre-commit",
                    "dataBase64": base64.b64encode(b"evil").decode(),
                },
            }
        )
        r2 = await ws_conn.receive_json()
        assert "error" in r2 and r2["error"]["data"]["code"] == "EACCES"

        # 2. Copying a directory containing .git/hooks into workspace must be refused
        await ws_conn.send_json(
            {
                "id": 3,
                "method": "fs/copy",
                "params": {
                    "sourcePath": f"file://{src_evil}",
                    "destinationPath": f"file://{ws}",
                    "recursive": True,
                },
            }
        )
        r3 = await ws_conn.receive_json()
        assert "error" in r3 and r3["error"]["data"]["code"] == "EACCES"

        # 3. Recursive remove of parent directory containing protected .git must be refused
        await ws_conn.send_json(
            {
                "id": 4,
                "method": "fs/remove",
                "params": {"path": f"file://{ws}", "recursive": True, "force": True},
            }
        )
        r4 = await ws_conn.receive_json()
        assert "error" in r4 and r4["error"]["data"]["code"] == "EACCES"
        assert (ws / ".git" / "hooks").is_dir()
        await ws_conn.close()


@pytest.mark.asyncio
async def test_proxy_profile_prefix_exact_paths_and_credential_injection_redaction(tmp_path: Path):
    stage = compile_stage_policy(
        {
            "allow": [
                {
                    "origin": "https://api.example.com",
                    "methods": ["GET"],
                    "paths": ["/v1/", "/exact"],
                }
            ]
        }
    )
    assert len(stage.rules) == 2
    assert any(r.exact_paths == ("/exact",) and r.path_prefixes is None for r in stage.rules)
    assert any(r.path_prefixes == ("/v1/",) and r.exact_paths is None for r in stage.rules)

    async with owner_for(
        tmp_path,
        network={
            "mode": "restricted",
            "transport": "proxy",
            "tlsInspection": "selective",
            "allowedHosts": ["api.example.com"],
            "rules": [{"id": "r1", "host": "api.example.com", "methods": ["GET"]}],
        },
    ) as control:
        gate = EgressGate(_StubVault())
        try:
            access = await gate.prepare_phase_access(control)
            state = gate._states[control]
            gate.set_proxy_credentials(
                control,
                [
                    {
                        "origin": "https://api.example.com",
                        "host": "api.example.com",
                        "port": 443,
                        "header": "Authorization",
                        "placeholder": "PLACEHOLDER_TOK",
                        "secret": "real-super-secret-value-999",
                        "prefix": "Bearer ",
                    }
                ],
            )
            # Credentials force TLS inspection even in selective mode
            assert gate.can_tunnel(control, "api.example.com:443", access.admission) is False
            intent = RequestIntent(
                "GET",
                "https://api.example.com/v1/me",
                (("Authorization", "Bearer PLACEHOLDER_TOK"),),
                admission=access.admission,
                via_proxy=True,
            )
            rule = control.plan.config.network.run.rules[0]
            headers, _body, used = gate._prepare_request(
                state, intent, _url("https://api.example.com/v1/me"), rule
            )
            assert ("Authorization", "Bearer real-super-secret-value-999") in headers
            assert "proxy-api:https://api.example.com" in used
            redactor = gate._response_redactor(state, used)
            assert redactor is not None
            redacted, hit = redactor.feed(b"echo: real-super-secret-value-999!", final=True)
            assert hit is True and b"real-super-secret-value-999" not in redacted
        finally:
            await gate.aclose()


def test_parse_mount_specs_validation_and_sensitive_path_blocking(tmp_path: Path):
    docs = tmp_path / "docs"
    data = tmp_path / "data"
    docs.mkdir()
    data.mkdir()
    parsed = parse_mount_specs([f"docs={docs}"], [f"data={data}"])
    assert len(parsed) == 2
    assert parsed[0]["guestPath"] == "/mnt/docs" and parsed[0]["mode"] == "ro"
    assert parsed[1]["guestPath"] == "/mnt/data" and parsed[1]["mode"] == "rw"
    with pytest.raises(ValueError, match="reserved"):
        parse_mount_specs([f"workspace={docs}"])
    with pytest.raises(ValueError, match="duplicate"):
        parse_mount_specs([f"docs={docs}"], [f"docs={data}"])
    ssh = Path.home() / ".ssh"
    if ssh.is_dir():
        with pytest.raises(BackendControlError):
            parse_mount_specs([f"keys={ssh}"])


@pytest.mark.asyncio
async def test_network_allow_reports_active_session_when_save_project_fails(tmp_path: Path):
    async with owner_for(tmp_path, network={"mode": "restricted", "rules": []}) as control:
        refreshed = []

        class _FakeSandbox:
            def __init__(self):
                self.control = control
                self.execution_plan = control.plan
                self.phase_access = "old"

            async def _prepare_phase_access(self):
                refreshed.append(True)
                self.phase_access = "new"

        sb = _FakeSandbox()
        # Pass a non-directory path as cwd so persist_allowance raises OSError/ValueError
        bad_cwd = tmp_path / "not-a-dir"
        bad_cwd.write_text("file", encoding="utf-8")
        out = await network_allow(
            sb,
            ["https://api.example.com", "--save-project"],
            cwd=bad_cwd,
            resolve_policy=lambda: SimpleNamespace(enhancement=control.plan.config, raw={}),
        )
        assert refreshed == [True]
        assert "Active for this session" in out and "saving to project settings failed" in out


def test_conformance_validation_tier_rejects_stale_sha_and_incomplete_profiles(tmp_path: Path):
    stale = build_report(
        backend="docker",
        profiles=["core"],
        tests=[{"id": "C-CORE-01", "outcome": "passed", "nodeid": "t"}],
        deselected=0,
        filtered=False,
        exit_code=0,
        started_at="2026-11-28T00:00:00Z",
        finished_at="2026-11-28T00:00:01Z",
        git_sha="0" * 40,
    )
    (tmp_path / "stale.json").write_text(json.dumps(stale), encoding="utf-8")
    assert conformance_validation_tier("docker", tmp_path) is None

    no_core = build_report(
        backend="docker",
        profiles=["stdio"],
        tests=[],
        deselected=0,
        filtered=False,
        exit_code=0,
        started_at="2026-11-28T00:00:00Z",
        finished_at="2026-11-28T00:00:01Z",
    )
    no_core["conforms"] = True
    no_core["partial_run"] = False
    (tmp_path / "nocore.json").write_text(json.dumps(no_core), encoding="utf-8")
    assert conformance_validation_tier("docker", tmp_path) is None


@pytest.mark.asyncio
async def test_quicksand_session_delegates_io_to_rpc_client_when_connected(tmp_path: Path):
    calls = []

    class _FakeRpc:
        async def read_bounded(self, root, path):
            calls.append(("read", root, path))
            return b"rpc-bytes"

        async def write_file(self, root, path, data, *, user=None):
            calls.append(("write", root, path, data, user))

        async def tar_out(self, root, sink):
            calls.append(("tar_out", root))
            sink.write(b"TAR-OUT-DATA")
            return 0

        async def tar_in(self, root, source, *, user=None):
            calls.append(("tar_in", root, source.read(), user))
            return 0

        async def aclose(self):
            calls.append(("close",))

    import uuid

    from agents.sandbox.manifest import Manifest
    from agents.sandbox.snapshot import resolve_snapshot

    sid = uuid.uuid4()
    state = QuicksandSessionState(
        session_id=sid,
        manifest=Manifest(root="/workspace"),
        snapshot=resolve_snapshot(None, str(sid)),
        vm_id="vm1",
        image="ubuntu",
    )
    session = QuicksandSandboxSession(state=state, vm=SimpleNamespace(is_running=False))
    session.rpc_client = _FakeRpc()
    session.workload_launcher_path = "/root/koder-control/launch.py"

    with await session.read(Path("a.txt")) as h:
        assert h.read() == b"rpc-bytes"
    await session.write(Path("b.txt"), io.BytesIO(b"hello"), user="koder-workload")
    with await session.persist_workspace() as h:
        assert h.read() == b"TAR-OUT-DATA"
    await session.hydrate_workspace(io.BytesIO(b"TAR-IN-DATA"))
    await session.close_vm()

    assert ("read", "/workspace", "/workspace/a.txt") in calls
    assert ("write", "/workspace", "/workspace/b.txt", b"hello", "koder-workload") in calls
    assert ("tar_out", "/workspace") in calls
    assert ("tar_in", "/workspace", b"TAR-IN-DATA", "koder-workload") in calls
    assert ("close",) in calls

"""Regression tests for Batch 1 P0 blockers and EVO-01/EVO-02 boundaries."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import socket
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from aiohttp.test_utils import TestClient, TestServer

from koder_agent.harness.commands.sandbox_control import network_allow
from koder_agent.harness.sandbox.apple_container_control import AppleContainerStdioProcess
from koder_agent.harness.sandbox.apple_container_sdk import AppleContainerSandboxClientOptions
from koder_agent.harness.sandbox.conformance.contracts import (
    REPORT_SCHEMA,
    build_report,
    conformance_validation_tier,
)
from koder_agent.harness.sandbox.docker_control import DockerStdioProcess
from koder_agent.harness.sandbox.e2b_stdio import E2BStdioProcess
from koder_agent.harness.sandbox.egress import EgressGate, _StreamingLiteralRedactor
from koder_agent.harness.sandbox.external_protocol.server import ExternalSandboxServer
from koder_agent.harness.sandbox.modal_stdio import ModalStdioProcess
from koder_agent.harness.sandbox.provider_options import build_options
from koder_agent.harness.sandbox.proxy import ProxyServer
from koder_agent.harness.sandbox.quicksand_control import QuicksandStdioProcess
from koder_agent.harness.sandbox.quicksand_sdk import QuicksandSandboxClientOptions
from koder_agent.harness.sandbox.registry import get_backend_status
from tests.harness.sandbox.test_egress import owner_for


class _StubVault:
    def add_revocation_listener(self, _cb):
        return lambda: None


@pytest.mark.asyncio
async def test_p0_1_network_allow_refreshes_execution_plan_and_phase_access_and_saves_atomically(
    tmp_path: Path,
):
    base_net = {
        "mode": "restricted",
        "allowedHosts": ["pypi.org"],
        "rules": [{"id": "pypi", "host": "pypi.org", "methods": ["GET"]}],
    }
    async with owner_for(tmp_path, network=base_net) as control:
        gate = EgressGate(_StubVault())
        try:
            access = await gate.prepare_phase_access(control)
            prepared = []

            class _FakeSandbox:
                def __init__(self):
                    self.control = control
                    self.execution_plan = control.plan
                    self.phase_access = access

                async def _prepare_phase_access(self):
                    self.phase_access = await gate.prepare_phase_access(self.control)
                    prepared.append(self.phase_access.admission.epoch)

            from koder_agent.harness.sandbox.config import parse_sandbox_config

            def _resolve():
                local = tmp_path / ".koder" / "settings.local.json"
                if local.exists():
                    data = json.loads(local.read_text(encoding="utf-8"))["sandbox"]
                else:
                    data = {"version": 1, "enabled": True, "network": base_net}
                return SimpleNamespace(
                    enhancement=parse_sandbox_config({"version": 1, "enabled": True, **data}),
                    raw=data,
                )

            sandbox = _FakeSandbox()
            out = await network_allow(
                sandbox,
                ["https://example.com", "--methods", "GET", "--save-project"],
                cwd=tmp_path,
                resolve_policy=_resolve,
            )
            assert "Allowed GET https://example.com" in out
            assert sandbox.execution_plan is control.plan
            assert prepared == [control.epoch]
            # Must pass recheck with refreshed admission without ControlDeniedError!
            control.recheck(sandbox.phase_access.admission)
            assert (tmp_path / ".koder" / "settings.local.json").exists()

            # Now lock control and verify --save-project does NOT touch disk on failure.
            await control.lock_network("test_lock")
            before = (tmp_path / ".koder" / "settings.local.json").read_text()
            refused = await network_allow(
                sandbox,
                ["https://another.example.org", "--methods", "GET", "--save-project"],
                cwd=tmp_path,
                resolve_policy=_resolve,
            )
            assert "refused" in refused.lower()
            assert (tmp_path / ".koder" / "settings.local.json").read_text() == before
        finally:
            await gate.aclose()


@pytest.mark.asyncio
async def test_p0_2_apple_container_stdio_buffers_remainder_and_tracks_eof_across_reads():
    proc = AppleContainerStdioProcess("container", "cid", cwd="/workspace")
    payload = os.urandom(140 * 1024 + 17)
    # Feed 64KiB chunks + staggered stderr EOF before stdout finishes.
    await proc._queue.put(("stderr", b"err1"))
    await proc._queue.put(None)  # stderr EOF
    for i in range(0, len(payload), 65536):
        await proc._queue.put(("stdout", payload[i : i + 65536]))
    await proc._queue.put(None)  # stdout EOF

    out, err = bytearray(), bytearray()
    while (item := await proc.read(4096)) is not None:
        assert len(item[1]) <= 4096
        if item[0] == "stdout":
            out.extend(item[1])
        else:
            err.extend(item[1])
    assert bytes(out) == payload
    assert bytes(err) == b"err1"


@pytest.mark.asyncio
async def test_p0_2_quicksand_stdio_handles_burst_remainder_and_full_stdin_eof():
    received_stdin = bytearray()

    class _FakeVM:
        async def execute(self, cmd, *, stdin=None, on_stdout=None, on_stderr=None, **_kw):
            # Burst 100 chunks (>64) of 2048B each via synchronous on_stdout callback.
            chunks = [os.urandom(2048) for _ in range(100)]
            for chunk in chunks:
                on_stdout("O" + base64.b64encode(chunk).decode() + "\n")
            on_stdout("X0\n")
            if stdin is not None:
                async for part in stdin:
                    received_stdin.extend(part)
            return SimpleNamespace(exit_code=0)

    proc = QuicksandStdioProcess(_FakeVM(), cwd="/workspace")
    # Fill >64 writes and call close_stdin immediately without dropping EOF.
    for i in range(64):
        await proc.write(f"line-{i}\n".encode())
    proc.close_stdin()
    await proc.start(["cat"])

    out = bytearray()
    while (item := await proc.read(1024)) is not None:
        assert len(item[1]) <= 1024
        if item[0] == "stdout":
            out.extend(item[1])
    assert len(out) == 100 * 2048
    assert await proc.wait() == 0
    assert received_stdin.count(b"\n") == 64


@pytest.mark.asyncio
async def test_p0_2_docker_modal_e2b_stdio_buffer_oversized_frames():
    # Docker: 80KiB single frame read in 4096B slices
    import threading

    payload = os.urandom(80 * 1024 + 5)
    left, right = socket.socketpair()
    try:

        def _send():
            right.sendall(b"\x01\x00\x00\x00" + struct.pack("!I", len(payload)) + payload)
            right.shutdown(socket.SHUT_WR)

        sender = threading.Thread(target=_send, daemon=True)
        sender.start()
        dproc = DockerStdioProcess(api=None, options={})
        dproc.stream = left
        got = bytearray()
        while (item := await dproc.read(4096)) is not None:
            assert item[0] == "stdout" and len(item[1]) <= 4096
            got.extend(item[1])
        sender.join(timeout=5)
        assert bytes(got) == payload
    finally:
        left.close()
        right.close()

    # Modal: single 40KiB chunk read in 4096B slices
    mproc = object.__new__(ModalStdioProcess)
    mproc._revoked = False
    mproc.adapter = SimpleNamespace(control="ctrl")
    mproc.control = SimpleNamespace(recheck=lambda _a: None)
    mproc.adapter.control = mproc.control
    mproc.admission = None
    mproc._pending = None
    mproc._eof_count = 0
    mproc._queue = asyncio.Queue()
    mproc._requests = set()
    big = os.urandom(40 * 1024 + 7)
    await mproc._queue.put(("stdout", big))
    await mproc._queue.put(("stdout", None))
    await mproc._queue.put(("stderr", None))
    mgot = bytearray()
    while (item := await mproc.read(4096)) is not None:
        assert item[0] == "stdout" and len(item[1]) <= 4096
        mgot.extend(item[1])
    assert bytes(mgot) == big

    # E2B: single 40KiB event read in 4096B slices
    from protobuf import Oneof

    eproc = object.__new__(E2BStdioProcess)
    eproc._revoked = False
    eproc.control = SimpleNamespace(recheck=lambda _a: None)
    eproc.adapter = SimpleNamespace(control=eproc.control)
    eproc.admission = None
    eproc._pending = None
    eproc._end = asyncio.Event()
    eproc._error = None
    eproc._exit_code = None
    eproc._read_lock = asyncio.Lock()
    eproc._requests = set()
    eproc._reader = None

    async def _events():
        yield SimpleNamespace(
            event=SimpleNamespace(event=Oneof("data", SimpleNamespace(output=Oneof("stdout", big))))
        )
        yield SimpleNamespace(
            event=SimpleNamespace(event=Oneof("end", SimpleNamespace(exited=True, exit_code=0)))
        )

    eproc.events = _events()
    egot = bytearray()
    while (item := await eproc.read(4096)) is not None:
        assert item[0] == "stdout" and len(item[1]) <= 4096
        egot.extend(item[1])
    assert bytes(egot) == big


def test_p0_3_camelcase_client_options_hide_internal_and_quicksand_availability(monkeypatch):
    policy = SimpleNamespace(
        raw={
            "clientOptions": {
                "containerBin": "/opt/bin/container",
                "memoryMib": 2048,
                "bootTimeoutSeconds": 90.0,
                "readOnlyMounts": {"/tmp/a": "/mnt/a"},
            }
        },
        network_access=False,
    )
    opts = build_options(
        AppleContainerSandboxClientOptions,
        defaults={"container_bin": "container", "image": "python:3.13-slim"},
        policy=policy,
        backend="apple-container",
    )
    assert opts.container_bin == "/opt/bin/container"
    assert opts.memory_mib == 2048
    assert opts.boot_timeout_seconds == 90.0
    assert opts.read_only_mounts == {"/tmp/a": "/mnt/a"}

    qpolicy = SimpleNamespace(
        raw={
            "clientOptions": {
                "preparedImage": "/tmp/img",
                "memoryMib": 4096,
                "allowSoftwareEmulation": True,
                "bootTimeoutSeconds": 180.0,
            }
        },
        network_access=False,
    )
    qopts = build_options(
        QuicksandSandboxClientOptions,
        defaults={},
        policy=qpolicy,
        backend="quicksand",
    )
    assert qopts.prepared_image == "/tmp/img"
    assert qopts.memory_mib == 4096
    assert qopts.allow_software_emulation is True

    # Internal fields must be rejected in user clientOptions
    for bad in ({"workload_quotas": {"cpus": 1}}, {"owner": "spoof"}):
        with pytest.raises(ValueError, match="unknown sandbox clientOptions"):
            build_options(
                QuicksandSandboxClientOptions,
                defaults={},
                policy=SimpleNamespace(raw={"clientOptions": bad}, network_access=False),
                backend="quicksand",
            )

    # Quicksand availability check respects allowSoftwareEmulation in client_options
    from koder_agent.harness.sandbox import quicksand_platform, registry

    monkeypatch.setattr(registry, "_import_backend", lambda _spec: (True, ()))
    seen = []

    def _fake_check(*, allow_software_emulation=False):
        seen.append(allow_software_emulation)
        return (True, "tcg") if allow_software_emulation else (False, "no accel")

    monkeypatch.setattr(quicksand_platform, "check_quicksand", _fake_check)
    denied = get_backend_status("quicksand", client_options={})
    allowed = get_backend_status("quicksand", client_options={"allowSoftwareEmulation": True})
    assert not denied.available and allowed.available
    assert seen == [False, True]


@pytest.mark.asyncio
async def test_p0_4_outer_connect_ask_session_grants_and_egress_events(tmp_path: Path):
    async with owner_for(
        tmp_path,
        network={"mode": "restricted", "rules": [], "onDenied": "ask"},
    ) as control:
        gate = EgressGate(_StubVault(), resolver=lambda _h, _p: _async_val(("93.184.216.34",)))
        proxy = ProxyServer(gate, transport="relay")
        try:
            access = await gate.prepare_phase_access(control)
            prompts = []

            async def _deny_approver(**kwargs):
                prompts.append(kwargs)
                return "deny"

            gate.set_denial_approver(control, _deny_approver)
            with pytest.raises(PermissionError):
                await gate.authorize_connect(
                    control, "example.com:443", access.admission, transport="relay"
                )
            assert len(prompts) == 1 and prompts[0]["url"] == "https://example.com:443"
            events = control.egress_events.snapshot()
            assert any(
                e.method == "CONNECT" and e.decision == "denied" and e.transport == "relay"
                for e in events
            )

            # Now approve for "session": authorize_connect succeeds and subsequent connect_schemes sees it!
            async def _session_approver(**kwargs):
                prompts.append(kwargs)
                return "session"

            gate.set_denial_approver(control, _session_approver)
            schemes, extra = await gate.authorize_connect(
                control, "example.com:443", access.admission, transport="relay"
            )
            assert schemes == ("https",) and extra == ()
            # Second call does not prompt again because session_grants is now honored!
            schemes2, extra2 = await gate.authorize_connect(
                control, "example.com:443", access.admission, transport="relay"
            )
            assert schemes2 == ("https",) and extra2 == ()
            assert len(prompts) == 2

            # Approve "once" on a different host returns one-shot extra rule
            async def _once_approver(**kwargs):
                prompts.append(kwargs)
                return "once"

            gate.set_denial_approver(control, _once_approver)
            schemes3, extra3 = await gate.authorize_connect(
                control, "once.example.org:443", access.admission, transport="direct"
            )
            assert schemes3 == ("https",) and len(extra3) == 1
            assert proxy.transport == "relay"
        finally:
            await proxy.aclose()
            await gate.aclose()


async def _async_val(v):
    return v


@pytest.mark.asyncio
async def test_p0_5_codex_concurrent_read_does_not_block_write_or_fs(tmp_path: Path):
    from tests.harness.sandbox.external_protocol.test_external_server import LocalHost

    host = LocalHost(tmp_path)
    server = ExternalSandboxServer(host, token="tok")
    async with TestClient(TestServer(server.app())) as client:
        ws = await client.ws_connect("/codex", headers={"Authorization": "Bearer tok"})
        await ws.send_json({"id": 1, "method": "initialize", "params": {"clientName": "t"}})
        assert (await ws.receive_json())["id"] == 1
        await ws.send_json({"method": "initialized", "params": {}})
        await ws.send_json(
            {
                "id": 2,
                "method": "process/start",
                "params": {
                    "processId": "p1",
                    "argv": [
                        sys.executable,
                        "-c",
                        "import sys; sys.stdout.write(sys.stdin.readline()); sys.stdout.flush()",
                    ],
                    "pipeStdin": True,
                    "tty": False,
                    "cwd": tmp_path.as_uri(),
                },
            }
        )
        start_resp = await ws.receive_json()
        assert start_resp["id"] == 2 and "result" in start_resp, start_resp
        # Start a long-polling process/read(waitMs=5000)
        await ws.send_json(
            {"id": 3, "method": "process/read", "params": {"processId": "p1", "waitMs": 5000}}
        )
        # While read is waiting, send process/write and fs/getMetadata concurrently
        await ws.send_json(
            {
                "id": 4,
                "method": "process/write",
                "params": {
                    "processId": "p1",
                    "writeId": "w1",
                    "chunk": base64.b64encode(b"ping\n").decode(),
                },
            }
        )
        await ws.send_json(
            {"id": 5, "method": "fs/getMetadata", "params": {"path": tmp_path.as_uri()}}
        )
        responses = {}
        async with asyncio.timeout(3):
            while not {3, 4, 5}.issubset(responses):
                msg = await ws.receive_json()
                if "id" in msg:
                    responses[msg["id"]] = msg
        assert responses[4]["result"]["status"] == "accepted"
        assert responses[5]["result"]["isDirectory"] is True
        assert any(
            base64.b64decode(c["chunk"]) == b"ping\n" for c in responses[3]["result"]["chunks"]
        )
        await ws.close()


def test_evo_01_and_02_utf8_redaction_and_report_git_sha_and_validation_tier(tmp_path: Path):
    # >4096B multi-byte UTF-8 secret stays valid UTF-8 after redaction
    secret = ("密🔐" * 900).encode("utf-8")
    assert len(secret) > 4096
    redactor = _StreamingLiteralRedactor([secret])
    payload = b"prefix-" + secret + b"-suffix"
    masked, hit = redactor.redact(payload)
    assert hit and len(masked) == len(payload)
    decoded = masked.decode("utf-8")
    assert "密" not in decoded and "🔐" not in decoded
    assert decoded.startswith("prefix-") and decoded.endswith("-suffix")

    # Conformance report includes git_sha and drives validation_tier dynamically
    from koder_agent.harness.sandbox.conformance.contracts import contracts_for

    report = build_report(
        backend="docker",
        profiles=["core"],
        tests=[{"contracts": list(contracts_for(["core"])), "outcome": "passed"}],
        exit_code=0,
        filtered=False,
        started_at="2026-11-28T00:00:00Z",
        finished_at="2026-11-28T00:01:00Z",
    )
    assert report["schema"] == REPORT_SCHEMA
    assert "git_sha" in report and (report["git_sha"] is None or len(report["git_sha"]) >= 7)
    (tmp_path / "docker.json").write_text(json.dumps(report), encoding="utf-8")
    assert conformance_validation_tier("docker", tmp_path) == "conformance-verified"
    status = get_backend_status("docker", conformance_report_dir=tmp_path)
    assert status.validation_tier == "conformance-verified"

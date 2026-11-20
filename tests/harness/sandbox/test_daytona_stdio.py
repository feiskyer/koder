"""Actual Daytona models/serializers and subprocess pipes, with no cloud access."""

from __future__ import annotations

import asyncio
import base64
import json
import shlex
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
import pytest_asyncio

pytest.importorskip("daytona")

import aiohttp  # noqa: E402
from daytona._async.process import AsyncProcess  # noqa: E402
from daytona_toolbox_api_client_async import ApiClient, Configuration, ProcessApi  # noqa: E402
from daytona_toolbox_api_client_async.models.session_send_input_request import (  # noqa: E402
    SessionSendInputRequest,
)
from daytona_toolbox_api_client_async.rest import RESTResponse  # noqa: E402

from koder_agent.harness.sandbox import daytona_stdio_guest  # noqa: E402
from koder_agent.harness.sandbox.control import StopResult  # noqa: E402
from koder_agent.harness.sandbox.daytona_control import DaytonaBackendControl  # noqa: E402
from koder_agent.harness.sandbox.daytona_stdio import DaytonaStdioProcess  # noqa: E402
from koder_agent.mcp.workspace_transport import WorkspaceMCPTransport  # noqa: E402

GUEST = Path(daytona_stdio_guest.__file__)
PEER = Path(__file__).parents[2] / "fixtures/mcp_stdio_server.py"


def message(kind, data, extra=""):
    return SimpleNamespace(type=kind, data=data, extra=extra)


def frame(data):
    return b"D:" + base64.b64encode(data) + b"\n"


class Provider:
    def __init__(self, tmp_path, chunks=None):
        self.tmp_path, self.chunks = tmp_path, chunks
        self.requests, self.inputs = [], []
        self.queue = asyncio.Queue(maxsize=8)
        self.closed, self.close_code = False, None
        self.child = self.monitor = self.record = None
        self.ws_count = self.terminations = 0
        self.created = asyncio.Event()
        self.start_gate = None

    async def handle(self, request):
        self.requests.append(request)
        assert request.headers["authorization"] == "Bearer synthetic-daytona"
        if request.url.path == "/process/session":
            assert request.method == "POST"
            self.session_id = json.loads(request.content)["sessionId"]
            return httpx.Response(200)
        prefix = "/process/session/" + self.session_id
        if request.url.path == prefix + "/exec":
            body = json.loads(request.content)
            assert body["runAsync"] is True
            self.record = {"id": "command-owned", "command": body["command"], "exitCode": None}
            if self.chunks is None:
                payload = json.loads(shlex.split(body["command"])[-1])
                self.child = await asyncio.create_subprocess_exec(
                    sys.executable,
                    "-I",
                    str(GUEST),
                    str(payload["stdio_timeout"]),
                    *payload["argv"],
                    stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                    cwd=self.tmp_path,
                    env={"PATH": "/usr/bin:/bin", "HOME": str(self.tmp_path)},
                )
                self.monitor = asyncio.create_task(self.pump())
            self.created.set()
            if self.start_gate is not None:
                await self.start_gate.wait()
            return httpx.Response(200, json={"cmdId": self.record["id"]})
        if request.url.path == prefix and request.method == "DELETE":
            self.deleted = True
            return httpx.Response(200)
        command = prefix + "/command/command-owned"
        if request.url.path == command + "/input":
            value = json.loads(request.content)["data"]
            self.inputs.append(value)
            if self.child is not None:
                self.child.stdin.write(value.encode())
                await self.child.stdin.drain()
            elif value == "E\n":
                self.record["exitCode"] = 23
                await self.queue.put(message(aiohttp.WSMsgType.CLOSE, 1000))
            return httpx.Response(200)
        assert request.method == "GET" and request.url.path == command
        return httpx.Response(200, json=self.record)

    async def pump(self):
        async def channel(stream, marker):
            while data := await stream.read(137):
                await self.queue.put(message(aiohttp.WSMsgType.BINARY, marker + data))

        await asyncio.gather(
            channel(self.child.stdout, b"\x01\x01\x01"),
            channel(self.child.stderr, b"\x02\x02\x02"),
        )
        self.record["exitCode"] = await self.child.wait()
        await self.queue.put(message(aiohttp.WSMsgType.CLOSE, 1000))

    async def ws_connect(self, url, *, headers, protocols, heartbeat):
        self.ws_count += 1
        assert (
            url
            == f"wss://daytona.test/process/session/{self.session_id}/command/command-owned/logs?follow=true"
        )
        assert headers["Authorization"] == "Bearer synthetic-daytona"
        assert protocols == () and heartbeat > 0
        if self.chunks is not None:
            for chunk in self.chunks:
                await self.queue.put(message(aiohttp.WSMsgType.BINARY, chunk))
        return self

    async def receive(self):
        msg = await self.queue.get()
        if msg.type == aiohttp.WSMsgType.CLOSE:
            self.close_code = msg.data
        return msg

    async def close(self):
        self.closed = True

    async def terminate(self, *args):
        self.terminations += 1
        if self.child is not None and self.child.returncode is None:
            self.child.kill()
            await self.child.wait()
        return StopResult("confirmed-deleted", "synthetic-daytona-deletion")

    async def cleanup(self):
        await self.terminate()
        if self.monitor is not None:
            self.monitor.cancel()
            await asyncio.gather(self.monitor, return_exceptions=True)


@pytest_asyncio.fixture
async def build(monkeypatch, tmp_path):
    resources = []

    async def forbidden(*args, **kwargs):
        raise AssertionError("Daytona tests may only use MockTransport")

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", forbidden)
    monkeypatch.setattr(aiohttp.ClientSession, "_request", forbidden)

    async def environment(session, command, values, **kwargs):
        assert kwargs["setup_user"] == "root" and kwargs["user"].name == "koder-workload"
        path = tmp_path / "private-env.sh"
        path.write_text("export PRIVATE_VALUE=" + shlex.quote(values["PRIVATE_VALUE"]) + "\n")
        path.chmod(0o600)
        return f". {shlex.quote(str(path))} && rm {shlex.quote(str(path))} && {command}", None

    monkeypatch.setattr(
        "koder_agent.harness.sandbox.daytona_stdio.prepare_command_environment", environment
    )

    def create(chunks=None, *, command_timeout=20, lease=60):
        provider = Provider(tmp_path, chunks)
        http = httpx.AsyncClient(transport=httpx.MockTransport(provider.handle))
        client = ApiClient(Configuration(host="https://daytona.test"))
        client.default_headers["Authorization"] = "Bearer synthetic-daytona"
        client.http_session = provider

        async def request(method, url, headers=None, body=None, **kwargs):
            response = await http.request(method, url, headers=headers, json=body)
            return RESTResponse(
                SimpleNamespace(
                    status=response.status_code,
                    reason=response.reason_phrase,
                    headers=response.headers,
                    read=response.aread,
                )
            )

        client.rest_client.request = request
        api = AsyncProcess("python", ProcessApi(client))
        epoch = SimpleNamespace(value=1)

        def check(admission):
            if epoch.value != admission:
                raise PermissionError("stale Daytona owner")

        control = SimpleNamespace(capture=lambda: epoch.value, recheck=check)
        adapter = SimpleNamespace(
            control=control,
            owner="owned",
            sandbox=SimpleNamespace(process=api),
            launcher_path="/root/koder-control/launch.py",
            native_expires_at=time.time() + lease,
            plan=SimpleNamespace(
                config=SimpleNamespace(
                    limits=SimpleNamespace(max_command_timeout_seconds=command_timeout)
                )
            ),
            verify_session=AsyncMock(),
            _verify_owner=AsyncMock(),
            _verify_network=lambda: None,
            terminate=provider.terminate,
        )
        adapter.command = lambda argv, **kw: DaytonaBackendControl.command(adapter, argv, **kw)
        process = DaytonaStdioProcess(
            adapter, object(), cwd=str(tmp_path), env={"PRIVATE_VALUE": "synthetic secret"}
        )
        resources.append((provider, http, client, process))
        return process, provider, epoch

    yield create
    for provider, http, client, process in resources:
        await provider.cleanup()
        if process._watchdog is not None:
            process._watchdog.cancel()
            await asyncio.gather(process._watchdog, return_exceptions=True)
        await http.aclose()
        await client.close()


async def drain(process, size=1024):
    outputs = {"stdout": bytearray(), "stderr": bytearray()}
    while result := await process.read(size):
        channel, data = result
        outputs[channel].extend(data)
    return outputs


@pytest.mark.asyncio
async def test_native_serializers_binary_markers_chunks_and_adapter_eof(build):
    raw = b"\xff\x00\x01\x01\x01\x02\x02\x02\xe4\xb8\xad\n"
    wire = b"\x01\x01\x01" + frame(raw) + b"E\n\x02\x02\x02" + frame(b"err\xff") + b"E\n"
    process, provider, epoch = build([wire[:1], wire[1:3], wire[3:17], wire[17:]])
    await process.start(["server"])
    assert "synthetic secret" not in provider.record["command"]
    await process.write(raw * 9000)
    assert (
        b"".join(base64.b64decode(value[2:-1], validate=True) for value in provider.inputs)
        == raw * 9000
    )
    assert all(len(value) <= daytona_stdio_guest.FRAME_BYTES for value in provider.inputs)
    process.close_stdin()
    process.close_stdin()
    assert await drain(process, 3) == {"stdout": raw, "stderr": b"err\xff"}
    assert await process.wait() == 23
    assert provider.inputs.count("E\n") == 1 and provider.ws_count == 1
    epoch.value += 1
    with pytest.raises(PermissionError, match="stale"):
        await process.write(b"forbidden")
    await process.aclose()
    assert provider.deleted and provider.closed
    with pytest.raises(Exception):
        SessionSendInputRequest(data=b"bytes rejected")


@pytest.mark.asyncio
async def test_real_supervisor_roundtrips_arbitrary_bytes_and_real_eof(build):
    process, provider, _ = build()
    code = "import os,sys; data=sys.stdin.buffer.read(); sys.stdout.buffer.write(data); sys.stderr.buffer.write(os.environ['PRIVATE_VALUE'].encode()+b'\\xff\\x02\\x02\\x02'); sys.exit(23)"
    await process.start([sys.executable, "-I", "-c", code])
    raw = bytes(range(256)) * 900
    receiver = asyncio.create_task(drain(process, 997))
    await process.write(raw)
    process.close_stdin()
    async with asyncio.timeout(5):
        output = await receiver
        assert await process.wait() == 23
    assert output == {"stdout": raw, "stderr": b"synthetic secret\xff\x02\x02\x02"}
    assert provider.child.returncode == 23 and provider.ws_count == 1
    assert provider.inputs[-1] == "E\n"  # Adapter EOF travelled through the text input API.
    await process.aclose()


@pytest.mark.asyncio
async def test_actual_mcp_initialize_list_call_and_eof(build, tmp_path):
    import mcp

    process, provider, _ = build()
    trace = tmp_path / "peer.jsonl"
    transport = WorkspaceMCPTransport.__new__(WorkspaceMCPTransport)
    transport.process, transport.owner = process, process.control
    transport.admission = process.admission
    transport.config = SimpleNamespace(execution=SimpleNamespace(required=True))
    transport.message_bytes, transport.stderr_bytes, transport.close_timeout = 1024 * 1024, 65536, 3
    transport.stderr, transport.exit_code = bytearray(), None
    transport._closed = transport._closing = False
    transport._close_task = None
    transport._start = lambda: process.start(
        [sys.executable, "-I", str(PEER), "--trace", str(trace)]
    )
    transport.owner.emergency_stop = AsyncMock(
        side_effect=AssertionError("unexpected emergency stop")
    )
    transport.owner.revoke_access = lambda why: pytest.fail(why)
    async with asyncio.timeout(8):
        async with mcp.Client(transport.streams(), mode="legacy") as client:
            result = await client.list_tools()
            assert result.tools[0].name == "startup_echo"
            result = await client.call_tool("startup_echo", {})
            assert result.content[0].text == "MCP_HANDSHAKE_OK"
    events = [json.loads(line) for line in trace.read_text().splitlines()]
    assert events[-1] == {"closed": True}
    assert transport.exit_code == 0 and provider.deleted and provider.ws_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "wire", [b"\x01\x01\x01D:%%%\n", b"\x01\x01\x01D:YWJj", b"\x01\x01\x01E\n"]
)
async def test_invalid_or_incomplete_output_is_not_eof_or_replayed(build, wire):
    process, provider, _ = build([wire])
    await process.start(["server"])
    await provider.queue.put(message(aiohttp.WSMsgType.CLOSE, 1000))
    with pytest.raises((ValueError, ConnectionError)):
        await drain(process)
    assert provider.ws_count == 1
    await process.aclose()
    assert provider.terminations == 1


@pytest.mark.asyncio
async def test_unexpected_disconnect_and_foreign_command_are_rejected(build):
    process, provider, _ = build([])
    await process.start(["server"])
    await provider.queue.put(message(aiohttp.WSMsgType.CLOSE, 1006))
    with pytest.raises(ConnectionError, match="EOF"):
        await process.read(1024)
    await process.aclose()
    process, provider, _ = build([])
    await process.start(["server"])
    provider.record["id"] = "foreign"
    with pytest.raises(ConnectionError, match="identity"):
        await process.write(b"wrong owner")
    assert provider.inputs == []
    await process.aclose()


@pytest.mark.asyncio
async def test_revoke_wakes_pending_io_and_unknown_start_cannot_replay(build):
    process, provider, _ = build([])
    provider.start_gate = asyncio.Event()
    starting = asyncio.create_task(process.start(["server"]))
    await provider.created.wait()
    process.revoke()
    with pytest.raises(asyncio.CancelledError):
        await starting
    with pytest.raises(ConnectionError, match="unconfirmed"):
        await process.wait()
    with pytest.raises(RuntimeError, match="restarted"):
        await process.start(["server"])
    await process.aclose()
    assert provider.terminations == 1 and provider.ws_count == 0
    process, provider, _ = build([])
    await process.start(["server"])
    reading = asyncio.create_task(process.read(1024))
    await asyncio.sleep(0)
    process.revoke()
    with pytest.raises(asyncio.CancelledError):
        await reading
    await process.aclose()


@pytest.mark.asyncio
async def test_workspace_lease_survives_command_timeout_then_terminates_native_resource(build):
    process, provider, _ = build([], command_timeout=0.02, lease=1)
    await process.start(["server"])
    payload = json.loads(shlex.split(provider.record["command"])[-1])
    assert 0.02 < payload["stdio_timeout"] <= 1
    await asyncio.sleep(0.05)
    await process.write(b"service remains live after the command timeout")
    assert provider.terminations == 0 and not process._watchdog.done()
    async with asyncio.timeout(2):
        await process._watchdog
    assert provider.terminations == 1
    with pytest.raises(TimeoutError):
        await process.wait()
    await process.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_ambiguous_input_is_never_replayed_and_failed_delete_stops_owner(build, cancel):
    process, provider, _ = build([])
    await process.start(["server"])
    send = process.api.send_session_command_input
    accepted = asyncio.Event()

    async def lost(*args, **kwargs):
        await send(*args, **kwargs)
        if args[2] == "E\n":
            return
        if cancel:
            accepted.set()
            await asyncio.Event().wait()
        raise ConnectionError("input acknowledgement lost")

    process.api.send_session_command_input = lost
    if cancel:
        writing = asyncio.create_task(process.write(b"business request"))
        await accepted.wait()
        writing.cancel()
        with pytest.raises(asyncio.CancelledError):
            await writing
        assert "unconfirmed" in str(process._error)
    else:
        with pytest.raises(ConnectionError, match="acknowledgement"):
            await process.write(b"business request")
    with pytest.raises(ConnectionError, match="revoked" if cancel else "acknowledgement"):
        await process.write(b"do not replay")
    assert len([value for value in provider.inputs if value.startswith("D:")]) == 1
    process.api.send_session_command_input = send
    if cancel:
        await process.aclose()
        assert provider.terminations == 1
        return
    process.close_stdin()
    assert await process.wait() == 23
    process.api.delete_session = AsyncMock(side_effect=ConnectionError("delete failed"))
    with pytest.raises(ConnectionError, match="delete failed"):
        await process.aclose()
    assert provider.terminations == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "input_bytes", [b"", b"D:%%%\n", b"D:" + b"A" * (daytona_stdio_guest.FRAME_BYTES + 1) + b"\n"]
)
async def test_real_guest_rejects_missing_eof_or_invalid_frames(input_bytes):
    child = await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        str(GUEST),
        "1",
        sys.executable,
        "-I",
        "-c",
        "import sys; sys.stdin.buffer.read()",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        async with asyncio.timeout(3):
            _, stderr = await child.communicate(input_bytes)
        assert child.returncode == 125 and not stderr.endswith(b"E\n")
    finally:
        if child.returncode is None:
            child.kill()
            await child.wait()


@pytest.mark.asyncio
async def test_daytona_stdio_carries_relayed_https(build, tmp_path):
    from tests.harness.sandbox.test_cloud_relay_integration import fetch_through, relayed_client

    process, _provider, _epoch = build()
    (tmp_path / "relay").mkdir()
    async with relayed_client(tmp_path / "relay", process) as route:
        code, stdout, stderr = await fetch_through(route)
        assert code == 0, stderr
        assert stdout.strip(), "the upstream answered through the Daytona stdio relay"
        assert route.failures == []

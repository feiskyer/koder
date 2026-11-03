"""Real Blaxel process models and HTTP clients with synthetic transport only."""

from __future__ import annotations

import asyncio
import base64
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

pytest.importorskip("blaxel.core.sandbox")

from blaxel.core.sandbox.client.client import Client  # noqa: E402
from blaxel.core.sandbox.default.process import SandboxProcess  # noqa: E402

from koder_agent.harness.sandbox.blaxel_control import _CONTROL_ENV  # noqa: E402
from koder_agent.harness.sandbox.blaxel_stdio import BlaxelStdioProcess  # noqa: E402


class Output(httpx.AsyncByteStream):
    def __init__(self, chunks, ended):
        self.chunks, self.ended = chunks, ended

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk
        await self.ended.wait()


class Provider:
    def __init__(self, chunks, *, status=200):
        self.chunks, self.status = chunks, status
        self.ended = asyncio.Event()
        self.requests, self.input = [], bytearray()
        self.create_gate = None
        self.created = asyncio.Event()
        self.output_attached = 0
        self.after_eof_reads = 0
        self.record = None

    async def handle(self, request):
        self.requests.append(request)
        if request.method == "POST" and request.url.path == "/process":
            values = json.loads(request.content)
            self.record = {
                "pid": "77",
                "name": values["name"],
                "command": values["command"],
                "workingDir": values["workingDir"],
                "startedAt": "Mon, 10 Nov 2026 12:00:00 GMT",
                "completedAt": "",
                "status": "running",
                "exitCode": 0,
                "logs": "",
                "stdout": "",
                "stderr": "",
                "stdin": True,
            }
            self.created.set()
            if self.create_gate is not None:
                await self.create_gate.wait()
            return httpx.Response(200, json=self.record)
        assert self.record is not None
        prefix = "/process/" + self.record["name"]
        if request.url.path == prefix + "/logs/stream":
            self.output_attached += 1
            assert request.headers["accept"] == "application/x-ndjson"
            if self.status != 200:
                return httpx.Response(self.status, json={"message": "structured history absent"})
            return httpx.Response(
                200,
                headers={"Content-Type": "application/x-ndjson"},
                stream=Output(self.chunks, self.ended),
            )
        if request.url.path == prefix + "/stdin":
            if request.method == "POST":
                assert request.headers["content-type"] == "application/octet-stream"
                self.input.extend(request.content)
            else:
                assert request.method == "DELETE"
                self.ended.set()
            return httpx.Response(200, json={"message": "accepted"})
        assert request.method == "GET" and request.url.path == prefix
        if self.ended.is_set():
            self.after_eof_reads += 1
            if self.after_eof_reads > 1:
                self.record.update(
                    status="failed", exitCode=23, completedAt="Mon, 10 Nov 2026 12:00:01 GMT"
                )
        return httpx.Response(200, json=self.record)


@pytest.fixture
def build(monkeypatch):
    clients = []

    async def blocked(*args, **kwargs):
        raise AssertionError("Blaxel stdio tests require fake HTTP")

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", blocked)

    async def environment(session, command, values, **kwargs):
        assert values == {"INPUT": "private synthetic value"}
        assert kwargs["setup_user"] == "root" and kwargs["user"].name == "koder-workload"
        return ". /workspace/private-env && " + command, None

    monkeypatch.setattr(
        "koder_agent.harness.sandbox.blaxel_stdio.prepare_command_environment", environment
    )

    def create(chunks, *, status=200):
        provider = Provider(chunks, status=status)
        transport = httpx.MockTransport(provider.handle)
        headers = {"X-Blaxel-Authorization": "Bearer synthetic", "X-Blaxel-Workspace": "test"}
        client = httpx.AsyncClient(
            base_url="https://blaxel.test", headers=headers, transport=transport
        )
        clients.append(client)
        api = SandboxProcess(SimpleNamespace(force_url="https://blaxel.test", headers=headers))
        api.get_client = lambda: client
        api.get_api_client = lambda: Client(
            base_url="https://blaxel.test",
            headers=headers,
            httpx_args={"transport": transport},
            raise_on_unexpected_status=False,
        )
        epoch = SimpleNamespace(value=1)

        def check(admission):
            if admission != epoch.value:
                raise PermissionError("old owner epoch")

        adapter = SimpleNamespace(
            control=SimpleNamespace(capture=lambda: epoch.value, recheck=check),
            sandbox=SimpleNamespace(process=api),
            launcher_path="/root/koder-control/launch.py",
            _applied_network={},
            _verify_native=AsyncMock(),
        )
        return (
            BlaxelStdioProcess(
                adapter, object(), cwd="/workspace", env={"INPUT": "private synthetic value"}
            ),
            provider,
            epoch,
        )

    return create, clients


def event(kind, data=None, **fields):
    return (
        json.dumps(
            {"type": kind, **({"data": data} if data is not None else {}), **fields}
        ).encode()
        + b"\n"
    )


@pytest.mark.asyncio
async def test_native_ndjson_preserves_bytes_partial_lines_and_eof_without_replay(build):
    create, clients = build
    wire = event("keepalive") + event(
        "stdout", base64.b64encode(b"\xe4\xb8").decode(), encoding="base64"
    )
    wire += event("stderr", base64.b64encode(b"\xff\x00\n").decode(), encoding="base64")
    wire += event("stdout", base64.b64encode(b"\xad\n").decode(), encoding="base64")
    wire += event("stdout", "repeat\n") + event("stdout", "repeat\n")
    process, provider, epoch = create([wire[:13], wire[13:]])
    try:
        await process.start(["python3", "server.py"])
        request = json.loads(provider.requests[0].content)
        assert request["env"] == _CONTROL_ENV
        assert request["stdin"] is True and request["timeout"] == 0 and request["keepAlive"] is True
        assert request["restartOnFailure"] is False and request["maxRestarts"] == 0
        assert "private synthetic value" not in repr(request)
        assert await asyncio.wait_for(process.read(1024), 1) == ("stdout", b"\xe4\xb8")
        assert not provider.ended.is_set()
        assert await process.read(1024) == ("stderr", b"\xff\x00\n")
        assert await process.read(1024) == ("stdout", b"\xad\n")
        assert await process.read(1024) == ("stdout", b"repeat\n")
        assert await process.read(1024) == ("stdout", b"repeat\n")
        await process.write(b"\xff\x00\n")
        assert provider.input == b"\xff\x00\n"
        process.close_stdin()
        assert await asyncio.wait_for(process.wait(), 1) == 23
        assert await process.read(1024) is None
        assert provider.output_attached == 1
        epoch.value += 1
        with pytest.raises(PermissionError, match="old owner"):
            await process.write(b"stale")
    finally:
        await process.aclose()
        await asyncio.gather(*(client.aclose() for client in clients))


@pytest.mark.asyncio
@pytest.mark.parametrize("legacy", [False, True])
async def test_history_gap_or_legacy_response_cannot_become_text_fallback(build, legacy):
    create, clients = build
    process, provider, _ = create(
        [event("truncated", "old output lost")], status=409 if legacy else 200
    )
    try:
        if legacy:
            with pytest.raises(ConnectionError, match="text fallback"):
                await process.start(["server"])
        else:
            await process.start(["server"])
            with pytest.raises(ConnectionError, match="continuity"):
                await process.read(1024)
        assert provider.output_attached == 1
    finally:
        process.close_stdin()
        await process.wait()
        await process.aclose()
        await asyncio.gather(*(client.aclose() for client in clients))


@pytest.mark.asyncio
async def test_revoked_dispatched_start_requires_owner_cleanup(build):
    create, clients = build
    process, provider, _ = create([])
    provider.create_gate = asyncio.Event()
    task = asyncio.create_task(process.start(["server"]))
    try:
        await provider.created.wait()
        process.revoke()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 1)
        with pytest.raises(ConnectionError, match="unconfirmed"):
            await process.wait()
        assert process.process is None and provider.output_attached == 0
    finally:
        await process.aclose()
        await asyncio.gather(*(client.aclose() for client in clients))

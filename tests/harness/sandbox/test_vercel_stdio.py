"""Real Vercel process types with a local streaming service substitute."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from vercel.sandbox._internal.async_runtime import Process
from vercel.sandbox._internal.state import ProcessState

from koder_agent.harness.sandbox.vercel_control import _CONTROL_ENV
from koder_agent.harness.sandbox.vercel_stdio import VercelStdioProcess


class Response:
    def __init__(self, chunks, closed):
        self.chunks, self.closed = chunks, closed
        self.aclose = AsyncMock()

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk
        await self.closed.wait()


class Service:
    def __init__(self, chunks):
        self.closed = asyncio.Event()
        self.response = Response(chunks, self.closed)
        self.inputs = bytearray()
        self.state = ProcessState("process", "python3", (), "/workspace", "session", None, 1)
        self.process_logs_response = AsyncMock(return_value=self.response)

    async def write_process_stdin(
        self, *, session_id, process_id, data=b"", offset=None, close=False
    ):
        assert (session_id, process_id) == ("session", "process")
        if data:
            assert offset == len(self.inputs)
            self.inputs.extend(data)
        if close:
            self.closed.set()
        return len(self.inputs)

    async def get_process(self, *, session_id, process_id, wait=False):
        assert wait and (session_id, process_id) == ("session", "process")
        await self.closed.wait()
        return replace(self.state, returncode=23)


def setup(monkeypatch, chunks):
    service = Service(chunks)
    native = Process(payload=service.state, service=service, stdin="attached")
    epoch = SimpleNamespace(value=1)

    def recheck(value):
        if value != epoch.value:
            raise PermissionError("owner epoch changed")

    control = SimpleNamespace(capture=lambda: epoch.value, recheck=recheck)
    create = AsyncMock(return_value=native)
    adapter = SimpleNamespace(
        control=control,
        sandbox=SimpleNamespace(_session=SimpleNamespace(create_process=create)),
        launcher_path="/root/koder-control/launch.py",
    )

    async def environment(session, command, values, **kwargs):
        assert values == {"INPUT": "private synthetic value"}
        assert kwargs["setup_user"] == "root" and kwargs["user"].name == "koder-workload"
        return ". /workspace/private-env && " + command, None

    monkeypatch.setattr(
        "koder_agent.harness.sandbox.vercel_stdio.prepare_command_environment", environment
    )
    process = VercelStdioProcess(
        adapter, object(), cwd="/workspace", env={"INPUT": "private synthetic value"}
    )
    return process, service, create, epoch


def record(channel, data):
    return json.dumps({"stream": channel, "data": data}, ensure_ascii=False).encode() + b"\n"


@pytest.mark.asyncio
async def test_small_live_unicode_records_keep_channels_newlines_duplicates_and_native_eof(
    monkeypatch,
):
    output = '{"jsonrpc":"2.0","result":"💡"}\n'
    prefix = output[: output.index("💡") + 1]
    suffix = output[len(prefix) :]
    encoded = record("stdout", prefix)
    split = encoded.index("💡".encode()) + 2
    process, service, create, epoch = setup(
        monkeypatch,
        [
            encoded[:split],
            encoded[split:]
            + record("stdout", suffix)
            + record("stderr", "diagnostic\n")
            + record("stdout", "repeat\n")
            + record("stdout", "repeat\n"),
        ],
    )
    await process.start(["python3", "server.py"])
    assert create.call_args.args[:1] == ("/usr/bin/python3",)
    assert create.call_args.args[1][:2] == ["-I", "/root/koder-control/launch.py"]
    assert create.call_args.kwargs["env"] == _CONTROL_ENV
    assert create.call_args.kwargs["sudo"] is True
    assert create.call_args.kwargs["kill_after"] is None
    assert "private synthetic value" not in repr(create.call_args)
    assert await asyncio.wait_for(process.read(1024), 1) == ("stdout", prefix.encode())
    assert not service.closed.is_set()  # Headers/body remain live after the small reply.
    assert await process.read(1024) == ("stdout", suffix.encode())
    assert await process.read(1024) == ("stderr", b"diagnostic\n")
    assert await process.read(1024) == ("stdout", b"repeat\n")
    assert await process.read(1024) == ("stdout", b"repeat\n")
    await process.write(b"request\n")
    assert service.inputs == b"request\n"
    process.close_stdin()
    assert await process.wait() == 23
    assert await process.read(1024) is None
    service.process_logs_response.assert_awaited_once_with(
        session_id="session", process_id="process"
    )
    epoch.value += 1
    with pytest.raises(PermissionError, match="epoch"):
        await process.write(b"stale\n")
    await process.aclose()
    service.response.aclose.assert_awaited_once()


@pytest.mark.asyncio
async def test_malformed_or_oversized_log_is_not_skipped_or_reconnected(monkeypatch):
    process, service, _, _ = setup(monkeypatch, [b'{"stream":"stdout","data":7}\n'])
    await process.start(["server"])
    with pytest.raises(ValueError, match="invalid log record"):
        await process.read(1024)
    await process.aclose()
    service.process_logs_response.assert_awaited_once()

    monkeypatch.setattr("koder_agent.harness.sandbox.vercel_stdio._MAX_LOG_LINE", 32)
    process, service, _, _ = setup(monkeypatch, [b"x" * 16, b"x" * 17])
    await process.start(["server"])
    with pytest.raises(ValueError, match="record exceeds"):
        await asyncio.wait_for(process.read(1024), 1)
    await process.aclose()
    service.process_logs_response.assert_awaited_once()

    process, service, _, _ = setup(monkeypatch, [b"{}\n" * 12])
    await process.start(["server"])
    with pytest.raises(ValueError, match="HTTP chunk exceeds"):
        await asyncio.wait_for(process.read(1024), 1)
    assert not process._chunk
    await process.aclose()
    service.process_logs_response.assert_awaited_once()


@pytest.mark.asyncio
async def test_revoked_pending_start_remains_unknown_and_cannot_replay(monkeypatch):
    process, _, create, _ = setup(monkeypatch, [])
    entered = asyncio.Event()

    async def pending(*args, **kwargs):
        entered.set()
        await asyncio.Event().wait()

    create.side_effect = pending
    task = asyncio.create_task(process.start(["server"]))
    await entered.wait()
    process.revoke()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 1)
    with pytest.raises(ConnectionError, match="unconfirmed"):
        await process.wait()
    with pytest.raises(RuntimeError, match="cannot be restarted"):
        await process.start(["server"])
    await process.aclose()


@pytest.mark.asyncio
async def test_log_header_opening_is_bounded_without_a_body_lifetime_limit(monkeypatch):
    process, service, _, _ = setup(monkeypatch, [])
    monkeypatch.setattr("koder_agent.harness.sandbox.vercel_stdio._OPEN_TIMEOUT", 0.01)

    async def pending(**kwargs):
        await asyncio.Event().wait()

    service.process_logs_response.side_effect = pending
    with pytest.raises(TimeoutError):
        await process.start(["server"])
    assert process.process is not None  # The caller still owns the launched process.
    process.close_stdin()
    assert await process.wait() == 23
    await process.aclose()

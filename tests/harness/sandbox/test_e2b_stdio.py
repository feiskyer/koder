"""Native envd protobuf streams with fake transport, without a remote E2B account."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from e2b.envd.process import process_pb as pb
from e2b.envd.versions import ENVD_ENVD_CLOSE
from packaging.version import Version
from protobuf import Oneof

from koder_agent.harness.sandbox.backend_control import BackendControlError
from koder_agent.harness.sandbox.e2b_control import _CONTROL_ENV
from koder_agent.harness.sandbox.e2b_stdio import E2BStdioProcess


def event(name, value):
    return pb.StartResponse(event=pb.ProcessEvent(event=Oneof(name, value)))


def process(monkeypatch, responses, *, version=ENVD_ENVD_CLOSE):
    scope = SimpleNamespace(epoch=1)

    def recheck(value):
        if value != scope.epoch:
            raise PermissionError("old owner epoch")

    control = SimpleNamespace(capture=lambda: scope.epoch, recheck=recheck)
    calls = []

    def start(request, **kwargs):
        calls.append((request, kwargs))

        async def stream():
            yield event("start", pb.ProcessEvent.StartEvent(pid=42))
            for value in responses:
                yield value

        return stream()

    commands = SimpleNamespace(
        _rpc=SimpleNamespace(start=start),
        _envd_version=version,
        send_stdin=AsyncMock(),
        close_stdin=AsyncMock(),
    )
    adapter = SimpleNamespace(
        control=control,
        sandbox=SimpleNamespace(commands=commands),
        launcher_path="/root/koder-control/launch.py",
    )

    async def environment(session, command, values, **kwargs):
        assert values == {"INPUT": "private synthetic value"}
        assert kwargs["setup_user"] == "root" and kwargs["user"].name == "koder-workload"
        return ". /workspace/private-env && " + command, None

    monkeypatch.setattr(
        "koder_agent.harness.sandbox.e2b_stdio.prepare_command_environment", environment
    )
    return (
        E2BStdioProcess(
            adapter, object(), cwd="/workspace", env={"INPUT": "private synthetic value"}
        ),
        scope,
        commands,
        calls,
    )


@pytest.mark.asyncio
async def test_raw_stdio_preserves_bytes_eof_and_exit_without_root_environment_injection(
    monkeypatch,
):
    frames = [
        event("data", pb.ProcessEvent.DataEvent(output=Oneof("stdout", b"\xe4\xb8"))),
        event("data", pb.ProcessEvent.DataEvent(output=Oneof("stderr", b"\xff\x00"))),
        event("data", pb.ProcessEvent.DataEvent(output=Oneof("stdout", b"\xad\n"))),
        event("end", pb.ProcessEvent.EndEvent(exit_code=23, exited=True)),
    ]
    stream, _, commands, calls = process(monkeypatch, frames)
    await stream.start(["python3", "server.py"])
    request, options = calls[0]
    assert request.process.envs == _CONTROL_ENV
    assert request.process.cmd == "/usr/bin/python3"
    assert request.process.args[:2] == ["-I", "/root/koder-control/launch.py"]
    assert "private synthetic value" not in repr(calls)
    assert request.stdin and options["timeout_ms"] is None
    assert await stream.read(100) == ("stdout", b"\xe4\xb8")
    assert await stream.read(100) == ("stderr", b"\xff\x00")
    assert await stream.read(100) == ("stdout", b"\xad\n")
    await stream.write(b"request\n")
    commands.send_stdin.assert_awaited_once_with(42, b"request\n", request_timeout=10)
    stream.close_stdin()
    await asyncio.sleep(0)
    commands.close_stdin.assert_awaited_once_with(42, request_timeout=5)
    assert await asyncio.wait_for(stream.wait(), 1) == 23
    assert await stream.read(100) is None
    await stream.aclose()


@pytest.mark.asyncio
async def test_old_epoch_and_unconfirmed_stream_end_cannot_be_reused(monkeypatch):
    stream, scope, _, calls = process(monkeypatch, [])
    scope.epoch += 1
    with pytest.raises(PermissionError, match="old owner"):
        await stream.start(["server"])
    assert not calls
    scope.epoch -= 1
    await stream.start(["server"])
    with pytest.raises(ConnectionError, match="without an exit receipt"):
        await stream.read(100)
    with pytest.raises(ConnectionError, match="unconfirmed"):
        await stream.wait()
    await stream.aclose()


def test_native_stdin_eof_capability_is_required(monkeypatch):
    with pytest.raises(BackendControlError, match="stdin EOF"):
        process(monkeypatch, [], version=Version("0.0.1"))


@pytest.mark.asyncio
async def test_revocation_cancels_pending_start_and_preserves_unknown_outcome(monkeypatch):
    stream, _, commands, _ = process(monkeypatch, [])
    opened = asyncio.Event()

    async def pending(*args, **kwargs):
        opened.set()
        await asyncio.Event().wait()
        yield event("start", pb.ProcessEvent.StartEvent(pid=42))

    commands._rpc.start = pending
    task = asyncio.create_task(stream.start(["server"]))
    await opened.wait()
    stream.revoke()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 1)
    with pytest.raises(ConnectionError, match="unconfirmed"):
        await stream.wait()
    await stream.aclose()

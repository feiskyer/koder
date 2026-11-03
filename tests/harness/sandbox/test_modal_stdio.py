"""Modal pipe contracts with native-shaped streams, without an account."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from koder_agent.harness.sandbox.modal_control import _CONTROL_ENV
from koder_agent.harness.sandbox.modal_stdio import ModalStdioProcess


class Output:
    def __init__(self, value, finished):
        self.value, self.finished = value, finished
        self.aclose = SimpleNamespace(aio=AsyncMock())

    async def __aiter__(self):
        yield self.value
        await self.finished.wait()


def setup(monkeypatch, execute):
    control = SimpleNamespace(capture=lambda: "owned", recheck=lambda admission: None)
    adapter = SimpleNamespace(
        control=control,
        sandbox=SimpleNamespace(exec=SimpleNamespace(aio=execute)),
        launcher_path="/root/koder-control/launch.py",
    )

    async def environment(session, command, values, **kwargs):
        assert values == {"INPUT": "private synthetic value"}
        assert kwargs["setup_user"] == "root" and kwargs["user"].name == "koder-workload"
        return ". /workspace/private-env && " + command, None

    monkeypatch.setattr(
        "koder_agent.harness.sandbox.modal_stdio.prepare_command_environment", environment
    )
    return ModalStdioProcess(
        adapter, object(), cwd="/workspace", env={"INPUT": "private synthetic value"}
    )


@pytest.mark.asyncio
async def test_live_binary_streams_eof_and_exit_keep_workload_env_out_of_root_launch(monkeypatch):
    finished = asyncio.Event()
    inputs = []

    async def wait():
        await finished.wait()
        return 0

    native = SimpleNamespace(
        stdout=Output(b"small\n", finished),
        stderr=Output(b"\xff\x00", finished),
        stdin=SimpleNamespace(
            write=inputs.append, write_eof=finished.set, drain=SimpleNamespace(aio=AsyncMock())
        ),
        wait=SimpleNamespace(aio=wait),
    )
    execute = AsyncMock(return_value=native)
    process = setup(monkeypatch, execute)
    await process.start(["python3", "server.py"])
    sent = execute.call_args
    assert sent.kwargs == {
        "env": _CONTROL_ENV,
        "workdir": "/workspace",
        "timeout": None,
        "text": False,
    }
    assert sent.args[:3] == ("/usr/bin/python3", "-I", "/root/koder-control/launch.py")
    assert "private synthetic value" not in repr(sent)
    outputs = dict(
        [await asyncio.wait_for(process.read(100), 1), await asyncio.wait_for(process.read(100), 1)]
    )
    assert outputs == {"stdout": b"small\n", "stderr": b"\xff\x00"}
    assert not finished.is_set()
    await process.write(b"rpc\n")
    assert inputs == [b"rpc\n"]
    process.close_stdin()
    assert await process.wait() == 0
    assert await process.read(100) is None
    await process.aclose()


@pytest.mark.asyncio
async def test_revoke_cancels_start_and_keeps_unknown_launch_for_owner_cleanup(monkeypatch):
    entered = asyncio.Event()

    async def execute(*args, **kwargs):
        entered.set()
        await asyncio.Event().wait()

    process = setup(monkeypatch, execute)
    task = asyncio.create_task(process.start(["server"]))
    await entered.wait()
    process.revoke()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 1)
    with pytest.raises(ConnectionError, match="unconfirmed"):
        await process.wait()
    await process.aclose()

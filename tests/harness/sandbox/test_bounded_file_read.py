"""Bounded file reads keep backend path checks and the requested OS identity."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from agents.extensions.sandbox.e2b.sandbox import E2BSandboxSession, E2BSandboxSessionState
from agents.sandbox import Manifest
from agents.sandbox.errors import WorkspaceArchiveReadError, WorkspaceReadNotFoundError
from agents.sandbox.session import SandboxSession
from agents.sandbox.snapshot import resolve_snapshot
from agents.sandbox.types import User

from koder_agent.harness.sandbox.backend_control import BackendControlError
from koder_agent.harness.sandbox.config import SandboxConfigV1
from koder_agent.harness.sandbox.control import ExecutionPlan, StopResult
from koder_agent.harness.sandbox.docker_control import DockerBackendControl
from koder_agent.harness.sandbox.e2b_control import (
    WORKLOAD_USER,
    E2BBackendControl,
    _ControlTransport,
)


def adapter_for(backend):
    cls = DockerBackendControl if backend == "docker" else E2BBackendControl
    adapter = cls(ExecutionPlan(backend, "fixture", SandboxConfigV1(), "HostToolsOnly"))
    adapter.verify_session = AsyncMock()
    return adapter


@pytest.mark.asyncio
@pytest.mark.parametrize("backend", ["docker", "e2b"])
@pytest.mark.parametrize(
    "maximum,timeout",
    [(0, 1), (-1, 1), (True, 1), (1, 0), (1, -1), (1, float("nan")), (1, float("inf"))],
)
async def test_invalid_read_limits_do_not_start_compute(backend, maximum, timeout):
    adapter = adapter_for(backend)
    workspace = SimpleNamespace(start=AsyncMock())
    with pytest.raises(ValueError):
        await adapter.read_bounded(
            workspace, Path("repo/a"), user=None, max_bytes=maximum, timeout=timeout
        )
    workspace.start.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("code", [1, 44, 45])
async def test_docker_read_failure_never_retries_with_default_user(code):
    adapter = adapter_for("docker")
    session = SimpleNamespace(
        _inner=SimpleNamespace(
            _validate_path_access=AsyncMock(return_value=Path("/workspace/repo/private"))
        ),
        exec=AsyncMock(
            return_value=SimpleNamespace(exit_code=code, stdout=b"", stderr=b"private diagnostic")
        ),
        read=AsyncMock(side_effect=AssertionError("full read forbidden")),
    )
    workspace = SimpleNamespace(start=AsyncMock(return_value=session), emergency_stop=AsyncMock())
    user = User(name="reader")
    error = WorkspaceReadNotFoundError if code == 44 else WorkspaceArchiveReadError
    with pytest.raises(error) as caught:
        await adapter.read_bounded(
            workspace, Path("repo/private"), user=user, max_bytes=9, timeout=2
        )
    assert "private diagnostic" not in str(caught.value)
    session.exec.assert_awaited_once()
    assert session.exec.call_args.kwargs["user"] == user
    workspace.emergency_stop.assert_not_awaited()


@pytest.mark.asyncio
async def test_docker_path_scope_is_checked_before_open():
    adapter = adapter_for("docker")
    session = SimpleNamespace(
        _inner=SimpleNamespace(
            _validate_path_access=AsyncMock(side_effect=PermissionError("outside workspace"))
        ),
        exec=AsyncMock(),
    )
    with pytest.raises(PermissionError, match="outside workspace"):
        await adapter.read_bounded(
            SimpleNamespace(start=AsyncMock(return_value=session)),
            Path("repo/link"),
            user=User(name="reader"),
            max_bytes=9,
            timeout=2,
        )
    session.exec.assert_not_awaited()


@pytest.mark.asyncio
async def test_docker_returns_binary_prefix_and_rejects_a_broken_helper_limit():
    adapter = adapter_for("docker")
    execute = AsyncMock(return_value=SimpleNamespace(exit_code=0, stdout=b"\0\xffa", stderr=b""))
    session = SimpleNamespace(
        _inner=SimpleNamespace(
            _validate_path_access=AsyncMock(return_value=Path("/workspace/repo/a"))
        ),
        exec=execute,
    )
    workspace = SimpleNamespace(start=AsyncMock(return_value=session))
    user = User(name="reader")
    assert (
        await adapter.read_bounded(workspace, Path("repo/a"), user=user, max_bytes=3, timeout=2)
        == b"\0\xffa"
    )
    assert execute.call_args.kwargs["user"] is user
    execute.return_value.stdout = b"oversized-helper-output"
    with pytest.raises(WorkspaceArchiveReadError, match="failed to read"):
        await adapter.read_bounded(workspace, Path("repo/a"), user=user, max_bytes=3, timeout=2)


@pytest.mark.asyncio
async def test_docker_read_timeout_stops_its_bound_owner():
    adapter = adapter_for("docker")
    exited = asyncio.Event()

    async def execute(*args, **kwargs):
        try:
            await asyncio.Event().wait()
        finally:
            exited.set()

    adapter.control = SimpleNamespace(
        emergency_stop=AsyncMock(return_value=StopResult("confirmed-deleted", "test"))
    )
    session = SimpleNamespace(
        _inner=SimpleNamespace(
            _validate_path_access=AsyncMock(return_value=Path("/workspace/repo/a"))
        ),
        exec=execute,
    )
    with pytest.raises(WorkspaceArchiveReadError):
        await adapter.read_bounded(
            SimpleNamespace(start=AsyncMock(return_value=session)),
            Path("repo/a"),
            user=User(name="reader"),
            max_bytes=3,
            timeout=0.01,
        )
    assert exited.is_set()
    adapter.control.emergency_stop.assert_awaited_once_with("bounded_read_unconfirmed")


@pytest.mark.asyncio
async def test_docker_cancel_joins_the_owned_read_before_returning():
    adapter = adapter_for("docker")
    entered, released = asyncio.Event(), asyncio.Event()

    async def read(*args, **kwargs):
        entered.set()
        await released.wait()
        return SimpleNamespace(exit_code=0, stdout=b"\0\xff", stderr=b"")

    session = SimpleNamespace(
        _inner=SimpleNamespace(
            _validate_path_access=AsyncMock(return_value=Path("/workspace/repo/a"))
        ),
        exec=read,
    )
    task = asyncio.create_task(
        adapter.read_bounded(
            SimpleNamespace(start=AsyncMock(return_value=session)),
            Path("repo/a"),
            user=User(name="reader"),
            max_bytes=2,
            timeout=2,
        )
    )
    await asyncio.wait_for(entered.wait(), 2)
    task.cancel()
    await asyncio.sleep(0)
    assert not task.done()
    released.set()
    with pytest.raises(asyncio.CancelledError):
        await task


class Chunks:
    def __init__(self, *, release=None, failed=False):
        self.closed = False
        self.entered = asyncio.Event()
        self.release = release
        self.failed = failed

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        self.closed = True

    async def __aiter__(self):
        self.entered.set()
        if self.release is not None:
            await self.release.wait()
        if self.failed:
            raise OSError("payload diagnostic must stay private")
        yield b"\0\xff"
        yield b"abcd"


def e2b_workspace(chunks):
    native = SimpleNamespace(
        files=SimpleNamespace(read=AsyncMock(return_value=chunks)), commands=object(), pty=object()
    )
    transport = _ControlTransport(native)
    state = E2BSandboxSessionState(
        sandbox_id="fixture", manifest=Manifest(), snapshot=resolve_snapshot(None, "fixture")
    )
    inner = E2BSandboxSession.from_state(state, sandbox=transport)
    inner._validate_path_access = AsyncMock(return_value=Path("/workspace/repo/a"))
    session = SandboxSession(inner)
    return SimpleNamespace(start=AsyncMock(return_value=session)), transport, native, inner


@pytest.mark.asyncio
@pytest.mark.parametrize("user", [None, WORKLOAD_USER, User(name=WORKLOAD_USER)])
async def test_e2b_public_sdk_stream_uses_workload_uid_and_restores_context(user):
    chunks = Chunks()
    workspace, transport, native, inner = e2b_workspace(chunks)
    before = transport.file_user.set("root")
    try:
        result = await adapter_for("e2b").read_bounded(
            workspace, Path("repo/a"), user=user, max_bytes=3, timeout=2
        )
        assert result == b"\0\xffa"
        assert chunks.closed
        assert native.files.read.call_args.kwargs["format"] == "stream"
        assert native.files.read.call_args.kwargs["user"] == WORKLOAD_USER
        assert transport.file_user.get() == "root"
        inner._validate_path_access.assert_awaited_once_with(Path("repo/a"))
    finally:
        transport.file_user.reset(before)


@pytest.mark.asyncio
@pytest.mark.parametrize("user", ["root", "0", "another", User(name="another")])
async def test_e2b_rejects_unapproved_read_user_without_opening_file(user):
    workspace, _transport, native, _inner = e2b_workspace(Chunks())
    with pytest.raises(BackendControlError, match="user"):
        await adapter_for("e2b").read_bounded(
            workspace, Path("repo/a"), user=user, max_bytes=3, timeout=2
        )
    native.files.read.assert_not_awaited()


@pytest.mark.asyncio
async def test_e2b_failure_closes_stream_and_resets_user():
    chunks = Chunks(failed=True)
    workspace, transport, _native, _inner = e2b_workspace(chunks)
    with pytest.raises(WorkspaceArchiveReadError) as caught:
        await adapter_for("e2b").read_bounded(
            workspace, Path("repo/a"), user=User(name=WORKLOAD_USER), max_bytes=3, timeout=2
        )
    assert "payload diagnostic" not in str(caught.value)
    assert chunks.closed and transport.file_user.get() is None


@pytest.mark.asyncio
async def test_e2b_cancel_drains_stream_under_its_deadline():
    released = asyncio.Event()
    chunks = Chunks(release=released)
    workspace, transport, _native, _inner = e2b_workspace(chunks)
    task = asyncio.create_task(
        adapter_for("e2b").read_bounded(
            workspace, Path("repo/a"), user=User(name=WORKLOAD_USER), max_bytes=3, timeout=2
        )
    )
    await asyncio.wait_for(chunks.entered.wait(), 2)
    task.cancel()
    released.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert chunks.closed and transport.file_user.get() is None


@pytest.mark.asyncio
async def test_e2b_read_deadline_closes_native_stream():
    chunks = Chunks(release=asyncio.Event())
    workspace, transport, _native, _inner = e2b_workspace(chunks)
    with pytest.raises(WorkspaceArchiveReadError):
        await adapter_for("e2b").read_bounded(
            workspace, Path("repo/a"), user=User(name=WORKLOAD_USER), max_bytes=3, timeout=0.01
        )
    assert chunks.closed and transport.file_user.get() is None

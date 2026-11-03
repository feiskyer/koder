"""Real owned pipes/reaping with a synthetic native-domain boundary."""

import asyncio
import ctypes
import os
import sys
import threading

import pytest

from koder_agent.harness.sandbox import macos_process as mp


class NativeBoundary:
    def __init__(self):
        self.admission = False
        self.revision = 0
        self.pause_spawn = self.pause_close = self.pause_open = False
        self.entered = threading.Event()
        self.release = threading.Event()
        self.closed = 0

    def koder_macos_domain_create(self, handle, *error):
        ctypes.cast(handle, ctypes.POINTER(ctypes.c_void_p)).contents.value = 1
        return 0

    def koder_macos_domain_admission(self, handle, accepting, revision, *error):
        value = ctypes.cast(revision, ctypes.POINTER(ctypes.c_uint64)).contents
        if accepting and self.pause_open:
            self.entered.set()
            assert self.release.wait(5)
        if not accepting:
            self.revision += 1
        elif value.value != self.revision:
            value.value = self.revision
            return 16
        value.value = self.revision
        self.admission = bool(accepting)
        return 0

    def koder_macos_domain_spawn(self, handle, options, output, *error):
        assert self.admission
        options = ctypes.cast(options, ctypes.POINTER(mp._SpawnOptions)).contents
        assert options.gate_revision == self.revision
        result = ctypes.cast(output, ctypes.POINTER(mp._SpawnResult)).contents

        def strings(pointer):
            values = []
            index = 0
            while pointer[index] is not None:
                values.append(os.fsdecode(pointer[index]))
                index += 1
            return values

        argv = strings(options.argv)
        assert argv[:2] == [sys.executable, "--koder-session"]
        command = argv[2:]
        descriptors = [options.stdin_fd, options.stdout_fd, options.stderr_fd]
        actions = [(os.POSIX_SPAWN_DUP2, fd, index) for index, fd in enumerate(descriptors)]
        actions.extend((os.POSIX_SPAWN_CLOSE, fd) for fd in descriptors)
        pid = os.posix_spawn(
            command[0],
            command,
            dict(value.split("=", 1) for value in strings(options.envp)),
            file_actions=actions,
        )
        result.command_id, result.pid, result.owned, result.resumed = 1, pid, 1, 1
        if self.pause_spawn:
            self.entered.set()
            assert self.release.wait(5)
        return 0

    def koder_macos_domain_stop(self, handle, command, timeout, *error):
        assert not self.admission
        self.revision += 1
        return 0  # Test children exit independently; this boundary sends no signals.

    def koder_macos_domain_close(self, handle, *error):
        assert not self.admission
        if self.pause_close:
            self.entered.set()
            assert self.release.wait(5)
        self.closed += 1
        return 0


@pytest.fixture
def native(monkeypatch):
    boundary = NativeBoundary()
    monkeypatch.setattr(mp, "_library", lambda: boundary)
    return boundary


@pytest.mark.asyncio
async def test_real_binary_pipes_eof_and_reaping(native, tmp_path):
    domain = await mp.MacOSProcessDomain.create("synthetic-pipes")
    await domain.set_admission(True)
    process = await domain.spawn(
        [
            sys.executable,
            "-I",
            "-c",
            "import sys;data=sys.stdin.buffer.read();sys.stdout.buffer.write(data);sys.stderr.buffer.write(b'err\\xff')",
        ],
        cwd=tmp_path,
        env={},
    )
    assert await process.communicate(b"binary\x00\xff\n") == (b"binary\x00\xff\n", b"err\xff")
    assert await process.wait() == 0
    await domain.aclose()
    assert domain.lookup(domain.owner) is None and native.closed == 1


@pytest.mark.asyncio
async def test_cancelled_spawn_retains_then_reaps_the_late_owned_child(native, tmp_path):
    domain = await mp.MacOSProcessDomain.create("synthetic-cancel-spawn")
    await domain.set_admission(True)
    native.pause_spawn = True
    task = asyncio.create_task(
        domain.spawn([sys.executable, "-I", "-c", "pass"], cwd=tmp_path, env={})
    )
    assert await asyncio.to_thread(native.entered.wait, 3)
    task.cancel()
    await asyncio.sleep(0)
    assert not native.admission  # Cancellation closed the gate before spawn settled.
    native.release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    (process,) = domain._processes.values()
    assert await process.wait() == 0
    await domain.aclose()
    assert domain.lookup(domain.owner) is None


@pytest.mark.asyncio
async def test_cancelled_close_publishes_native_deletion_before_return(native):
    domain = await mp.MacOSProcessDomain.create("synthetic-cancel-close")
    native.pause_close = True
    task = asyncio.create_task(domain.aclose())
    assert await asyncio.to_thread(native.entered.wait, 3)
    task.cancel()
    native.release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert domain.lookup(domain.owner) is None
    assert not domain._handle.value and native.closed == 1
    await domain.aclose()
    assert native.closed == 1


@pytest.mark.asyncio
async def test_delayed_admission_cannot_reopen_a_revoked_domain(native):
    domain = await mp.MacOSProcessDomain.create("synthetic-stale-open")
    native.pause_open = True
    opening = asyncio.create_task(domain.set_admission(True))
    assert await asyncio.to_thread(native.entered.wait, 3)
    await domain.set_admission(False)
    native.release.set()
    with pytest.raises(mp.BackendControlError):
        await opening
    assert not native.admission
    native.pause_open = False
    await domain.set_admission(True)
    assert native.admission
    await domain.aclose()

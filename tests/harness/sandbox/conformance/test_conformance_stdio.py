"""stdio profile: C-STDIO-01..04 for WorkspaceStdioControl processes."""

from __future__ import annotations

import asyncio
import os
import time

import pytest

pytestmark = pytest.mark.asyncio


async def read_until(process, channel, expected: bytes, *, deadline: float = 15):
    seen = bytearray()
    async with asyncio.timeout(deadline):
        while expected not in seen:
            item = await process.read(65536)
            assert item is not None, f"EOF before {expected!r}; saw {bytes(seen)!r}"
            if item[0] == channel:
                seen += item[1]
    return bytes(seen)


async def drain(process, *, deadline: float = 30, max_bytes: int = 65536):
    streams = {"stdout": bytearray(), "stderr": bytearray()}
    async with asyncio.timeout(deadline):
        while (item := await process.read(max_bytes)) is not None:
            streams[item[0]] += item[1]
    return bytes(streams["stdout"]), bytes(streams["stderr"])


@pytest.mark.sandbox_contract("C-STDIO-01")
async def test_output_is_readable_before_any_input(sandbox_target):
    async with sandbox_target() as target:
        process = await target.stdio(["sh", "-c", 'echo ready; read line; echo "got:$line"'])
        assert await read_until(process, "stdout", b"ready\n") == b"ready\n"
        await process.write(b"hello\n")
        assert b"got:hello\n" in await read_until(process, "stdout", b"got:hello\n")
        assert await asyncio.wait_for(process.wait(), 15) == 0


@pytest.mark.sandbox_contract("C-STDIO-02")
async def test_large_binary_input_arrives_intact(sandbox_target):
    async with sandbox_target() as target:
        payload = os.urandom(96 * 1024 + 13)
        process = await target.stdio(["cat"])

        async def feed():
            for index in range(0, len(payload), 7 * 1024 + 3):
                await process.write(payload[index : index + 7 * 1024 + 3])
            process.close_stdin()

        writer = asyncio.create_task(feed())
        stdout, stderr = await drain(process, max_bytes=4096)
        await writer
        assert len(stdout) == len(payload) and stdout == payload, "binary stream changed"
        assert stderr == b""
        assert await asyncio.wait_for(process.wait(), 15) == 0


@pytest.mark.sandbox_contract("C-STDIO-03")
async def test_closing_stdin_keeps_later_output(sandbox_target):
    async with sandbox_target() as target:
        process = await target.stdio(["sh", "-c", "cat; echo after-eof; echo done >&2"])
        await process.write(b"before-eof\n")
        process.close_stdin()
        stdout, stderr = await drain(process)
        assert stdout == b"before-eof\nafter-eof\n"
        assert stderr == b"done\n"
        assert await asyncio.wait_for(process.wait(), 15) == 0


@pytest.mark.sandbox_contract("C-STDIO-04")
async def test_revocation_wakes_blocked_reads_and_reclaims_the_process(sandbox_target):
    async with sandbox_target() as target:
        process = await target.stdio(["sh", "-c", "echo started; exec sleep 120"])
        await read_until(process, "stdout", b"started\n")
        blocked = asyncio.create_task(process.read(65536))
        await asyncio.sleep(0.2)
        assert not blocked.done(), "read returned before revocation"
        started = time.monotonic()
        target.revoke()
        try:
            await asyncio.wait_for(blocked, 0.5)
        except (PermissionError, OSError, RuntimeError):
            pass
        assert time.monotonic() - started <= 0.5, "revocation did not wake the read in 500 ms"
        status = await asyncio.wait_for(process.wait(), 15)
        assert status != 0, "a revoked process reported a successful exit"

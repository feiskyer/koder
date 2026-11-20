"""Host side of one supervised guest command (see ``guest.SUPERVISOR``)."""

from __future__ import annotations

import asyncio
import base64
import json
from contextlib import suppress

from .guest import FS_HELPER, SUPERVISOR


class GuestStartError(RuntimeError):
    """The command never started (for example, a missing cwd)."""


class GuestCommand:
    """Separate binary streams, input EOF, signals and the exact exit status."""

    def __init__(self, process):
        self.process = process
        self.events: asyncio.Queue = asyncio.Queue()
        self.pid: int | None = None
        self.status: dict | None = None
        self._started = asyncio.get_running_loop().create_future()
        self._reader: asyncio.Task | None = None
        self._lock = asyncio.Lock()
        self.closed = False

    @classmethod
    async def launch(cls, backend, workspace, root, spec, *, env=None) -> GuestCommand:
        process = await backend.prepare_stdio(workspace, cwd=root, env=dict(env or {}))
        command = cls(process)
        try:
            await process.start(["python3", "-I", "-c", SUPERVISOR])
            await process.write(json.dumps(spec).encode() + b"\n")
            command._reader = asyncio.create_task(command._read(), name="external-command")
            await command._started
        except BaseException:
            await command.aclose()
            raise
        return command

    async def _read(self) -> None:
        buffer = bytearray()
        try:
            while (item := await self.process.read(1 << 20)) is not None:
                channel, data = item
                if channel != "stdout":
                    continue
                buffer += data
                while (end := buffer.find(b"\n")) >= 0:
                    line = bytes(buffer[:end])
                    del buffer[: end + 1]
                    self._frame(line)
        except (OSError, ConnectionError, ValueError):
            pass
        finally:
            if not self._started.done():
                self._started.set_exception(GuestStartError("guest supervisor ended early"))
            if self.status is None:
                # The supervisor vanished: report a kill rather than inventing success.
                self.status = {"exitCode": None, "signal": 9, "lost": True}
                self.events.put_nowait(("exit", self.status))

    def _frame(self, line: bytes) -> None:
        kind, payload = line[:1], line[1:]
        if kind == b"S" and not self._started.done():
            self.pid = int(payload)
            self._started.set_result(None)
        elif kind == b"F" and not self._started.done():
            self._started.set_exception(GuestStartError(payload.decode("ascii", "replace")))
        elif kind in {b"O", b"E"}:
            stream = "stdout" if kind == b"O" else "stderr"
            self.events.put_nowait((stream, base64.b64decode(payload)))
        elif kind == b"C":
            self.events.put_nowait(("stdin_closed", None))
        elif kind == b"X" and self.status is None:
            self.status = json.loads(payload)
            self.events.put_nowait(("exit", self.status))

    async def _send(self, frame: bytes) -> None:
        async with self._lock:
            await self.process.write(frame + b"\n")

    async def write(self, data: bytes) -> None:
        await self._send(b"D" + base64.b64encode(data))

    async def close_stdin(self) -> None:
        await self._send(b"E")

    async def signal(self, number: int) -> None:
        with suppress(Exception):
            await self._send(b"K%d" % number)

    async def aclose(self) -> None:
        """Losing the control channel makes the supervisor kill the process group."""
        if self.closed:
            return
        self.closed = True
        with suppress(Exception):
            self.process.close_stdin()
        if self._reader is not None:
            with suppress(asyncio.TimeoutError, Exception):
                await asyncio.wait_for(asyncio.shield(self._reader), 5)
            self._reader.cancel()
        with suppress(Exception):
            await self.process.aclose()


async def run_fs(backend, workspace, root, request: dict, *, timeout: float = 60) -> dict:
    """Run one filesystem operation in the guest and return its JSON reply."""
    process = await backend.prepare_stdio(workspace, cwd=root, env={})
    output = bytearray()
    try:
        await process.start(["python3", "-I", "-c", FS_HELPER])
        await process.write(json.dumps(request).encode())
        process.close_stdin()
        async with asyncio.timeout(timeout):
            while (item := await process.read(1 << 20)) is not None:
                if item[0] == "stdout":
                    output += item[1]
                    if len(output) > 64 * 1024 * 1024:
                        raise RuntimeError("filesystem reply is too large")
            await process.wait()
    finally:
        with suppress(Exception):
            await process.aclose()
    return json.loads(output)

"""Vercel native UTF-8 MCP streams, without log replay or per-channel queues.

The provider exposes process output as Unicode log records. This preserves valid
MCP text, but cannot recover arbitrary binary output already decoded upstream.
"""

from __future__ import annotations

import asyncio
import json
import shlex
import subprocess
import uuid

from agents.sandbox.types import User

from koder_agent.utils.async_tasks import await_owned_task

from .command_environment import cleanup_environment_file, prepare_command_environment

_OPEN_TIMEOUT = 10
# JSON can expand a one-MiB text chunk to six MiB through Unicode escaping.
_MAX_LOG_LINE = 8 * 1024 * 1024
_MAX_LOG_DATA = 1024 * 1024


class VercelStdioProcess:
    def __init__(self, adapter, session, *, cwd, env):
        from .vercel_control import WORKLOAD_USER

        self.adapter, self.session, self.cwd, self.env = adapter, session, cwd, env
        self.control = adapter.control
        self.admission = self.control.capture()
        self.user = User(name=WORKLOAD_USER)
        self.process = self.environment_file = self.response = self._reader = None
        self._started = self._dispatched = self._revoked = False
        self._ended = False
        self._buffer = bytearray()
        self._chunk = memoryview(b"")
        self._pending = None
        self._requests = set()
        self._stdin_close = None

    def _check(self):
        if self._revoked or self.adapter.control is not self.control:
            raise ConnectionError("Vercel stdio owner was revoked")
        self.control.recheck(self.admission)

    async def start(self, argv):
        from .vercel_control import _CONTROL_ENV

        if self._started:
            raise RuntimeError("Vercel stdio process cannot be restarted")
        self._check()
        self._started = True
        task = asyncio.current_task()
        self._requests.add(task)
        try:
            command, self.environment_file = await prepare_command_environment(
                self.session,
                "exec " + shlex.join(argv),
                self.env,
                user=self.user,
                setup_user="root",
                directory=".koder-stdio-" + uuid.uuid4().hex,
            )
            self._check()
            self._dispatched = True
            async with asyncio.timeout(_OPEN_TIMEOUT):
                self.process = await self.adapter.sandbox._session.create_process(
                    "/usr/bin/python3",
                    ["-I", self.adapter.launcher_path, "/bin/sh", "-c", command],
                    cwd=self.cwd,
                    env=dict(_CONTROL_ENV),
                    sudo=True,
                    kill_after=None,
                    stdin=subprocess.PIPE,
                )
            self._check()
            if self.process.stdin is None:
                raise ConnectionError("Vercel stdio did not provide native stdin")
            async with asyncio.timeout(_OPEN_TIMEOUT):
                self.response = await self.process._service.process_logs_response(
                    session_id=self.process.session_id, process_id=self.process.id
                )
            self._check()
            self._reader = self.response.__aiter__()
        finally:
            self._requests.discard(task)

    async def _line(self):
        while True:
            if not self._chunk:
                try:
                    chunk = await anext(self._reader)
                except StopAsyncIteration:
                    self._ended = True
                    if self._buffer:
                        raise ConnectionError("Vercel log stream ended inside a record") from None
                    return None
                self._check()
                if len(chunk) > _MAX_LOG_LINE:
                    raise ValueError("Vercel stdio HTTP chunk exceeds its limit")
                self._chunk = memoryview(chunk)
            # Retain at most one bounded record, even if HTTP combines records.
            remaining = _MAX_LOG_LINE + 1 - len(self._buffer)
            fragment = self._chunk[:remaining].tobytes()
            newline = fragment.find(b"\n")
            length = len(fragment) if newline < 0 else newline + 1
            self._buffer.extend(fragment[:length])
            self._chunk = self._chunk[length:]
            if len(self._buffer) > _MAX_LOG_LINE:
                raise ValueError("Vercel stdio log record exceeds its limit")
            if newline >= 0:
                line = bytes(self._buffer[:-1])
                self._buffer.clear()
                return line

    async def read(self, max_bytes):
        if max_bytes <= 0:
            raise ValueError("stdio read limit must be positive")
        self._check()
        task = asyncio.current_task()
        self._requests.add(task)
        try:
            if self._pending is not None:
                channel, data = self._pending
            else:
                while True:
                    if self._ended:
                        return None
                    line = await self._line()
                    if line is None:
                        return None
                    if line:
                        break
                record = json.loads(line.decode("utf-8"))
                if (
                    not isinstance(record, dict)
                    or record.get("stream") not in {"stdout", "stderr"}
                    or not isinstance(record.get("data"), str)
                ):
                    raise ValueError("Vercel stdio received an invalid log record")
                channel, data = record["stream"], record["data"].encode("utf-8")
                if len(data) > _MAX_LOG_DATA:
                    raise ValueError("Vercel stdio output chunk exceeds its limit")
            self._check()
            self._pending = (channel, data[max_bytes:]) if len(data) > max_bytes else None
            return channel, data[:max_bytes]
        finally:
            self._requests.discard(task)

    async def write(self, value):
        self._check()
        if self._stdin_close is not None:
            raise ConnectionError("Vercel stdio stdin is closed")
        task = asyncio.current_task()
        self._requests.add(task)
        try:
            await self.process.stdin.send(value)
            self._check()
        finally:
            self._requests.discard(task)

    def close_stdin(self):
        if (
            self.process is not None
            and self.process.stdin is not None
            and self._stdin_close is None
        ):

            async def close():
                async with asyncio.timeout(5):
                    await self.process.stdin.aclose()

            self._stdin_close = asyncio.create_task(close(), name="vercel-stdio-eof")

    def revoke(self):
        self._revoked = True
        self.close_stdin()
        for task in tuple(self._requests):
            if task is not asyncio.current_task() and not task.done():
                task.cancel()

    async def wait(self):
        if self.process is None:
            if self._dispatched:
                raise ConnectionError("Vercel stdio start outcome is unconfirmed")
            return None
        if self._stdin_close is not None:
            await asyncio.gather(self._stdin_close, return_exceptions=True)
        code = await self.process.wait()
        if type(code) is not int:
            raise ConnectionError("Vercel stdio exit is unconfirmed")
        return code

    async def aclose(self):
        self.revoke()
        tasks = [task for task in self._requests if task is not asyncio.current_task()]
        if self._stdin_close is not None:
            tasks.append(self._stdin_close)
        if tasks:
            await await_owned_task(asyncio.gather(*tasks, return_exceptions=True))
        if self.response is not None:
            await self.response.aclose()
        await cleanup_environment_file(self.session, self.environment_file, user=self.user)

"""Owned non-PTY Modal process streams for workspace MCP."""

from __future__ import annotations

import asyncio
import shlex
import uuid

from agents.sandbox.types import User

from koder_agent.utils.async_tasks import await_owned_task

from .command_environment import cleanup_environment_file, prepare_command_environment

_MAX_FRAME_BYTES = 1024 * 1024


class ModalStdioProcess:
    def __init__(self, adapter, session, *, cwd, env, user=None, launcher_path=None):
        from .modal_control import WORKLOAD_USER

        self.adapter, self.session, self.cwd, self.env = adapter, session, cwd, env
        self.control = adapter.control
        self.admission = self.control.capture()
        self.user = User(name=getattr(user, "name", user) or WORKLOAD_USER)
        self.launcher_path = launcher_path or adapter.launcher_path
        self.process = self.environment_file = None
        self._started = self._dispatched = self._revoked = False
        self._eof_count = 0
        self._queue = asyncio.Queue(maxsize=2)
        self._pending: tuple[str, bytes] | None = None
        self._pumps = []
        self._requests = set()
        self._stdin_close = None

    def _check(self):
        if self._revoked or self.adapter.control is not self.control:
            raise ConnectionError("Modal stdio owner was revoked")
        self.control.recheck(self.admission)

    async def start(self, argv):
        from .modal_control import _CONTROL_ENV

        if self._started:
            raise RuntimeError("Modal stdio process cannot be restarted")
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
            async with asyncio.timeout(10):
                self.process = await self.adapter.sandbox.exec.aio(
                    "/usr/bin/python3",
                    "-I",
                    self.launcher_path,
                    "/bin/sh",
                    "-c",
                    command,
                    env=dict(_CONTROL_ENV),
                    workdir=self.cwd,
                    timeout=None,
                    text=False,
                )
            self._check()
            self._pumps = [
                asyncio.create_task(self._pump(channel, stream), name="modal-stdio-" + channel)
                for channel, stream in (
                    ("stdout", self.process.stdout),
                    ("stderr", self.process.stderr),
                )
            ]
        finally:
            self._requests.discard(task)

    async def _pump(self, channel, stream):
        try:
            async for chunk in stream:
                if not isinstance(chunk, bytes):
                    raise ValueError("Modal stdio requires native byte streams")
                await self._queue.put((channel, chunk))
        except asyncio.CancelledError:
            raise
        except Exception:
            await self._queue.put(ConnectionError("Modal stdio stream failed"))
        else:
            await self._queue.put((channel, None))

    async def read(self, max_bytes):
        if max_bytes <= 0:
            raise ValueError("max_bytes must be positive")
        self._check()
        if self._pending is not None:
            channel, chunk = self._pending
            self._pending = (channel, chunk[max_bytes:]) if len(chunk) > max_bytes else None
            return channel, chunk[:max_bytes]
        task = asyncio.current_task()
        self._requests.add(task)
        try:
            while self._eof_count < 2:
                result = await self._queue.get()
                self._check()
                if isinstance(result, Exception):
                    raise result
                channel, chunk = result
                if chunk is None:
                    self._eof_count += 1
                    continue
                if len(chunk) > _MAX_FRAME_BYTES:
                    raise ValueError("Modal stdio output frame exceeds its limit")
                if len(chunk) > max_bytes:
                    self._pending = (channel, chunk[max_bytes:])
                    return channel, chunk[:max_bytes]
                return channel, chunk
            return None
        finally:
            self._requests.discard(task)

    async def write(self, value):
        self._check()
        task = asyncio.current_task()
        self._requests.add(task)
        try:
            self.process.stdin.write(value)
            await self.process.stdin.drain.aio()
            self._check()
        finally:
            self._requests.discard(task)

    def close_stdin(self):
        if self.process is not None and self._stdin_close is None:
            self.process.stdin.write_eof()

            async def flush():
                async with asyncio.timeout(5):
                    await self.process.stdin.drain.aio()

            self._stdin_close = asyncio.create_task(flush(), name="modal-stdio-eof")

    def revoke(self):
        self._revoked = True
        self.close_stdin()
        for task in (*self._pumps, *self._requests):
            if task is not asyncio.current_task() and not task.done():
                task.cancel()

    async def wait(self):
        if self.process is None:
            if self._dispatched:
                raise ConnectionError("Modal stdio start outcome is unconfirmed")
            return None
        result = await self.process.wait.aio()
        if type(result) is not int:
            raise ConnectionError("Modal stdio exit is unconfirmed")
        return result

    async def aclose(self):
        self.revoke()
        tasks = [*self._pumps, *self._requests]
        if self._stdin_close is not None:
            tasks.append(self._stdin_close)
        tasks = [task for task in tasks if task is not asyncio.current_task()]
        if tasks:
            await await_owned_task(asyncio.gather(*tasks, return_exceptions=True))
        if self.process is not None:
            await asyncio.gather(self.process.stdout.aclose.aio(), self.process.stderr.aclose.aio())
        await cleanup_environment_file(self.session, self.environment_file, user=self.user)

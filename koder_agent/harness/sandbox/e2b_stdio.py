"""Raw envd process streams; the high-level command handle decodes bytes to text."""

from __future__ import annotations

import asyncio
import shlex
import uuid

from agents.sandbox.types import User
from e2b.connection_config import KEEPALIVE_PING_HEADER, KEEPALIVE_PING_INTERVAL_SEC
from e2b.envd.client_async import as_stream, first_event
from e2b.envd.process import process_pb
from e2b.envd.utils import authentication_header, extract_start_pid
from e2b.envd.versions import ENVD_ENVD_CLOSE
from protobuf import Oneof

from koder_agent.utils.async_tasks import await_owned_task

from .backend_control import BackendControlError
from .command_environment import cleanup_environment_file, prepare_command_environment

_MAX_FRAME_BYTES = 1024 * 1024


class E2BStdioProcess:
    def __init__(self, adapter, session, *, cwd, env, user=None, launcher_path=None):
        from .e2b_control import WORKLOAD_USER

        self.adapter, self.session = adapter, session
        self.control = adapter.control
        self.admission = self.control.capture()
        self.commands = adapter.sandbox.commands
        if self.commands._envd_version < ENVD_ENVD_CLOSE:
            raise BackendControlError("E2B envd does not support native stdin EOF")
        self.cwd, self.env = cwd, env
        self.user = User(name=getattr(user, "name", user) or WORKLOAD_USER)
        self.launcher_path = launcher_path or adapter.launcher_path
        self.pid = self.events = self.environment_file = None
        self._started = self._revoked = False
        self._reader = self._stdin_close = None
        self._drainer = None
        self._read_lock = asyncio.Lock()
        self._requests = set()
        self._end = asyncio.Event()
        self._exit_code = None
        self._error = None
        self._pending: tuple[str, bytes] | None = None

    def _check(self):
        if self._revoked or self.adapter.control is not self.control:
            raise ConnectionError("E2B stdio owner was revoked")
        self.control.recheck(self.admission)

    async def start(self, argv):
        if self._started:
            raise RuntimeError("E2B stdio process cannot be restarted")
        self._check()
        self._started = True
        task = asyncio.current_task()
        self._requests.add(task)
        try:
            await self._start_native(argv)
        finally:
            self._requests.discard(task)

    async def _start_native(self, argv):
        from .e2b_control import _CONTROL_ENV

        command, self.environment_file = await prepare_command_environment(
            self.session,
            "exec " + shlex.join(argv),
            self.env,
            user=self.user,
            setup_user="root",
            directory=".koder-stdio-" + uuid.uuid4().hex,
        )
        self._check()
        # Root receives only the trusted control environment. The launcher drops
        # into the owned cgroup/UID before the shell reads workload variables.
        self.events = as_stream(
            self.commands._rpc.start(
                process_pb.StartRequest(
                    process=process_pb.ProcessConfig(
                        cmd="/usr/bin/python3",
                        args=["-I", self.launcher_path, "/bin/sh", "-c", command],
                        cwd=self.cwd,
                        envs=dict(_CONTROL_ENV),
                    ),
                    stdin=True,
                ),
                headers={
                    **authentication_header(self.commands._envd_version, "root"),
                    KEEPALIVE_PING_HEADER: str(KEEPALIVE_PING_INTERVAL_SEC),
                },
                timeout_ms=None,
            )
        )
        try:
            self.pid = extract_start_pid(await first_event(self.events, 10), "start workspace MCP")
            if self.pid <= 0:
                raise ConnectionError("E2B stdio did not return a process identity")
            self._check()
        except BaseException:
            self._error = ConnectionError("E2B stdio start outcome is unconfirmed")
            self._end.set()
            raise

    async def read(self, max_bytes):
        task = asyncio.current_task()
        self._requests.add(task)
        try:
            async with self._read_lock:
                return await self._read(max_bytes)
        finally:
            self._requests.discard(task)

    async def _read(self, max_bytes):
        if max_bytes <= 0:
            raise ValueError("max_bytes must be positive")
        self._check()
        if self._pending is not None:
            channel, chunk = self._pending
            self._pending = (channel, chunk[max_bytes:]) if len(chunk) > max_bytes else None
            return channel, chunk[:max_bytes]
        if self._end.is_set() and self._error is None:
            return None
        self._reader = asyncio.current_task()
        try:
            async for response in self.events:
                self._check()
                event = response.event.event if response.event is not None else None
                match event:
                    case Oneof(field="data", value=data):
                        match data.output:
                            case Oneof(field=channel, value=chunk) if channel in {
                                "stdout",
                                "stderr",
                            }:
                                if len(chunk) > _MAX_FRAME_BYTES:
                                    raise ValueError("E2B stdio output frame exceeds its limit")
                                if len(chunk) > max_bytes:
                                    self._pending = (channel, chunk[max_bytes:])
                                    return channel, chunk[:max_bytes]
                                return channel, chunk
                            case _:
                                raise ValueError("E2B stdio received a non-byte-stream output")
                    case Oneof(field="end", value=end):
                        if not end.exited:
                            raise ConnectionError("E2B stdio did not confirm process exit")
                        self._exit_code = end.exit_code
                        self._end.set()
                        return None
                    case Oneof(field="keepalive"):
                        continue
                    case _:
                        raise ValueError("E2B stdio received an invalid process event")
            raise ConnectionError("E2B stdio ended without an exit receipt")
        except BaseException as error:
            self._error = error
            self._end.set()
            raise

    async def write(self, value):
        self._check()
        task = asyncio.current_task()
        self._requests.add(task)
        try:
            await self.commands.send_stdin(self.pid, value, request_timeout=10)
            self._check()
        finally:
            self._requests.discard(task)

    def close_stdin(self):
        if self.pid is not None and self._stdin_close is None:
            self._stdin_close = asyncio.create_task(
                self.commands.close_stdin(self.pid, request_timeout=5), name="e2b-stdio-eof"
            )

    def revoke(self):
        self._revoked = True
        self.close_stdin()
        for task in (self._reader, self._drainer, *self._requests):
            if task is not None and task is not asyncio.current_task() and not task.done():
                task.cancel()

    async def wait(self):
        if self.events is None:
            return None

        async def drain():
            try:
                while await self.read(1024 * 1024) is not None:
                    pass
            except BaseException as error:
                self._error = error
                self._end.set()

        if not self._end.is_set() and self._drainer is None:
            # The native exit receipt shares the output stream. Closing may need
            # to drain it even when the previous reader is awaiting this waiter.
            self._drainer = asyncio.create_task(drain(), name="e2b-stdio-drain")
        await self._end.wait()
        if self._error is not None:
            raise ConnectionError("E2B stdio exit is unconfirmed") from None
        return self._exit_code

    async def aclose(self):
        self.revoke()
        tasks = [
            task
            for task in (self._reader, self._drainer, self._stdin_close, *self._requests)
            if task is not None and task is not asyncio.current_task()
        ]
        if tasks:
            await await_owned_task(asyncio.gather(*tasks, return_exceptions=True))
        if self.events is not None:
            await self.events.aclose()
        await cleanup_environment_file(self.session, self.environment_file, user=self.user)

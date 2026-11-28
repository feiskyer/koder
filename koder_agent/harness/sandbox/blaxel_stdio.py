"""Blaxel structured process logs preserve byte channels without text fallback."""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import shlex
import uuid
from urllib.parse import quote

import httpx
from agents.sandbox.types import User

from koder_agent.utils.async_tasks import await_owned_task

from .command_environment import cleanup_environment_file, prepare_command_environment

_OPEN_TIMEOUT = 10
_MAX_RECORD = 8 * 1024 * 1024
_MAX_DATA = 1024 * 1024
_TERMINAL = {"completed", "failed", "killed", "stopped"}


class BlaxelStdioProcess:
    def __init__(self, adapter, session, *, cwd, env, user=None, launcher_path=None):
        from .blaxel_control import WORKLOAD_USER

        self.adapter, self.session, self.cwd, self.env = adapter, session, cwd, env
        self.control = adapter.control
        self.admission = self.control.capture()
        self.api = adapter.sandbox.process
        self.user = User(name=getattr(user, "name", user) or WORKLOAD_USER)
        self.launcher_path = launcher_path or adapter.launcher_path
        self.name = "koder-mcp-" + uuid.uuid4().hex
        self.process = self.response = self.environment_file = self._reader = None
        self._started = self._dispatched = self._revoked = self._ended = False
        self._buffer = bytearray()
        self._chunk = memoryview(b"")
        self._pending = None
        self._requests = set()
        self._stdin_close = None
        self._exit = None

    def _check(self):
        if self._revoked or self.adapter.control is not self.control:
            raise ConnectionError("Blaxel stdio owner was revoked")
        self.control.recheck(self.admission)

    def _check_process(self, result):
        metadata = result.to_dict()
        if (
            result.name != self.name
            or not isinstance(result.pid, str)
            or not result.pid
            or not isinstance(result.started_at, str)
            or not result.started_at
            or result.stdin is not True
            or metadata.get("restartOnFailure", False) is not False
            or type(metadata.get("restartCount", 0)) is not int
            or metadata.get("restartCount", 0) != 0
            or self.process is not None
            and (result.pid, result.started_at) != (self.process.pid, self.process.started_at)
        ):
            raise ConnectionError("Blaxel stdio process identity or restart state changed")

    async def start(self, argv):
        from .blaxel_control import _CONTROL_ENV

        if self._started:
            raise RuntimeError("Blaxel stdio process cannot be restarted")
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
            await self.adapter._verify_native(expected_network=self.adapter._applied_network)
            self._check()
            self._dispatched = True
            async with asyncio.timeout(_OPEN_TIMEOUT):
                result = await self.api.exec(
                    {
                        "name": self.name,
                        "command": shlex.join(
                            [
                                "/usr/bin/python3",
                                "-I",
                                self.launcher_path,
                                "/bin/sh",
                                "-c",
                                command,
                            ]
                        ),
                        "env": dict(_CONTROL_ENV),
                        "working_dir": self.cwd,
                        "stdin": True,
                        "wait_for_completion": False,
                        "timeout": 0,
                        "keep_alive": True,
                        "restart_on_failure": False,
                        "max_restarts": 0,
                    }
                )
            self._check_process(result)
            self.process = result
            self._check()
            client = self.api.get_client()
            request = client.build_request(
                "GET",
                f"/process/{quote(self.name, safe='')}/logs/stream",
                headers={"Accept": "application/x-ndjson"},
                timeout=httpx.Timeout(None, connect=10, write=10, pool=10),
            )
            async with asyncio.timeout(_OPEN_TIMEOUT):
                self.response = await client.send(request, stream=True)
            self._check()
            if (
                self.response.status_code != 200
                or self.response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
                != "application/x-ndjson"
            ):
                raise ConnectionError(
                    "Blaxel structured process output is unavailable; text fallback is forbidden"
                )
            self._reader = self.response.aiter_bytes().__aiter__()
        finally:
            self._requests.discard(task)

    async def _record(self):
        while True:
            if not self._chunk:
                try:
                    chunk = await anext(self._reader)
                except StopAsyncIteration:
                    self._ended = True
                    if self._buffer:
                        raise ConnectionError("Blaxel log stream ended inside a record") from None
                    return None
                self._check()
                if len(chunk) > _MAX_RECORD:
                    raise ValueError("Blaxel stdio HTTP chunk exceeds its limit")
                self._chunk = memoryview(chunk)
            remaining = _MAX_RECORD + 1 - len(self._buffer)
            fragment = self._chunk[:remaining].tobytes()
            newline = fragment.find(b"\n")
            length = len(fragment) if newline < 0 else newline + 1
            self._buffer.extend(fragment[:length])
            self._chunk = self._chunk[length:]
            if len(self._buffer) > _MAX_RECORD:
                raise ValueError("Blaxel stdio log record exceeds its limit")
            if newline >= 0:
                line = bytes(self._buffer[:-1])
                self._buffer.clear()
                if not line:
                    continue
                record = json.loads(line.decode("utf-8"))
                if not isinstance(record, dict):
                    raise ValueError("invalid Blaxel structured log record")
                return record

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
                    record = await self._record()
                    if record is None:
                        return None
                    channel = record.get("type")
                    if channel == "keepalive":
                        continue
                    if channel in {"restart", "truncated", "error"}:
                        raise ConnectionError(
                            "Blaxel process stream lost continuity; do not replay"
                        )
                    if channel not in {"stdout", "stderr"} or not isinstance(
                        record.get("data"), str
                    ):
                        raise ValueError("invalid Blaxel structured log output")
                    encoding = record.get("encoding")
                    if encoding == "base64":
                        try:
                            data = base64.b64decode(record["data"], validate=True)
                        except binascii.Error:
                            raise ValueError("invalid Blaxel output encoding") from None
                    elif encoding is None:
                        data = record["data"].encode("utf-8")
                    else:
                        raise ValueError("unsupported Blaxel output encoding")
                    if len(data) > _MAX_DATA:
                        raise ValueError("Blaxel stdio output chunk exceeds its limit")
                    break
            self._check()
            self._pending = (channel, data[max_bytes:]) if len(data) > max_bytes else None
            return channel, data[:max_bytes]
        finally:
            self._requests.discard(task)

    async def write(self, value):
        self._check()
        if self._stdin_close is not None:
            raise ConnectionError("Blaxel stdio stdin is closed")
        task = asyncio.current_task()
        self._requests.add(task)
        try:
            async with asyncio.timeout(10):
                await self.adapter._verify_native(expected_network=self.adapter._applied_network)
                self._check_process(await self.api.get(self.name, retry=False))
                self._check()
                await self.api.write_stdin(self.name, value)
            self._check()
        finally:
            self._requests.discard(task)

    def close_stdin(self):
        if self.process is not None and self._stdin_close is None:

            async def close():
                async with asyncio.timeout(5):
                    await self.adapter._verify_native(
                        expected_network=self.adapter._applied_network
                    )
                    self._check_process(await self.api.get(self.name, retry=False))
                    await self.api.close_stdin(self.name)

            self._stdin_close = asyncio.create_task(close(), name="blaxel-stdio-eof")

    def revoke(self):
        self._revoked = True
        self.close_stdin()
        for task in tuple(self._requests):
            if task is not asyncio.current_task() and not task.done():
                task.cancel()

    async def wait(self):
        if self.process is None:
            if self._dispatched:
                raise ConnectionError("Blaxel stdio launch outcome is unconfirmed")
            return None
        if self._stdin_close is not None:
            await asyncio.gather(self._stdin_close, return_exceptions=True)
        while self._exit is None:
            await self.adapter._verify_native(expected_network=self.adapter._applied_network)
            result = await self.api.get(self.name, retry=False)
            self._check_process(result)
            if str(result.status) in _TERMINAL:
                if type(result.exit_code) is not int:
                    raise ConnectionError("Blaxel stdio exit is unconfirmed")
                self._exit = result.exit_code
                break
            if str(result.status) != "running":
                raise ConnectionError("Blaxel stdio process state is unconfirmed")
            await asyncio.sleep(0.05)
        return self._exit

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

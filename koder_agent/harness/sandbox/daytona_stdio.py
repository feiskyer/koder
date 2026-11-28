"""Daytona byte stdio over native log WebSocket and per-command adapter EOF."""

from __future__ import annotations

import asyncio
import base64
import re
import shlex
import time
import uuid
from collections import deque

from agents.sandbox.types import User

from koder_agent.utils.async_tasks import await_owned_task

from .backend_control import BackendControlError
from .command_environment import cleanup_environment_file, prepare_command_environment
from .daytona_stdio_guest import CHUNK_BYTES, FRAME_BYTES

_MARKERS = ((b"\x01\x01\x01", "stdout"), (b"\x02\x02\x02", "stderr"))
_MAX_WIRE_BYTES = 4 * 1024 * 1024


class DaytonaStdioProcess:
    def __init__(self, adapter, session, *, cwd, env, user=None):
        from .daytona_control import WORKLOAD_USER

        self.adapter, self.session, self.cwd, self.env = adapter, session, cwd, env
        self.control = adapter.control
        self.admission = self.control.capture()
        self.api = adapter.sandbox.process
        if not callable(getattr(self.api, "_open_ws", None)) or not callable(
            getattr(self.api._api_client, "_get_session_command_logs_serialize", None)
        ):
            raise BackendControlError("Daytona SDK lacks the required binary log WebSocket API")
        self.user = User(name=getattr(user, "name", user) or WORKLOAD_USER)
        self.session_id = "koder-mcp-" + uuid.uuid4().hex
        self.command_id = self.command = self.environment_file = self.ws = None
        self._started = self._dispatched = self._revoked = self._ended = False
        self._deadline = self._watchdog = self._stdin_close = self._exit = self._error = None
        self._requests = set()
        self._read_lock, self._write_lock = asyncio.Lock(), asyncio.Lock()
        self._wire = bytearray()
        self._channel = None
        self._frames = {channel: bytearray() for _, channel in _MARKERS}
        self._output_eof = set()
        self._output = deque()

    def _check(self):
        if self._revoked or self.adapter.control is not self.control:
            raise ConnectionError("Daytona stdio owner was revoked")
        self.control.recheck(self.admission)
        if self._error is not None:
            raise self._error

    async def _owned_command(self):
        await self.adapter._verify_owner(self.adapter.sandbox, self.adapter.owner)
        self.adapter._verify_network()
        result = await self.api.get_session_command(
            self.session_id, self.command_id, request_timeout=5
        )
        if result.id != self.command_id or result.command != self.command:
            raise ConnectionError("Daytona stdio command identity changed")
        return result

    async def start(self, argv):
        from .daytona_control import _CONTROL_ENV, _sdk

        if self._started:
            raise RuntimeError("Daytona stdio process cannot be restarted")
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
            await self.adapter.verify_session(self.session)
            self._check()
            # Workspace MCP is a service. Its lifetime follows the native
            # workspace lease, independently of individual command/call limits.
            timeout = self.adapter.native_expires_at - time.time()
            if timeout <= 0:
                raise TimeoutError("Daytona stdio workspace lease elapsed")
            launch = self.adapter.command(
                ["/bin/sh", "-c", command], user=self.user, stdio_timeout=timeout
            )
            self.command = f"cd {shlex.quote(self.cwd)} && exec " + shlex.join(
                ["/usr/bin/env", "-i", *(f"{k}={v}" for k, v in _CONTROL_ENV.items()), *launch]
            )
            self._deadline = asyncio.get_running_loop().time() + timeout
            self._dispatched = True
            self._watchdog = asyncio.create_task(self._expire(), name="daytona-stdio-deadline")
            async with asyncio.timeout(min(10, timeout)):
                await self.api.create_session(self.session_id, request_timeout=5)
                self._check()
                result = await self.api.execute_session_command(
                    self.session_id,
                    _sdk().SessionExecuteRequest(command=self.command, run_async=True),
                    timeout=5,
                )
                self.command_id = result.cmd_id
                if not isinstance(self.command_id, str) or not self.command_id:
                    raise ConnectionError("Daytona stdio did not return a command identity")
                self._check()
                await self._owned_command()
                self._check()
                # Follow exactly once. Use the SDK's authenticated serializer and
                # pooled WebSocket, bypassing its lossy UTF-8 output decoder.
                _, url, headers, *_ = self.api._api_client._get_session_command_logs_serialize(
                    session_id=self.session_id,
                    command_id=self.command_id,
                    follow=True,
                    _request_auth=None,
                    _content_type=None,
                    _headers=None,
                    _host_index=None,
                )
                self.ws = await self.api._open_ws(re.sub(r"^http", "ws", url), headers)
                self._check()
        finally:
            self._requests.discard(task)

    async def _expire(self):
        await asyncio.sleep(max(0, self._deadline - asyncio.get_running_loop().time()))
        self._error = TimeoutError("Daytona stdio workspace lease elapsed")
        self.revoke()
        result = await self.adapter.terminate(None, None)
        if result.status != "confirmed-deleted":
            raise BackendControlError("Daytona stdio deadline termination is unconfirmed")

    def _accept(self, data):
        if not data:
            return
        if self._channel is None or self._channel in self._output_eof:
            raise ConnectionError("Daytona stdio output has no live channel")
        buffer = self._frames[self._channel]
        buffer.extend(data)
        while b"\n" in buffer:
            frame, _, rest = buffer.partition(b"\n")
            buffer[:] = rest
            if len(frame) + 1 > FRAME_BYTES:
                raise ValueError("Daytona stdio output frame exceeds its limit")
            if frame == b"E":
                self._output_eof.add(self._channel)
                if buffer:
                    raise ConnectionError("Daytona stdio output followed its EOF")
                return
            if not frame.startswith(b"D:"):
                raise ValueError("invalid Daytona stdio output frame")
            payload = base64.b64decode(frame[2:], validate=True)
            if len(payload) > CHUNK_BYTES:
                raise ValueError("Daytona stdio output chunk exceeds its limit")
            if payload:
                self._output.append((self._channel, payload))
        if len(buffer) > FRAME_BYTES:
            raise ValueError("Daytona stdio output frame exceeds its limit")

    def _demux(self, chunk):
        self._wire.extend(chunk)
        while self._wire:
            markers = [(self._wire.find(marker), marker, channel) for marker, channel in _MARKERS]
            present = [item for item in markers if item[0] >= 0]
            if present:
                index, marker, channel = min(present)
                self._accept(self._wire[:index])
                del self._wire[: index + len(marker)]
                self._channel = channel
                continue
            # Keep only a possible incomplete native channel marker.
            hold = 0
            for marker, _ in _MARKERS:
                for size in (1, 2):
                    if self._wire.endswith(marker[:size]):
                        hold = max(hold, size)
            length = len(self._wire) - hold
            self._accept(self._wire[:length])
            del self._wire[:length]
            break

    async def read(self, max_bytes):
        import aiohttp

        if max_bytes <= 0:
            raise ValueError("stdio read limit must be positive")
        task = asyncio.current_task()
        self._requests.add(task)
        try:
            async with self._read_lock:
                self._check()
                while not self._output:
                    if self._ended:
                        return None
                    msg = await self.ws.receive()
                    self._check()
                    if msg.type == aiohttp.WSMsgType.BINARY:
                        if len(msg.data) > _MAX_WIRE_BYTES:
                            raise ValueError("Daytona stdio WebSocket frame exceeds its limit")
                        self._demux(msg.data)
                    elif msg.type in {aiohttp.WSMsgType.PING, aiohttp.WSMsgType.PONG}:
                        continue
                    elif msg.type in {
                        aiohttp.WSMsgType.CLOSE,
                        aiohttp.WSMsgType.CLOSED,
                        aiohttp.WSMsgType.CLOSING,
                    }:
                        code = (
                            msg.data if msg.type == aiohttp.WSMsgType.CLOSE else self.ws.close_code
                        )
                        if (
                            code != 1000
                            or self._wire
                            or any(self._frames.values())
                            or self._output_eof != {"stdout", "stderr"}
                        ):
                            raise ConnectionError("Daytona stdio stream ended without complete EOF")
                        self._ended = True
                    else:
                        raise ConnectionError(
                            "Daytona stdio requires an uninterrupted binary stream"
                        )
                channel, data = self._output.popleft()
                if len(data) > max_bytes:
                    self._output.appendleft((channel, data[max_bytes:]))
                return channel, data[:max_bytes]
        except Exception as error:
            self._error = error
            raise
        finally:
            self._requests.discard(task)

    async def write(self, value):
        self._check()
        if self._stdin_close is not None:
            raise ConnectionError("Daytona stdio stdin is closed")
        task = asyncio.current_task()
        self._requests.add(task)
        try:
            async with self._write_lock:
                self._check()
                async with asyncio.timeout(10):
                    result = await self._owned_command()
                    self._check()
                    if result.exit_code is not None:
                        raise ConnectionError("Daytona stdio command already exited")
                    for offset in range(0, len(value), CHUNK_BYTES):
                        self._check()
                        frame = (
                            "D:"
                            + base64.b64encode(value[offset : offset + CHUNK_BYTES]).decode()
                            + "\n"
                        )
                        await self.api.send_session_command_input(
                            self.session_id, self.command_id, frame, request_timeout=5
                        )
                        self._check()
        except asyncio.CancelledError:
            self._error = ConnectionError("Daytona stdio input outcome is unconfirmed")
            self.revoke()
            raise
        except Exception as error:
            self._error = error
            raise
        finally:
            self._requests.discard(task)

    def close_stdin(self):
        if self.command_id is not None and self._stdin_close is None:

            async def close():
                async with asyncio.timeout(5):
                    async with self._write_lock:
                        result = await self._owned_command()
                        if result.exit_code is None:
                            await self.api.send_session_command_input(
                                self.session_id, self.command_id, "E\n", request_timeout=5
                            )

            self._stdin_close = asyncio.create_task(close(), name="daytona-stdio-adapter-eof")

    def revoke(self):
        self._revoked = True
        for task in self._requests:
            if task is not asyncio.current_task() and not task.done():
                task.cancel()
        self.close_stdin()

    async def wait(self):
        if self.command_id is None:
            if self._dispatched:
                raise ConnectionError("Daytona stdio start outcome is unconfirmed")
            return None
        if self._stdin_close is not None:
            await asyncio.shield(self._stdin_close)
        while self._exit is None:
            if self._watchdog.done():
                await self._watchdog
                raise TimeoutError("Daytona stdio workspace lease elapsed")
            async with asyncio.timeout(10):
                result = await self._owned_command()
            if result.exit_code is not None:
                if type(result.exit_code) is not int:
                    raise ConnectionError("Daytona stdio exit is unconfirmed")
                self._exit = result.exit_code
                self._watchdog.cancel()
                await asyncio.gather(self._watchdog, return_exceptions=True)
                break
            await asyncio.sleep(0.05)
        return self._exit

    async def aclose(self):
        self.revoke()
        tasks = [task for task in self._requests if task is not asyncio.current_task()]
        if self._stdin_close is not None:
            tasks.append(self._stdin_close)
        if tasks:
            await await_owned_task(asyncio.gather(*tasks, return_exceptions=True))
        try:
            if self.ws is not None:
                async with asyncio.timeout(5):
                    await self.ws.close()
            if self._dispatched:
                if self._exit is None:
                    result = await self.adapter.terminate(None, None)
                    if result.status != "confirmed-deleted":
                        raise BackendControlError("Daytona stdio cleanup is unconfirmed")
                else:
                    await self.adapter._verify_owner(self.adapter.sandbox, self.adapter.owner)
                    await self.api.delete_session(self.session_id, request_timeout=5)
        except BaseException:
            await await_owned_task(asyncio.create_task(self.adapter.terminate(None, None)))
            raise
        finally:
            if self._watchdog is not None:
                self._watchdog.cancel()
                await await_owned_task(asyncio.gather(self._watchdog, return_exceptions=True))
            await cleanup_environment_file(self.session, self.environment_file, user=self.user)

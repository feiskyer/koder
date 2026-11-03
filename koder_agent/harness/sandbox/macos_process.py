"""Async ownership and pipes for the signed runtime's in-process macOS domain."""

from __future__ import annotations

import asyncio
import ctypes
import math
import os
import platform
import sys
import uuid
from pathlib import Path

from koder_agent.utils.async_tasks import await_owned_task, run_sync_owned

from .backend_control import BackendControlError


class _SpawnOptions(ctypes.Structure):
    _fields_ = [
        ("executable", ctypes.c_char_p),
        ("cwd", ctypes.c_char_p),
        ("argv", ctypes.POINTER(ctypes.c_char_p)),
        ("envp", ctypes.POINTER(ctypes.c_char_p)),
        ("stdin_fd", ctypes.c_int32),
        ("stdout_fd", ctypes.c_int32),
        ("stderr_fd", ctypes.c_int32),
        ("timeout_ms", ctypes.c_uint32),
        ("gate_revision", ctypes.c_uint64),
    ]


class _SpawnResult(ctypes.Structure):
    _fields_ = [
        ("command_id", ctypes.c_uint64),
        ("pid", ctypes.c_int32),
        ("owned", ctypes.c_int32),
        ("resumed", ctypes.c_int32),
        ("exit_observed", ctypes.c_int32),
        ("wait_status", ctypes.c_int32),
    ]


class _Status(ctypes.Structure):
    _fields_ = [
        ("active_processes", ctypes.c_uint64),
        ("pending_spawns", ctypes.c_uint64),
        ("last_sequence", ctypes.c_uint64),
        ("accepting", ctypes.c_int32),
        ("stopping", ctypes.c_int32),
        ("valid", ctypes.c_int32),
        ("quiescent", ctypes.c_int32),
        ("exit_observed", ctypes.c_int32),
        ("wait_status", ctypes.c_int32),
    ]


def _library():
    if sys.platform != "darwin" or int(platform.mac_ver()[0].split(".")[0]) < 27:
        raise BackendControlError("macOS workspace controls require macOS 27 or newer")
    library = ctypes.CDLL(None)
    try:
        version = library.koder_macos_domain_abi_version
    except AttributeError as error:
        raise BackendControlError(
            "macOS workspace controls require the optional signed Koder runtime"
        ) from error
    version.argtypes, version.restype = [], ctypes.c_uint32
    if version() != 1:
        raise BackendControlError("the signed Koder runtime has an incompatible control ABI")
    try:
        scope = library.koder_macos_runtime_scope_approved
    except AttributeError as error:
        raise BackendControlError(
            "rebuild the signed Koder runtime with its process-scope guard"
        ) from error
    scope.argtypes, scope.restype = [], ctypes.c_int
    if not scope():
        raise BackendControlError(
            "macOS ES restricts setuid/setgid execution for this Koder process and all descendants, "
            "including host MCP and unsandboxed commands; explicit startup option "
            "--allow-process-setid-restriction is required"
        )
    handle, error = ctypes.c_void_p, ctypes.POINTER(ctypes.c_char)
    signatures = {
        "create": [ctypes.POINTER(handle)],
        "admission": [handle, ctypes.c_int, ctypes.POINTER(ctypes.c_uint64)],
        "spawn": [handle, ctypes.POINTER(_SpawnOptions), ctypes.POINTER(_SpawnResult)],
        "stop": [handle, ctypes.c_uint64, ctypes.c_uint32],
        "status_read": [handle, ctypes.c_uint64, ctypes.POINTER(_Status)],
        "close": [handle],
    }
    for name, arguments in signatures.items():
        function = getattr(library, "koder_macos_domain_" + name)
        function.argtypes, function.restype = [*arguments, error, ctypes.c_size_t], ctypes.c_int
    return library


def check_native_runtime() -> None:
    """Check the entry point, without constructing an ES client or reading profiles."""
    _library()


def _milliseconds(timeout: float) -> int:
    if not math.isfinite(timeout) or not 0 < timeout <= (2**32 - 1) / 1000:
        raise ValueError("macOS native timeout must be finite and positive")
    return max(1, math.ceil(timeout * 1000))


class _WriteProtocol(asyncio.streams.FlowControlMixin):
    def __init__(self, loop):
        super().__init__(loop=loop)
        self.closed = loop.create_future()

    def connection_lost(self, exc):
        super().connection_lost(exc)
        if not self.closed.done():
            if exc is None:
                self.closed.set_result(None)
            else:
                self.closed.set_exception(exc)

    def _get_close_waiter(self, stream):
        return self.closed


class NativeProcess:
    def __init__(self, domain, result):
        self.domain, self.pid, self.command_id = domain, result.pid, result.command_id
        self.stdin = self.stdout = self.stderr = None
        self.returncode = None
        self._transports = []
        self._wait_task = asyncio.create_task(self._reap(), name="macos-owned-process-exit")

    async def _reap(self):
        _pid, status = await run_sync_owned(os.waitpid, self.pid, 0)
        self.returncode = os.waitstatus_to_exitcode(status)
        return self.returncode

    async def attach_pipes(self, descriptors, owned_fds):
        loop = asyncio.get_running_loop()
        input_fd, output_fd, error_fd = descriptors
        protocol = _WriteProtocol(loop)
        stream = os.fdopen(input_fd, "wb", buffering=0)
        owned_fds.remove(input_fd)
        try:
            transport, _ = await loop.connect_write_pipe(lambda: protocol, stream)
        except BaseException:
            stream.close()
            raise
        self._transports.append(transport)
        self.stdin = asyncio.StreamWriter(transport, protocol, None, loop)
        for name, fd in (("stdout", output_fd), ("stderr", error_fd)):
            reader = asyncio.StreamReader()
            stream = os.fdopen(fd, "rb", buffering=0)
            owned_fds.remove(fd)
            try:
                transport, _ = await loop.connect_read_pipe(
                    lambda reader=reader: asyncio.StreamReaderProtocol(reader), stream
                )
            except BaseException:
                stream.close()
                raise
            self._transports.append(transport)
            setattr(self, name, reader)

    async def wait(self):
        return await asyncio.shield(self._wait_task)

    async def communicate(self, input=None):
        async def feed():
            if self.stdin is not None:
                try:
                    if input is not None:
                        self.stdin.write(input)
                        await self.stdin.drain()
                except (BrokenPipeError, ConnectionResetError):
                    pass
                finally:
                    self.stdin.close()

        async def read(stream):
            return await stream.read() if stream is not None else b""

        _, stdout, stderr, _ = await asyncio.gather(
            feed(), read(self.stdout), read(self.stderr), self.wait()
        )
        return stdout, stderr

    async def terminate(self, timeout=5):
        if self.stdin is not None:
            self.stdin.close()
        await self.domain.stop(command_id=self.command_id, timeout=timeout)
        await self.wait()

    def close_pipes(self):
        for transport in self._transports:
            transport.close()
        self._transports.clear()


class MacOSProcessDomain:
    _domains = {}
    _creating = set()
    _controller_id = uuid.uuid4().hex

    def __init__(self, owner):
        self.owner, self.controller_id = owner, self._controller_id
        self._library = _library()
        self._handle = ctypes.c_void_p()
        self._processes = {}
        self._calls = set()
        self._closing = False
        self._close_task = None
        self._gate_revision = 0

    @classmethod
    def lookup(cls, owner):
        return cls._domains.get(owner)

    @classmethod
    async def create(cls, owner):
        if owner in cls._domains or owner in cls._creating:
            raise BackendControlError("macOS process domain already exists for this owner")
        cls._creating.add(owner)
        domain = None
        try:
            domain = cls(owner)
            await run_sync_owned(domain._call, "create", ctypes.byref(domain._handle))
        finally:
            cls._creating.remove(owner)
            if domain is not None and domain._handle.value:
                cls._domains[owner] = domain
        return domain

    def _call(self, operation, *args):
        error = ctypes.create_string_buffer(4096)
        result = getattr(self._library, "koder_macos_domain_" + operation)(*args, error, len(error))
        if result:
            message = error.value.decode("utf-8", errors="replace") or os.strerror(result)
            raise BackendControlError(f"macOS process domain {operation}: {message}")

    def _require_open(self):
        if self._closing or not self._handle.value:
            raise BackendControlError("macOS process domain is closing or closed")

    async def _operation(self, operation, *args):
        self._require_open()
        task = asyncio.create_task(run_sync_owned(self._call, operation, *args))
        self._calls.add(task)
        try:
            try:
                return await asyncio.shield(task)
            except asyncio.CancelledError as cancelled:
                if operation in {"spawn", "admission"} and not self._closing and self._handle.value:
                    try:
                        self._close_gate()
                    except BaseException as error:
                        cancelled.add_note(f"macOS cancellation gate failed: {error}")
                try:
                    await await_owned_task(task)
                except BaseException as error:
                    cancelled.add_note(f"macOS operation settled after cancellation: {error}")
                raise cancelled
        finally:
            self._calls.discard(task)

    def _close_gate(self):
        revision = ctypes.c_uint64(self._gate_revision)
        self._call("admission", self._handle, 0, ctypes.byref(revision))
        self._gate_revision = max(self._gate_revision, revision.value)

    async def set_admission(self, accepting):
        self._require_open()
        if not accepting:
            # This C path only sets its state gate, without waiting behind spawn.
            self._close_gate()
        else:
            revision = ctypes.c_uint64(self._gate_revision)
            try:
                await self._operation("admission", self._handle, 1, ctypes.byref(revision))
            finally:
                self._gate_revision = max(self._gate_revision, revision.value)

    async def spawn(self, argv, *, cwd, env, stdio=None, timeout=10):
        argv = [sys.executable, "--koder-session", *map(str, argv)]
        arguments = [os.fsencode(value) for value in argv]
        environment = [os.fsencode(f"{key}={value}") for key, value in env.items()]
        c_argv = (ctypes.c_char_p * (len(arguments) + 1))(*arguments, None)
        c_envp = (ctypes.c_char_p * (len(environment) + 1))(*environment, None)
        if not Path(cwd).is_absolute():
            raise ValueError("controlled macOS commands require an absolute working directory")
        owned_fds, pipes = set(), None
        result, process = _SpawnResult(), None
        try:
            if stdio is None:
                created = []
                for _ in range(3):
                    pair = os.pipe()
                    owned_fds.update(pair)
                    created.append(pair)
                (
                    (stdin_read, stdin_write),
                    (stdout_read, stdout_write),
                    (stderr_read, stderr_write),
                ) = created
                stdio = (stdin_read, stdout_write, stderr_write)
                pipes = (stdin_write, stdout_read, stderr_read)
            options = _SpawnOptions(
                arguments[0],
                os.fsencode(cwd),
                c_argv,
                c_envp,
                *stdio,
                _milliseconds(timeout),
                self._gate_revision,
            )
            try:
                await self._operation(
                    "spawn", self._handle, ctypes.byref(options), ctypes.byref(result)
                )
            finally:
                if result.pid and result.owned:
                    process = NativeProcess(self, result)
                    self._processes[result.command_id] = process
            if pipes is not None:
                # Close the parent's copies of child ends before waiting for EOF.
                for fd in stdio:
                    os.close(fd)
                    owned_fds.remove(fd)
                await process.attach_pipes(pipes, owned_fds)
            return process
        except BaseException as error:
            if result.command_id:
                try:
                    await await_owned_task(
                        asyncio.create_task(self.stop(command_id=result.command_id))
                    )
                    if process is None and result.pid:
                        # Successful stop proved the retained spawn's exit even
                        # when adoption was incomplete at the original return.
                        process = NativeProcess(self, result)
                        self._processes[result.command_id] = process
                    if process is not None:
                        await process.wait()
                except BaseException as cleanup:
                    error.add_note(f"macOS cleanup responsibility retained: {cleanup}")
            if process is not None:
                process.close_pipes()
            raise
        finally:
            for fd in owned_fds:
                os.close(fd)

    async def stop(self, *, timeout=5, command_id=0):
        await self.set_admission(False)
        try:
            await self._operation("stop", self._handle, command_id, _milliseconds(timeout))
        finally:
            if not self._closing and self._handle.value:
                self._close_gate()

    async def status(self, command_id=0):
        value = _Status()
        await self._operation("status_read", self._handle, command_id, ctypes.byref(value))
        return {name: getattr(value, name) for name, _type in value._fields_}

    async def _close(self):
        self._closing = True
        try:
            self._close_gate()
            await asyncio.gather(*self._calls, return_exceptions=True)
            await run_sync_owned(self._call, "close", self._handle)
            self._handle = ctypes.c_void_p()
            self._domains.pop(self.owner)
        except BaseException:
            self._closing = False
            raise
        for process in self._processes.values():
            await process.wait()
            process.close_pipes()
        self._processes.clear()

    async def aclose(self):
        if not self._handle.value:
            return
        if self._close_task is None or self._close_task.done():
            self._close_task = asyncio.create_task(self._close(), name="macos-domain-close")
        await await_owned_task(self._close_task)

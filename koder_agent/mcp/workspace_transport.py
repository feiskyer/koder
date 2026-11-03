"""MCP JSON-RPC over an owned backend's separate non-PTY streams."""

from __future__ import annotations

import asyncio
import posixpath
import re
from contextlib import asynccontextmanager
from pathlib import PurePosixPath

import anyio
from mcp import types
from mcp.shared.message import SessionMessage

from koder_agent.harness.sandbox.path_arguments import resolve_bound_argument
from koder_agent.utils.async_tasks import await_owned_task


def resolve_workspace_launch(launch, package_root: str, workspace_root: str):
    roots = {
        "${PACKAGE}": PurePosixPath(package_root),
        "${WORKSPACE}": PurePosixPath(workspace_root),
    }
    if any(not root.is_absolute() or ".." in root.parts for root in roots.values()):
        raise ValueError("MCP package/workspace roots must be absolute normalized paths")

    def expand(value, *, path=False):
        if "\\" in value or "\0" in value:
            raise ValueError("workspace MCP paths require POSIX syntax")
        resolved = resolve_bound_argument(value, package_root, workspace_root)
        if "${" in value:
            if not value.startswith(("${PACKAGE}", "${WORKSPACE}")):
                raise ValueError("workspace MCP command/cwd requires a whole bound path")
            return resolved
        if PurePosixPath(value).is_absolute():
            raise ValueError("workspace MCP must use a bound path instead of a host absolute path")
        if path:
            result = PurePosixPath(posixpath.normpath(str(roots["${PACKAGE}"] / value)))
            if not result.is_relative_to(roots["${PACKAGE}"]):
                raise ValueError("workspace MCP relative path escapes its package")
            return str(result)
        return value

    command = expand(
        launch.command, path="/" in launch.command and not launch.command.startswith("${")
    )
    if "/" not in command and not re.fullmatch(r"[^\s]+", command):
        raise ValueError("workspace MCP command and arguments must be separate")
    argv = [
        command,
        *(resolve_bound_argument(value, package_root, workspace_root) for value in launch.args),
    ]
    cwd = expand(launch.cwd or "${PACKAGE}", path=True)
    if any("${" in value for value in launch.env.values()):
        raise ValueError("workspace MCP environment values are literal, not host interpolation")
    return argv, cwd


def _parse(line: bytes):
    adapter = getattr(types, "jsonrpc_message_adapter", None)
    message = (
        adapter.validate_json(line, by_name=False)
        if adapter is not None
        else types.JSONRPCMessage.model_validate_json(line)
    )
    return SessionMessage(message)


class WorkspaceMCPTransport:
    """One service lease bound to an exact workspace admission and process."""

    def __init__(
        self, sandbox, config, *, message_bytes=1024 * 1024, stderr_bytes=65536, close_timeout=2
    ):
        self.sandbox, self.config = sandbox, config
        self.owner = sandbox.control
        self.admission = self.owner.capture()
        self.message_bytes, self.stderr_bytes, self.close_timeout = (
            message_bytes,
            stderr_bytes,
            close_timeout,
        )
        self.process = None
        self.stderr = bytearray()
        self.exit_code = None
        self._closed = False
        self._closing = False
        self._close_task = None
        self.owner.add_revoker(self.revoke)

    def revoke(self):
        if self.process is not None:
            self.process.revoke()

    def _admitted(self):
        try:
            self.owner.recheck(self.admission)
            return True
        except PermissionError:
            return False

    async def _start(self):
        if self._closed or self.process is not None:
            raise RuntimeError("workspace MCP transport cannot be reused")
        self.owner.recheck(self.admission)
        adapter = self.sandbox.backend_control
        from koder_agent.harness.sandbox.backend_control import WorkspaceStdioControl

        if not isinstance(adapter, WorkspaceStdioControl):
            raise ValueError(
                "workspace MCP stdio is unsupported by this backend; host fallback is forbidden"
            )
        package = await self.sandbox.package_path(self.config.execution.package)
        session = await self.sandbox.workspace.start()
        argv, cwd = resolve_workspace_launch(
            self.config.execution.launch, str(package), str(session.state.manifest.root)
        )
        env = await self.sandbox.workload_environment(self.config.execution.launch.env)
        self.process = await adapter.prepare_stdio(
            self.sandbox.workspace, cwd=cwd, user=self.sandbox.run_as, env=env
        )
        self.owner.recheck(self.admission)
        await self.process.start(argv)
        self.owner.recheck(self.admission)

    @asynccontextmanager
    async def streams(self):
        incoming_writer, incoming = anyio.create_memory_object_stream(0)
        outgoing, outgoing_reader = anyio.create_memory_object_stream(0)
        draining = False

        async def receive():
            nonlocal draining
            buffer = bytearray()
            try:
                async with incoming_writer:
                    while True:
                        output = await self.process.read(self.message_bytes)
                        if output is None:
                            break
                        channel, chunk = output
                        if channel == "stderr":
                            self.stderr.extend(chunk[-self.stderr_bytes :])
                            del self.stderr[: -self.stderr_bytes]
                            continue
                        buffer.extend(chunk)
                        while b"\n" in buffer:
                            line, _, rest = buffer.partition(b"\n")
                            buffer = bytearray(rest)
                            if len(line) > self.message_bytes:
                                raise ValueError("workspace MCP JSON message exceeds its limit")
                            if not draining:
                                try:
                                    await incoming_writer.send(_parse(bytes(line)))
                                except (anyio.ClosedResourceError, anyio.BrokenResourceError):
                                    draining = True
                        if len(buffer) > self.message_bytes:
                            raise ValueError("workspace MCP JSON message exceeds its limit")
            except (OSError, ConnectionError, ValueError) as exc:
                if not self._closing and self._admitted():
                    self.owner.revoke_access("mcp_transport_failed")
                    try:
                        await incoming_writer.send(exc)
                    except (anyio.ClosedResourceError, anyio.BrokenResourceError):
                        pass
            finally:
                if not self._closing and self.config.execution.required and self._admitted():
                    self.owner.revoke_access("required_mcp_disconnected")

        async def send():
            try:
                async with outgoing_reader:
                    async for message in outgoing_reader:
                        self.owner.recheck(self.admission)
                        data = (
                            message.message.model_dump_json(
                                by_alias=True, exclude_unset=True
                            ).encode()
                            + b"\n"
                        )
                        if len(data) > self.message_bytes:
                            raise ValueError("workspace MCP JSON message exceeds its limit")
                        await self.process.write(data)
            except Exception:
                if self._admitted():
                    self.owner.revoke_access("mcp_transport_failed")
                await incoming_writer.aclose()
                raise
            finally:
                self.process.close_stdin()

        tasks = []
        try:
            await self._start()
            tasks = [
                asyncio.create_task(receive(), name="workspace-mcp-stdout"),
                asyncio.create_task(send(), name="workspace-mcp-stdin"),
            ]
            yield incoming, outgoing
        finally:
            self._closing = True
            draining = True
            await incoming.aclose()
            await outgoing.aclose()
            try:
                await self.aclose()
            finally:
                for task in tasks:
                    task.cancel()
                if tasks:
                    await await_owned_task(asyncio.gather(*tasks, return_exceptions=True))
                await incoming_writer.aclose()
                await outgoing_reader.aclose()

    async def aclose(self):
        self._closing = True
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._close(), name="workspace-mcp-close")
        await await_owned_task(self._close_task)

    async def _close(self):
        self._closed = True
        if self.process is None:
            return
        self.process.close_stdin()
        try:
            async with asyncio.timeout(self.close_timeout):
                self.exit_code = await self.process.wait()
        except (Exception, asyncio.CancelledError):
            # The resource owner must stop compute if a service's exit is unknown.
            await self.owner.emergency_stop("mcp_exit_unconfirmed")
        finally:
            await self.process.aclose()

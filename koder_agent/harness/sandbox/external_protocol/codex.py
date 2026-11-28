"""The ``/codex`` WebSocket: Codex process and filesystem RPC (sections 4 and 5)."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import uuid
from contextlib import suppress
from dataclasses import dataclass, field

from aiohttp import WSMsgType

from .process import GuestStartError, run_fs
from .validation import (
    InvalidRequestError,
    canonical_base64,
    environment,
    file_path,
    file_uri,
    integral,
    text,
)

NOT_INITIALIZED, INVALID_ENVELOPE, UNSUPPORTED = -32002, -32600, -32601
INVALID_PARAMS, NOT_FOUND, BACKEND = -32602, -32004, -32603
REPLAY_BYTES = 1024 * 1024
MAX_HANDLES, SNAPSHOT_BYTES = 64, 32 * 1024 * 1024
MAX_PENDING_REQUESTS = 32
MAX_PROCESS_HANDLES = 128
MAX_CHUNKS_PER_PROCESS = 8192
MAX_SESSION_REPLAY_BYTES = 8 * 1024 * 1024
MAX_WRITE_IDS = 4096
MAX_WRITE_FILE_BYTES = 8 * 1024 * 1024
MAX_WALK_DEPTH = 64
MAX_WALK_DIRECTORIES = 4096
MAX_WALK_ENTRIES = 10_000
FS_METHODS = {
    "fs/readFile": "readFile",
    "fs/writeFile": "writeFile",
    "fs/getMetadata": "getMetadata",
    "fs/canonicalize": "canonicalize",
    "fs/readDirectory": "readDirectory",
    "fs/createDirectory": "createDirectory",
    "fs/remove": "remove",
    "fs/copy": "copy",
    "fs/walk": "walk",
}
_POLICY_FIELDS = {"inherit", "exclude", "includeOnly", "set", "ignoreDefaultExcludes"}


class RPCError(Exception):
    def __init__(self, code: int, message: str, errno: str | None = None):
        super().__init__(message)
        self.code, self.message, self.errno = code, message, errno


@dataclass
class _Process:
    id: str
    pipe_stdin: bool
    command: object = None
    seq: int = 0
    chunks: list = field(default_factory=list)
    retained: int = 0
    evicted: int = 0
    exited: bool = False
    exit_code: int | None = None
    closed: bool = False
    stdin_open: bool = True
    writes: dict = field(default_factory=dict)
    cond: asyncio.Condition = field(default_factory=asyncio.Condition)
    task: asyncio.Task | None = None


def _policy(value):
    if value is None:
        return None
    if not isinstance(value, dict) or set(value) - _POLICY_FIELDS:
        raise InvalidRequestError("envPolicy has unknown fields")
    if value.get("inherit", "all") not in {"all", "core", "none"}:
        raise InvalidRequestError("envPolicy.inherit is invalid")
    for name in ("exclude", "includeOnly"):
        patterns = value.get(name, [])
        if not isinstance(patterns, list) or len(patterns) > 128:
            raise InvalidRequestError(f"envPolicy.{name} is invalid")
        for pattern in patterns:
            text(pattern, f"envPolicy.{name}", limit=256)
    if "set" in value and value["set"] is not None:
        environment(value["set"], "envPolicy.set")
    if not isinstance(value.get("ignoreDefaultExcludes", False), bool):
        raise InvalidRequestError("envPolicy.ignoreDefaultExcludes must be a boolean")
    return value


class CodexSession:
    """One multiplexed session; closing it ends its processes and snapshots."""

    def __init__(self, server, ws):
        self.server, self.ws = server, ws
        self.host = server.host
        self.session_id = uuid.uuid4().hex
        self.initialize_seen = self.ready = False
        self.processes: dict[str, _Process] = {}
        self.handles: dict[str, tuple[str, int]] = {}
        # Private snapshot copies: the runtime area first, then the guest tmp.
        self.snapshot_roots = [
            f"/koder-runtime/snapshots/{self.session_id}",
            f"/tmp/.koder-external/{self.session_id}",
        ]
        self._send_lock = asyncio.Lock()
        self._open_lock = asyncio.Lock()
        self._rpc_tasks: set[asyncio.Task] = set()

    async def send(self, value) -> None:
        async with self._send_lock:
            if not self.ws.closed:
                await self.ws.send_str(json.dumps(value))

    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 10
        try:
            while True:
                timeout = None if self.ready else max(0, deadline - loop.time())
                try:
                    message = await asyncio.wait_for(self.ws.receive(), timeout)
                except TimeoutError:
                    return
                if message.type != WSMsgType.TEXT:
                    return
                try:
                    envelope = json.loads(message.data)
                except ValueError:
                    return
                if not isinstance(envelope, dict):
                    return
                if not self.ready:
                    await self._dispatch(envelope)
                    continue
                if len(self._rpc_tasks) >= MAX_PENDING_REQUESTS:
                    request_id = envelope.get("id")
                    if "id" in envelope and request_id is not None:
                        await self._error(
                            request_id, RPCError(BACKEND, "too many concurrent requests")
                        )
                    continue
                task = asyncio.create_task(self._dispatch(envelope), name="codex-rpc")
                self._rpc_tasks.add(task)
                task.add_done_callback(self._rpc_tasks.discard)
        finally:
            await self.close()

    async def _dispatch(self, envelope) -> None:
        request_id = envelope.get("id")
        has_id = "id" in envelope and request_id is not None
        method = envelope.get("method")
        params = envelope.get("params")
        valid_id = not has_id or (
            (isinstance(request_id, str) and len(request_id) <= 256)
            or (type(request_id) is int and abs(request_id) <= 2**53 - 1)
        )
        if (
            not valid_id
            or not isinstance(method, str)
            or not isinstance(params, (dict, type(None)))
        ):
            if has_id and valid_id:
                await self._error(
                    request_id, RPCError(INVALID_ENVELOPE, "invalid request envelope")
                )
            return
        params = params or {}
        if not has_id:
            if method == "initialized" and self.initialize_seen:
                self.ready = True
            return
        try:
            result = await self._call(method, params)
        except RPCError as error:
            await self._error(request_id, error)
            return
        except InvalidRequestError as error:
            await self._error(request_id, RPCError(INVALID_PARAMS, str(error)))
            return
        except Exception as error:
            await self._error(request_id, RPCError(BACKEND, type(error).__name__))
            return
        if callable(result):
            # process/start: the response precedes that process's notifications.
            await self.send({"id": request_id, "result": result.response})
            result()
        else:
            await self.send({"id": request_id, "result": result})

    async def _error(self, request_id, error: RPCError) -> None:
        detail = {"code": error.code, "message": error.message}
        if error.errno:
            detail["data"] = {"code": error.errno}
        await self.send({"id": request_id, "error": detail})

    async def _call(self, method: str, params: dict):
        if method == "initialize":
            if self.initialize_seen or params.get("resumeSessionId") is not None:
                raise RPCError(INVALID_PARAMS, "reinitialization and resume are unsupported")
            name = params.get("clientName")
            if not isinstance(name, str) or not name or len(name.encode()) > 256:
                raise RPCError(INVALID_PARAMS, "clientName must be a nonempty string")
            self.initialize_seen = True
            return {"sessionId": self.session_id, "environmentInfo": self.environment_info()}
        if not self.ready:
            raise RPCError(NOT_INITIALIZED, "session is not initialized")
        if method == "environment/info":
            return self.environment_info()
        if method == "environment/status":
            return {"status": "ready"}
        if method == "process/start":
            return await self._start(params)
        if method in {"process/read", "process/write", "process/signal", "process/terminate"}:
            return await getattr(self, "_" + method.split("/")[1])(params)
        if method in FS_METHODS:
            return await self._fs(FS_METHODS[method], params)
        if method in {"fs/open", "fs/readBlock", "fs/close"}:
            return await getattr(self, "_" + method.split("/")[1].lower())(params)
        raise RPCError(UNSUPPORTED, f"unsupported method {method}")

    def environment_info(self) -> dict:
        from koder_agent.version import resolve_package_version_info

        return {
            "shell": {"name": "bash", "path": "/bin/bash"},
            "executorVersion": f"koder-{resolve_package_version_info()[0]}",
            "cwd": file_uri(self.host.default_cwd),
            "userHomeDir": file_uri(self.host.home),
            "platformOs": "linux",
            "temporaryDirectories": [file_uri("/tmp")],
            "tempDir": file_uri("/tmp"),
            "capabilities": {},
        }

    # --- processes -------------------------------------------------------------

    async def _start(self, params):
        process_id = params.get("processId")
        if not isinstance(process_id, str) or not process_id or len(process_id.encode()) > 256:
            raise RPCError(INVALID_PARAMS, "processId must be a nonempty string")
        if process_id in self.processes:
            raise RPCError(INVALID_PARAMS, "processId is already in use")
        if len(self.processes) >= MAX_PROCESS_HANDLES:
            raise RPCError(BACKEND, "too many process handles in this session")
        if params.get("tty") is not False:
            raise RPCError(INVALID_PARAMS, "only tty:false is supported")
        if params.get("shellSnapshot") is not None:
            raise RPCError(INVALID_PARAMS, "shell snapshots are unsupported")
        if "managedNetwork" in params or "networkProxy" in params:
            raise RPCError(INVALID_PARAMS, "managed networking is unsupported")
        if params.get("enforceManagedNetwork") is True:
            raise RPCError(INVALID_PARAMS, "managed networking is unsupported")
        sandbox = params.get("sandbox")
        if sandbox is not None and (
            not isinstance(sandbox, dict)
            or not isinstance(sandbox.get("permissions"), dict)
            or sandbox["permissions"].get("type") != "disabled"
        ):
            raise RPCError(INVALID_PARAMS, "only a disabled Codex sandbox is supported")
        argv = params.get("argv")
        if (
            not isinstance(argv, list)
            or not 1 <= len(argv) <= 1024
            or not all(isinstance(item, str) and "\0" not in item for item in argv)
            or not argv[0]
            or sum(len(item.encode()) + 1 for item in argv) > 65536
        ):
            raise RPCError(INVALID_PARAMS, "argv is invalid")
        arg0 = params.get("arg0")
        if arg0 is not None:
            text(arg0, "arg0", limit=65536)
        pipe = params.get("pipeStdin", False)
        if not isinstance(pipe, bool):
            raise RPCError(INVALID_PARAMS, "pipeStdin must be a boolean")
        env = environment(params.get("env", {}))
        policy = _policy(params.get("envPolicy"))
        cwd = file_path(params.get("cwd"))
        process = _Process(process_id, pipe)
        self.processes[process_id] = process
        spec = {"argv": argv, "arg0": arg0, "cwd": cwd, "env": env, "policy": policy, "stdin": pipe}
        try:
            process.command = await self.server.launch(spec)
        except GuestStartError:
            process.command = None
        except asyncio.CancelledError:
            self.processes.pop(process_id, None)
            raise

        def begin():
            process.task = asyncio.create_task(self._follow(process), name="codex-process")

        begin.response = {"processId": process_id, "sandboxType": "none"}
        return begin

    async def _notify(self, process: _Process, method: str, **params) -> None:
        process.seq += 1
        await self.send(
            {"method": method, "params": {"processId": process.id, "seq": process.seq, **params}}
        )

    async def _follow(self, process: _Process) -> None:
        command = process.command
        try:
            if command is None:
                process.exit_code = 125
            else:
                while True:
                    kind, value = await command.events.get()
                    if kind in {"stdout", "stderr"}:
                        await self._notify(
                            process,
                            "process/output",
                            stream=kind,
                            chunk=base64.b64encode(value).decode(),
                        )
                        process.chunks.append((process.seq, kind, value))
                        process.retained += len(value)
                        while (
                            process.retained > REPLAY_BYTES
                            or len(process.chunks) > MAX_CHUNKS_PER_PROCESS
                        ) and len(process.chunks) > 1:
                            seq, _, evicted = process.chunks.pop(0)
                            process.retained -= len(evicted)
                            process.evicted = seq
                        # Enforce session-wide 8 MiB replay buffer ceiling across all processes.
                        while (
                            sum(p.retained for p in self.processes.values())
                            > MAX_SESSION_REPLAY_BYTES
                        ):
                            candidates = [p for p in self.processes.values() if len(p.chunks) > 1]
                            if not candidates:
                                break
                            victim = max(candidates, key=lambda p: p.retained)
                            seq, _, evicted = victim.chunks.pop(0)
                            victim.retained -= len(evicted)
                            victim.evicted = seq
                        async with process.cond:
                            process.cond.notify_all()
                    elif kind == "stdin_closed":
                        process.stdin_open = False
                    elif kind == "exit":
                        signal = value.get("signal")
                        process.exit_code = (
                            125
                            if value.get("lost")
                            else 128 + signal
                            if signal
                            else value["exitCode"]
                        )
                        break
            process.stdin_open, process.exited = False, True
            await self._notify(
                process, "process/exited", exitCode=process.exit_code, sandboxDenied=False
            )
            process.closed = True
            await self._notify(process, "process/closed")
        finally:
            process.exited = True
            async with process.cond:
                process.cond.notify_all()
            if command is not None:
                await self.server.release(command)

    def _process(self, params) -> _Process:
        process = self.processes.get(params.get("processId"))
        if process is None:
            raise RPCError(INVALID_PARAMS, "unknown process")
        return process

    async def _read(self, params):
        process = self._process(params)
        after = integral(params.get("afterSeq", 0), 0, 2**53 - 1, "afterSeq")
        limit = integral(params.get("maxBytes", 1 << 20), 0, 16 << 20, "maxBytes")
        wait = integral(params.get("waitMs", 0), 0, 30000, "waitMs")
        if wait and not process.closed and not any(seq > after for seq, _, _ in process.chunks):
            with suppress(TimeoutError):
                async with process.cond:
                    if not process.closed and not any(seq > after for seq, _, _ in process.chunks):
                        await asyncio.wait_for(process.cond.wait(), wait / 1000)
        chunks, size = [], 0
        for seq, stream, data in process.chunks:
            if seq <= after:
                continue
            if chunks and size + len(data) > limit:
                break
            chunks.append({"seq": seq, "stream": stream, "chunk": base64.b64encode(data).decode()})
            size += len(data)
        complete = not chunks or chunks[-1]["seq"] == process.chunks[-1][0]
        next_seq = (process.seq + 1) if complete else chunks[-1]["seq"] + 1
        return {
            "chunks": chunks,
            "nextSeq": max(next_seq, after + 1),
            "exited": process.exited,
            "exitCode": process.exit_code,
            "closed": process.closed,
            "sandboxDenied": False,
            "failure": "earlier output was evicted from the replay window"
            if after < process.evicted
            else None,
        }

    async def _write(self, params):
        process = self.processes.get(params.get("processId"))
        if process is None:
            return {"status": "unknownProcess"}
        write_id = params.get("writeId")
        if not isinstance(write_id, str) or not write_id or len(write_id.encode()) > 256:
            raise RPCError(INVALID_PARAMS, "writeId must be a nonempty string")
        data = canonical_base64(params.get("chunk"), limit=32768)
        if not process.pipe_stdin or not process.stdin_open or process.exited:
            return {"status": "stdinClosed"}
        if write_id in process.writes:
            if process.writes[write_id] != data:
                raise RPCError(INVALID_PARAMS, "writeId was reused with different bytes")
            return {"status": "accepted"}
        if len(process.writes) >= MAX_WRITE_IDS:
            raise RPCError(BACKEND, "writeId retention limit reached for this process")
        process.writes[write_id] = data
        await process.command.write(data)
        return {"status": "accepted"}

    async def _signal(self, params):
        if params.get("signal") != "interrupt":
            raise RPCError(INVALID_PARAMS, "only the interrupt signal is supported")
        process = self.processes.get(params.get("processId"))
        if process is not None and not process.exited and process.command is not None:
            await process.command.signal(2)
        return {}

    async def _terminate(self, params):
        process = self.processes.get(params.get("processId"))
        running = process is not None and not process.exited
        if running and process.command is not None:
            await process.command.signal(9)
        return {"running": running}

    # --- filesystem ------------------------------------------------------------

    async def _guest(self, request: dict) -> dict:
        reply = await run_fs(
            self.host.backend_control, self.host.workspace, self.host.root, request
        )
        if "error" in reply:
            error = reply["error"]
            code = {"notfound": NOT_FOUND, "invalid": INVALID_ENVELOPE, "unsupported": UNSUPPORTED}
            raise RPCError(
                code.get(error.get("kind"), BACKEND),
                "filesystem operation failed",
                error.get("code"),
            )
        return reply["ok"]

    def _follow_flag(self, params) -> bool:
        value = params.get("followSymlinks", True)
        if not isinstance(value, bool):
            raise RPCError(INVALID_PARAMS, "followSymlinks must be a boolean")
        return value

    def _protection_context(self) -> dict:
        from koder_agent.harness.sandbox.policy import (
            DEFAULT_PROTECTED_PATHS,
            DEFAULT_SENSITIVE_DENY_WRITE,
        )

        runtime = getattr(self.host, "runtime", None)
        policy = getattr(runtime, "policy", None) if runtime is not None else None
        protected_rel = getattr(policy, "protected_paths", None) or DEFAULT_PROTECTED_PATHS
        deny_write = getattr(policy, "deny_write", None) or DEFAULT_SENSITIVE_DENY_WRITE

        bases: list[str] = []
        for candidate in (
            getattr(self.host, "default_cwd", None),
            getattr(self.host, "root", None),
        ):
            if candidate and str(candidate) not in bases:
                bases.append(str(candidate))
        ro_mounts: list[str] = []
        for mount in getattr(self.host, "mounts", []):
            if not isinstance(mount, dict):
                continue
            if mount.get("mode") == "ro" and mount.get("guestPath"):
                ro_mounts.append(str(mount["guestPath"]))
            for preserved in mount.get("preservedPaths") or ():
                if preserved and str(preserved) not in bases:
                    bases.append(str(preserved))
        roots = [base.rstrip("/") + "/" + rel for base in bases for rel in protected_rel]
        return {
            "protectedRoots": roots,
            "protectedGlobs": list(deny_write),
            "readOnlyMounts": ro_mounts,
            "snapshotRoots": list(self.snapshot_roots),
        }

    async def _fs(self, op: str, params):
        request = {"op": op}
        if op in {"writeFile", "createDirectory", "remove", "copy"}:
            request.update(self._protection_context())
        if op == "copy":
            request["sourcePath"] = file_path(params.get("sourcePath"))
            request["destinationPath"] = file_path(params.get("destinationPath"))
            if not isinstance(params.get("recursive"), bool):
                raise RPCError(INVALID_PARAMS, "recursive must be a boolean")
            request["recursive"] = params["recursive"]
        else:
            request["path"] = file_path(params.get("path"))
            request["followSymlinks"] = self._follow_flag(params)
        if op == "writeFile":
            data = canonical_base64(params.get("dataBase64"), limit=MAX_WRITE_FILE_BYTES)
            request["dataBase64"] = base64.b64encode(data).decode()
        for flag in ("recursive", "force"):
            if op in {"createDirectory", "remove"} and flag in params:
                if not isinstance(params[flag], bool):
                    raise RPCError(INVALID_PARAMS, f"{flag} must be a boolean")
                request[flag] = params[flag]
        if op == "walk":
            options = params.get("options")
            if not isinstance(options, dict):
                raise RPCError(INVALID_PARAMS, "options are required")
            walk_caps = {
                "maxDepth": MAX_WALK_DEPTH,
                "maxDirectories": MAX_WALK_DIRECTORIES,
                "maxEntries": MAX_WALK_ENTRIES,
            }
            request["options"] = {
                name: integral(options.get(name), 0, cap, name) for name, cap in walk_caps.items()
            }
            for name in ("followDirectorySymlinks", "pruneHiddenDirectories"):
                value = options.get(name, False)
                if not isinstance(value, bool):
                    raise RPCError(INVALID_PARAMS, f"{name} must be a boolean")
                request["options"][name] = value
        result = await self._guest(request)
        if op == "canonicalize":
            return {"path": file_uri(result["path"])}
        if op == "walk":
            return {
                "entries": [
                    {"path": file_uri(entry["path"]), "kind": entry["kind"]}
                    for entry in result["entries"]
                ],
                "errors": [
                    {"path": file_uri(item["path"]), "message": item["message"]}
                    for item in result["errors"]
                ],
                "truncated": result["truncated"],
            }
        return result

    def _handle(self, params) -> str:
        handle = params.get("handleId")
        if not isinstance(handle, str) or not handle or len(handle.encode()) > 32:
            raise RPCError(INVALID_PARAMS, "handleId must be a short nonempty string")
        return handle

    async def _open(self, params):
        handle = self._handle(params)
        path = file_path(params.get("path"))
        async with self._open_lock:
            if handle in self.handles:
                raise RPCError(INVALID_PARAMS, "handleId is already open")
            if len(self.handles) >= MAX_HANDLES:
                raise RPCError(INVALID_PARAMS, "too many open handles")
            used = sum(size for _, size in self.handles.values())
            result = await self._guest(
                {
                    "op": "open",
                    "path": path,
                    "roots": self.snapshot_roots,
                    "name": hashlib.sha256(handle.encode()).hexdigest(),
                    "remaining": SNAPSHOT_BYTES - used,
                }
            )
            self.handles[handle] = (result["snapshot"], result["size"])
        return {"handleId": handle}

    async def _readblock(self, params):
        handle = self._handle(params)
        if handle not in self.handles:
            raise RPCError(INVALID_PARAMS, "unknown handle")
        offset = integral(params.get("offset"), 0, 2**53 - 1, "offset")
        length = integral(params.get("len"), 0, 8 * 1024 * 1024, "len")
        return await self._guest(
            {
                "op": "readBlock",
                "snapshot": self.handles[handle][0],
                "offset": offset,
                "len": length,
            }
        )

    async def _close(self, params):
        handle = self._handle(params)
        entry = self.handles.pop(handle, None)
        if entry is not None:
            await self._guest({"op": "close", "snapshot": entry[0]})
        return {}

    async def close(self) -> None:
        tasks = list(self._rpc_tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        # Hand every command to owned cleanup first, so a cancelled handler leaks none.
        for process in self.processes.values():
            if process.command is not None:
                self.server.dispose(process.command, process.task)
        if self.handles:
            self.handles.clear()
            for root in self.snapshot_roots:
                with suppress(Exception):
                    await self._guest({"op": "remove", "path": root})
        if not self.ws.closed:
            await self.ws.close()

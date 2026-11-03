"""Owned copies for one explicit workspace-to-host MCP call and its return."""

from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import inspect
import json
import math
import os
import shutil
import stat
import time
import uuid
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from typing import Any

from mcp.types import BlobResourceContents, CallToolResult, EmbeddedResource, TextContent

from koder_agent.mcp.file_adapters import FileAdapter, validate_adapter_id
from koder_agent.utils.async_tasks import await_owned_task, run_sync_owned

from .artifacts import ArtifactLimits, MCPArtifactStore
from .audit import AuditEvent
from .content import MAX_ARTIFACT_BYTES, MAX_ARTIFACTS
from .workspace_io import _candidate_bytes, _stage_candidate

MAX_BRIDGE_CALLS = 128
_IDENTITY = {"runtime_id", "session_id", "node_id", "generation"}
_RECEIVER = {"server", "tool", "public_tool", "config_digest"}


class FileBridgeError(RuntimeError):
    """Inspect the bridge receipt; an MCP effect must never be replayed implicitly."""

    unsafe_to_replay = True


def _hex(value, length):
    return (
        isinstance(value, str)
        and len(value) == length
        and all(char in "0123456789abcdef" for char in value)
    )


def _json(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def _digest(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _field(value, path):
    for key in path:
        if not isinstance(value, dict) or key not in value:
            raise FileBridgeError("registered MCP output field is missing")
        value = value[key]
    return value


def _set_field(arguments, path, value):
    for key in path[:-1]:
        child = arguments.setdefault(key, {})
        if not isinstance(child, dict):
            raise ValueError("MCP arguments conflict with a registered file field")
        arguments = child
    if path[-1] in arguments:
        raise ValueError("bound MCP file fields must be supplied through sources, not arguments")
    arguments[path[-1]] = value


def _metadata(data, **values):
    return {**values, "sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}


def _validate_content(value):
    if (
        not isinstance(value, dict)
        or not _hex(value.get("sha256"), 64)
        or type(value.get("size")) is not int
        or not 0 <= value["size"] <= MAX_ARTIFACT_BYTES
    ):
        raise ValueError("invalid MCP bridge content version")


def validate_bridge_calls(records):
    """Validate metadata only; saved receipts never authorize a new host call."""
    if not isinstance(records, list) or len(records) > MAX_BRIDGE_CALLS:
        raise ValueError("invalid MCP bridge ledger")
    seen = set()
    total = 0
    for record in records:
        if (
            not isinstance(record, dict)
            or not _hex(record.get("id"), 32)
            or record["id"] in seen
            or not isinstance(record.get("identity"), dict)
            or set(record["identity"]) != _IDENTITY
            or any(
                not isinstance(v, str) or not v or len(v) > 256 for v in record["identity"].values()
            )
            or type(record.get("epoch")) is not int
            or record["epoch"] < 0
            or not isinstance(record.get("receiver"), dict)
            or set(record["receiver"]) != _RECEIVER
            or any(
                not isinstance(v, str) or not v or len(v) > 256 for v in record["receiver"].values()
            )
            or not _hex(record["receiver"]["config_digest"], 64)
            or not _hex(record.get("arguments_digest"), 64)
            or not _hex(record.get("binding_digest"), 64)
            or record.get("call_outcome") not in {"not_started", "unknown", "success", "error"}
            or record.get("return_transfer_outcome")
            not in {"not_started", "ready", "blocked", "transferring", "complete", "unknown"}
            or record.get("cleanup_outcome") not in {"not_started", "complete", "unknown"}
            or not isinstance(record.get("sources"), dict)
            or not 1 <= len(record["sources"]) <= 16
            or not isinstance(record.get("outputs"), list)
            or len(record["outputs"]) > 16
            or not isinstance(record.get("returned_artifacts"), list)
        ):
            raise ValueError("invalid MCP bridge call receipt")
        validate_adapter_id(record.get("adapter_id"))
        if (
            not isinstance(record.get("adapter"), dict)
            or record["adapter"].get("id") != record["adapter_id"]
            or _digest(record["adapter"]) != record.get("adapter_digest")
        ):
            raise ValueError("invalid MCP bridge adapter binding")
        if record["binding_digest"] != _digest(
            {
                "receiver": record["receiver"],
                "adapter": record["adapter"],
                "sources": record["sources"],
            }
        ):
            raise ValueError("invalid MCP bridge source/receiver binding")
        for name in ("created_at", "expires_at"):
            if type(record.get(name)) not in (int, float) or not math.isfinite(record[name]):
                raise ValueError("invalid MCP bridge deadline")
        if record["expires_at"] <= record["created_at"]:
            raise ValueError("invalid MCP bridge lifetime")
        for source in record["sources"].values():
            _validate_content(source)
            if source.get("identity") != record["identity"] or not _hex(source.get("id"), 32):
                raise ValueError("MCP bridge source belongs to another owner")
        for index, output in enumerate(record["outputs"]):
            _validate_content(output)
            if output.get("index") != index or not isinstance(output.get("mime"), str):
                raise ValueError("invalid MCP bridge output manifest")
        if record.get("result") is not None:
            _validate_content(record["result"])
        total += sum(item["size"] for item in record["sources"].values())
        total += sum(item["size"] for item in record["outputs"])
        total += (record.get("result") or {}).get("size", 0)
        if (
            record["return_transfer_outcome"] in {"ready", "blocked", "transferring", "complete"}
            and record.get("result") is None
        ):
            raise ValueError("MCP bridge return has no frozen result")
        seen.add(record["id"])
    if total > MAX_ARTIFACT_BYTES:
        raise ValueError("MCP bridge retained content exceeds its byte limit")


class _CopyArea:
    def __init__(self, root):
        self.root = root
        self.descriptors = {}
        self.root_fd = None
        self.identity = None

    def create(self):
        self.root.mkdir(mode=0o700, exist_ok=False)
        self.identity = self.root.lstat()
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        try:
            self.root_fd = os.open(self.root, flags)
            opened = os.fstat(self.root_fd)
            if (opened.st_dev, opened.st_ino) != (self.identity.st_dev, self.identity.st_ino):
                raise FileBridgeError("MCP bridge copy directory identity changed")
            for name in ("input", "work", "output"):
                os.mkdir(name, mode=0o700, dir_fd=self.root_fd)
                self.descriptors[name] = os.open(name, flags, dir_fd=self.root_fd)
        except BaseException:
            self.close()
            raise

    def path(self, folder, name):
        return str(self.root / folder / name)

    def validate(self):
        current = self.root.lstat()
        if (current.st_dev, current.st_ino) != (self.identity.st_dev, self.identity.st_ino):
            raise FileBridgeError("MCP bridge copy directory identity changed")
        for name, descriptor in self.descriptors.items():
            pinned = os.fstat(descriptor)
            current = os.stat(name, dir_fd=self.root_fd, follow_symlinks=False)
            if (current.st_dev, current.st_ino) != (pinned.st_dev, pinned.st_ino):
                raise FileBridgeError("MCP bridge private directory was replaced")

    def write(self, folder, name, data, writable):
        fd = os.open(
            name,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600,
            dir_fd=self.descriptors[folder],
        )
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            os.fchmod(stream.fileno(), 0o600 if writable else 0o400)

    def read(self, folder, name, maximum):
        self.validate()
        parent = self.descriptors[folder]
        fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        with os.fdopen(fd, "rb") as stream:
            before = os.fstat(stream.fileno())
            if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or before.st_size > maximum:
                raise FileBridgeError("MCP bridge output must be a bounded, unlinked regular file")
            data = stream.read(maximum + 1)
            after = os.fstat(stream.fileno())
            current = os.stat(name, dir_fd=parent, follow_symlinks=False)

        def version(value):
            return (
                value.st_dev,
                value.st_ino,
                value.st_size,
                value.st_mtime_ns,
                value.st_ctime_ns,
            )

        if (
            len(data) > maximum
            or version(before) != version(after)
            or version(after) != version(current)
        ):
            raise FileBridgeError("MCP bridge file changed while its content was captured")
        return data

    def close(self):
        for fd in self.descriptors.values():
            os.close(fd)
        self.descriptors.clear()
        if self.root_fd is not None:
            os.close(self.root_fd)
            self.root_fd = None

    def cleanup(self):
        try:
            if self.identity is None:
                return
            current = self.root.lstat()
            if (current.st_dev, current.st_ino) != (self.identity.st_dev, self.identity.st_ino):
                raise FileBridgeError("MCP bridge copy directory identity changed")
            shutil.rmtree(self.root)
        finally:
            self.close()


@dataclass
class PreparedBridgeCall:
    call_id: str
    arguments: dict
    admission: Any
    record: dict
    adapter: FileAdapter
    _area: _CopyArea | None
    _source_paths: dict
    _output_paths: dict
    _receiver_check: Any = None
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class MCPFileBridge:
    """A bound file operation, not a host server or an OS confinement boundary."""

    def __init__(self, runtime, authorize, limits=None):
        self.runtime, self.authorize = runtime, authorize
        self.owner, self.files = runtime.control, runtime.files
        if self.owner is None or self.files is None:
            raise ValueError("MCP bridge requires a prepared version 1 workspace")
        self.limits = limits or ArtifactLimits()
        if self.limits.timeout_seconds is None:
            raise ValueError("MCP bridge operations require a finite deadline")
        self.data_root = runtime.data_root / "mcp-file-bridge"
        self._calls = {}
        self._receive_locks = {}

    @property
    def copy_root(self):
        return self.data_root / "copies"

    async def initialize(self):
        """Create the private copy root before a configured host server connects."""
        self._current()

        def create():
            self.runtime.data_root.mkdir(parents=True, mode=0o700, exist_ok=True)
            flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
            descriptor = os.open(self.runtime.data_root, flags)
            try:
                for name in ("mcp-file-bridge", "copies"):
                    try:
                        os.mkdir(name, mode=0o700, dir_fd=descriptor)
                    except FileExistsError:
                        pass
                    child = os.open(name, flags, dir_fd=descriptor)
                    os.close(descriptor)
                    descriptor = child
                    os.fchmod(descriptor, 0o700)
            finally:
                os.close(descriptor)

        try:
            await run_sync_owned(create)
        except OSError as error:
            raise FileBridgeError(
                "MCP bridge copy root must be a private directory, not a link"
            ) from error
        self._current()
        return self.copy_root

    def _current(self, admission=None):
        if self.runtime.control is not self.owner or self.runtime.files is not self.files:
            raise PermissionError("MCP bridge belongs to a retired workspace")
        if admission is not None:
            self.owner.recheck(admission)

    def _record(self, identifier):
        if not _hex(identifier, 32):
            raise KeyError("unknown MCP bridge call")
        self._current()
        record = next(
            (item for item in self.files.content.bridge_calls if item["id"] == identifier), None
        )
        if record is None:
            raise KeyError("unknown MCP bridge call")
        if record["identity"] != asdict(self.owner.identity):
            raise PermissionError("MCP bridge call belongs to another owner or generation")
        if time.time() >= record["expires_at"]:
            raise PermissionError("MCP bridge call has expired")
        return record

    async def _persist(self):
        self._current()
        try:
            await self.files._persist_content()
        except BaseException:
            self.owner.revoke_access("bridge_persistence_failed")
            raise
        self._current()

    async def _event(self, record, kind, result):
        await self.owner.audit.emit(
            AuditEvent(
                kind,
                self.owner.identity.owner_id,
                self.owner.identity.generation,
                str(self.owner.phase),
                self.owner.epoch,
                result,
                operation_id=record["id"],
                path_digest=record["binding_digest"],
                file_count=len(record["sources"]),
                request_bytes=sum(item["size"] for item in record["sources"].values()),
                scope="host-mcp-file-bridge",
                reason="cooperative_private_copies",
            )
        )

    async def _authorize(self, operation, record):
        if self.authorize is None:
            return False
        return await self.authorize(operation, deepcopy(record)) is not False

    def _check_call(self, call):
        if (
            self._calls.get(call.call_id) is not call
            or self._record(call.call_id) is not call.record
        ):
            raise PermissionError("MCP bridge call is not owned by this operation")
        self._current(call.admission)
        if (
            self.owner.plan.policy_digest != call.record["policy_digest"]
            or self.owner.plan.authority_digest != call.record["authority_digest"]
        ):
            raise PermissionError("MCP bridge workspace authority changed")
        if _digest(call.arguments) != call.record["arguments_digest"]:
            raise PermissionError("MCP bridge arguments changed after preparation")
        if _digest(asdict(call.adapter)) != call.record["adapter_digest"]:
            raise PermissionError("MCP bridge adapter changed after preparation")

    async def _receiver_current(self, call):
        if call._receiver_check is not None:
            result = call._receiver_check()
            if inspect.isawaitable(result):
                result = await result
            if result is False:
                raise PermissionError("MCP bridge receiver binding changed")
        self._check_call(call)

    async def prepare(self, adapter, *, receiver, sources, arguments, recheck_receiver=None):
        """Freeze source versions and plan paths without exposing data to the receiver."""
        if not isinstance(adapter, FileAdapter) or not isinstance(arguments, dict):
            raise ValueError("MCP bridge requires its registered adapter and object arguments")
        if (
            not isinstance(receiver, dict)
            or set(receiver) != _RECEIVER
            or receiver["tool"] != adapter.tool_name
        ):
            raise ValueError("MCP bridge receiver does not match the registered tool")
        if not isinstance(sources, dict) or set(sources) != {item.name for item in adapter.inputs}:
            raise ValueError("MCP bridge sources must exactly match registered inputs")
        if max(len(adapter.inputs), len(adapter.outputs)) > self.limits.max_files:
            raise FileBridgeError("MCP bridge exceeds its file count limit")
        if len(self.files.content.bridge_calls) >= MAX_BRIDGE_CALLS:
            raise FileBridgeError("MCP bridge receipt capacity reached")
        admission = self.owner.capture()
        self._current(admission)
        await self.initialize()
        self._current(admission)
        identifier = uuid.uuid4().hex
        now = time.time()
        expiry = min(
            now + (self.limits.ttl_seconds or self.limits.timeout_seconds),
            self.owner.absolute_expires_at or float("inf"),
        )
        records, bodies = {}, {}
        store = self.runtime.output_artifacts()
        async with asyncio.timeout(self.limits.timeout_seconds):
            for entry in adapter.inputs:
                source = sources[entry.name]
                if not isinstance(source, dict) or set(source) not in ({"path"}, {"artifact_id"}):
                    raise ValueError("MCP bridge source requires one workspace path or artifact ID")
                if "path" in source:
                    captured = await store.capture(
                        source["path"],
                        producer={
                            "kind": "tool",
                            "name": "MCP bridge capture for " + receiver["public_tool"],
                            "operation_id": identifier,
                        },
                    )
                    source_id = captured["id"]
                else:
                    source_id = source["artifact_id"]
                metadata, data = await store.read_captured(source_id)
                self._current(admission)
                if metadata["identity"] != asdict(admission.identity):
                    raise PermissionError("MCP bridge input belongs to another workspace")
                if (
                    len(data) > self.limits.max_file_bytes
                    or sum(map(len, bodies.values())) + len(data) > self.limits.max_batch_bytes
                ):
                    raise FileBridgeError("MCP bridge sources exceed the file or batch limit")
                if entry.encoding == "utf8" or entry.text_only:
                    data.decode("utf-8", errors="strict")
                records[entry.name] = {
                    key: deepcopy(metadata[key])
                    for key in ("id", "path", "identity", "sha256", "size", "mime", "expires_at")
                }
                if metadata["expires_at"] is not None:
                    expiry = min(expiry, metadata["expires_at"])
                bodies[entry.name] = data
            async with self.files.snapshot_scope():
                self._capacity(sum(item["size"] for item in records.values()))
                actual = deepcopy(arguments)
                planned_root = self.copy_root / identifier
                source_paths, output_paths = {}, {}
                try:
                    for entry in adapter.inputs:
                        data = bodies[entry.name]
                        if entry.encoding == "path":
                            folder = "work" if entry.writable else "input"
                            source_paths[entry.name] = (folder, entry.name)
                            value = str(planned_root / folder / entry.name)
                        else:
                            value = (
                                data.decode("utf-8")
                                if entry.encoding == "utf8"
                                else base64.b64encode(data).decode("ascii")
                            )
                        _set_field(actual, entry.parameter, value)
                    for entry in adapter.outputs:
                        if entry.parameter is not None:
                            output_paths[entry.name] = ("output", entry.name)
                            _set_field(
                                actual, entry.parameter, str(planned_root / "output" / entry.name)
                            )
                        elif entry.source_input is not None:
                            output_paths[entry.name] = source_paths[entry.source_input]
                    if len(_json(actual).encode()) > self.limits.max_batch_bytes * 2:
                        raise FileBridgeError("MCP bridge arguments exceed their encoded limit")
                    record = {
                        "id": identifier,
                        "identity": asdict(admission.identity),
                        "epoch": admission.epoch,
                        "policy_digest": self.owner.plan.policy_digest,
                        "authority_digest": self.owner.plan.authority_digest,
                        "adapter_id": adapter.id,
                        "adapter": asdict(adapter),
                        "adapter_digest": _digest(asdict(adapter)),
                        "receiver": deepcopy(receiver),
                        "sources": records,
                        "arguments_digest": _digest(actual),
                        "binding_digest": _digest(
                            {"receiver": receiver, "adapter": asdict(adapter), "sources": records}
                        ),
                        "created_at": now,
                        "expires_at": expiry,
                        "call_outcome": "not_started",
                        "return_transfer_outcome": "not_started",
                        "cleanup_outcome": "not_started",
                        "result": None,
                        "outputs": [],
                        "returned_artifacts": [],
                        "boundary": "cooperative-host-copy",
                    }
                    validate_bridge_calls([*self.files.content.bridge_calls, record])
                    call = PreparedBridgeCall(
                        identifier,
                        actual,
                        admission,
                        record,
                        adapter,
                        None,
                        source_paths,
                        output_paths,
                        recheck_receiver,
                    )
                    self.files.content.bridge_calls.append(record)
                    self._calls[identifier] = call
                    await self._receiver_current(call)
                    await self._persist()
                    return call
                except BaseException:
                    if identifier in self._calls:
                        await self._cleanup(self._calls[identifier])
                    raise

    async def before_send(self, call, *, recheck_target=None):
        """Approve the exact transfer and persist its intent immediately before send."""
        async with call._lock:
            try:
                async with asyncio.timeout(max(0, call.record["expires_at"] - time.time())):
                    await self._receiver_current(call)
                    if call.record["call_outcome"] != "not_started" or call._area is not None:
                        raise FileBridgeError("MCP bridge call cannot be replayed")
                    if not await self._authorize("send", call.record):
                        raise PermissionError("MCP bridge receiver transfer was not authorized")
                    await self._receiver_current(call)
                    store = self.runtime.output_artifacts()
                    bodies = {}
                    for name, source in call.record["sources"].items():
                        metadata, data = await store.read_captured(source["id"])
                        if metadata["sha256"] != source["sha256"] or len(data) != source["size"]:
                            raise PermissionError("MCP bridge source version changed")
                        self._check_call(call)
                        bodies[name] = data
                    await self._receiver_current(call)
                    if recheck_target is not None:
                        await recheck_target()
                    self._check_call(call)
                    call._area = _CopyArea(self.copy_root / call.call_id)
                    await run_sync_owned(call._area.create)
                    for entry in call.adapter.inputs:
                        self._check_call(call)
                        if entry.encoding == "path":
                            folder, name = call._source_paths[entry.name]
                            await run_sync_owned(
                                call._area.write, folder, name, bodies[entry.name], entry.writable
                            )
                            self._check_call(call)
                            copied = await run_sync_owned(
                                call._area.read, folder, name, self.limits.max_file_bytes
                            )
                            if (
                                hashlib.sha256(copied).hexdigest()
                                != call.record["sources"][entry.name]["sha256"]
                            ):
                                raise PermissionError(
                                    "MCP bridge private input changed before delivery"
                                )
                    await self._receiver_current(call)
                    call.record["call_outcome"] = "unknown"
                    await self._persist()
                    await self._event(call.record, "bridge_call", "begin")
                    self._check_call(call)
                    await run_sync_owned(call._area.validate)
                    if recheck_target is not None:
                        await recheck_target()
                    self._check_call(call)
            except BaseException:
                await self._cleanup(call)
                raise

    def _result_directory(self, identifier):
        return self.data_root / "results" / identifier

    def _capacity(self, extra):
        retained = sum(
            sum(source["size"] for source in record["sources"].values())
            + sum(output["size"] for output in record["outputs"])
            + (record.get("result") or {}).get("size", 0)
            for record in self.files.content.bridge_calls
        )
        if retained + extra > MAX_ARTIFACT_BYTES:
            raise FileBridgeError("MCP bridge retained content exceeds its byte limit")

    async def complete(self, call, result):
        """Retain observed results before attempting any workspace return transfer."""
        async with call._lock, asyncio.timeout(max(0, call.record["expires_at"] - time.time())):
            self._check_call(call)
            if call.record["call_outcome"] != "unknown" or call.record["result"] is not None:
                raise FileBridgeError("MCP bridge result was already handled or was not sent")
            result_error = bool(result.model_dump(by_alias=True).get("isError"))
            call.record["call_outcome"] = "error" if result_error else "success"
            async with self.files.snapshot_scope():
                directory = self._result_directory(call.call_id)
                outputs = []
                call.record["outputs"] = outputs
                try:
                    raw = result.model_dump_json(by_alias=True).encode()
                    if len(raw) > self.limits.max_batch_bytes:
                        raise FileBridgeError(
                            "MCP bridge raw result exceeds its retained byte limit"
                        )
                    self._capacity(len(raw))
                    call.record["result"] = _metadata(raw)
                    await self._persist()
                    await run_sync_owned(_stage_candidate, directory / "result.json", raw)
                    if not result_error:
                        structured = result.model_dump(mode="json", by_alias=True).get(
                            "structuredContent"
                        )
                        for entry in call.adapter.outputs:
                            if entry.result_field is not None:
                                value = _field(structured, entry.result_field)
                                if (
                                    not isinstance(value, str)
                                    or len(value) > self.limits.max_file_bytes * 2
                                ):
                                    raise FileBridgeError(
                                        "registered MCP content output is not bounded text/base64"
                                    )
                                try:
                                    data = (
                                        value.encode("utf-8")
                                        if entry.encoding == "utf8"
                                        else base64.b64decode(value, validate=True)
                                    )
                                except (UnicodeError, ValueError, binascii.Error) as error:
                                    raise FileBridgeError(
                                        "registered MCP output encoding is invalid"
                                    ) from error
                            else:
                                data = await run_sync_owned(
                                    call._area.read,
                                    *call._output_paths[entry.name],
                                    self.limits.max_file_bytes,
                                )
                            if (
                                len(data) > self.limits.max_file_bytes
                                or sum(item["size"] for item in outputs) + len(data)
                                > self.limits.max_batch_bytes
                            ):
                                raise FileBridgeError(
                                    "MCP bridge outputs exceed their file or batch limit"
                                )
                            index = len(outputs)
                            self._capacity(len(data))
                            outputs.append(
                                _metadata(
                                    data,
                                    index=index,
                                    name=entry.name,
                                    mime=entry.mime or "application/octet-stream",
                                )
                            )
                            await self._persist()
                            await run_sync_owned(
                                _stage_candidate, directory / f"part-{index}", data
                            )
                    call.record["outputs"] = outputs
                    call.record["return_transfer_outcome"] = (
                        "ready" if not result_error else "not_started"
                    )
                    await self._persist()
                    await self._event(call.record, "bridge_call", call.record["call_outcome"])
                except BaseException as error:
                    error.unsafe_to_replay = True
                    call.record["outputs"] = outputs
                    call.record["return_transfer_outcome"] = "unknown"
                    await self._persist()
                    raise
                finally:
                    await self._cleanup(call)
        return await self.receive(call.call_id) if not result_error else result

    async def _cleanup(self, call):
        if call.record["cleanup_outcome"] == "complete":
            return
        try:
            if call._area is not None:
                await await_owned_task(asyncio.create_task(run_sync_owned(call._area.cleanup)))
        except BaseException:
            call.record["cleanup_outcome"] = "unknown"
            await self._persist()
            raise
        else:
            call.record["cleanup_outcome"] = "complete"
            self._calls.pop(call.call_id, None)
            await self._persist()

    async def fail(self, call, error):
        """Record uncertainty without erasing a result already observed successfully."""
        error.unsafe_to_replay = True
        async with call._lock:
            if call.record["call_outcome"] == "unknown":
                call.record["return_transfer_outcome"] = "unknown"
            try:
                await self._persist()
            finally:
                await self._cleanup(call)

    async def _frozen_result(self, record):
        directory = self._result_directory(record["id"])
        raw = await run_sync_owned(_candidate_bytes, directory / "result.json", record["result"])
        result = CallToolResult.model_validate_json(raw)
        structured = deepcopy(
            result.model_dump(mode="json", by_alias=True).get("structuredContent")
        )
        resources = []
        for item in record["outputs"]:
            data = await run_sync_owned(_candidate_bytes, directory / f"part-{item['index']}", item)
            resources.append(
                EmbeddedResource(
                    type="resource",
                    resource=BlobResourceContents(
                        uri=f"koder-bridge://{record['id']}/{item['name']}",
                        mimeType=item["mime"],
                        blob=base64.b64encode(data).decode("ascii"),
                    ),
                )
            )
        for output in record["adapter"]["outputs"]:
            if output["result_field"] is not None:
                node = structured
                for key in output["result_field"][:-1]:
                    node = node[key]
                node[output["result_field"][-1]] = (
                    f"MCP bridge output {output['name']} is represented by its returned artifact."
                )
        structured_key = (
            "structured_content"
            if "structured_content" in type(result).model_fields
            else "structuredContent"
        )
        return result, result.model_copy(
            update={
                "content": [*result.content, *resources],
                structured_key: structured,
            }
        )

    def _parts(self, result):
        return MCPArtifactStore(
            files=self.files,
            owner=self.owner,
            data_root=self.data_root,
            authorize=None,
            limits=self.limits,
        )._parts(result)

    def _budget_blocked(self, parts):
        budget = self.runtime.prepared.input_budget
        total = sum(len(part.data) for part in parts)
        if not budget.known:
            return "saved input budget is unknown"
        if (
            len(self.files.content.artifacts) + len(parts) > MAX_ARTIFACTS
            or sum(item["size"] for item in self.files.content.artifacts) + total
            > MAX_ARTIFACT_BYTES
        ):
            return "workspace artifact capacity is exhausted"
        limits = budget.limits
        if limits is not None and (
            budget.entries + len(parts) + 1 > limits.max_entries
            or budget.bytes + total > limits.max_bytes
            or budget.staging_bytes + total > limits.staging_bytes
            or any(len(part.data) > limits.max_file_bytes for part in parts)
        ):
            return "remaining workspace input budget is insufficient"
        return None

    def _notice(self, result, record, message):
        return result.model_copy(
            update={
                "content": [
                    TextContent(
                        type="text",
                        text=f"MCP bridge {record['id']}: {message}. The host call is not repeated; its frozen result is retained.",
                    ),
                    *result.content,
                ]
            }
        )

    async def receive(self, call_id):
        """Transfer only a frozen result; this method never invokes a host MCP tool."""
        self._record(call_id)
        async with self._receive_locks.setdefault(call_id, asyncio.Lock()):
            record = self._record(call_id)
            admission = self.owner.capture()
            if record["call_outcome"] != "success" or record["return_transfer_outcome"] not in {
                "ready",
                "blocked",
                "complete",
            }:
                raise FileBridgeError(
                    "MCP bridge return is unconfirmed; automatic replay is forbidden"
                )
            async with asyncio.timeout(
                min(self.limits.timeout_seconds, record["expires_at"] - time.time())
            ):
                if record["return_transfer_outcome"] == "complete":
                    return CallToolResult(
                        content=[
                            TextContent(
                                type="text",
                                text=f"MCP bridge {call_id}: returned content was already saved as "
                                + ", ".join(record["returned_artifacts"])
                                + ". No new call or transfer was attempted.",
                            )
                        ]
                    )
                raw, result = await self._frozen_result(record)
                self._current(admission)
                parts = self._parts(result)
                reason = self._budget_blocked(parts)
                if reason is not None or not await self._authorize("receive", record):
                    record["return_transfer_outcome"] = "blocked"
                    await self._persist()
                    return self._notice(raw, record, reason or "return transfer was not authorized")
                self._current(admission)
                self._record(call_id)
                record["return_transfer_outcome"] = "transferring"
                await self._persist()
                try:
                    materialized = await self.runtime.materialize_mcp_result(
                        record["receiver"]["server"],
                        record["receiver"]["tool"],
                        result,
                        admission=admission,
                        call_id=call_id,
                    )
                    self._current(admission)
                    returned = [
                        item
                        for item in self.files.content.artifacts
                        if item["id"].startswith(call_id + ":")
                    ]
                    if not returned:
                        record["return_transfer_outcome"] = "blocked"
                        await self._persist()
                        return self._notice(
                            raw, record, "workspace destination transfer was not authorized"
                        )
                    if len(returned) != len(parts) or any(
                        item["identity"] != record["identity"] for item in returned
                    ):
                        raise FileBridgeError(
                            "MCP bridge return receipt does not match its source call"
                        )
                    record["returned_artifacts"] = [item["id"] for item in returned]
                    record["return_transfer_outcome"] = "complete"
                    await self._persist()
                    return materialized
                except BaseException as error:
                    error.unsafe_to_replay = True
                    record["return_transfer_outcome"] = "unknown"
                    await self._persist()
                    raise

    async def aclose(self):
        """Remove this service's owned live copies, retaining frozen result receipts."""
        errors = []
        for call in tuple(self._calls.values()):
            try:
                await self._cleanup(call)
            except BaseException as error:
                errors.append(error)
        if len(errors) == 1:
            raise errors[0]
        if errors:
            raise BaseExceptionGroup("MCP bridge copy cleanup remains incomplete", errors)

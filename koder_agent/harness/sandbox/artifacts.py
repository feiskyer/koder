"""Materialize already-returned MCP content through the owned file channel."""

from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import json
import math
import os
import tempfile
import time
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath

from mcp.types import TextContent

from koder_agent.utils.async_tasks import await_owned_task, run_sync_owned

from .audit import AuditEvent
from .content import MAX_ARTIFACT_BYTES, MAX_ARTIFACTS
from .manifest import InputBudget


class ArtifactError(RuntimeError):
    """The MCP call may have succeeded; retrying that call is not a transfer retry."""

    unsafe_to_replay = True


def _inline_budget() -> int:
    from koder_agent.mcp.limits import _micro_char_limit, get_max_mcp_output_tokens

    maximum = get_max_mcp_output_tokens()
    return _micro_char_limit(maximum) or maximum * 4


def _field(value, name, legacy):
    return getattr(value, name, getattr(value, legacy, None))


@dataclass(frozen=True)
class ArtifactLimits:
    inline_chars: int = field(default_factory=_inline_budget)
    max_file_bytes: int = 10 * 1024 * 1024
    max_batch_bytes: int = 32 * 1024 * 1024
    max_files: int = 64
    timeout_seconds: float = 60
    ttl_seconds: float | None = None

    def __post_init__(self):
        if (
            any(
                type(value) is not int or value <= 0
                for value in (
                    self.inline_chars,
                    self.max_file_bytes,
                    self.max_batch_bytes,
                    self.max_files,
                )
            )
            or not 0 < self.max_file_bytes <= self.max_batch_bytes <= MAX_ARTIFACT_BYTES
            or self.max_files > MAX_ARTIFACTS
        ):
            raise ValueError("invalid MCP artifact limits")
        for value in (self.timeout_seconds, self.ttl_seconds):
            if value is not None and (
                type(value) not in (int, float) or not math.isfinite(value) or value <= 0
            ):
                raise ValueError("invalid MCP artifact deadline")


@dataclass(frozen=True)
class _Part:
    index: int | None
    name: str
    data: bytes
    mime: str


_EXTENSIONS = {
    "image/png": "png",
    "image/jpeg": "jpg",
    "image/webp": "webp",
    "image/gif": "gif",
    "audio/wav": "wav",
    "audio/mpeg": "mp3",
    "application/pdf": "pdf",
    "application/json": "json",
    "text/plain": "txt",
}


class MCPArtifactStore:
    def __init__(
        self,
        *,
        files,
        owner,
        data_root: Path,
        authorize,
        user=None,
        limits: ArtifactLimits | None = None,
        input_budget: InputBudget | None = None,
    ):
        self.files, self.owner, self.data_root = files, owner, Path(data_root)
        self.authorize, self.user = authorize, user
        self.limits = limits or ArtifactLimits()
        self.input_budget = input_budget

    def _parts(self, result) -> list[_Part]:
        content = getattr(result, "content", None)
        if not isinstance(content, list):
            return []
        if len(content) > 1024:
            raise ArtifactError("MCP call completed; returned content has too many blocks")
        total_text = sum(
            len(getattr(item, "text", ""))
            for item in content
            if getattr(item, "type", None) == "text"
        )
        parts = []

        def add(index, value, mime, binary=False):
            if not isinstance(value, str):
                raise ArtifactError("MCP returned content is not valid text/base64")
            if len(parts) >= self.limits.max_files:
                raise ArtifactError("MCP call completed; artifact file count exceeds its limit")
            if len(value) > self.limits.max_file_bytes * (4 / 3 if binary else 1) + (
                4 if binary else 0
            ):
                raise ArtifactError("MCP call completed; returned artifact exceeds its file limit")
            try:
                data = base64.b64decode(value, validate=True) if binary else value.encode("utf-8")
            except (binascii.Error, UnicodeError, ValueError):
                raise ArtifactError(
                    "MCP call completed; returned content encoding is invalid"
                ) from None
            if (
                len(data) > self.limits.max_file_bytes
                or sum(len(part.data) for part in parts) + len(data) > self.limits.max_batch_bytes
            ):
                raise ArtifactError(
                    "MCP call completed; artifact bytes exceed the configured limit"
                )
            mime = (
                mime if isinstance(mime, str) and len(mime) <= 128 else "application/octet-stream"
            )
            suffix = _EXTENSIONS.get(mime, "bin")
            parts.append(_Part(index, f"part-{len(parts):04d}.{suffix}", data, mime))

        for index, item in enumerate(content):
            kind = getattr(item, "type", None)
            if kind == "text" and total_text > self.limits.inline_chars:
                add(index, item.text, "text/plain")
            elif kind in {"image", "audio"}:
                add(index, item.data, _field(item, "mime_type", "mimeType"), binary=True)
            elif kind == "resource":
                resource = item.resource
                if isinstance(getattr(resource, "text", None), str):
                    add(
                        index,
                        resource.text,
                        _field(resource, "mime_type", "mimeType") or "text/plain",
                    )
                elif isinstance(getattr(resource, "blob", None), str):
                    add(
                        index, resource.blob, _field(resource, "mime_type", "mimeType"), binary=True
                    )
            # resource_link and arbitrary text paths are data, never host reads.
        structured = _field(result, "structured_content", "structuredContent")
        if structured is not None:
            serialized = json.dumps(structured, ensure_ascii=False, separators=(",", ":"))
            if len(serialized) > self.limits.inline_chars:
                add(None, serialized, "application/json")
        return parts

    def reference(self, identifier: str) -> dict:
        self.owner.capture()
        identity = asdict(self.owner.identity)
        for record in self.files.content.artifacts:
            if record["id"] == identifier:
                if record["identity"] != identity or (
                    record["expires_at"] is not None and time.time() >= record["expires_at"]
                ):
                    raise PermissionError(
                        "MCP artifact belongs to an expired or different workspace"
                    )
                return deepcopy(record)
        raise KeyError("unknown MCP artifact")

    async def materialize(
        self,
        server_name: str,
        tool_name: str,
        result,
        *,
        admission=None,
        call_id: str | None = None,
    ):
        if (
            admission is None
            or not isinstance(call_id, str)
            or len(call_id) != 32
            or any(char not in "0123456789abcdef" for char in call_id)
            or self.authorize is None
        ):
            raise PermissionError("MCP content materialization requires its bound source call")
        self.owner.recheck(admission)
        parts = self._parts(result)
        if not parts:
            return result
        transfer = {
            "backend": self.owner.plan.backend,
            "destination": f"inputs/mcp/{call_id}",
            "files": [
                {
                    "name": part.name,
                    "size": len(part.data),
                    "sha256": hashlib.sha256(part.data).hexdigest(),
                    "mime": part.mime,
                }
                for part in parts
            ],
        }
        allowed = await self.authorize(
            server_name, tool_name, admission, call_id, transfer=transfer
        )
        self.owner.recheck(admission)
        if allowed is False:
            notice = TextContent(
                type="text",
                text="MCP call completed. Returned content was not copied to the sandbox because destination transfer was not authorized.",
            )
            return result.model_copy(update={"content": [notice, *result.content]})
        async with self.owner.activity(timeout=self.limits.timeout_seconds):
            async with self.files.snapshot_scope():
                self.owner.recheck(admission)
                existing = self.files.content.artifacts
                if (
                    len(existing) + len(parts) > MAX_ARTIFACTS
                    or sum(item["size"] for item in existing)
                    + sum(len(part.data) for part in parts)
                    > MAX_ARTIFACT_BYTES
                ):
                    raise ArtifactError("MCP call completed; workspace artifact quota is exhausted")
                self.data_root.mkdir(parents=True, exist_ok=True, mode=0o700)
                self.data_root.chmod(0o700)
                timeout = self.limits.timeout_seconds
                budget = self.input_budget
                if budget is not None and budget.limits is not None:
                    timeout = min(timeout, budget.limits.timeout_seconds)
                deadline = time.monotonic() + timeout
                reservation = (
                    budget.reserve(deadline) if budget is not None else asyncio.timeout_at(deadline)
                )
                started = False
                try:
                    async with reservation:
                        if budget is not None:
                            budget.count_entries(len(parts) + 1)
                            for part in parts:
                                budget.count_file(len(part.data))
                        with tempfile.TemporaryDirectory(
                            prefix=".mcp-content-", dir=self.data_root
                        ) as directory:
                            started = True
                            return await self._publish(
                                server_name,
                                tool_name,
                                result,
                                parts,
                                Path(directory),
                                admission,
                                call_id,
                            )
                except BaseException as error:
                    if started and budget is not None:
                        try:
                            # Publication already restores its content receipts.
                            # Persist the reservation rollback as the same state.
                            await self.files._persist_content()
                        except BaseException:
                            self.owner.revoke_access("artifact_persistence_failed")
                    if isinstance(error, (ValueError, TimeoutError)):
                        if budget is not None and not budget.known:
                            raise ArtifactError(
                                "MCP call completed; saved input budget is unknown; start a new generation before copying returned content"
                            ) from None
                        raise ArtifactError(
                            "MCP call completed; returned content exceeded its workspace input budget or transfer deadline"
                        ) from None
                    raise

    async def _publish(self, server_name, tool_name, result, parts, staging, admission, call_id):
        relative = PurePosixPath("inputs/mcp") / call_id
        total = sum(len(part.data) for part in parts)
        now = time.time()
        expiry = None if self.limits.ttl_seconds is None else now + self.limits.ttl_seconds
        if self.owner.absolute_expires_at is not None:
            expiry = (
                min(expiry, self.owner.absolute_expires_at)
                if expiry is not None
                else self.owner.absolute_expires_at
            )
        records = []
        for index, part in enumerate(parts):
            path = staging / part.name
            await run_sync_owned(_stage, path, part.data)
            digest = hashlib.sha256(part.data).hexdigest()
            destination = str(relative / part.name)
            self.owner.recheck(admission)
            records.append(
                {
                    "id": f"{call_id}:{index}",
                    "identity": asdict(admission.identity),
                    "epoch": admission.epoch,
                    "producer": {"server": server_name, "tool": tool_name},
                    "consumer_user": getattr(self.user, "name", self.user),
                    "path": destination,
                    "sha256": digest,
                    "size": len(part.data),
                    "mime": part.mime,
                    "created_at": now,
                    "expires_at": expiry,
                }
            )
        event = AuditEvent(
            "artifact_transfer",
            admission.identity.owner_id,
            admission.identity.generation,
            str(admission.phase),
            admission.epoch,
            "begin",
            operation_id=call_id,
            request_bytes=total,
            scope="backend-file-channel",
            reason="mcp_returned_content",
        )
        await self.owner.audit.emit(event)
        self.owner.recheck(admission)
        session = await self.files.workspace.start()
        root = Path(session.state.manifest.root)
        final = root / str(relative)
        temporary = final.with_name(f".loading-{call_id}")
        session.register_persist_workspace_skip_path(temporary.relative_to(root))
        published = False
        recorded = False
        previous = list(self.files.content.artifacts)
        try:
            self.owner.recheck(admission)
            # This is a trusted input copy into a host-chosen namespace, not a
            # guest project edit. The control identity owns the directory;
            # runAs consumers need read access, not write authority over it.
            await session.mkdir(temporary, parents=True)
            for part in parts:
                self.owner.recheck(admission)
                with (staging / part.name).open("rb") as source:
                    await session.write(temporary / part.name, source)
                check = await session.read_bounded(
                    temporary / part.name, max_bytes=len(part.data) + 1
                )
                if (
                    len(check) != len(part.data)
                    or hashlib.sha256(check).digest() != hashlib.sha256(part.data).digest()
                ):
                    raise ArtifactError(
                        "MCP returned content failed workspace integrity verification"
                    )
            permissions = await session.exec("chmod", "0755", str(temporary), shell=False)
            if permissions.exit_code != 0:
                raise ArtifactError("MCP input directory could not be made readable")
            permissions = await session.exec(
                "chmod", "0644", *(str(temporary / part.name) for part in parts), shell=False
            )
            if permissions.exit_code != 0:
                raise ArtifactError("MCP input files could not be made readable")
            self.owner.recheck(admission)
            output = await session.exec(
                "sh",
                "-c",
                'test ! -e "$2" && mv -- "$1" "$2"',
                "koder-mcp-publish",
                str(session.normalize_path(temporary, for_write=True)),
                str(session.normalize_path(final, for_write=True)),
                shell=False,
            )
            if output.exit_code != 0:
                raise ArtifactError("MCP returned content could not be atomically published")
            published = True
            self.owner.recheck(admission)
            self.files.content.artifacts.extend(records)
            await self.files._persist_content()
            recorded = True
            self.owner.recheck(admission)
            await self.owner.audit.emit(
                AuditEvent(**{**asdict(event), "result": "success", "response_bytes": total})
            )
            self.owner.recheck(admission)
            content = list(result.content)
            structured = _field(result, "structured_content", "structuredContent")
            for part, record in zip(parts, records):
                summary = TextContent(
                    type="text",
                    text=f"MCP content saved in workspace: {root / record['path']}\nartifact: {record['id']}\nsha256: {record['sha256']}\nsize: {record['size']} bytes",
                )
                if part.index is None:
                    structured = None
                    content.append(summary)
                else:
                    content[part.index] = summary
            structured_field = (
                "structured_content"
                if "structured_content" in type(result).model_fields
                else "structuredContent"
            )
            return result.model_copy(update={"content": content, structured_field: structured})
        except BaseException as error:
            self.files.content.artifacts = previous
            if recorded:
                try:
                    await self.files._persist_content()
                except BaseException:
                    self.owner.revoke_access("artifact_persistence_failed")
            try:
                await self.owner.audit.emit(
                    AuditEvent(
                        **{
                            **asdict(event),
                            "result": "cancelled"
                            if isinstance(error, asyncio.CancelledError)
                            else "failure",
                            "reason": "artifact_transfer_incomplete",
                        }
                    )
                )
            except BaseException:
                pass
            if published:
                try:
                    await await_owned_task(asyncio.create_task(session.rm(final, recursive=True)))
                except BaseException:
                    self.owner.revoke_access("artifact_cleanup_unconfirmed")
            raise
        finally:
            try:
                await await_owned_task(asyncio.create_task(session.rm(temporary, recursive=True)))
            except BaseException:
                self.owner.revoke_access("artifact_cleanup_unconfirmed")


def _stage(path: Path, data: bytes):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())

"""Immutable output versions and independent saves in the existing content ledger."""

from __future__ import annotations

import asyncio
import hashlib
import io
import math
import mimetypes
import os
import time
import uuid
from contextvars import Context
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

from koder_agent.utils.async_tasks import await_owned_task, run_sync_owned

from .artifacts import ArtifactLimits
from .audit import AuditEvent
from .content import MAX_ARTIFACT_BYTES, MAX_ARTIFACTS
from .control import Phase, WorkspaceIdentity
from .manifest import workspace_relative_path
from .workspace_io import _candidate_bytes, _stage_candidate, _sync_directory


class OutputArtifactError(RuntimeError):
    """A content operation failed; its producer must not be replayed implicitly."""

    unsafe_to_replay = True


def _hex(value, length):
    return (
        isinstance(value, str)
        and len(value) == length
        and all(char in "0123456789abcdef" for char in value)
    )


def validate_outputs(records):
    """Validate persisted output metadata without reading any host path."""
    if not isinstance(records, list) or len(records) > MAX_ARTIFACTS:
        raise ValueError("invalid output artifact ledger")
    seen, total = set(), 0
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("invalid output artifact")
        identifier = record.get("id")
        identity = record.get("identity")
        producer = record.get("producer")
        if (
            not _hex(identifier, 32)
            or identifier in seen
            or not isinstance(identity, dict)
            or set(identity) != {"runtime_id", "session_id", "node_id", "generation"}
            or any(
                not isinstance(value, str) or not value or len(value) > 256
                for value in identity.values()
            )
            or not isinstance(producer, dict)
            or set(producer) != {"kind", "name", "operation_id"}
            or producer["kind"] not in {"command", "tool", "mcp", "user"}
            or any(
                not isinstance(value, str) or not value or len(value) > 256
                for value in producer.values()
            )
            or not _hex(record.get("sha256"), 64)
            or type(record.get("size")) is not int
            or not 0 <= record["size"] <= MAX_ARTIFACT_BYTES
            or type(record.get("epoch")) is not int
            or record["epoch"] < 0
            or not isinstance(record.get("mime"), str)
            or not 1 <= len(record["mime"]) <= 256
            or record.get("status") not in {"intent", "complete", "unknown", "missing", "corrupt"}
            or record.get("save_status")
            not in {
                "unsaved",
                "queued",
                "stale",
                "intent",
                "saved",
                "unknown",
                "missing",
                "corrupt",
            }
            or record.get("saved_location") not in {None, f"saved/{identifier}"}
            or (
                record.get("save_epoch") is not None
                and (type(record["save_epoch"]) is not int or record["save_epoch"] < 0)
            )
        ):
            raise ValueError("invalid output artifact identity or content")
        path = record.get("path")
        if not isinstance(path, str) or workspace_relative_path(path).as_posix() != path:
            raise ValueError("invalid output artifact source path")
        for name in ("created_at", "expires_at", "saved_at"):
            value = record.get(name)
            if value is None and name != "created_at":
                continue
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("invalid output artifact deadline")
        if record["expires_at"] is not None and record["expires_at"] < record["created_at"]:
            raise ValueError("output artifact expires before capture")
        if record["save_status"] == "saved" and (
            record["saved_location"] != f"saved/{identifier}" or record["saved_at"] is None
        ):
            raise ValueError("saved output artifact has no independent save receipt")
        if record["save_status"] == "queued" and record.get("save_epoch") is None:
            raise ValueError("queued output artifact has no bound save authorization")
        seen.add(identifier)
        total += record["size"]
    if total > MAX_ARTIFACT_BYTES:
        raise ValueError("output artifact ledger exceeds its byte limit")


def validate_output_imports(records):
    """Keep saved-output input receipts separate from the historical MCP schema."""
    if not isinstance(records, list) or len(records) > MAX_ARTIFACTS:
        raise ValueError("invalid output import ledger")
    seen, total = set(), 0
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("invalid output import receipt")
        identifier, source, receiver = (
            record.get("id"),
            record.get("source"),
            record.get("receiver"),
        )
        if (
            not _hex(identifier, 32)
            or identifier in seen
            or not isinstance(source, dict)
            or not _hex(source.get("id"), 32)
            or not _hex(record.get("sha256"), 64)
            or type(record.get("size")) is not int
            or not 0 <= record["size"] <= MAX_ARTIFACT_BYTES
            or record.get("path") != f"inputs/artifacts/{identifier}/payload"
            or type(record.get("epoch")) is not int
            or record["epoch"] < 0
            or record.get("status") not in {"intent", "complete", "failed", "unknown"}
            or not isinstance(receiver, dict)
            or not 1 <= len(receiver) <= 8
            or any(
                not isinstance(key, str)
                or not 1 <= len(key) <= 64
                or not isinstance(value, str)
                or not 1 <= len(value) <= 256
                for key, value in receiver.items()
            )
        ):
            raise ValueError("invalid output import identity or content")
        for identity in (record.get("identity"), source.get("identity")):
            if (
                not isinstance(identity, dict)
                or set(identity) != {"runtime_id", "session_id", "node_id", "generation"}
                or any(
                    not isinstance(value, str) or not value or len(value) > 256
                    for value in identity.values()
                )
            ):
                raise ValueError("invalid output import owner")
        for name in ("created_at", "expires_at"):
            value = record.get(name)
            if value is None and name == "expires_at":
                continue
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("invalid output import deadline")
        seen.add(identifier)
        total += record["size"]
    if total > MAX_ARTIFACT_BYTES:
        raise ValueError("output import ledger exceeds its byte limit")


class OutputArtifacts:
    """A file service bound to the runtime's ledger and existing authorization.

    ``data_root`` is a trusted private artifact directory, never a model path.
    The authorization callback receives an operation plus exact content/source/
    destination metadata. It must enforce current permission and receiver scope.
    """

    def __init__(
        self,
        *,
        files,
        owner,
        data_root,
        authorize,
        limits=None,
        persist=None,
        source_identity: WorkspaceIdentity | None = None,
        read_bounded=None,
        validate_transfer=None,
    ):
        self.files, self.owner = files, owner
        self.data_root = Path(data_root)
        self.authorize = authorize
        self.limits = limits or ArtifactLimits()
        if self.limits.timeout_seconds is None:
            raise ValueError("output artifact operations require a finite deadline")
        self.persist = persist or files._persist_content
        if source_identity is not None and not isinstance(source_identity, WorkspaceIdentity):
            raise ValueError("historical output view requires a WorkspaceIdentity")
        self._source_identity = source_identity
        self.read_bounded = read_bounded
        self.validate_transfer = validate_transfer

    @property
    def source_identity(self):
        return self._source_identity or self.owner.identity

    def _require_current_source(self):
        if self.source_identity != self.owner.identity:
            raise PermissionError("historical output views cannot capture or save new content")

    def _record(self, identifier, *, complete=True):
        if not _hex(identifier, 32):
            raise KeyError("unknown output artifact")
        identity = asdict(self.source_identity)
        for record in self.files.content.outputs:
            if record["id"] != identifier:
                continue
            if record["identity"] != identity:
                raise PermissionError("output artifact belongs to a different owner or generation")
            if record["expires_at"] is not None and time.time() >= record["expires_at"]:
                raise PermissionError("output artifact has expired")
            if complete and record["status"] != "complete":
                raise OutputArtifactError("output content is unconfirmed; reconcile its receipt")
            return record
        raise KeyError("unknown output artifact")

    def reference(self, identifier):
        """Return metadata for one exact content version; this does not grant use."""
        return deepcopy(self._record(identifier))

    async def list(self):
        await self._authorize("list", {"identity": asdict(self.source_identity)})
        identity = asdict(self.source_identity)
        now = time.time()
        return [
            deepcopy(record)
            for record in self.files.content.outputs
            if record["identity"] == identity
            and (record["expires_at"] is None or now < record["expires_at"])
        ]

    async def _authorize(self, operation, details):
        if self.source_identity != self.owner.identity:
            details = {**details, "consumer_identity": asdict(self.owner.identity)}
        if self.authorize is None or await self.authorize(operation, deepcopy(details)) is False:
            raise PermissionError(f"output artifact {operation} was not authorized")

    async def _persist(self):
        try:
            await self.persist()
        except BaseException:
            self.owner.revoke_access("artifact_persistence_failed")
            raise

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
                path_digest=hashlib.sha256(record["path"].encode()).hexdigest(),
                file_count=1,
                request_bytes=record["size"],
                scope="managed-artifact-storage",
                reason="output_content_version",
            )
        )

    def _candidate(self, record):
        return self.data_root / "candidates" / record["id"]

    def _saved(self, record):
        return self.data_root / "saved" / record["id"]

    async def capture(self, path, *, producer, mime=None):
        """Freeze a bounded, authorized workspace file into a new content version."""
        self._require_current_source()
        admission = self.owner.capture()
        relative = self.files.relative(path)
        if self.files.user is not None and self.read_bounded is None:
            raise OutputArtifactError(
                "bounded output capture with explicit runAs is not implemented"
            )
        async with (
            asyncio.timeout(self.limits.timeout_seconds),
            self.owner.activity(timeout=self.limits.timeout_seconds),
        ):
            async with self.files.snapshot_scope():
                with self.files.operation_scope() as recheck:
                    recheck()
                    await self.files.authorize("read_file", {"path": relative})
                    recheck()
                    self.owner.recheck(admission)
                    session = await self.files.workspace.start()
                    self.owner.recheck(admission)
                    data = (
                        await self.read_bounded(
                            Path(relative),
                            user=self.files.user,
                            max_bytes=self.limits.max_file_bytes + 1,
                            timeout=self.limits.timeout_seconds,
                        )
                        if self.read_bounded is not None
                        else await session.read_bounded(
                            Path(relative), max_bytes=self.limits.max_file_bytes + 1
                        )
                    )
                    if len(data) > self.limits.max_file_bytes:
                        raise OutputArtifactError(
                            "output capture exceeds its single-file byte limit"
                        )
                    recheck()
                    self.owner.recheck(admission)
                now = time.time()
                expiry = self.owner.absolute_expires_at
                if self.limits.ttl_seconds is not None:
                    expiry = min(expiry or float("inf"), now + self.limits.ttl_seconds)
                record = {
                    "id": uuid.uuid4().hex,
                    "identity": asdict(admission.identity),
                    "epoch": admission.epoch,
                    "producer": deepcopy(producer),
                    "path": relative,
                    "sha256": hashlib.sha256(data).hexdigest(),
                    "size": len(data),
                    "mime": mime or mimetypes.guess_type(relative)[0] or "application/octet-stream",
                    "created_at": now,
                    "expires_at": expiry,
                    "status": "intent",
                    "save_status": "unsaved",
                    "saved_location": None,
                    "saved_at": None,
                }
                validate_outputs([*self.files.content.outputs, record])
                if len(data) > self.limits.max_batch_bytes:
                    raise OutputArtifactError("output capture exceeds its byte limit")
                await self._authorize("capture", record)
                self.owner.recheck(admission)
                await self._event(record, "artifact_capture", "begin")
                self.owner.recheck(admission)
                self.files.content.outputs.append(record)
                await self._persist()
                try:
                    await run_sync_owned(_stage_candidate, self._candidate(record), data)
                    await run_sync_owned(_candidate_bytes, self._candidate(record), record)
                    self.owner.recheck(admission)
                    record["status"] = "complete"
                    await self._persist()
                    await self._event(record, "artifact_capture", "success")
                    return deepcopy(record)
                except BaseException as error:
                    record["status"] = "unknown"
                    try:
                        await self._persist()
                    except BaseException:
                        pass
                    if isinstance(error, asyncio.CancelledError):
                        raise
                    raise OutputArtifactError(
                        "output capture outcome is unconfirmed; reconcile its receipt"
                    ) from error

    async def save(self, identifier):
        """Save this version independently of compute snapshots and host export."""
        admission = self.owner.capture()
        async with (
            asyncio.timeout(self.limits.timeout_seconds),
            self.owner.activity(timeout=self.limits.timeout_seconds),
        ):
            async with self.files.snapshot_scope():
                record = self._record(identifier)
                await self._authorize("save", {**record, "destination": str(self._saved(record))})
                self.owner.recheck(admission)
                if record["save_status"] == "saved":
                    await run_sync_owned(_candidate_bytes, self._saved(record), record)
                    self.owner.recheck(admission)
                    return deepcopy(record)
                return await self._save_record(record, lambda: self.owner.recheck(admission))

    async def queue_save(self, identifier):
        """Authorize this exact frozen version for the next ordinary close."""
        self._require_current_source()
        admission = self.owner.capture()
        async with self.files.snapshot_scope():
            record = self._record(identifier)
            if record["save_status"] == "saved":
                return deepcopy(record)
            if record["save_status"] in {"intent", "unknown", "corrupt"}:
                raise OutputArtifactError("reconcile the prior save before queuing preservation")
            await self._authorize("queue_save", {**record, "destination": str(self._saved(record))})
            self.owner.recheck(admission)
            record.update(save_status="queued", save_epoch=admission.epoch)
            await self._persist()
            self.owner.recheck(admission)
            return deepcopy(record)

    async def save_pending(self):
        """Finish authorized, unstarted saves after ordinary close quiescence."""
        self._require_current_source()
        if self.owner.phase != Phase.CLOSING or self.owner._stop_task is not None:
            return []
        closing_epoch = self.owner.epoch

        def recheck():
            if (
                self.owner.phase != Phase.CLOSING
                or self.owner.epoch != closing_epoch
                or self.owner._stop_task is not None
                or not self.owner.consumers_closed
                or self.owner.lock_reasons
                or self.owner.deadline_reason() is not None
            ):
                raise PermissionError("output close preservation is no longer authorized")

        saved = []
        async with self.files.snapshot_scope():
            for record in self.files.content.outputs:
                if (
                    record["identity"] != asdict(self.owner.identity)
                    or record["save_status"] != "queued"
                ):
                    continue
                if record.get("save_epoch") != closing_epoch - 1:
                    record["save_status"] = "stale"
                    await self._persist()
                    continue
                recheck()
                self._record(record["id"])
                remaining = self.owner.remaining_lease_seconds()
                if remaining is None:
                    raise PermissionError("output preservation has no finite close deadline")
                timeout = min(self.limits.timeout_seconds, max(0, remaining))
                if record["expires_at"] is not None:
                    timeout = min(timeout, max(0, record["expires_at"] - time.time()))
                async with asyncio.timeout(timeout):
                    await self._authorize(
                        "save_pending", {**record, "destination": str(self._saved(record))}
                    )
                    recheck()
                    saved.append(await self._save_record(record, recheck))
        return saved

    async def _save_record(self, record, recheck):
        record.update(save_status="intent", saved_location=f"saved/{record['id']}")
        await self._persist()
        await self._event(record, "artifact_save", "begin")
        recheck()
        try:
            await run_sync_owned(_save_file, self._candidate(record), self._saved(record), record)
            recheck()
            self._record(record["id"])
            record.update(save_status="saved", saved_at=time.time())
            await self._persist()
            await self._event(record, "artifact_save", "success")
            recheck()
            return deepcopy(record)
        except BaseException as error:
            record["save_status"] = "unknown"
            try:
                await self._persist()
            except BaseException:
                pass
            if isinstance(error, asyncio.CancelledError):
                raise
            raise OutputArtifactError(
                "output save outcome is unconfirmed; reconcile its receipt"
            ) from error

    async def read_saved(self, identifier):
        """Read an authorized saved version even after its compute was deleted."""
        admission = self.owner.capture() if self.owner.phase != Phase.CLOSED else None
        record = self._record(identifier)
        if record["save_status"] != "saved":
            raise OutputArtifactError("output artifact has no confirmed independent save")
        await self._authorize("read_saved", record)
        if admission is not None:
            self.owner.recheck(admission)
        record = self._record(identifier)
        async with asyncio.timeout(self.limits.timeout_seconds):
            data = await run_sync_owned(_candidate_bytes, self._saved(record), record)
        self._record(identifier)
        if admission is not None:
            self.owner.recheck(admission)
        return data

    async def read_captured(self, identifier: str) -> tuple[dict, bytes]:
        """Read a current owner's frozen version without granting receiver use."""
        self._require_current_source()
        owner = self.owner
        admission = owner.capture()

        def current():
            if self.owner is not owner:
                raise PermissionError("output reader belongs to a retired workspace owner")
            self._require_current_source()
            owner.recheck(admission)
            return self._record(identifier)

        async with (
            asyncio.timeout(self.limits.timeout_seconds),
            owner.activity(timeout=self.limits.timeout_seconds),
            self.files.snapshot_scope(),
        ):
            with self.files.operation_scope() as recheck:
                record = current()
                await self.files.authorize("read_file", {"path": record["path"]})
                recheck()
                record = current()
                path = (
                    self._saved(record)
                    if record["save_status"] == "saved"
                    else self._candidate(record)
                )
                data = await run_sync_owned(_candidate_bytes, path, record)
                recheck()
                return deepcopy(current()), data

    async def reconcile(self, identifier):
        """Inspect existing version bytes; never replay the producer or save."""
        async with self.files.snapshot_scope():
            record = self._record(identifier, complete=False)
            await self._authorize("reconcile", record)
            self._record(identifier, complete=False)
            saved = await run_sync_owned(_file_status, self._saved(record), record)
            if record["save_status"] != "unsaved":
                record["save_status"] = "saved" if saved == "complete" else saved
                if saved == "complete":
                    record["saved_at"] = record["saved_at"] or time.time()
            candidate = (
                "complete"
                if saved == "complete"
                else await run_sync_owned(_file_status, self._candidate(record), record)
            )
            record["status"] = candidate
            await self._persist()
            return deepcopy(record)

    async def transfer_to(
        self,
        identifier,
        target,
        *,
        receiver,
        transfer_id=None,
        source_context: Context | None = None,
    ):
        """Deliver an explicitly authorized saved version through backend file I/O.

        The caller binds ``receiver`` to its real tool/parameter or node purpose.
        Reusing a completed transfer ID verifies the existing copy without charging
        the budget again. An unsettled receipt is never automatically replayed.
        ``source_context`` keeps source authorization separate from the receiver.
        """

        source_owner = self.owner
        source_admission = source_owner.capture() if source_owner.phase != Phase.CLOSED else None

        def recheck_source():
            if self.owner is not source_owner:
                raise PermissionError("output source belongs to a retired workspace owner")
            if source_admission is not None:
                source_owner.recheck(source_admission)
            return self._record(identifier)

        return await _transfer_saved(
            recheck_source(),
            target,
            receiver=receiver,
            authorize=self._authorize,
            read_saved=lambda: self.read_saved(identifier),
            recheck_source=recheck_source,
            validate_source=self.validate_transfer,
            transfer_id=transfer_id,
            source_context=source_context,
        )


async def _transfer_saved(
    source,
    target,
    *,
    receiver,
    authorize,
    read_saved,
    recheck_source,
    validate_source=None,
    transfer_id=None,
    source_context: Context | None = None,
):
    """Transfer verified saved metadata using the receiver's existing file protocol."""

    async def source_operation(operation):
        if source_context is None:
            return await operation
        return await asyncio.create_task(operation, context=source_context.copy())

    if source["save_status"] != "saved":
        raise OutputArtifactError("only independently saved output can be transferred")
    admission = target.owner.capture()
    transfer_id = transfer_id or uuid.uuid4().hex
    expiry = source["expires_at"]
    if target.owner.absolute_expires_at is not None:
        expiry = min(expiry or float("inf"), target.owner.absolute_expires_at)
    record = {
        "id": transfer_id,
        "identity": asdict(admission.identity),
        "epoch": admission.epoch,
        "source": {"id": source["id"], "identity": deepcopy(source["identity"])},
        "receiver": deepcopy(receiver),
        "path": f"inputs/artifacts/{transfer_id}/payload",
        "sha256": source["sha256"],
        "size": source["size"],
        "created_at": time.time(),
        "expires_at": expiry,
        "status": "intent",
    }
    validate_output_imports([record])
    if source["size"] > min(target.limits.max_file_bytes, target.limits.max_batch_bytes):
        raise OutputArtifactError("output transfer exceeds the receiver's file limit")
    details = {**record, "backend": target.owner.plan.backend}
    await source_operation(authorize("transfer", details))
    await target._authorize("receive", details)
    target.owner.recheck(admission)
    recheck_source()
    budget = target.files.prepared.input_budget
    timeout = target.limits.timeout_seconds
    if budget.limits is not None:
        timeout = min(timeout, budget.limits.timeout_seconds)
    if expiry is not None:
        timeout = min(timeout, max(0, expiry - time.time()))
    deadline = time.monotonic() + timeout
    async with asyncio.timeout_at(deadline), target.owner.activity(timeout=timeout):
        async with target.files.snapshot_scope():
            with target.files.operation_scope() as recheck:
                recheck()
                await target.files.authorize("write_file", {"path": record["path"]})
                recheck()
                target.owner.recheck(admission)
                previous = next(
                    (
                        item
                        for item in target.files.content.output_imports
                        if item["id"] == transfer_id
                    ),
                    None,
                )
                if previous is not None:
                    if any(
                        previous[key] != record[key]
                        for key in ("identity", "source", "receiver", "sha256", "size", "path")
                    ):
                        raise PermissionError(
                            "output transfer ID belongs to another source or receiver"
                        )
                    if previous["status"] != "complete":
                        raise OutputArtifactError(
                            "output transfer is unsettled; automatic replay is forbidden"
                        )
                    if previous["expires_at"] is not None and time.time() >= previous["expires_at"]:
                        raise PermissionError("output transfer has expired")
                    session = await target.files.workspace.start()
                    actual = await session.read_bounded(
                        Path(record["path"]), max_bytes=record["size"] + 1
                    )
                    target.owner.recheck(admission)
                    recheck()
                    recheck_source()
                    if (
                        len(actual) != record["size"]
                        or hashlib.sha256(actual).hexdigest() != record["sha256"]
                    ):
                        raise OutputArtifactError(
                            "saved transfer copy no longer matches its content version"
                        )
                    return deepcopy(previous)
                validate_output_imports([*target.files.content.output_imports, record])
                try:
                    async with budget.reserve(deadline):
                        budget.count_entries(2)
                        budget.count_file(record["size"])
                        data = await source_operation(read_saved())
                        target.owner.recheck(admission)
                        recheck()
                        recheck_source()
                        target.files.content.output_imports.append(record)
                        await target._persist()
                        await target._event(record, "artifact_transfer", "begin")

                        def recheck_transfer():
                            recheck()
                            recheck_source()

                        if validate_source is None:
                            await _publish_input(target, record, data, admission, recheck_transfer)
                        else:
                            await _publish_input(
                                target,
                                record,
                                data,
                                admission,
                                recheck_transfer,
                                validate_source=lambda: source_operation(validate_source(details)),
                            )
                        record["status"] = "complete"
                        await target._persist()
                        await target._event(record, "artifact_transfer", "success")
                        target.owner.recheck(admission)
                        recheck()
                        recheck_source()
                        return deepcopy(record)
                except BaseException as error:
                    uncertain = (
                        isinstance(error, (_InputCopyError, _InputCopyCancelled))
                        and error.uncertain
                    )
                    if uncertain:
                        budget.known = False
                        target.owner.revoke_access("artifact_input_unconfirmed")
                    if record in target.files.content.output_imports:
                        record["status"] = (
                            "unknown" if uncertain or record["status"] == "complete" else "failed"
                        )
                        if record["status"] == "unknown":
                            budget.known = False
                            target.owner.revoke_access("artifact_input_unconfirmed")
                        try:
                            await target._persist()
                        except BaseException:
                            pass
                    if isinstance(error, asyncio.CancelledError):
                        raise
                    raise OutputArtifactError(
                        f"output transfer {transfer_id} did not complete; inspect its receipt before retrying"
                    ) from error


class _InputCopyError(OutputArtifactError):
    def __init__(self, *, uncertain):
        super().__init__("output input copy was not confirmed")
        self.uncertain = uncertain


class _InputCopyCancelled(asyncio.CancelledError):
    uncertain = True


async def _publish_input(target, record, data, admission, recheck, *, validate_source=None):
    session = await target.files.workspace.start()
    root = Path(session.state.manifest.root)
    final = root / record["path"]
    temporary = final.parent.with_name(f".loading-{record['id']}")
    session.register_persist_workspace_skip_path(temporary.relative_to(root))
    published = uncertain = temporary_owned = False
    try:
        if validate_source is not None:
            await validate_source()
        target.owner.recheck(admission)
        recheck()
        available = await session.exec("test", "!", "-e", str(temporary), shell=False)
        if available.exit_code:
            raise OutputArtifactError("output input staging path already exists")
        await session.mkdir(temporary, parents=True)
        temporary_owned = True
        await session.write(temporary / "payload", io.BytesIO(data))
        actual = await session.read_bounded(temporary / "payload", max_bytes=len(data) + 1)
        if actual != data:
            raise OutputArtifactError("output transfer failed its staged integrity check")
        for mode, path in (("0755", temporary), ("0644", temporary / "payload")):
            result = await session.exec("chmod", mode, str(path), shell=False)
            if result.exit_code:
                raise OutputArtifactError("output input permissions were not established")
        if validate_source is not None:
            await validate_source()
        target.owner.recheck(admission)
        recheck()

        async def rename():
            async with asyncio.timeout(5):
                return await session.exec(
                    "sh",
                    "-c",
                    'test ! -e "$2" && mv -- "$1" "$2"',
                    "koder-output-input",
                    str(session.normalize_path(temporary, for_write=True)),
                    str(session.normalize_path(final.parent, for_write=True)),
                    shell=False,
                    timeout=5,
                )

        task = asyncio.create_task(rename())
        try:
            result = await await_owned_task(task)
        finally:
            try:
                published = task.result().exit_code == 0
            except BaseException:
                uncertain = True
        if result.exit_code:
            raise OutputArtifactError("output input directory could not be published")
        actual = await session.read_bounded(final, max_bytes=len(data) + 1)
        if actual != data:
            raise OutputArtifactError("published output input failed integrity verification")
        target.owner.recheck(admission)
        recheck()
    except BaseException as error:
        if isinstance(error, (asyncio.CancelledError, TimeoutError, ConnectionError)):
            uncertain = True
        if published:
            try:
                await _remove_input(session, final.parent)
            except BaseException:
                uncertain = True
        if isinstance(error, asyncio.CancelledError):
            raise _InputCopyCancelled() from error
        raise _InputCopyError(uncertain=uncertain) from error
    finally:
        if temporary_owned:
            try:
                await _remove_input(session, temporary)
            except BaseException as error:
                raise _InputCopyError(uncertain=True) from error


async def _remove_input(session, path):
    async def remove():
        async with asyncio.timeout(5):
            await session.rm(path, recursive=True)

    await await_owned_task(asyncio.create_task(remove()))


def _file_status(path, record):
    try:
        _candidate_bytes(path, record)
    except FileNotFoundError:
        return "missing"
    except ValueError:
        return "corrupt"
    return "complete"


def _save_file(source, target, record):
    if target.exists():
        _candidate_bytes(target, record)
        return
    _candidate_bytes(source, record)
    target.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    os.replace(source, target)
    _sync_directory(source.parent)
    _sync_directory(target.parent)
    _candidate_bytes(target, record)

"""Inspect and preserve frozen outputs without opening a compute workspace."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import stat
import time
from collections.abc import Awaitable, Callable
from contextvars import Context
from copy import deepcopy
from pathlib import Path, PurePosixPath
from typing import Any

from koder_agent.utils.async_tasks import run_sync_owned

from .manifest import workspace_relative_path
from .output_artifacts import (
    OutputArtifactError,
    _file_status,
    _save_file,
    _transfer_saved,
    validate_outputs,
)
from .state_store import update_workspace_state
from .workspace_io import _candidate_bytes

MAX_CATALOG_STATE_BYTES = 64 * 1024 * 1024
AuthorizeArtifact = Callable[[str, dict[str, Any]], Awaitable[bool | None]]


class ArtifactCatalogError(ValueError):
    """Saved artifact metadata or bytes cannot establish a usable version."""


class ArtifactCatalog:
    """Host-selected frozen outputs with current, operation-specific consent.

    The host resolves ``data_root`` and binds the conversation and node before
    exposing this object. Model input may select an ID/generation, never a data
    root or a blob path. No WorkspaceControl, SDK client or session is created.
    Authorization is evaluated on each use, independently of old save consent.
    """

    def __init__(
        self,
        *,
        data_root: Path,
        origin: Path,
        session_id: str,
        node_id: str,
        outputs: list[dict[str, Any]],
        authorize: AuthorizeArtifact | None,
        timeout_seconds: float,
        source_paths: dict[str, Path] | None = None,
        audit=None,
        control_identity: dict | None = None,
    ) -> None:
        self._data_root = data_root
        self._origin = origin
        self.session_id, self.node_id = session_id, node_id
        self._outputs = deepcopy(outputs)
        self._authorize = authorize
        self._timeout = timeout_seconds
        self._source_paths = source_paths or {}
        self._audit = audit
        self._control_identity = deepcopy(control_identity)

    @classmethod
    async def load(
        cls,
        *,
        data_root: Path,
        origin: Path,
        session_id: str,
        node_id: str = "main",
        authorize: AuthorizeArtifact | None,
        timeout_seconds: float = 60,
        audit=None,
    ) -> ArtifactCatalog:
        """Read a bounded, ordinary state file and validate its owned namespace."""
        if (
            not _identity_part(session_id)
            or not _identity_part(node_id)
            or type(timeout_seconds) not in (int, float)
            or not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0
        ):
            raise ValueError("artifact catalog requires a bound owner and finite deadline")
        root = Path(data_root).resolve()
        async with asyncio.timeout(timeout_seconds):
            state = await run_sync_owned(_load_state, root)
        origin = Path(origin).resolve()
        outputs = _validate_state(state, root, origin, session_id, node_id)
        return cls(
            data_root=root,
            origin=origin,
            session_id=session_id,
            node_id=node_id,
            outputs=outputs,
            authorize=authorize,
            timeout_seconds=timeout_seconds,
            audit=audit,
            control_identity=(state.get("control") or {}).get("identity"),
            source_paths={
                record["id"]: _source_path(state, record["path"], Path(origin))
                for record in outputs
            },
        )

    async def list(self, *, generation: str | None = None) -> list[dict[str, Any]]:
        """Return only currently authorized, unexpired and verified saved versions."""
        _check_generation(generation)
        records = []
        async with asyncio.timeout(self._timeout):
            await self._permit(
                "list",
                {"session_id": self.session_id, "node_id": self.node_id, "generation": generation},
            )
            for record in self._outputs:
                if generation is not None and record["identity"]["generation"] != generation:
                    continue
                if not _saved(record) or _expired(record):
                    continue
                await self._read_verified(record, "reference")
                records.append(deepcopy(record))
        return records

    async def reference(self, identifier: str, *, generation: str | None = None) -> dict[str, Any]:
        """Return exact metadata after checking current source access and bytes."""
        record = self._find(identifier, generation)
        await self._read_verified(record, "reference")
        return deepcopy(record)

    async def read_saved(self, identifier: str, *, generation: str | None = None) -> bytes:
        """Read one saved content version, with no compute or candidate fallback."""
        record = self._find(identifier, generation)
        return await self._read_verified(record, "read_saved")

    async def transfer_to(
        self,
        identifier: str,
        target,
        *,
        receiver,
        transfer_id=None,
        source_context: Context | None = None,
        generation: str | None = None,
    ):
        """Deliver an independently saved version without recreating its compute."""
        return await _transfer_saved(
            self._find(identifier, generation),
            target,
            receiver=receiver,
            authorize=self._permit,
            read_saved=lambda: self.read_saved(identifier, generation=generation),
            recheck_source=lambda: self._find(identifier, generation),
            validate_source=lambda details: self._permit("validate", details),
            transfer_id=transfer_id,
            source_context=source_context,
        )

    async def save(self, identifier: str, *, generation: str | None = None) -> dict[str, Any]:
        """Preserve the selected frozen bytes with a fresh, explicit save receipt."""
        record = deepcopy(self._find(identifier, generation, saved=False))
        if record["status"] != "complete" or record["save_status"] in {"intent", "unknown"}:
            raise OutputArtifactError("reconcile the unconfirmed artifact before saving it")
        self._require_audit()
        deadline = self._deadline(record)
        intent = {**record, "save_status": "intent", "saved_location": f"saved/{identifier}"}
        expected = record
        async with asyncio.timeout_at(deadline):
            await self._permit("save", record)
            self._check_deadline(record, deadline)
            await self._update(record, lambda current: intent, deadline=deadline)
            expected = intent
            try:
                await self._event(intent, "artifact_save", "begin")
                await self._permit("validate", record)

                def preserve(current):
                    self._check_deadline(current, deadline)
                    candidate, saved = _storage_paths(self._data_root, current)
                    _save_file(candidate, saved, current)
                    self._check_deadline(current, deadline)
                    return {
                        **current,
                        "save_status": "saved",
                        "saved_at": current["saved_at"] or time.time(),
                    }

                result = await self._update(intent, preserve, deadline=deadline)
                expected = result
                await self._event(result, "artifact_save", "success")
                return result
            except BaseException as error:
                try:
                    await self._update(
                        expected, lambda current: {**current, "save_status": "unknown"}
                    )
                except BaseException:
                    pass
                if isinstance(error, asyncio.CancelledError):
                    raise
                raise OutputArtifactError(
                    "archive save is unconfirmed; reconcile its receipt before retrying"
                ) from error

    async def reconcile(self, identifier: str, *, generation: str | None = None) -> dict[str, Any]:
        """Record what retained bytes prove, without moving them or replaying a producer."""
        record = deepcopy(self._find(identifier, generation, saved=False))
        self._require_audit()
        deadline = self._deadline(record)
        async with asyncio.timeout_at(deadline):
            await self._permit("reconcile", record)
            await self._event(record, "artifact_reconcile", "begin")
            await self._permit("validate", record)

            def inspect(current):
                self._check_deadline(current, deadline)
                candidate, saved = _storage_paths(self._data_root, current)
                saved_status = _file_status(saved, current)
                result = deepcopy(current)
                if result["save_status"] != "unsaved":
                    result["save_status"] = "saved" if saved_status == "complete" else saved_status
                    if saved_status == "complete":
                        result["saved_at"] = result["saved_at"] or time.time()
                result["status"] = (
                    "complete" if saved_status == "complete" else _file_status(candidate, current)
                )
                self._check_deadline(current, deadline)
                return result

            result = await self._update(record, inspect, deadline=deadline)
            await self._event(result, "artifact_reconcile", "success")
            return result

    def _require_audit(self):
        if self._audit is None or not self._audit.available:
            raise OutputArtifactError("artifact archive writes require the current session audit")

    def _deadline(self, record):
        timeout = self._timeout
        if record["expires_at"] is not None:
            timeout = min(timeout, record["expires_at"] - time.time())
        return time.monotonic() + timeout

    @staticmethod
    def _check_deadline(record, deadline):
        if _expired(record):
            raise PermissionError("output artifact has expired")
        if time.monotonic() >= deadline:
            raise TimeoutError("artifact archive operation deadline exceeded")

    async def _update(self, expected, change, *, deadline=None):
        def update(state):
            outputs = _validate_state(
                state, self._data_root, self._origin, self.session_id, self.node_id
            )
            current = next((item for item in outputs if item["id"] == expected["id"]), None)
            if (
                current != expected
                or _source_path(state, expected["path"], self._origin)
                != self._source_paths[expected["id"]]
            ):
                raise ArtifactCatalogError(
                    "artifact changed during the operation; reload its catalog"
                )
            if deadline is not None:
                self._check_deadline(current, deadline)
            result = change(deepcopy(current))
            current.clear()
            current.update(result)
            validate_outputs(outputs)
            return state

        timeout = self._timeout if deadline is None else deadline - time.monotonic()
        if timeout <= 0:
            raise TimeoutError("artifact archive operation deadline exceeded")
        state = await run_sync_owned(
            update_workspace_state,
            self._data_root,
            update,
            timeout_seconds=timeout,
            expected_identity=self._control_identity,
        )
        self._outputs = deepcopy(state["content"]["outputs"])
        self._source_paths = {
            item["id"]: _source_path(state, item["path"], self._origin) for item in self._outputs
        }
        return deepcopy(next(item for item in self._outputs if item["id"] == expected["id"]))

    async def _event(self, record, kind, result):
        from .audit import AuditEvent
        from .control import WorkspaceIdentity

        identity = WorkspaceIdentity(**record["identity"])
        await self._audit.emit(
            AuditEvent(
                kind,
                identity.owner_id,
                identity.generation,
                "ARCHIVE",
                record["epoch"],
                result,
                operation_id=record["id"],
                path_digest=hashlib.sha256(record["path"].encode()).hexdigest(),
                request_bytes=record["size"],
                file_count=1,
                scope="managed-artifact-storage",
                reason="explicit_archive_operation",
            )
        )

    async def _read_verified(self, record: dict[str, Any], operation: str) -> bytes:
        async with asyncio.timeout(self._timeout):
            await self._permit(operation, record)
            _require_live(record)
            data = await run_sync_owned(_read_saved_bytes, self._data_root, record)
        _require_live(record)
        return data

    async def _permit(self, operation: str, details: dict[str, Any]) -> None:
        payload = deepcopy(details)
        identifier = details["source"]["id"] if "source" in details else details.get("id")
        if identifier in self._source_paths:
            payload["source_path"] = str(self._source_paths[identifier])
            if operation in {"save", "reconcile", "validate"} and "source" not in details:
                payload["destination"] = str(
                    self._data_root / "output-artifacts" / "saved" / identifier
                )
        if self._authorize is None or await self._authorize(operation, payload) is False:
            raise PermissionError(f"artifact catalog {operation} was not authorized")

    def _find(self, identifier: str, generation: str | None, *, saved=True) -> dict[str, Any]:
        _check_generation(generation)
        if not isinstance(identifier, str) or len(identifier) != 32:
            raise KeyError("unknown saved output artifact")
        record = next((item for item in self._outputs if item["id"] == identifier), None)
        if record is None:
            raise KeyError("unknown saved output artifact")
        if generation is not None and record["identity"]["generation"] != generation:
            raise PermissionError("output artifact belongs to a different generation")
        if _expired(record):
            raise PermissionError("output artifact has expired")
        if saved:
            _require_live(record)
        return record


def _validate_state(state, root, origin, session_id, node_id):
    if (
        not isinstance(state, dict)
        or state.get("version") != 1
        or not isinstance(state.get("sandbox_state"), dict)
    ):
        raise ArtifactCatalogError("artifact catalog workspace state is invalid")
    if state.get("origin") != str(origin) or state.get("session_id") != session_id:
        raise PermissionError("artifact catalog belongs to another conversation or project")
    content = state.get("content")
    if (
        not isinstance(content, dict)
        or content.get("version") != 1
        or content.get("owner") != str(root / "checkpoints" / "remote")
    ):
        raise ArtifactCatalogError("artifact catalog has a different workspace namespace")
    control = state.get("control")
    if control is not None:
        identity = control.get("identity") if isinstance(control, dict) else None
        if (
            not isinstance(identity, dict)
            or identity.get("session_id") != session_id
            or identity.get("node_id") != node_id
        ):
            raise PermissionError("artifact catalog control belongs to another owner")
    outputs = content.get("outputs", [])
    try:
        validate_outputs(outputs)
    except (ValueError, KeyError, TypeError):
        raise ArtifactCatalogError("artifact catalog contains invalid output metadata") from None
    if any(
        record["identity"]["session_id"] != session_id or record["identity"]["node_id"] != node_id
        for record in outputs
    ):
        raise PermissionError("artifact catalog contains another owner's output")
    return outputs


def _storage_paths(root, record):
    storage = root / "output-artifacts"
    candidate = storage / "candidates" / record["id"]
    saved = storage / "saved" / record["id"]
    for path in (storage, candidate.parent, saved.parent):
        if path.exists() or path.is_symlink():
            if not stat.S_ISDIR(path.lstat().st_mode):
                raise ArtifactCatalogError("artifact storage must use ordinary owned directories")
    for path in (candidate, saved):
        if path.exists() or path.is_symlink():
            if not stat.S_ISREG(path.lstat().st_mode):
                raise ArtifactCatalogError("artifact storage must use ordinary owned files")
    return candidate, saved


def _identity_part(value: object) -> bool:
    return isinstance(value, str) and 0 < len(value) <= 256


def _source_path(state, relative, origin):
    """Project the saved input binding for permission checks, never source reads."""
    imported = state.get("imported")
    roots = state.get("source_roots")
    if not isinstance(imported, dict) or not isinstance(roots, dict):
        raise ArtifactCatalogError("artifact source bindings are invalid")
    for prefix in roots:
        if not isinstance(prefix, str) or workspace_relative_path(prefix).as_posix() != prefix:
            raise ArtifactCatalogError("artifact source root is invalid")
    source = imported.get(relative)
    if source is not None:
        if not isinstance(source, dict) or not isinstance(source.get("source"), str):
            raise ArtifactCatalogError("artifact source binding is invalid")
        result = Path(source["source"])
    else:
        path = PurePosixPath(relative)
        result = origin / relative
        for prefix, value in sorted(
            roots.items(), key=lambda item: len(PurePosixPath(item[0]).parts), reverse=True
        ):
            if not isinstance(value, str) or not Path(value).is_absolute():
                raise ArtifactCatalogError("artifact source root is invalid")
            if path.is_relative_to(PurePosixPath(prefix)):
                result = Path(value).joinpath(*path.relative_to(prefix).parts)
                break
    if not result.is_absolute():
        raise ArtifactCatalogError("artifact source binding is not absolute")
    return result


def _check_generation(generation: str | None) -> None:
    if generation is not None and not _identity_part(generation):
        raise ValueError("output generation must be a nonempty identifier")


def _saved(record: dict[str, Any]) -> bool:
    return record["status"] == "complete" and record["save_status"] == "saved"


def _expired(record: dict[str, Any]) -> bool:
    return record["expires_at"] is not None and time.time() >= record["expires_at"]


def _require_live(record: dict[str, Any]) -> None:
    if _expired(record):
        raise PermissionError("output artifact has expired")
    if not _saved(record):
        raise ArtifactCatalogError("output artifact has no confirmed independent save")


def _load_state(root: Path) -> dict[str, Any]:
    path = root / "state.json"
    try:
        if not stat.S_ISREG(path.lstat().st_mode):
            raise ArtifactCatalogError("artifact catalog state must be an ordinary file")
        with path.open("rb") as stream:
            raw = stream.read(MAX_CATALOG_STATE_BYTES + 1)
        if len(raw) > MAX_CATALOG_STATE_BYTES:
            raise ArtifactCatalogError("artifact catalog state exceeds its metadata limit")
        state = json.loads(raw)
        if (
            not isinstance(state, dict)
            or state.get("version") != 1
            or not isinstance(state.get("sandbox_state"), dict)
        ):
            raise ArtifactCatalogError("artifact catalog workspace state is invalid")
        return state
    except (OSError, UnicodeError, json.JSONDecodeError):
        raise ArtifactCatalogError(
            "artifact catalog workspace state is unavailable or invalid"
        ) from None


def _read_saved_bytes(root: Path, record: dict[str, Any]) -> bytes:
    storage = root / "output-artifacts"
    saved = storage / "saved"
    path = saved / record["id"]
    try:
        if storage.is_symlink() or saved.is_symlink() or not stat.S_ISREG(path.lstat().st_mode):
            raise ArtifactCatalogError("saved artifact path must use ordinary owned files")
        return _candidate_bytes(path, record)
    except (OSError, ValueError):
        raise ArtifactCatalogError(
            f"saved artifact {record['id']} is missing or fails integrity validation"
        ) from None

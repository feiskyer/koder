"""Explicit three-way refresh of already authorized workspace input files."""

from __future__ import annotations

import asyncio
import fnmatch
import hashlib
import inspect
import io
import os
import shlex
import stat
import uuid
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path, PurePosixPath

from agents.sandbox.errors import WorkspaceReadNotFoundError
from agents.sandbox.types import Permissions

from koder_agent.utils.async_tasks import run_sync_owned

from .audit import AuditEvent
from .control import Phase, WorkspaceIdentity
from .directory_refresh import kind
from .manifest import DEFAULT_EXCLUDES, MAX_INPUT_FILE_BYTES, ImportedFile, workspace_relative_path
from .workspace_io import WorkspaceConflictError, _candidate_bytes, _stage_candidate

MAX_REFRESH_BATCHES = 64
MAX_REFRESH_FILES = 512
_STATES = {
    "staging",
    "pending",
    "intent",
    "applied",
    "unchanged",
    "kept",
    "conflict",
    "unknown",
    "failed",
}
_DECISIONS = {"replace", "agree", "unchanged", "keep", "conflict"}


class InputRefreshError(RuntimeError):
    """A refresh failed without authorizing replay of a possibly applied write."""

    unsafe_to_replay = True


def _hex(value, length):
    return (
        isinstance(value, str)
        and len(value) == length
        and all(c in "0123456789abcdef" for c in value)
    )


def _version(data: bytes | None, mode: int | None):
    return {
        "sha256": hashlib.sha256(data).hexdigest() if data is not None else None,
        "size": len(data) if data is not None else 0,
        "mode": mode if data is not None else None,
    }


def _same(left, right):
    if kind(left) != kind(right):
        return False
    if kind(left) == "directory":
        return (
            left.get("mode") is None
            or right.get("mode") is None
            or (left["mode"] & 0o111) == (right["mode"] & 0o111)
        )
    return left["sha256"] == right["sha256"] and (
        left["sha256"] is None or (left["mode"] & 0o111) == (right["mode"] & 0o111)
    )


def validate_refreshes(records):
    """Validate receipt shape only; live source binding is checked by the service."""
    if not isinstance(records, list) or len(records) > MAX_REFRESH_BATCHES:
        raise ValueError("invalid input refresh ledger")
    seen = set()
    for batch in records:
        if (
            not isinstance(batch, dict)
            or not _hex(batch.get("id"), 32)
            or batch["id"] in seen
            or not isinstance(batch.get("identity"), dict)
            or set(batch["identity"]) != {"runtime_id", "session_id", "node_id", "generation"}
            or any(not isinstance(value, str) or not value for value in batch["identity"].values())
            or type(batch.get("epoch")) is not int
            or batch["epoch"] < 0
            or type(batch.get("checkpoint")) is not int
            or batch["checkpoint"] < 1
            or not isinstance(batch.get("policy_digest"), str)
            or not isinstance(batch.get("items"), list)
            or len(batch["items"]) > MAX_REFRESH_FILES
        ):
            raise ValueError("invalid input refresh identity")
        seen.add(batch["id"])
        unprepared = batch.get("unprepared", [])
        if (
            not isinstance(unprepared, list)
            or any(not isinstance(path, str) for path in unprepared)
            or len(unprepared) + len(batch["items"]) > MAX_REFRESH_FILES
        ):
            raise ValueError("invalid unprepared input refresh selection")
        for path in unprepared:
            workspace_relative_path(path)
        directories = batch.get("directories", [])
        if (
            not isinstance(directories, list)
            or any(not isinstance(path, str) for path in directories)
            or len(set(directories)) != len(directories)
        ):
            raise ValueError("invalid input refresh directories")
        for directory in directories:
            workspace_relative_path(directory)
        paths = set()
        for item in batch["items"]:
            if (
                not isinstance(item, dict)
                or item.get("status") not in _STATES
                or item.get("decision") not in _DECISIONS
                or not isinstance(item.get("source"), str)
                or not Path(item["source"]).is_absolute()
                or workspace_relative_path(item.get("path", "")).as_posix() != item["path"]
                or item["path"] in paths
            ):
                raise ValueError("invalid input refresh item")
            paths.add(item["path"])
            for name in ("baseline", "host", "workspace"):
                version = item.get(name)
                if not isinstance(version, dict):
                    raise ValueError("invalid input refresh version")
                digest, mode = version.get("sha256"), version.get("mode")
                entry_kind = kind(version)
                if entry_kind not in {
                    "file",
                    "missing",
                    "directory",
                    "symlink",
                    "other",
                    "unknown",
                }:
                    raise ValueError("invalid input refresh entry kind")
                if entry_kind == "missing" and (
                    mode is not None or name != "baseline" and version.get("size") != 0
                ):
                    raise ValueError("invalid missing input refresh version")
                if entry_kind == "file" and (
                    not _hex(digest, 64) or type(mode) is not int or not 0 <= mode <= 0o777
                ):
                    raise ValueError("invalid input refresh version")
                if entry_kind in {"directory", "symlink", "other", "unknown"} and (
                    digest is not None
                    or version.get("size", 0) != 0
                    or mode is not None
                    and (type(mode) is not int or not 0 <= mode <= 0o777)
                    or name != "baseline"
                    and mode is None
                    or entry_kind == "unknown"
                    and name != "baseline"
                ):
                    raise ValueError("invalid directory refresh version")
                if name != "baseline" and (
                    type(version.get("size")) is not int
                    or not 0 <= version["size"] <= MAX_INPUT_FILE_BYTES
                ):
                    raise ValueError("invalid input refresh size")
            candidate = item.get("candidate")
            if (
                kind(item["host"]) == "file"
                and item["decision"] in {"replace", "conflict"}
                and candidate is None
            ) or (candidate is not None and kind(item["host"]) != "file"):
                raise ValueError("input refresh candidate does not match its entry kind")
            if "trees" in item and (
                not isinstance(item["trees"], dict)
                or type(item.get("trees_complete", True)) is not bool
                or set(item["trees"])
                != {"baseline_host", "baseline_workspace", "host", "workspace"}
                or any(not _hex(value, 64) for value in item["trees"].values())
                or any(
                    kind(item[name]) in {"unknown", "symlink", "other"}
                    for name in ("baseline", "host", "workspace")
                )
                and item["decision"] != "conflict"
            ):
                raise ValueError("invalid directory refresh tree receipt")
            if (
                kind(item["host"]) == "directory"
                and item["status"] in {"intent", "applied", "unknown"}
                and (
                    type(item.get("materialized_mode")) is not int
                    or not 0 <= item["materialized_mode"] <= 0o777
                )
            ):
                raise ValueError("directory refresh has no materialized mode receipt")
            authorization = item.get("authorization")
            if authorization is not None and (
                not isinstance(authorization, dict)
                or not isinstance(authorization.get("identity"), dict)
                or set(authorization["identity"])
                != {"runtime_id", "session_id", "node_id", "generation"}
                or type(authorization.get("epoch")) is not int
                or authorization["epoch"] < 0
            ):
                raise ValueError("invalid input refresh authorization")
            if candidate is not None:
                parts = candidate.split("/") if isinstance(candidate, str) else []
                if (
                    len(parts) != 2
                    or not _hex(parts[0], 32)
                    or not parts[1].isascii()
                    or not parts[1].isdecimal()
                    or int(parts[1]) >= MAX_REFRESH_FILES
                ):
                    raise ValueError("invalid input refresh candidate")
        if len(set(unprepared)) != len(unprepared) or paths.intersection(unprepared):
            raise ValueError("duplicate input refresh selection")


class InputRefresh:
    """Refresh selected files under a caller-owned, fixed quiescence ticket.

    ``recheck`` must attest that tools, commands and MCP writers are quiescent,
    and that this owner's identity, epoch, phase, plan and original deadlines
    still apply. It grants no file authority: callbacks keep host reads,
    workspace writes and exact backend receipt consent separate.
    """

    def __init__(
        self,
        *,
        files,
        owner,
        data_root,
        authorize_host,
        authorize_workspace,
        authorize_transfer,
        persist=None,
        recovery_identity: WorkspaceIdentity | None = None,
        excludes=DEFAULT_EXCLUDES,
        read_bounded=None,
        backend=None,
    ):
        self.files, self.owner = files, owner
        self.data_root = Path(data_root)
        self.authorize_host = authorize_host
        self.authorize_workspace = authorize_workspace
        self.authorize_transfer = authorize_transfer
        self.persist = persist or files._persist_content
        self.recovery_identity = recovery_identity
        self.excludes = tuple(excludes)
        self.read_bounded = read_bounded
        self.backend = backend
        self.budget = files.prepared.input_budget

    @property
    def records(self):
        return self.files.content.refreshes

    def _ticket(self, check):
        if not callable(check):
            raise TypeError("input refresh requires a quiescence ticket")
        identity, epoch, plan, phase = (
            self.owner.identity,
            self.owner.epoch,
            self.owner.plan,
            self.owner.phase,
        )

        def recheck():
            check()
            if (
                self.owner.identity != identity
                or self.owner.epoch != epoch
                or self.owner.plan is not plan
                or self.owner.phase != phase
                or phase not in {Phase.RUN, Phase.SEALING}
                or self.owner.lock_reasons
                or self.owner.deadline_reason() is not None
                or not self.owner.audit.available
                or self.owner._activities
            ):
                raise PermissionError("input refresh quiescence was revoked, busy or expired")

        recheck()
        return recheck

    async def _await(self, awaitable, check):
        try:
            check()
        except BaseException:
            if inspect.iscoroutine(awaitable):
                awaitable.close()
            raise
        value = await awaitable
        check()
        return value

    async def _save(self, *, budget_changed=False):
        try:
            await self.persist()
        except BaseException:
            if budget_changed:
                self.budget.known = False
            self.owner.revoke_access("input_refresh_persistence_failed")
            raise

    def _source(self, relative):
        path = workspace_relative_path(relative)
        prepared = self.files.prepared
        imported = prepared.imported.get(relative)
        roots = [
            (PurePosixPath(prefix), source)
            for prefix, source in prepared.source_roots.items()
            if path.is_relative_to(PurePosixPath(prefix))
        ]
        if imported is None and not roots:
            raise PermissionError("input refresh requires an existing authorized source binding")
        if imported is None and self._excluded(relative):
            raise PermissionError("input refresh path is excluded")
        source = imported.source if imported is not None else prepared.source_path(path)
        # Existing file bindings are exact resolved sources; new paths must stay
        # below a directory binding without following a newly introduced symlink.
        base = max(roots, key=lambda pair: len(pair[0].parts))[1] if roots else source.parent
        if imported is not None and not source.is_relative_to(base):
            base = source.parent
        current = source
        while current != base:
            if current.is_symlink():
                raise PermissionError("input refresh cannot follow a new source symlink")
            if current == current.parent:
                raise PermissionError("input refresh source escaped its binding")
            current = current.parent
        if base.is_symlink():
            raise PermissionError("input refresh source binding became a symlink")
        return source

    def _excluded(self, relative):
        path = PurePosixPath(relative)
        prepared = self.files.prepared
        if relative in prepared.imported:
            return False
        roots = [
            PurePosixPath(prefix) for prefix in prepared.source_roots if path.is_relative_to(prefix)
        ]
        if roots:
            if any(
                path == PurePosixPath(omitted) or path.is_relative_to(PurePosixPath(omitted))
                for omitted in prepared.excluded
            ):
                return True
            prefix = min(roots, key=lambda prefix: len(prefix.parts))
            local = path.relative_to(prefix)
            if any(
                fnmatch.fnmatchcase(local.as_posix(), pattern)
                or any(fnmatch.fnmatchcase(part, pattern) for part in local.parts)
                for pattern in self.excludes
            ):
                return True
        return False

    async def _host(self, source, check):
        await self._await(self.authorize_host(source), check)
        limit = (
            min(MAX_INPUT_FILE_BYTES, self.budget.limits.max_file_bytes)
            if self.budget.limits
            else MAX_INPUT_FILE_BYTES
        )
        return await self._await(run_sync_owned(_host_file, source, limit), check)

    async def _metadata(self, session, path, check):
        from .backend_control import WorkspaceFileOperationsBackend

        if isinstance(self.backend, WorkspaceFileOperationsBackend):
            return await self._await(
                self.backend.workspace_metadata(session, Path(path), user=self.files.user), check
            )
        result = await self._await(
            session.exec("ls", "-ldn", "--", Path(path), shell=False, user=self.files.user), check
        )
        if not result.ok():
            try:
                await self._read_workspace(session, path, 1, check)
            except WorkspaceReadNotFoundError:
                return None
            raise InputRefreshError("workspace metadata could not be read")
        mode_text = result.stdout.split(None, 1)[0].decode("ascii")
        return mode_text[0], Permissions.from_str(mode_text).to_mode() & 0o777

    async def _chmod(self, session, path, mode, check):
        from .backend_control import WorkspaceFileOperationsBackend

        if isinstance(self.backend, WorkspaceFileOperationsBackend):
            await self._await(
                self.backend.chmod_workspace(session, Path(path), mode, user=self.files.user), check
            )
            return
        result = await self._await(
            session.exec(
                "/bin/chmod", format(mode, "o"), Path(path), shell=False, user=self.files.user
            ),
            check,
        )
        if not result.ok():
            raise InputRefreshError("input refresh file permissions were not applied")

    async def _rmdir(self, session, path, check, *, user):
        from .backend_control import WorkspaceFileOperationsBackend

        if isinstance(self.backend, WorkspaceFileOperationsBackend):
            await self._await(
                self.backend.remove_empty_directory(session, Path(path), user=user),
                check,
            )
            return
        result = await self._await(
            session.exec("/bin/rmdir", "--", Path(path), shell=False, user=user), check
        )
        if not result.ok():
            raise InputRefreshError("directory removal was not confirmed")

    async def _read_workspace(self, session, path, maximum, check):
        operation = (
            self.read_bounded(
                Path(path),
                user=self.files.user,
                max_bytes=maximum,
                timeout=self.owner.limits.inputs.timeout_seconds,
            )
            if self.read_bounded is not None
            else session.read_bounded(Path(path), max_bytes=maximum)
        )
        return await self._await(operation, check)

    async def _workspace(self, session, path, check):
        await self._new_parents(session, path, check)
        metadata = await self._metadata(session, path, check)
        if metadata is None:
            return _version(None, None)
        kind, mode = metadata
        if kind != "-":
            raise InputRefreshError("input refresh currently requires explicit regular file paths")
        maximum = (
            min(MAX_INPUT_FILE_BYTES, self.budget.limits.max_file_bytes)
            if self.budget.limits
            else MAX_INPUT_FILE_BYTES
        )
        data = await self._read_workspace(session, path, maximum + 1, check)
        if len(data) > maximum:
            raise InputRefreshError("workspace comparison file exceeds its input limit")
        return _version(data, mode)

    async def _new_parents(self, session, path, check):
        missing = []
        for parent in reversed(PurePosixPath(path).parents):
            if parent == PurePosixPath("."):
                continue
            metadata = await self._metadata(session, parent.as_posix(), check)
            if metadata is None:
                missing.append(parent.as_posix())
            elif metadata[0] != "d":
                raise WorkspaceConflictError("input refresh parent is not a workspace directory")
        return missing

    def _candidate(self, item):
        return self.data_root / "candidates" / item["candidate"]

    async def _cached_candidate(self, source, host, check):
        for batch in reversed(self.records):
            if batch["identity"] != asdict(self.owner.identity):
                continue
            for item in reversed(batch["items"]):
                if (
                    item["source"] != str(source)
                    or item["candidate"] is None
                    or not _same(item["host"], host)
                ):
                    continue
                try:
                    await self._await(
                        run_sync_owned(_candidate_bytes, self._candidate(item), host), check
                    )
                except (FileNotFoundError, WorkspaceConflictError):
                    continue
                return item["candidate"]
        return None

    def _batch(self, identifier):
        validate_refreshes(self.records)
        batch = next((batch for batch in self.records if batch["id"] == identifier), None)
        accepted = {self.owner.identity}
        if self.recovery_identity is not None and (
            self.recovery_identity.session_id,
            self.recovery_identity.node_id,
        ) == (self.owner.identity.session_id, self.owner.identity.node_id):
            accepted.add(self.recovery_identity)
        if (
            batch is None
            or WorkspaceIdentity(**batch["identity"]) not in accepted
            or batch["policy_digest"] != self.owner.plan.policy_digest
        ):
            raise PermissionError("input refresh receipt belongs to another owner or plan")
        for item in batch["items"]:
            if str(self._source(item["path"])) != item["source"]:
                raise PermissionError("input refresh source binding changed")
        return batch

    async def refresh(self, paths, *, recheck):
        """Freeze selected input versions and refresh them at one quiescent point."""
        check = self._ticket(recheck)
        validate_refreshes(self.records)
        if self.files.user is not None and self.read_bounded is None:
            raise InputRefreshError("explicit runAs refresh needs a trusted bounded file reader")
        if not self.budget.known:
            raise InputRefreshError("saved input budget is unknown; start a new generation")
        if not paths or len(paths) > MAX_REFRESH_FILES:
            raise ValueError("input refresh requires a bounded, nonempty file selection")
        relative = [self.files.relative(path) for path in paths]
        if len(set(relative)) != len(relative):
            raise ValueError("input refresh contains duplicate paths")
        async with self.files.snapshot_scope():
            self.files.content.require_export_ready()
            if len(self.records) >= MAX_REFRESH_BATCHES:
                raise InputRefreshError("input refresh receipt capacity reached")
            if any(
                item["status"] in {"intent", "unknown", "staging", "pending"}
                for batch in self.records
                for item in batch["items"]
            ):
                raise InputRefreshError(
                    "reconcile or explicitly continue the previous refresh first"
                )
            from .directory_refresh import DirectoryPlan

            deadline = self.budget.operation_deadline(initial=False)
            async with asyncio.timeout_at(deadline):
                session = await self._await(self.files.workspace.start(), check)
                directories = DirectoryPlan(self, session, check, MAX_REFRESH_FILES)
                tree = await directories.contains_directory(relative)
                if tree:
                    relative = await directories.collect(relative)
            batch = {
                "id": uuid.uuid4().hex,
                "identity": asdict(self.owner.identity),
                "epoch": self.owner.epoch,
                "policy_digest": self.owner.plan.policy_digest,
                "directories": [],
                "unprepared": list(relative),
                "checkpoint": self.files.begin_turn(),
                "items": [],
            }
            self.records.append(batch)
            await self._await(self._save(), check)
            async with asyncio.timeout_at(deadline):
                for path in relative:
                    if tree and directories.special(path):
                        await directories.prepare(batch, path)
                    else:
                        await self._prepare_item(batch, session, path, check)
                await self._apply(batch, session, check)
            return deepcopy(batch)

    async def _prepare_item(self, batch, session, path, check):
        source = self._source(path)
        data, host = await self._host(source, check)
        await self._await(self.authorize_workspace("read_file", {"path": path}), check)
        workspace = await self._workspace(session, path, check)
        imported = self.files.prepared.imported.get(path)
        baseline = {
            "sha256": imported.sha256 if imported else None,
            "mode": imported.mode & 0o777 if imported and imported.sha256 is not None else None,
        }
        materialized = {
            **baseline,
            "mode": (
                imported.materialized_mode
                if imported.materialized_mode is not None
                else imported.mode
            )
            & 0o777
            if imported
            else None,
        }
        host_changed, workspace_changed = (
            not _same(host, baseline),
            not _same(workspace, materialized),
        )
        decision = (
            "unchanged"
            if not host_changed and not workspace_changed
            else "keep"
            if not host_changed
            else "agree"
            if _same(host, workspace)
            else "replace"
            if not workspace_changed
            else "conflict"
        )
        item = {
            "path": path,
            "source": str(source),
            "baseline": baseline,
            "host": host,
            "workspace": workspace,
            "decision": decision,
            "status": {"unchanged": "unchanged", "keep": "kept", "conflict": "conflict"}.get(
                decision, "pending"
            ),
            "candidate": None,
            "authorization": None,
        }
        await self._stage_item(batch, session, item, data, check)

    async def _stage_item(self, batch, session, item, data, check):
        path, source, host, decision = (
            item["path"],
            Path(item["source"]),
            item["host"],
            item["decision"],
        )
        if decision == "replace":
            await self._authorize_change(item, check)
        directories = (
            await self._new_parents(session, path, check)
            if decision == "replace" and kind(host) != "missing"
            else []
        )
        new_directories = [path for path in directories if path not in batch["directories"]]
        creates_directory = (
            decision == "replace"
            and kind(host) == "directory"
            and kind(item["workspace"]) == "missing"
        )
        cached = None
        if decision in {"replace", "conflict"} and data is not None:
            cached = await self._cached_candidate(source, host, check)
            item["candidate"] = cached or f"{batch['id']}/{len(batch['items'])}"
        if item["candidate"] is not None or decision == "replace":
            await self._approve_transfer(item, check)
            if cached is not None:
                async with self.budget.reserve(self.budget.operation_deadline(initial=False)):
                    self.budget.count_entries(len(new_directories))
                    batch["items"].append(item)
                    batch["unprepared"].remove(path)
                    batch["directories"].extend(new_directories)
                    if creates_directory and path not in batch["directories"]:
                        batch["directories"].append(path)
                    await self._await(self._save(budget_changed=bool(new_directories)), check)
            else:
                async with self.budget.reserve(self.budget.operation_deadline(initial=False)):
                    self.budget.count_entries(1 + len(new_directories))
                    if data is not None:
                        self.budget.count_file(len(data))
                    batch["items"].append(item)
                    batch["unprepared"].remove(path)
                    batch["directories"].extend(new_directories)
                    if creates_directory and path not in batch["directories"]:
                        batch["directories"].append(path)
                    await self._await(self._save(budget_changed=True), check)
            if item["candidate"] is not None and cached is None:
                try:
                    await self._await(
                        run_sync_owned(_stage_candidate, self._candidate(item), data), check
                    )
                except BaseException:
                    item["status"] = "failed"
                    await self._save()
                    raise
        else:
            batch["items"].append(item)
            batch["unprepared"].remove(path)
        await self._await(self._save(), check)

    async def apply(self, identifier, *, recheck):
        """Explicitly continue known unsent items without charging candidates again."""
        check = self._ticket(recheck)
        if not self.budget.known:
            raise InputRefreshError("saved input budget is unknown; start a new generation")
        async with self.files.snapshot_scope():
            self.files.content.require_export_ready()
            batch = self._batch(identifier)
            if any(item["status"] in {"intent", "unknown", "staging"} for item in batch["items"]):
                raise InputRefreshError("unknown refresh writes cannot be replayed")
            async with asyncio.timeout_at(self.budget.operation_deadline(initial=False)):
                session = await self._await(self.files.workspace.start(), check)
                await self._apply(batch, session, check)
            return deepcopy(batch)

    async def _apply(self, batch, session, check):
        from .directory_refresh import apply_directory, ordered

        for index, item in ordered(batch["items"]):
            if item["status"] != "pending":
                continue
            if "trees" in item:
                await apply_directory(self, batch, index, item, session, check)
                continue
            path = item["path"]
            _data, host = await self._host(Path(item["source"]), check)
            current = await self._workspace(session, path, check)
            if not _same(host, item["host"]) or not _same(current, item["workspace"]):
                item["status"] = "conflict"
                await self._await(self._save(), check)
                continue
            if item["decision"] == "agree":
                self._applied(item, current)
                await self._await(self._save(), check)
                continue
            await self._authorize_change(item, check)
            await self._approve_transfer(item, check)
            preimage = None
            if current["sha256"] is not None:
                preimage = await self._read_workspace(session, path, current["size"] + 1, check)
                if hashlib.sha256(preimage).hexdigest() != current["sha256"]:
                    raise WorkspaceConflictError("workspace changed before its refresh checkpoint")
            await self._await(
                run_sync_owned(
                    self.files.checkpoints.record_content, path, batch["checkpoint"], preimage
                ),
                check,
            )
            data = (
                await self._await(
                    run_sync_owned(_candidate_bytes, self._candidate(item), item["host"]), check
                )
                if item["candidate"]
                else None
            )
            mode = (
                ((current["mode"] & 0o666) | (item["host"]["mode"] & 0o111))
                if current["sha256"] is not None and data is not None
                else item["host"]["mode"]
            )
            item["materialized_mode"] = mode
            item["status"] = "intent"
            await self._await(self._save(), check)
            try:
                await self._await(self._event(batch, index, item, "begin"), check)
                if not _same(await self._workspace(session, path, check), current):
                    raise WorkspaceConflictError("workspace changed before input refresh")
                self.files.read_state.forget_workspace_read(self.files.namespace, path)
                await self._publish(session, item, data, mode, check)
                observed = await self._workspace(session, path, check)
                if not _same(observed, item["host"]):
                    raise InputRefreshError("refreshed workspace bytes were not confirmed")
                self._applied(item, observed)
                await self._await(self._save(), check)
                await self._await(self._event(batch, index, item, "success"), check)
            except BaseException:
                item["status"] = "unknown"
                self.owner.revoke_access("input_refresh_unconfirmed")
                try:
                    await self._save()
                except BaseException:
                    pass
                raise

    async def _approve_transfer(self, item, check):
        if item.get("authorization") != {
            "identity": asdict(self.owner.identity),
            "epoch": self.owner.epoch,
        }:
            permitted = await self._await(
                self.authorize_transfer(
                    {
                        "source": {"path": item["source"], **item["host"]},
                        "destination": {"backend": self.owner.plan.backend, "path": item["path"]},
                        "identity": asdict(self.owner.identity),
                    }
                ),
                check,
            )
            if permitted is False:
                raise PermissionError("input refresh destination transfer was not authorized")
            item["authorization"] = {
                "identity": asdict(self.owner.identity),
                "epoch": self.owner.epoch,
            }

    async def _authorize_change(self, item, check):
        path = item["path"]
        await self._await(self.authorize_workspace("write_file", {"path": path}), check)
        if kind(item["host"]) == "missing":
            command = "/bin/rmdir" if "trees" in item else "rm"
            await self._await(
                self.authorize_workspace(
                    "run_shell",
                    {"command": f"{command} -- {shlex.quote(path)}", "_sandbox_path": path},
                ),
                check,
            )

    async def _publish(self, session, item, data, mode, check):
        path = Path(item["path"])
        if data is None:
            await self._await(session.rm(path, user=self.files.user), check)
            return
        temporary = path.parent / f".koder-refresh-{uuid.uuid4().hex}"
        await self._await(session.mkdir(path.parent, parents=True, user=self.files.user), check)
        try:
            await self._await(
                session.write(temporary, io.BytesIO(data), user=self.files.user), check
            )
            await self._chmod(session, temporary, mode, check)
            await self._await(session.mv(temporary, path, user=self.files.user), check)
        finally:
            # Remove only this operation's private temporary path, including on revocation.
            try:
                async with asyncio.timeout(5):
                    await session.rm(temporary, user=self.files.user)
            except Exception:
                pass

    def _applied(self, item, workspace):
        previous = self.files.prepared.imported.get(item["path"])
        host = item["host"]
        baseline = {
            "sha256": previous.sha256 if previous else None,
            "mode": previous.mode & 0o777 if previous and previous.sha256 is not None else None,
        }
        if not _same(baseline, item["baseline"]) and not _same(baseline, host):
            raise WorkspaceConflictError(
                "input refresh baseline changed; explicit resolution is required"
            )
        mode = host["mode"] if host["mode"] is not None else previous.mode if previous else 0o644
        self.files.prepared.imported[item["path"]] = ImportedFile(
            Path(item["source"]), host["sha256"], mode, workspace["mode"]
        )
        if item["status"] != "applied" and not _same(baseline, host):
            self.files.content.revision += 1
        item["status"] = "applied"
        item["revision"] = self.files.content.revision
        self.files.read_state.forget_workspace_read(self.files.namespace, item["path"])

    async def reconcile(self, identifier, *, recheck):
        """Confirm actual matching writes without replaying an unknown operation."""
        check = self._ticket(recheck)
        async with (
            self.files.snapshot_scope(),
            asyncio.timeout_at(self.budget.operation_deadline(initial=False)),
        ):
            batch = self._batch(identifier)
            session = await self._await(self.files.workspace.start(), check)
            for item in batch["items"]:
                if "trees" in item and item["status"] in {"intent", "unknown"}:
                    from .directory_refresh import reconcile_directory

                    await reconcile_directory(self, item, session, check)
                    continue
                if item["status"] == "pending" and item["candidate"] is not None:
                    try:
                        await self._await(
                            run_sync_owned(_candidate_bytes, self._candidate(item), item["host"]),
                            check,
                        )
                    except (FileNotFoundError, WorkspaceConflictError):
                        # No workspace intent was recorded. Do not resend or reconstruct
                        # the candidate; mark the interrupted local preparation failed.
                        item["status"] = "failed"
                    continue
                if item["status"] not in {"intent", "unknown"}:
                    continue
                await self._await(
                    self.authorize_workspace("read_file", {"path": item["path"]}), check
                )
                current = await self._workspace(session, item["path"], check)
                if _same(current, item["host"]):
                    self._applied(item, current)
            await self._await(self._save(), check)
            return deepcopy(batch)

    async def _event(self, batch, index, item, result):
        await self.owner.audit.emit(
            AuditEvent(
                "file_refresh",
                self.owner.identity.owner_id,
                self.owner.identity.generation,
                str(self.owner.phase),
                self.owner.epoch,
                result,
                operation_id=f"{batch['id']}:{index}",
                path_digest=hashlib.sha256(item["path"].encode()).hexdigest(),
                request_bytes=item["host"]["size"],
                file_count=1,
                scope="backend-file-channel",
            )
        )


def _host_file(path: Path, maximum: int):
    descriptor = os.open(path.anchor, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for part in path.parts[1:-1]:
            child = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
        file_descriptor = os.open(
            path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=descriptor
        )
        with os.fdopen(file_descriptor, "rb") as stream:
            metadata = os.fstat(stream.fileno())
            if not stat.S_ISREG(metadata.st_mode):
                raise InputRefreshError("input refresh requires an authorized regular host file")
            data = stream.read(maximum + 1)
            after = os.fstat(stream.fileno())
    except FileNotFoundError:
        return None, _version(None, None)
    finally:
        os.close(descriptor)
    if len(data) > maximum:
        raise InputRefreshError("host refresh input exceeds its single-file limit")
    if (metadata.st_dev, metadata.st_ino, metadata.st_size, metadata.st_mtime_ns) != (
        after.st_dev,
        after.st_ino,
        after.st_size,
        after.st_mtime_ns,
    ):
        raise WorkspaceConflictError("host input changed while it was read")
    return data, _version(data, stat.S_IMODE(after.st_mode) & 0o777)

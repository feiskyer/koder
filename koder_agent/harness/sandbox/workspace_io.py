"""Remote file edits, read evidence, checkpoints and explicit host exports."""

from __future__ import annotations

import asyncio
import fnmatch
import hashlib
import inspect
import io
import os
import posixpath
import shlex
import shutil
import stat
import tempfile
import uuid
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager, nullcontext
from contextvars import ContextVar
from functools import wraps
from pathlib import Path, PurePosixPath
from typing import Any

from agents.sandbox.apply_patch import WorkspaceEditor
from agents.sandbox.capabilities.tools.apply_patch_tool import SandboxApplyPatchTool
from agents.sandbox.errors import WorkspaceReadNotFoundError
from agents.sandbox.types import User

from koder_agent.harness.checkpoint import CheckpointStore, WorkspaceCheckpointStore
from koder_agent.tools.file_state import ReadFileState
from koder_agent.utils.async_tasks import run_sync_owned

from .content import MAX_EXPORT_BYTES, MAX_EXPORT_FILES, ContentLedger, WorkspaceChange
from .manifest import ImportedFile, PreparedManifest, workspace_relative_path
from .sessions import SandboxWorkspace

AuthorizeOperation = Callable[[str, dict[str, Any]], Awaitable[None]]


def _unchecked() -> None:
    pass


def _workspace_operation(method):
    @wraps(method)
    async def invoke(self, *args, **kwargs):
        with self.operation_scope() as recheck:
            token = self._operation_check.set(recheck)
            try:
                recheck()
                result = await method(self, *args, **kwargs)
                recheck()
                return result
            finally:
                self._operation_check.reset(token)

    return invoke


class _OperationSession:
    """Check the same operation ticket at each SDK file I/O boundary."""

    def __init__(self, session, recheck):
        self._session, self._recheck = session, recheck

    def __getattr__(self, name):
        value = getattr(self._session, name)
        if not inspect.iscoroutinefunction(value):
            return value

        async def invoke(*args, **kwargs):
            self._recheck()
            result = await value(*args, **kwargs)
            self._recheck()
            return result

        return invoke


class WorkspaceConflictError(ValueError):
    """A host or remote preimage changed after it was observed."""


def _host_digest(path: Path) -> str | None:
    if path.is_symlink():
        raise WorkspaceConflictError(f"export destination is a symlink: {path}")
    if path.exists() and not path.is_file():
        raise WorkspaceConflictError(f"export destination is not a regular file: {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def _export_file(
    path: Path, data: bytes | None, expected: str | None, mode: int, recheck=_unchecked
) -> None:
    if _host_digest(path) != expected:
        raise WorkspaceConflictError(f"host file changed since import/export: {path}")
    if data is None:
        recheck()
        path.unlink(missing_ok=True)
        if expected is not None:
            _sync_directory(path.parent)
        return
    recheck()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        mode = stat.S_IMODE(path.stat().st_mode)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, mode)
        if _host_digest(path) != expected:
            raise WorkspaceConflictError(f"host file changed during export: {path}")
        recheck()
        os.replace(temporary, path)
        _sync_directory(path.parent)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _sync_directory(path: Path) -> None:
    if os.name == "nt":
        return  # Windows does not expose POSIX directory fsync through os.open.
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _stage_candidate(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    _sync_directory(path.parent)


def _candidate_bytes(path: Path, item: dict[str, Any]) -> bytes | None:
    if item["sha256"] is None:
        return None
    if path.is_symlink():
        raise WorkspaceConflictError("export candidate is a symlink")
    with path.open("rb") as stream:
        data = stream.read(item["size"] + 1)
    if len(data) != item["size"] or hashlib.sha256(data).hexdigest() != item["sha256"]:
        raise WorkspaceConflictError("export candidate changed after preparation")
    return data


class WorkspaceFiles:
    def __init__(
        self,
        *,
        workspace: SandboxWorkspace,
        prepared: PreparedManifest,
        read_state: ReadFileState,
        checkpoints: WorkspaceCheckpointStore,
        authorize: AuthorizeOperation,
        authorize_export: AuthorizeOperation | None = None,
        cwd: str = "repo",
        user: User | None = None,
        root: str | None = None,
        content_state: dict[str, Any] | None = None,
        persist: Callable[[], Awaitable[None]] | None = None,
        operation_scope=None,
    ) -> None:
        self.workspace = workspace
        self.prepared = prepared
        self.read_state = read_state
        self.checkpoints = checkpoints
        self.authorize = authorize
        self.authorize_export = authorize_export
        self.cwd = workspace_relative_path(cwd) if cwd else None
        self.user = user
        self.root = PurePosixPath(root) if root else None
        self.checkpoint = checkpoints.latest_checkpoint()
        self.namespace = str(checkpoints.dir)
        self.content = ContentLedger(prepared, owner=self.namespace, state=content_state)
        self.persist = persist
        self.operation_scope = operation_scope or (lambda: nullcontext(_unchecked))
        self._operation_check = ContextVar("workspace_file_operation", default=_unchecked)
        self._export_lock = asyncio.Lock()
        self._persistence_failed = False

    async def _authorize(self, tool, args):
        self._operation_check.get()()
        await self.authorize(tool, args)
        self._operation_check.get()()

    async def _authorize_host(self, tool, args):
        self._operation_check.get()()
        await self.authorize_export(tool, args)
        self._operation_check.get()()

    async def _persist_content(self) -> None:
        if self.persist is not None:
            try:
                await self.persist()
            except BaseException:
                self._persistence_failed = True
                raise

    @asynccontextmanager
    async def snapshot_scope(self):
        """Keep a snapshot and its content revision ordered against host exports."""
        async with self._export_lock:
            yield self.content.snapshot_revision

    def _candidate_path(self, batch: dict[str, Any], index: int) -> Path:
        return self.checkpoints.dir / "export-candidates" / batch["id"] / str(index)

    def begin_turn(self) -> int:
        self.checkpoint += 1
        return self.checkpoint

    def relative(self, path: str) -> str:
        parsed = PurePosixPath(path)
        if parsed.is_absolute():
            if self.root is None or ".." in parsed.parts or not parsed.is_relative_to(self.root):
                raise ValueError("absolute paths must stay inside this sandbox workspace")
            relative = parsed.relative_to(self.root).as_posix()
            return workspace_relative_path(relative).as_posix() if relative != "." else "."
        if "\\" in path or "\0" in path:
            raise ValueError("sandbox paths must use relative POSIX path syntax")
        normalized = posixpath.normpath(str((self.cwd or PurePosixPath(".")) / parsed))
        if normalized == ".." or normalized.startswith("../"):
            raise ValueError("relative paths must stay inside this sandbox workspace")
        return workspace_relative_path(normalized).as_posix() if normalized != "." else "."

    async def _session(self):
        session = await self.workspace.start()
        recheck = self._operation_check.get()
        recheck()
        return _OperationSession(session, recheck)

    async def _read_bytes(self, relative: str) -> bytes | None:
        session = await self._session()
        try:
            with await session.read(Path(relative), user=self.user) as stream:
                data = stream.read(50 * 1024 * 1024 + 1)
        except WorkspaceReadNotFoundError:
            return None
        if len(data) > 50 * 1024 * 1024:
            raise ValueError("sandbox file exceeds the 50 MiB read limit")
        return data

    @_workspace_operation
    async def read(
        self,
        path: str,
        *,
        max_chars: int = 30000,
        offset: int | None = None,
        limit: int | None = None,
    ) -> str:
        relative = self.relative(path)
        await self._authorize("read_file", {"path": relative})
        data = await self._read_bytes(relative)
        if data is None:
            raise FileNotFoundError(path)
        text = data.decode("utf-8", errors="replace")
        lines = text.splitlines()
        start = max(0, (offset or 1) - 1)
        end = min(len(lines), start + limit) if limit is not None else len(lines)
        if limit is not None and limit < 0:
            raise ValueError("limit must be nonnegative")
        rendered = "\n".join(
            f"{number:6d}|{line}" for number, line in enumerate(lines[start:end], start + 1)
        )
        partial = len(rendered) > max_chars or start > 0 or end < len(lines)
        self.read_state.record_workspace_read(self.namespace, relative, data, is_partial=partial)
        if partial:
            marker = "\n[partial file read]"
            return rendered[: max(0, max_chars - len(marker))] + marker
        return rendered

    @_workspace_operation
    async def apply_patch(self, patch: str) -> str:
        session = await self._session()
        parser = SandboxApplyPatchTool(session=session)
        operations = parser.parse_custom_input(patch)
        preimages: dict[str, bytes | None] = {}
        for operation in operations:
            operation.path = self.relative(operation.path)
            target_path = operation.path
            if operation.type == "delete_file":
                await self._authorize(
                    "run_shell",
                    {"command": f"rm -- {shlex.quote(target_path)}", "_sandbox_path": target_path},
                )
            else:
                await self._authorize(
                    "write_file" if operation.type == "create_file" else "edit_file",
                    {"path": target_path, "diff": operation.diff},
                )
            data = await self._read_bytes(operation.path)
            if operation.type != "create_file" and (
                data is None
                or not self.read_state.workspace_read_is_current(
                    self.namespace, operation.path, data
                )
            ):
                raise WorkspaceConflictError(
                    f"read the complete current file before editing: {operation.path}"
                )
            if operation.type == "create_file" and data is not None:
                raise WorkspaceConflictError(f"file already exists: {operation.path}")
            preimages[operation.path] = data
            if operation.move_to is not None:
                operation.move_to = self.relative(operation.move_to)
                target = operation.move_to
                await self._authorize("write_file", {"path": target, "diff": operation.diff})
                await self._authorize(
                    "run_shell",
                    {"command": f"rm -- {shlex.quote(target_path)}", "_sandbox_path": target_path},
                )
                if await self._read_bytes(operation.move_to) is not None:
                    raise WorkspaceConflictError(f"move destination exists: {operation.move_to}")
                preimages[operation.move_to] = None
        for path, data in preimages.items():
            await run_sync_owned(
                self.checkpoints.record_content, path, max(1, self.checkpoint), data
            )
        try:
            return await WorkspaceEditor(session, user=self.user).apply_patch(operations)
        finally:
            for path in preimages:
                self.read_state.forget_workspace_read(self.namespace, path)

    @_workspace_operation
    async def rewind(self, checkpoint: int) -> list[str]:
        contents = await run_sync_owned(self.checkpoints.contents_after, checkpoint)
        for path, data in contents.items():
            workspace_relative_path(path)
            target = path
            if data is None:
                await self._authorize("run_shell", {"command": f"rm -- {shlex.quote(str(target))}"})
            else:
                await self._authorize("write_file", {"path": target})
        session = await self._session()
        restored: list[str] = []
        try:
            for path, data in contents.items():
                if data is None:
                    if await self._read_bytes(path) is not None:
                        await session.rm(Path(path), user=self.user)
                else:
                    await session.write(Path(path), io.BytesIO(data), user=self.user)
                self.read_state.forget_workspace_read(self.namespace, path)
                restored.append(path)
        finally:
            await run_sync_owned(self.checkpoints.consume_after, checkpoint, restored)
        return restored

    @_workspace_operation
    async def export(
        self,
        paths: list[str],
        *,
        host_checkpoints: CheckpointStore,
        audit: Callable[[str, str, str, int], Awaitable[None]] | None = None,
    ) -> list[str]:
        if self.authorize_export is None:
            raise PermissionError("host export requires a separate authorization boundary")
        async with self._export_lock:
            self._operation_check.get()()
            if self._persistence_failed:
                raise WorkspaceConflictError(
                    "export state persistence failed; recover before retrying"
                )
            self.content.require_export_ready()
            if not paths:
                return []
            if len(paths) > MAX_EXPORT_FILES:
                raise ValueError(f"export exceeds the {MAX_EXPORT_FILES} file limit")
            batch = {"id": uuid.uuid4().hex, "checkpoint": max(1, self.checkpoint), "items": []}
            total = 0
            seen = set()
            try:
                for path in paths:
                    relative = self.relative(path)
                    if relative in seen:
                        raise ValueError(f"duplicate export path: {relative}")
                    seen.add(relative)
                    baseline = self.prepared.imported.get(relative)
                    target = self.prepared.host_path(relative)
                    await self._authorize("read_file", {"path": relative})
                    data = await self._read_bytes(relative)
                    if data is None and baseline is None:
                        raise FileNotFoundError(path)
                    if data is None:
                        await self._authorize_host(
                            "run_shell", {"command": f"rm -- {shlex.quote(str(target))}"}
                        )
                    else:
                        await self._authorize_host("write_file", {"path": str(target)})
                    expected = baseline.sha256 if baseline is not None else None
                    if await run_sync_owned(_host_digest, target) != expected:
                        raise WorkspaceConflictError(
                            f"host file changed since import/export: {target}"
                        )
                    total += len(data) if data is not None else 0
                    if total > MAX_EXPORT_BYTES:
                        raise ValueError(
                            f"export exceeds the {MAX_EXPORT_BYTES} byte staging limit"
                        )
                    item = {
                        "path": relative,
                        "target": str(target),
                        "old_sha256": expected,
                        "sha256": hashlib.sha256(data).hexdigest() if data is not None else None,
                        "mode": baseline.mode if baseline else 0o644,
                        "size": len(data) if data is not None else 0,
                        "status": "pending",
                    }
                    if data is not None:
                        await run_sync_owned(
                            _stage_candidate, self._candidate_path(batch, len(batch["items"])), data
                        )
                    batch["items"].append(item)
            except BaseException:
                await run_sync_owned(
                    shutil.rmtree, self._candidate_path(batch, 0).parent, ignore_errors=True
                )
                raise
            self.content.exports.append(batch)
            await self._persist_content()
            exported = []
            for index, item in enumerate(batch["items"]):
                target = Path(item["target"])
                await run_sync_owned(host_checkpoints.record, str(target), batch["checkpoint"])
                item["status"] = "intent"
                await self._persist_content()
                try:
                    if audit is not None:
                        await audit(f"{batch['id']}:{index}", "begin", item["path"], item["size"])
                    data = await run_sync_owned(
                        _candidate_bytes, self._candidate_path(batch, index), item
                    )
                    await run_sync_owned(
                        _export_file,
                        target,
                        data,
                        item["old_sha256"],
                        item["mode"],
                        self._operation_check.get(),
                    )
                except BaseException as error:
                    # A thread cancellation or failed directory fsync can occur after
                    # replacement. Only target bytes can resolve that outcome.
                    item["status"] = "unknown"
                    try:
                        await self._persist_content()
                    except BaseException:
                        pass
                    if audit is not None:
                        try:
                            await audit(
                                f"{batch['id']}:{index}", "unknown", item["path"], item["size"]
                            )
                        except BaseException:
                            pass
                    error.add_note(
                        f"export batch {batch['id']} has {len(exported)} applied items; inspect its receipts"
                    )
                    raise
                self._record_applied(item)
                await self._persist_content()
                exported.append(str(target))
                if audit is not None:
                    await audit(f"{batch['id']}:{index}", "success", item["path"], item["size"])
            await run_sync_owned(
                shutil.rmtree, self._candidate_path(batch, 0).parent, ignore_errors=True
            )
            return exported

    def _record_applied(self, item: dict[str, Any]) -> None:
        previous = self.prepared.imported.get(item["path"])
        self.prepared.imported[item["path"]] = ImportedFile(
            Path(item["target"]),
            item["sha256"],
            item["mode"],
            previous.materialized_mode if previous is not None else None,
        )
        if item["status"] != "applied" and item["old_sha256"] != item["sha256"]:
            self.content.revision += 1
        item["status"] = "applied"
        item["revision"] = self.content.revision

    @_workspace_operation
    async def reconcile_exports(self, *, snapshot_revision: int | None) -> None:
        """Classify interrupted exports without writing any host/workspace content."""
        if self.authorize_export is None:
            raise PermissionError("export recovery requires separate host authorization")
        async with self._export_lock:
            for batch in self.content.exports:
                for item in batch["items"]:
                    if item["status"] not in {"intent", "unknown"}:
                        continue
                    await self._authorize_host("read_file", {"path": item["target"]})
                    try:
                        current = await run_sync_owned(_host_digest, Path(item["target"]))
                    except OSError:
                        item["status"] = "unknown"
                        continue
                    except WorkspaceConflictError:
                        item["status"] = "conflict"
                        continue
                    if current == item["sha256"]:
                        self._record_applied(item)
                    elif current == item["old_sha256"]:
                        item["status"] = "pending"
                    else:
                        item["status"] = "conflict"
            self.content.restored_snapshot(snapshot_revision)
            await self._persist_content()
            self._persistence_failed = False

    @_workspace_operation
    async def changes(self, paths: list[str] | None = None) -> list[WorkspaceChange]:
        """Preview selected byte changes without granting host write authority."""
        if paths is None:
            paths = await self._change_paths()
        elif len(paths) > MAX_EXPORT_FILES:
            raise ValueError(f"change preview exceeds the {MAX_EXPORT_FILES} file limit")
        changes = []
        for path in paths:
            relative = self.relative(path)
            await self._authorize("read_file", {"path": relative})
            baseline = self.prepared.imported.get(relative)
            data = await self._read_bytes(relative)
            old = baseline.sha256 if baseline else None
            current = hashlib.sha256(data).hexdigest() if data is not None else None
            if current == old:
                continue
            changes.append(
                WorkspaceChange(
                    relative,
                    self.prepared.host_path(relative),
                    "deleted" if data is None else "added" if old is None else "modified",
                    old,
                    current,
                    len(data) if data is not None else 0,
                    baseline.mode if baseline else 0o644,
                    (
                        baseline.materialized_mode
                        if baseline and baseline.materialized_mode is not None
                        else baseline.mode
                        if baseline
                        else 0o644
                    ),
                )
            )
        return changes

    async def _change_paths(self) -> list[str]:
        session = await self._session()
        root = PurePosixPath(session.state.manifest.root)
        start = self.cwd or PurePosixPath(".")
        pending = [start]
        candidates = {
            path for path in self.prepared.imported if PurePosixPath(path).is_relative_to(start)
        }
        visited = 0
        while pending:
            directory = pending.pop()
            await self._authorize("read_file", {"path": directory.as_posix()})
            for entry in await session.ls(directory, user=self.user):
                path = PurePosixPath(entry.path)
                if path.name in {".", ".."}:
                    continue
                if path.is_absolute():
                    if not path.is_relative_to(root):
                        raise WorkspaceConflictError("change listing escaped its workspace")
                    path = path.relative_to(root)
                workspace_relative_path(path.as_posix())
                visited += 1
                if visited > 4096:
                    raise ValueError("change preview exceeds 4096 entries; select explicit paths")
                if any(
                    fnmatch.fnmatchcase(part, pattern)
                    for part in path.parts
                    for pattern in self.prepared.excluded
                ):
                    continue
                if entry.is_dir():
                    pending.append(path)
                elif str(entry.kind) in {"file", "EntryKind.FILE"}:
                    candidates.add(path.as_posix())
                else:
                    raise WorkspaceConflictError(
                        f"change preview cannot export non-regular file: {path}"
                    )
        if self.cwd is not None:
            return [
                PurePosixPath(path).relative_to(self.cwd).as_posix() for path in sorted(candidates)
            ]
        return sorted(candidates)

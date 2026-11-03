"""Bounded directory discovery and structural three-way refresh decisions."""

from __future__ import annotations

import hashlib
import json
import os
import stat
from dataclasses import replace
from pathlib import Path, PurePosixPath

from agents.sandbox.entries import Dir

from koder_agent.utils.async_tasks import run_sync_owned

_DIRECTORY_LIST_SCRIPT = """import json,os,sys
path,maximum,presence=sys.argv[1],int(sys.argv[2]),sys.argv[3]=='1'
fd=os.open('/',os.O_RDONLY|os.O_DIRECTORY)
try:
 for part in path.split('/'):
  if not part: continue
  child=os.open(part,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW,dir_fd=fd)
  os.close(fd);fd=child
 names=[]
 with os.scandir(fd) as entries:
  for entry in entries:
   if len(names)>=maximum: raise SystemExit(42)
   if len(entry.name)>1024: raise SystemExit(43)
   names.append(entry.name)
   if presence: break
 print(json.dumps(names,ensure_ascii=True))
finally:
 os.close(fd)
"""


def kind(version):
    return version.get("kind", "file" if version.get("sha256") is not None else "missing")


def directory(mode=None):
    return {"kind": "directory", "sha256": None, "size": 0, "mode": mode}


def missing():
    return {"sha256": None, "size": 0, "mode": None}


class DirectoryPlan:
    """A disposable view of trusted B and bounded current H/W trees."""

    def __init__(self, service, session, check, maximum):
        self.service, self.session, self.check = service, session, check
        self.maximum = maximum
        self.baseline, self.materialized, self.coverage = _baseline(service)
        self.host, self.workspace = {}, {}
        self.opaque = {}
        self.bytes = {"host": 0, "workspace": 0}
        self.blocked = set()
        self.uninspected = set()

    def baseline_version(self, path, *, workspace=False):
        values = self.materialized if workspace else self.baseline
        if path in values:
            return values[path]
        if any(PurePosixPath(path).is_relative_to(root) for root in self.coverage):
            return missing()
        return {"kind": "unknown", "sha256": None, "size": 0, "mode": None}

    async def contains_directory(self, selected):
        for path in selected:
            if kind(self.baseline_version(path)) == "directory":
                return True
            source = self.service._source(path)
            metadata = await self.service._await(run_sync_owned(_host_metadata, source), self.check)
            if kind(metadata) == "directory":
                return True
            probe = await self.service._await(
                self.session.exec(
                    "/bin/sh",
                    "-c",
                    '[ -d "$1" ]',
                    "sh",
                    Path(path),
                    shell=False,
                    user=self.service.files.user,
                ),
                self.check,
            )
            if probe.exit_code == 0:
                return True
            if probe.exit_code != 1:
                raise RuntimeError("workspace directory type probe failed")
        return False

    async def collect(self, selected):
        from .input_refresh import InputRefreshError

        pending = list(selected)
        discovered = set(selected)
        while pending:
            path = pending.pop(0)
            source = self.service._source(path)
            await self.service._await(self.service.authorize_host(source), self.check)
            host = await self.service._await(run_sync_owned(_host_metadata, source), self.check)
            await self.service._await(
                self.service.authorize_workspace("read_file", {"path": path}), self.check
            )
            await self.service._new_parents(self.session, path, self.check)
            metadata = await self.service._metadata(self.session, path, self.check)
            workspace = _metadata_version(metadata)
            base = self.baseline_version(path)
            present = {kind(value) for value in (host, workspace, base)} - {"missing", "unknown"}
            is_tree = "directory" in present
            conflict = len(present) > 1 or kind(base) == "unknown" and is_tree
            if is_tree and not any(
                PurePosixPath(path).is_relative_to(PurePosixPath(root))
                for root in self.service.files.prepared.source_roots
            ):
                conflict = True
            if conflict:
                self.blocked.add(path)
                self.uninspected.add(path)
            if kind(host) == "file":
                _data, host = await self.service._host(source, self.check)
                self._count("host", host["size"])
            if kind(workspace) == "file":
                workspace = await self.service._workspace(self.session, path, self.check)
                self._count("workspace", workspace["size"])
            self.host[path], self.workspace[path] = host, workspace
            if not is_tree or conflict:
                continue
            self._check_binding(path, source)
            names = set()
            if kind(host) == "directory":
                names.update(
                    await self.service._await(
                        run_sync_owned(_host_children, source, self.maximum), self.check
                    )
                )
            if kind(workspace) == "directory":
                names.update(await self._workspace_children(path))
            for node in (*self.baseline, *self.materialized):
                relative = PurePosixPath(node)
                if relative != PurePosixPath(path) and relative.is_relative_to(path):
                    names.add(relative.relative_to(path).parts[0])
            for name in sorted(names):
                child = (PurePosixPath(path) / name).as_posix()
                if self.service._excluded(child):
                    if kind(workspace) == "directory":
                        entry = await self.service._metadata(self.session, child, self.check)
                        if entry is not None:
                            self.opaque.setdefault(path, set()).add(name)
                    continue
                if child not in discovered:
                    discovered.add(child)
                    if len(discovered) > self.maximum:
                        raise InputRefreshError("directory refresh exceeds its entry limit")
                    pending.append(child)
        for path, base in self.baseline.items():
            if (
                path in self.host
                and kind(base) == "directory"
                and kind(self.host[path]) == "directory"
                and kind(self.workspace[path]) == "missing"
            ):
                self.blocked.add(path)
        return [
            path
            for path in self.host
            if not any(
                path != root and PurePosixPath(path).is_relative_to(root) for root in self.blocked
            )
        ]

    def _count(self, side, size):
        from .input_refresh import InputRefreshError

        self.bytes[side] += size
        limits = self.service.budget.limits or self.service.owner.limits.inputs
        if self.bytes[side] > limits.max_bytes:
            raise InputRefreshError("directory comparison exceeds its byte limit")

    def _check_binding(self, path, source):
        from .input_refresh import InputRefreshError

        for name, imported in self.service.files.prepared.imported.items():
            relative = PurePosixPath(name)
            if relative != PurePosixPath(path) and relative.is_relative_to(path):
                expected = source.joinpath(*relative.relative_to(path).parts)
                if imported.source != expected:
                    raise InputRefreshError(
                        "directory refresh contains independently bound child sources; select those files explicitly"
                    )

    async def _workspace_children(self, path, *, presence_only=False):
        from .input_refresh import InputRefreshError

        if self.service.owner.plan.backend == "unix-local" and self.service.files.user is None:
            from agents.sandbox.sandboxes.unix_local import UnixLocalSandboxSession

            if not isinstance(self.session._inner, UnixLocalSandboxSession):
                raise InputRefreshError("directory reader does not match its Unix-local session")
            return await self.service._await(
                run_sync_owned(
                    _unix_children, self.session._inner, path, self.maximum, presence_only
                ),
                self.check,
            )
        byte_limit = (self.maximum + 1) * 4097
        result = await self.service._await(
            self.session.exec(
                "/bin/sh",
                "-c",
                'PATH=/usr/local/bin:/usr/bin:/bin; export PATH; exec python3 -I -c "$1" "$2" "$3" "$4"',
                "koder-directory-refresh",
                _DIRECTORY_LIST_SCRIPT,
                Path(self.session.state.manifest.root) / path,
                str(self.maximum),
                "1" if presence_only else "0",
                shell=False,
                user=self.service.files.user,
                timeout=self.service.owner.limits.inputs.timeout_seconds,
            ),
            self.check,
        )
        if len(result.stdout) >= byte_limit:
            raise InputRefreshError("directory refresh exceeds its listing byte limit")
        if result.exit_code in {42, 43}:
            raise InputRefreshError("directory refresh exceeds its entry or name limit")
        if result.exit_code == 127:
            raise InputRefreshError(
                "bounded directory enumeration requires a trusted system Python 3"
            )
        if not result.ok():
            raise InputRefreshError("bounded workspace directory enumeration failed")
        names = json.loads(result.stdout)
        if (
            not isinstance(names, list)
            or any(
                not isinstance(name, str) or "/" in name or "\\" in name or "\0" in name
                for name in names
            )
            or len(names) > self.maximum
            or len(set(names)) != len(names)
            or any(name in {"", ".", ".."} for name in names)
        ):
            raise InputRefreshError(
                "directory refresh exceeds its entry limit or has an invalid listing"
            )
        return names

    def special(self, path):
        return path in self.blocked or any(
            kind(value) not in {"file", "missing"}
            for value in (self.host[path], self.workspace[path], self.baseline_version(path))
        )

    def trees(self, path):
        return {
            "baseline_host": _tree_digest(path, self.baseline, self.baseline),
            "baseline_workspace": _tree_digest(path, self.materialized, self.materialized),
            "host": _tree_digest(path, self.host, self.baseline),
            "workspace": _tree_digest(path, self.workspace, self.materialized, self.opaque),
        }

    def decision(self, path):
        from .input_refresh import _same

        host, workspace = self.host[path], self.workspace[path]
        baseline, materialized = (
            self.baseline_version(path),
            self.baseline_version(path, workspace=True),
        )
        present = {kind(value) for value in (host, workspace, baseline)} - {"missing", "unknown"}
        if (
            kind(baseline) == "unknown"
            or len(present) > 1
            or any(kind(value) in {"symlink", "other"} for value in (host, workspace))
        ):
            return "conflict", "entry_type_or_history_conflict"
        tree = self.trees(path)
        if (
            kind(host) == "directory"
            and kind(workspace) == "missing"
            and kind(baseline) == "directory"
        ):
            return (
                ("keep", "workspace_directory_removed")
                if tree["host"] == tree["baseline_host"]
                else ("conflict", "workspace_directory_removed_and_host_changed")
            )
        if (
            kind(host) == "missing"
            and kind(workspace) == "directory"
            and kind(baseline) == "directory"
        ):
            if materialized["mode"] is None:
                return "conflict", "directory_permission_baseline_unavailable"
            if tree["workspace"] != tree["baseline_workspace"]:
                return "conflict", "workspace_directory_changed"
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
        unknown_mode = (
            kind(baseline) == "directory" and kind(host) == "directory" and baseline["mode"] is None
        )
        return decision, "directory_source_mode_unrecorded" if unknown_mode else None

    async def prepare(self, batch, path):
        from .input_refresh import InputRefreshError

        source = self.service._source(path)
        host, workspace = self.host[path], self.workspace[path]
        data = None
        if kind(host) == "file":
            data, actual = await self.service._host(source, self.check)
            if actual != host:
                raise InputRefreshError("host entry changed during directory preparation")
        decision, reason = self.decision(path)
        item = {
            "path": path,
            "source": str(source),
            "baseline": self.baseline_version(path),
            "host": host,
            "workspace": workspace,
            "decision": decision,
            "status": {"unchanged": "unchanged", "keep": "kept", "conflict": "conflict"}.get(
                decision, "pending"
            ),
            "candidate": None,
            "authorization": None,
            "trees": self.trees(path),
            "trees_complete": not any(
                PurePosixPath(root).is_relative_to(path) for root in self.uninspected
            ),
            "reason": reason,
            "baseline_materialized_mode": self.baseline_version(path, workspace=True)["mode"],
        }
        await self.service._stage_item(batch, self.session, item, data, self.check)


def _baseline(service):
    prepared = service.files.prepared
    source, workspace, coverage = {}, {}, []
    for path, entry in prepared.manifest.iter_entries():
        path = path.as_posix()
        if isinstance(entry, Dir) and any(
            PurePosixPath(path).is_relative_to(root) for root in prepared.source_roots
        ):
            mode = entry.permissions.to_mode() & 0o777
            source[path] = directory(mode if service.files.user is None else None)
            workspace[path] = directory(mode)
            coverage.append(PurePosixPath(path))
    for batch in service.records:
        for item in batch["items"]:
            if item["status"] != "applied":
                continue
            path = PurePosixPath(item["path"])
            value = item["host"]
            if kind(value) == "directory":
                source[str(path)] = dict(value)
                workspace[str(path)] = directory(item.get("materialized_mode"))
            elif kind(value) == "missing" and kind(item["baseline"]) == "directory":
                for name in list(source):
                    if PurePosixPath(name).is_relative_to(path):
                        source.pop(name, None)
                        workspace.pop(name, None)
            if kind(value) != "missing":
                for parent in path.parents:
                    if any(parent.is_relative_to(root) for root in coverage):
                        source.setdefault(str(parent), directory())
                        workspace.setdefault(str(parent), directory())
    for path, imported in prepared.imported.items():
        if imported.sha256 is None:
            if kind(source.get(path, missing())) != "directory":
                source.pop(path, None)
                workspace.pop(path, None)
            continue
        source[path] = {"sha256": imported.sha256, "mode": imported.mode & 0o777}
        workspace[path] = {
            "sha256": imported.sha256,
            "mode": (
                imported.materialized_mode
                if imported.materialized_mode is not None
                else imported.mode
            )
            & 0o777,
        }
    return source, workspace, coverage


def _tree_digest(root, values, modes, opaque=None):
    rows = []
    for path, version in values.items():
        relative = PurePosixPath(path)
        if not relative.is_relative_to(root) or kind(version) == "missing":
            continue
        mode = version.get("mode")
        if modes.get(path, {}).get("mode") is None:
            mode = None
        rows.append(
            (
                relative.relative_to(root).as_posix(),
                kind(version),
                version.get("sha256"),
                mode & 0o111 if mode is not None else None,
            )
        )
    for path, names in (opaque or {}).items():
        if PurePosixPath(path).is_relative_to(root):
            rows.extend(
                ((PurePosixPath(path) / name).relative_to(root).as_posix(), "unmanaged", None, None)
                for name in names
            )
    return hashlib.sha256(json.dumps(sorted(rows), separators=(",", ":")).encode()).hexdigest()


def _metadata_version(metadata):
    if metadata is None:
        return missing()
    character, mode = metadata
    name = {"d": "directory", "-": "file", "l": "symlink"}.get(character, "other")
    return {"kind": name, "sha256": None, "size": 0, "mode": mode}


def _open_directory(path):
    descriptor = os.open(path.anchor, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for name in path.parts[1:]:
            child = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
        return descriptor
    except BaseException:
        os.close(descriptor)
        raise


def _host_metadata(path):
    try:
        if path == Path(path.anchor):
            descriptor = _open_directory(path)
            try:
                metadata = os.fstat(descriptor)
            finally:
                os.close(descriptor)
        else:
            descriptor = _open_directory(path.parent)
            try:
                metadata = os.stat(path.name, dir_fd=descriptor, follow_symlinks=False)
            finally:
                os.close(descriptor)
    except FileNotFoundError:
        return missing()
    mode = metadata.st_mode
    name = (
        "directory"
        if stat.S_ISDIR(mode)
        else "file"
        if stat.S_ISREG(mode)
        else "symlink"
        if stat.S_ISLNK(mode)
        else "other"
    )
    return {"kind": name, "sha256": None, "size": 0, "mode": stat.S_IMODE(mode) & 0o777}


def _host_children(path, maximum):
    from .input_refresh import InputRefreshError

    descriptor = _open_directory(path)
    try:
        with os.scandir(descriptor) as entries:
            names = []
            for entry in entries:
                if len(names) >= maximum:
                    raise InputRefreshError("directory refresh exceeds its entry limit")
                entry.name.encode("utf-8")
                names.append(entry.name)
            return names
    finally:
        os.close(descriptor)


def _unix_children(session, path, maximum, presence_only):
    """Use the same authorized dirfd as the SDK's native ls, with a finite iterator."""
    from .input_refresh import InputRefreshError

    normalized = session.normalize_path(Path(path))
    with session._files.directory(normalized) as descriptor, os.scandir(descriptor) as entries:
        names = []
        for entry in entries:
            if len(names) >= maximum:
                raise InputRefreshError("directory refresh exceeds its entry or name limit")
            entry.name.encode("utf-8")
            names.append(entry.name)
            if presence_only:
                break
        return names


def ordered(items):
    def order(pair):
        index, item = pair
        if "trees" not in item:
            return 1, 0, index
        if kind(item["host"]) == "directory" and kind(item["workspace"]) == "missing":
            return 0, len(PurePosixPath(item["path"]).parts), index
        return 2, -len(PurePosixPath(item["path"]).parts), index

    return sorted(enumerate(items), key=order)


async def apply_directory(service, batch, index, item, session, check):
    from .input_refresh import InputRefreshError, _same

    path = item["path"]
    await service._await(service.authorize_host(Path(item["source"])), check)
    host = await service._await(run_sync_owned(_host_metadata, Path(item["source"])), check)
    await service._await(service.authorize_workspace("read_file", {"path": path}), check)
    workspace = _metadata_version(await service._metadata(session, path, check))
    if not _same(host, item["host"]) or not _same(workspace, item["workspace"]):
        item["status"] = "conflict"
        await service._await(service._save(), check)
        return
    if item["decision"] == "agree":
        mark_applied(service, item, workspace)
        await service._await(service._save(), check)
        return
    await service._authorize_change(item, check)
    await service._approve_transfer(item, check)
    if kind(host) == "missing":
        helper = DirectoryPlan(service, session, check, 1)
        if await helper._workspace_children(path, presence_only=True):
            item.update(status="conflict", reason="workspace_directory_not_empty")
            await service._await(service._save(), check)
            return
    mode = None
    if kind(host) == "directory":
        mode = (
            ((workspace["mode"] & 0o666) | (host["mode"] & 0o111))
            if kind(workspace) == "directory"
            else host["mode"]
        )
        if service.files.user is not None and kind(workspace) == "missing":
            mode = (mode & 0o707) | ((mode & 0o700) >> 3)
        elif service.files.user is not None:
            mode = (mode & ~0o010) | ((mode & 0o100) >> 3)
    item.update(status="intent", materialized_mode=mode)
    await service._await(service._save(), check)
    try:
        await service._await(service._event(batch, index, item, "begin"), check)
        if kind(host) == "directory":
            if kind(workspace) == "missing":
                await service._await(
                    session.mkdir(Path(path), parents=True, user=service.files.user), check
                )
            await service._chmod(session, path, mode, check)
        else:
            await service._rmdir(session, path, check, user=service.files.user)
        observed = _metadata_version(await service._metadata(session, path, check))
        expected = {**host, "mode": mode}
        if not _same(observed, expected):
            raise InputRefreshError("directory refresh result was not confirmed")
        mark_applied(service, item, observed)
        await service._await(service._save(), check)
        await service._await(service._event(batch, index, item, "success"), check)
    except BaseException:
        item["status"] = "unknown"
        service.owner.revoke_access("input_refresh_unconfirmed")
        try:
            await service._save()
        except BaseException:
            pass
        raise


def mark_applied(service, item, observed):
    from .input_refresh import _same

    if kind(item["host"]) == "missing":
        prefix = PurePosixPath(item["path"])
        for path, value in tuple(service.files.prepared.imported.items()):
            if PurePosixPath(path).is_relative_to(prefix):
                service.files.prepared.imported[path] = replace(
                    value, sha256=None, materialized_mode=None
                )
                service.files.read_state.forget_workspace_read(service.files.namespace, path)
    if item["status"] != "applied" and not _same(item["baseline"], item["host"]):
        service.files.content.revision += 1
    item.update(
        status="applied",
        materialized_mode=observed["mode"],
        revision=service.files.content.revision,
    )


async def reconcile_directory(service, item, session, check):
    from .input_refresh import _same

    await service._await(service.authorize_workspace("read_file", {"path": item["path"]}), check)
    current = _metadata_version(await service._metadata(session, item["path"], check))
    expected = {**item["host"], "mode": item.get("materialized_mode")}
    if _same(current, expected):
        mark_applied(service, item, current)

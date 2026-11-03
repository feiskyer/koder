"""Explicit three-way updates of already declared local capability packages."""

from __future__ import annotations

import asyncio
import fnmatch
import hashlib
import shlex
import uuid
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path, PurePosixPath

from agents.sandbox.entries import Dir, File, LocalDir, LocalFile
from agents.sandbox.files import EntryKind
from agents.sandbox.types import Permissions

from koder_agent.utils.async_tasks import await_owned_task, run_sync_owned

from .capabilities import (
    MAX_PACKAGE_BYTES,
    MAX_PACKAGE_FILE_BYTES,
    MAX_PACKAGE_FILES,
    _digest,
    _source_revision,
    package_input_limits,
)
from .control import Phase
from .directory_refresh import (
    DirectoryPlan,
    _host_children,
    _host_metadata,
    _metadata_version,
    _tree_digest,
    directory,
    kind,
    missing,
)
from .input_refresh import InputRefresh, InputRefreshError, _hex, _same, _version
from .manifest import DEFAULT_EXCLUDES, workspace_relative_path
from .workspace_io import WorkspaceConflictError, _candidate_bytes, _stage_candidate

MAX_PACKAGE_REFRESH_BATCHES = 64


def validate_intent(intent):
    for value in intent.values():
        if not isinstance(value, dict) or kind(value) not in {"file", "directory", "missing"}:
            raise ValueError("invalid capability refresh intent version")
        if kind(value) != "missing" and (
            type(value.get("mode")) is not int or not 0 <= value["mode"] <= 0o777
        ):
            raise ValueError("invalid capability refresh intent mode")
        if kind(value) == "file" and (
            not _hex(value.get("sha256"), 64)
            or type(value.get("size")) is not int
            or not 0 <= value["size"] <= MAX_PACKAGE_FILE_BYTES
        ):
            raise ValueError("invalid capability refresh intent content")


async def matching_intent_metadata(session, item, path, intent, *, user):
    mode = item.permissions.to_mode() & 0o777
    if item.kind == EntryKind.DIRECTORY:
        current = directory(mode)
    elif item.kind == EntryKind.FILE and item.size <= MAX_PACKAGE_FILE_BYTES:
        with await session.read(Path(path), user=user) as stream:
            data = stream.read(item.size + 1)
        current = {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data), "mode": mode}
    else:
        raise ValueError("capability refresh contains an unsupported intent result")
    if not any(
        _same(current, value) and current["mode"] == value["mode"] for value in intent.values()
    ):
        raise ValueError("capability refresh result differs from both recorded versions")
    return _metadata(current)


def _manifest(record, *, materialized=False):
    field = "materialized_mode" if materialized else "source_mode"
    return {
        **{path: {**value, "mode": value[field]} for path, value in record["files"].items()},
        **{path: directory(value[field]) for path, value in record["directories"].items()},
    }


def _metadata(version):
    result = {"materialized_mode": version["mode"]}
    if kind(version) == "file":
        result.update(sha256=version["sha256"], size=version["size"])
    return result


def validate_package_refreshes(records):
    from .git_apply import validate_git_application
    from .git_refresh import validate_git_fetch

    if not isinstance(records, list) or len(records) > MAX_PACKAGE_REFRESH_BATCHES:
        raise ValueError("invalid capability refresh ledger")
    seen = set()
    for batch in records:
        if (
            not isinstance(batch, dict)
            or not _hex(batch.get("id"), 32)
            or batch["id"] in seen
            or not isinstance(batch.get("identity"), dict)
            or set(batch["identity"]) != {"runtime_id", "session_id", "node_id", "generation"}
            or any(not isinstance(value, str) or not value for value in batch["identity"].values())
            or not isinstance(batch.get("policy_digest"), str)
            or type(batch.get("epoch")) is not int
            or batch["epoch"] < 0
            or not isinstance(batch.get("packages"), dict)
            or not 1 <= len(batch["packages"]) <= 64
            or not isinstance(batch.get("items"), list)
        ):
            raise ValueError("invalid capability refresh batch")
        seen.add(batch["id"])
        from .source_update import validate_source_update

        validate_source_update(batch)
        source_limits = {
            key: source["input_limits"]
            for key, source in batch.get("source_update", {}).get("sources", {}).items()
            if "workspace_source" in source
        }
        maximum_items = 64 * (MAX_PACKAGE_FILES + 1) + sum(
            limits["max_entries"] for limits in source_limits.values()
        )
        if len(batch["items"]) > maximum_items:
            raise ValueError("invalid capability refresh batch")
        validate_git_fetch(batch.get("git_fetch"))
        validate_git_application(batch)
        paths = set()
        for package_id, record in batch["packages"].items():
            if (
                not isinstance(package_id, str)
                or not isinstance(record, dict)
                or not _hex(record.get("binding_digest"), 64)
                or not _hex(record.get("source_revision"), 64)
                or record.get("status")
                not in {"staging", "prepared", "requires_setup", "preparing", "complete"}
                or "preparation_id" in record
                and not _hex(record["preparation_id"], 32)
                or record.get("status") == "preparing"
                and "preparation_id" not in record
            ):
                raise ValueError("invalid capability refresh package")
        for item in batch["items"]:
            if (
                not isinstance(item, dict)
                or item.get("package_id") not in batch["packages"]
                or item.get("status")
                not in {
                    "staging",
                    "pending",
                    "applied",
                    "unchanged",
                    "kept",
                    "conflict",
                    "requires_setup",
                    "intent",
                    "unknown",
                    "failed",
                }
                or item.get("decision") not in {"replace", "agree", "unchanged", "keep", "conflict"}
                or not isinstance(item.get("source"), str)
            ):
                raise ValueError("invalid capability refresh item")
            relative = item.get("relative")
            if relative != ".":
                workspace_relative_path(relative)
            path = workspace_relative_path(item.get("path", "")).as_posix()
            if path in paths:
                raise ValueError("duplicate capability refresh item")
            paths.add(path)
            for name in ("baseline", "host", "workspace"):
                value = item.get(name)
                source = (
                    batch.get("source_update", {}).get("sources", {}).get(item["package_id"], {})
                )
                manifest_baseline = (
                    name == "baseline"
                    and "workspace_source" in source
                    and PurePosixPath(item["path"]).is_relative_to(source["workspace_source"])
                )
                maximum_bytes = source_limits.get(item["package_id"], {}).get(
                    "max_file_bytes", MAX_PACKAGE_BYTES
                )
                if not isinstance(value, dict) or kind(value) not in {
                    "file",
                    "directory",
                    "missing",
                }:
                    raise ValueError("invalid capability refresh version")
                if kind(value) == "missing":
                    if value.get("mode") is not None or value.get("size") != 0:
                        raise ValueError("invalid missing capability refresh version")
                elif not (
                    manifest_baseline and kind(value) == "directory" and value.get("mode") is None
                ) and (type(value.get("mode")) is not int or not 0 <= value["mode"] <= 0o777):
                    raise ValueError("invalid capability refresh mode")
                if kind(value) == "file" and (
                    not _hex(value.get("sha256"), 64)
                    or not (manifest_baseline and value.get("size") is None)
                    and (
                        type(value.get("size")) is not int
                        or not 0 <= value["size"] <= maximum_bytes
                    )
                ):
                    raise ValueError("invalid capability refresh content")
            candidate = item.get("candidate")
            if candidate is not None:
                parts = candidate.split("/") if isinstance(candidate, str) else []
                if (
                    len(parts) != 2
                    or not _hex(parts[0], 32)
                    or not parts[1].isascii()
                    or not parts[1].isdecimal()
                    or int(parts[1]) >= maximum_items
                    or kind(item["host"]) != "file"
                ):
                    raise ValueError("invalid capability refresh candidate")


class _WorkspaceTree(DirectoryPlan):
    """Reuse the bounded SDK directory enumerator without a project-source view."""

    def __init__(self, service, session, check):
        self.service, self.session, self.check = service, session, check
        self.maximum = MAX_PACKAGE_FILES + 1


class CapabilityRefresh(InputRefresh):
    """Package adapter over the existing quiescence and bounded file operations.

    Package roots never enter PreparedManifest's host-source/export bindings.
    The caller owns stopping and restarting consumers around these operations.
    """

    def __init__(self, *, packages, **kwargs):
        super().__init__(**kwargs)
        self.packages = packages
        if packages.budget is not self.budget:
            raise ValueError("capability refresh requires the shared generation input budget")

    @property
    def records(self):
        return self.files.content.package_refreshes

    def _package(self, package_id):
        package = self.packages.packages.get(package_id)
        if package is None:
            raise PermissionError("capability was not included in the trusted execution plan")
        if package.record is None or not package.published:
            raise ValueError("capability must be materialized before refresh")
        return package

    def _item_package(self, item):
        return self._package(item["package_id"])

    def _frozen_source(self, item, preparing):
        return preparing or item["source"].startswith("inline:")

    def _item_mode(self, item, current):
        return self._mode(item["host"], current)

    def _binding_matches(self, package):
        return package.binding_digest == _digest(
            {
                "declaration": asdict(package.declaration),
                "source": package.source.model_dump(mode="python"),
                "definition": str(package.definition) if package.definition else None,
            }
        )

    def _source_binding(self, package, relative):
        original = relative
        if (
            relative == "SKILL.md"
            and package.definition is not None
            and package.definition.name != "SKILL.md"
        ):
            relative = package.definition.name
        remaining, entry = PurePosixPath(relative), package.source
        while remaining.parts:
            if isinstance(entry, LocalDir):
                return str(
                    self._pinned_source(
                        package, self.packages.runtime.origin / entry.src / remaining
                    )
                )
            if not isinstance(entry, Dir):
                return f"inline:{package.declaration.id}/{original}"
            matches = [
                (PurePosixPath(str(name)), child)
                for name, child in entry.children.items()
                if remaining.is_relative_to(str(name))
            ]
            if not matches:
                return f"inline:{package.declaration.id}/{original}"
            prefix, entry = max(matches, key=lambda item: len(item[0].parts))
            remaining = remaining.relative_to(prefix)
        if isinstance(entry, (LocalDir, LocalFile)):
            return str(self._pinned_source(package, self.packages.runtime.origin / entry.src))
        return f"inline:{package.declaration.id}/{original}"

    @staticmethod
    def _source_bindings_match(package):
        bindings = package.record.get("source_bindings")
        if bindings is None:
            return False
        for raw, binding in bindings.items():
            raw = Path(raw)
            location = raw.parent.resolve(strict=False) / raw.name
            if str(location) != binding["location"]:
                return False
            # Removal of a previously flattened link is an input deletion.
            if (
                binding["location"] != binding["target"]
                and not location.exists()
                and not location.is_symlink()
            ):
                continue
            if str(raw.resolve(strict=False)) != binding["target"]:
                return False
        return True

    @staticmethod
    def _pinned_source(package, path):
        path = Path(path).absolute()
        bindings = package.record.get("source_bindings", {})
        for _ in range(len(bindings) + 1):
            matches = [
                (Path(raw), value) for raw, value in bindings.items() if path.is_relative_to(raw)
            ]
            if not matches:
                return path
            raw, binding = max(matches, key=lambda pair: len(pair[0].parts))
            location, target = Path(binding["location"]), Path(binding["target"])
            if location != target and not location.exists() and not location.is_symlink():
                target = location
            mapped = target / path.relative_to(raw)
            if mapped == path:
                return path
            path = mapped
        raise InputRefreshError("capability source bindings contain a cycle")

    def _batch(self, identifier):
        validate_package_refreshes(self.records)
        batch = next((value for value in self.records if value["id"] == identifier), None)
        identities = [asdict(self.owner.identity)]
        if self.recovery_identity is not None and (
            self.recovery_identity.session_id,
            self.recovery_identity.node_id,
        ) == (self.owner.identity.session_id, self.owner.identity.node_id):
            identities.append(asdict(self.recovery_identity))
        if (
            batch is None
            or batch["identity"] not in identities
            or batch["policy_digest"] != self.owner.plan.policy_digest
        ):
            raise PermissionError("capability refresh belongs to another owner or plan")
        fetch = batch.get("git_fetch")
        if fetch is not None and fetch["identity"] not in identities:
            raise PermissionError("Git candidate belongs to another workspace generation")
        for package_id, saved in batch["packages"].items():
            package = self._package(package_id)
            if (
                saved["binding_digest"] != package.binding_digest
                or not self._binding_matches(package)
                or not self._source_bindings_match(package)
            ):
                raise PermissionError("capability source binding changed; requires NEXT-03")
        for item in batch["items"]:
            package = self._item_package(item)
            if item["path"] != (PurePosixPath(package.root) / item["relative"]).as_posix():
                raise PermissionError("capability refresh path escaped its declared package")
            if item["source"] != self._source_binding(package, item["relative"]):
                raise PermissionError("capability refresh source differs from its binding")
        return batch

    async def _host_tree(self, package, check):
        selected = package.declaration.resources
        flat = package.definition is not None and package.definition.name != "SKILL.md"
        if selected is None and flat:
            selected = (package.definition.name,)
        if (
            selected is not None
            and package.definition is not None
            and package.definition.name not in selected
        ):
            selected = (*selected, package.definition.name)
        values, data, sources = {}, {}, {}
        visited, total = 0, 0

        async def walk(entry, relative, *, declared=True):
            nonlocal visited, total
            visited += 1
            if visited > MAX_PACKAGE_FILES + 1:
                raise InputRefreshError("capability refresh exceeds its entry limit")
            path = None
            if isinstance(entry, (LocalDir, LocalFile)):
                path = self._pinned_source(package, self.packages.runtime.origin / entry.src)
                await self._await(self.authorize_host(path), check)
                value = await self._await(run_sync_owned(_host_metadata, path), check)
            elif isinstance(entry, Dir):
                value = directory(entry.permissions.to_mode() & 0o777)
            elif isinstance(entry, File):
                value = _version(entry.content, entry.permissions.to_mode() & 0o777)
            else:
                raise InputRefreshError("capability refresh cannot execute an active source")
            if relative != "." and (
                any(
                    fnmatch.fnmatchcase(part, pattern)
                    for part in PurePosixPath(relative).parts
                    for pattern in DEFAULT_EXCLUDES
                )
                or selected is not None
                and not any(
                    PurePosixPath(relative) == PurePosixPath(item)
                    or PurePosixPath(relative).is_relative_to(item)
                    or kind(value) == "directory"
                    and PurePosixPath(item).is_relative_to(relative)
                    for item in selected
                )
            ):
                return
            if kind(value) not in {"file", "directory", "missing"}:
                raise InputRefreshError(
                    "capability refresh cannot follow a source link or special file"
                )
            if kind(value) == "file":
                if path is not None:
                    body, value = await self._host(path, check)
                else:
                    body = entry.content
                    if len(body) > min(MAX_PACKAGE_FILE_BYTES, self.budget.limits.max_file_bytes):
                        raise InputRefreshError("capability source exceeds its file byte limit")
                total += value["size"]
                if total > MAX_PACKAGE_BYTES:
                    raise InputRefreshError("capability refresh exceeds its byte limit")
                data[relative] = body
            values[relative], sources[relative] = (
                value,
                str(path) if path is not None else f"inline:{package.declaration.id}/{relative}",
            )
            if kind(value) == "directory" and not (declared and isinstance(entry, LocalFile)):
                if path is not None:
                    names = await self._await(
                        run_sync_owned(_host_children, path, MAX_PACKAGE_FILES + 1 - visited), check
                    )
                    children = {name: LocalFile(src=path / name) for name in names}
                else:
                    children = entry.children
                for name, child in sorted(children.items()):
                    name = workspace_relative_path(str(name)).as_posix()
                    await walk(
                        child, (PurePosixPath(relative) / name).as_posix(), declared=path is None
                    )

        await walk(package.source, ".")
        for relative in tuple(values):
            for parent in PurePosixPath(relative).parents:
                if parent != PurePosixPath("."):
                    values.setdefault(parent.as_posix(), directory(0o755))
                    sources.setdefault(
                        parent.as_posix(), self._source_binding(package, parent.as_posix())
                    )
        if flat and package.definition.name in values:
            values["SKILL.md"] = dict(values[package.definition.name])
            data["SKILL.md"] = data[package.definition.name]
            sources["SKILL.md"] = sources[package.definition.name]
        if len(values) > MAX_PACKAGE_FILES + 1:
            raise InputRefreshError("capability refresh exceeds its entry limit")
        return values, data, sources

    async def _workspace_tree(self, package, session, check):
        values, total = {}, 0
        reader = _WorkspaceTree(self, session, check)
        limits = package_input_limits(package, self.budget)
        maximum = limits.max_entries + (not package.manifest_source)
        reader.maximum = maximum

        async def walk(relative):
            nonlocal total
            path = (PurePosixPath(package.root) / relative).as_posix()
            await self._await(self.authorize_workspace("read_file", {"path": path}), check)
            await self._new_parents(session, path, check)
            value = _metadata_version(await self._metadata(session, path, check))
            if kind(value) not in {"file", "directory", "missing"}:
                raise InputRefreshError("capability contains an unsupported workspace link or file")
            if kind(value) == "file":
                value = await self._workspace(session, path, check)
                total += value["size"]
                if total > limits.max_bytes:
                    raise InputRefreshError("capability comparison exceeds its byte limit")
            if kind(value) == "missing":
                return
            values[relative] = value
            if len(values) > maximum:
                raise InputRefreshError("capability comparison exceeds its entry limit")
            if kind(value) == "directory":
                for name in sorted(await reader._workspace_children(path)):
                    if name != "__pycache__":
                        await walk((PurePosixPath(relative) / name).as_posix())

        await walk(".")
        return values

    def _workspace_record(self, package, values):
        record = package.record
        previous = record.get("workspace_revision") or _digest(
            {
                "source_revision": record["revision"],
                "files": {
                    path: {key: value for key, value in entry.items() if key != "source_mode"}
                    for path, entry in {
                        **record["files"],
                        **record.get("prepared_files", {}),
                    }.items()
                },
                "directories": {
                    path: {key: value for key, value in entry.items() if key != "source_mode"}
                    for path, entry in {
                        **record["directories"],
                        **record.get("prepared_directories", {}),
                    }.items()
                },
            }
        )
        record["workspace_files"] = {
            path: _metadata(value) for path, value in values.items() if kind(value) == "file"
        }
        record["workspace_directories"] = {
            path: _metadata(value) for path, value in values.items() if kind(value) == "directory"
        }
        record["workspace_revision"] = _digest(
            {
                "source_revision": record["revision"],
                "files": record["workspace_files"],
                "directories": record["workspace_directories"],
            }
        )
        if record["workspace_revision"] != previous:
            self.files.content.revision += 1

    async def _workspace_entry(self, package, relative, session, check):
        path = (PurePosixPath(package.root) / relative).as_posix()
        await self._new_parents(session, package.root, check)
        for parent in reversed(PurePosixPath(relative).parents):
            metadata = await self._metadata(
                session, (PurePosixPath(package.root) / parent).as_posix(), check
            )
            if metadata is None or metadata[0] == "-":
                return missing()
            if metadata[0] != "d":
                raise WorkspaceConflictError("capability parent is not a workspace directory")
        value = _metadata_version(await self._metadata(session, path, check))
        return await self._workspace(session, path, check) if kind(value) == "file" else value

    async def _host_entry(self, package, item, check):
        for relative in (*reversed(PurePosixPath(item["relative"]).parents), item["relative"]):
            path = Path(self._source_binding(package, str(relative)))
            await self._await(self.authorize_host(path), check)
            value = await self._await(run_sync_owned(_host_metadata, path), check)
            if str(relative) == item["relative"]:
                return value
            if kind(value) in {"missing", "file"}:
                return missing()
            if kind(value) != "directory":
                raise InputRefreshError("capability source parent is not a directory")

    async def refresh(self, package_ids, *, recheck):
        check = self._ticket(recheck)
        validate_package_refreshes(self.records)
        if not package_ids or len(package_ids) > 64 or len(set(package_ids)) != len(package_ids):
            raise ValueError("capability refresh requires a bounded, unique package selection")
        selected = [self._package(identifier) for identifier in package_ids]
        if not self.budget.known:
            raise InputRefreshError("saved input budget is unknown; start a new generation")
        if self.files.user is not None and self.read_bounded is None:
            raise InputRefreshError("explicit runAs refresh needs a trusted bounded file reader")
        async with (
            self.files.snapshot_scope(),
            asyncio.timeout_at(self.budget.operation_deadline(initial=False)),
        ):
            self.files.content.require_export_ready()
            if len(self.records) >= MAX_PACKAGE_REFRESH_BATCHES:
                raise InputRefreshError("capability refresh receipt capacity reached")
            if any(
                receipt["status"] == "preparing"
                for previous in self.records
                for receipt in previous["packages"].values()
            ) or any(
                item["status"] in {"intent", "unknown", "pending", "staging"}
                for batch in self.records
                for item in batch["items"]
            ):
                raise InputRefreshError(
                    "reconcile or continue the previous capability refresh first"
                )
            session = await self._await(self.files.workspace.start(), check)
            batch = {
                "id": uuid.uuid4().hex,
                "identity": asdict(self.owner.identity),
                "epoch": self.owner.epoch,
                "policy_digest": self.owner.plan.policy_digest,
                "packages": {
                    package.declaration.id: {
                        "binding_digest": package.binding_digest,
                        "source_revision": package.record["revision"],
                        "status": "staging",
                    }
                    for package in selected
                },
                "items": [],
            }
            self.records.append(batch)
            await self._await(self._save(), check)
            for package in selected:
                await self._prepare_package(batch, package, session, check)
            await self._apply(batch, session, check)
            return deepcopy(batch)

    def _decisions(self, baseline, materialized, host, workspace, *, preparation=False):
        blocked = set()
        for relative in sorted(
            set(baseline) | set(host) | set(workspace),
            key=lambda value: (len(PurePosixPath(value).parts), value),
        ):
            inherited_conflict = any(
                relative != root and PurePosixPath(relative).is_relative_to(root)
                for root in blocked
            )
            before, incoming, current = (
                baseline.get(relative, missing()),
                host.get(relative, missing()),
                workspace.get(relative, missing()),
            )
            previous = materialized.get(relative, missing())
            present = {kind(value) for value in (before, incoming, current)} - {"missing"}
            conflict = inherited_conflict or (
                len(present) > 1 and not _same({**incoming, "mode": self._mode(incoming)}, current)
            )
            if "directory" in present and kind(incoming) != kind(current):
                if (
                    kind(incoming) == "missing"
                    and kind(current) == "directory"
                    and (not preparation or kind(before) == "directory")
                ):
                    conflict |= _tree_digest(relative, workspace, materialized) != _tree_digest(
                        relative, materialized, materialized
                    )
                if kind(current) == "missing" and kind(before) == "directory":
                    conflict |= _tree_digest(relative, host, baseline) != _tree_digest(
                        relative, baseline, baseline
                    )
            host_changed, workspace_changed = (
                not _same(incoming, before),
                not _same(current, previous),
            )
            decision = (
                "conflict"
                if conflict
                else "unchanged"
                if not host_changed and not workspace_changed
                else "keep"
                if not host_changed
                else "agree"
                if _same({**incoming, "mode": self._mode(incoming)}, current)
                else "replace"
                if not workspace_changed
                else "conflict"
            )
            if conflict and "directory" in present:
                blocked.add(relative)
            yield relative, before, incoming, current, decision

    async def _prepare_package(self, batch, package, session, check):
        receipt = batch["packages"][package.declaration.id]
        reason = (
            "source_binding_changed_requires_NEXT03"
            if not self._binding_matches(package) or not self._source_bindings_match(package)
            else "source_fetch_requires_NEXT03"
            if not isinstance(package.source, (LocalDir, Dir))
            else "preparation_requires_NEXT03"
            if package.declaration.setup
            or package.record.get("prepared_files")
            or package.record.get("prepared_directories")
            else None
        )
        if (
            reason
            and not isinstance(package.source, (LocalDir, Dir))
            or reason == "source_binding_changed_requires_NEXT03"
        ):
            receipt.update(status="requires_setup", reason=reason)
            await self._await(self._save(), check)
            return
        host, bodies, sources = await self._host_tree(package, check)
        workspace = await self._workspace_tree(package, session, check)
        baseline, materialized = (
            _manifest(package.record),
            _manifest(package.record, materialized=True),
        )
        self._workspace_record(package, workspace)
        for relative, before, incoming, current, decision in self._decisions(
            baseline, materialized, host, workspace
        ):
            item = {
                "package_id": package.declaration.id,
                "relative": relative,
                "path": (PurePosixPath(package.root) / relative).as_posix(),
                "source": sources.get(
                    relative,
                    self._source_binding(package, relative),
                ),
                "baseline": before,
                "host": incoming,
                "workspace": current,
                "decision": decision,
                "candidate": None,
                "authorization": None,
                "status": "requires_setup"
                if reason
                else {"unchanged": "unchanged", "keep": "kept", "conflict": "conflict"}.get(
                    decision, "pending"
                ),
            }
            if reason:
                item["reason"] = reason
            await self._stage(batch, item, bodies.get(relative), check)
        receipt.update(
            status="requires_setup" if reason else "prepared",
            candidate_revision=_source_revision(
                {
                    path: {
                        "sha256": value["sha256"],
                        "size": value["size"],
                        "source_mode": value["mode"],
                        "materialized_mode": self._mode(value),
                    }
                    for path, value in host.items()
                    if kind(value) == "file"
                },
                {
                    path: {"source_mode": value["mode"], "materialized_mode": self._mode(value)}
                    for path, value in host.items()
                    if kind(value) == "directory"
                },
            ),
        )
        if reason:
            receipt["reason"] = reason
        await self._await(self._save(), check)

    def _mode(self, value, current=None):
        mode = value["mode"]
        if mode is None:
            return None
        if self.files.user is not None:
            mode = (mode & 0o707) | ((mode & 0o700) >> 3)
        if current is not None and kind(current) == kind(value):
            return (current["mode"] & 0o666) | (mode & 0o111)
        return (mode & 0o555) | (0o700 if kind(value) == "directory" else 0)

    async def _stage(self, batch, item, data, check):
        changed = not _same(item["host"], item["baseline"])
        cached = None
        restage = False
        if changed:
            for previous in reversed(self.records):
                if (
                    previous["identity"]["session_id"] != self.owner.identity.session_id
                    or previous["identity"]["node_id"] != self.owner.identity.node_id
                    or previous["policy_digest"] != self.owner.plan.policy_digest
                ):
                    continue
                for old in previous["items"]:
                    if (
                        old["package_id"] == item["package_id"]
                        and old["relative"] == item["relative"]
                        and _same(old["host"], item["host"])
                        and old.get("charged")
                    ):
                        if old["candidate"] is not None:
                            try:
                                await self._await(
                                    run_sync_owned(
                                        _candidate_bytes, self._candidate(old), old["host"]
                                    ),
                                    check,
                                )
                            except FileNotFoundError:
                                restage = True
                        cached = old
                        break
                if cached is not None:
                    break
        if changed and data is not None:
            item["candidate"] = (
                cached["candidate"]
                if cached is not None
                else f"{batch['id']}/{len(batch['items'])}"
            )
            await self._approve_transfer(item, check)
        if changed and cached is None:
            async with self.budget.reserve(self.budget.operation_deadline(initial=False)):
                check()
                self.budget.count_entries(1)
                if data is not None:
                    self.budget.count_file(len(data))
                item["charged"] = True
                if item["candidate"] is not None:
                    status = item["status"]
                    item["status"] = "staging"
                batch["items"].append(item)
                await self._save(budget_changed=True)
            check()
            if item["candidate"] is not None:
                try:
                    await self._await(
                        run_sync_owned(_stage_candidate, self._candidate(item), data), check
                    )
                    item["status"] = status
                except BaseException:
                    item["status"] = "failed"
                    await self._save()
                    raise
        else:
            item["charged"] = changed
            batch["items"].append(item)
            if restage:
                status = item["status"]
                item["status"] = "staging"
                await self._await(self._save(), check)
                await self._await(
                    run_sync_owned(_stage_candidate, self._candidate(item), data), check
                )
                item["status"] = status
        await self._await(self._save(), check)

    def _preparation_ticket(self, recheck, *, preparation_id=None, complete=False):
        check = self._ticket(recheck)
        maintenance = self.owner.maintenance
        identity = self.owner._maintenance_identity

        def current():
            check()
            operation = self.owner.maintenance
            if (
                not self.owner._maintenance_active
                or self.owner._maintenance_identity is not identity
                or maintenance is None
                or operation is None
                or operation.operation_id != maintenance.operation_id
                or preparation_id is not None
                and operation.operation_id != preparation_id
                or self.owner.phase != Phase.SEALING
                or operation.stage != ("sealing" if complete else "quiescing")
                or operation.cleanup_outcome != "confirmed"
                or complete
                and (operation.setup_outcome != "success" or operation.exit_code != 0)
                or not complete
                and operation.setup_outcome != "not_started"
            ):
                raise PermissionError(
                    "package preparation requires confirmed maintenance quiescence"
                )

        current()
        return current

    def _preparation_selection(self, batch, package_ids):
        if not package_ids or len(package_ids) > 64 or len(set(package_ids)) != len(package_ids):
            raise ValueError("package preparation requires a bounded, unique package selection")
        selected = []
        for package_id in package_ids:
            package = self._package(package_id)
            receipt = batch["packages"].get(package_id)
            if (
                receipt is None
                or receipt["status"] != "requires_setup"
                or receipt.get("reason") != "preparation_requires_NEXT03"
                or not package.declaration.setup
                or not isinstance(package.source, (LocalDir, Dir))
                or "git_commit" in package.record
                or package_id in self.packages._git_bindings
                or package.record.get("refresh_intents")
            ):
                raise InputRefreshError("package is not a frozen local preparation candidate")
            if receipt["source_revision"] != package.record["revision"]:
                raise WorkspaceConflictError(
                    "package source baseline changed after candidate freeze"
                )
            selected.append(package)
        return selected

    async def _preparation_items(self, batch, package, workspace, check):
        frozen = {
            item["relative"]: item
            for item in batch["items"]
            if item["package_id"] == package.declaration.id
        }
        baseline = _manifest(package.record)
        if not frozen or any(item["status"] != "requires_setup" for item in frozen.values()):
            raise InputRefreshError(
                "incomplete or unknown preparation candidates cannot be replayed"
            )
        if set(baseline) != {
            relative for relative, item in frozen.items() if kind(item["baseline"]) != "missing"
        } or any(
            not _same(item["baseline"], baseline.get(relative, missing()))
            or item["baseline"]["mode"] != baseline.get(relative, missing())["mode"]
            for relative, item in frozen.items()
        ):
            raise WorkspaceConflictError("package source baseline differs from frozen receipt")
        host = {
            relative: item["host"]
            for relative, item in frozen.items()
            if kind(item["host"]) != "missing"
        }
        revision = _source_revision(
            {
                relative: {
                    "sha256": value["sha256"],
                    "size": value["size"],
                    "source_mode": value["mode"],
                    "materialized_mode": self._mode(value),
                }
                for relative, value in host.items()
                if kind(value) == "file"
            },
            {
                relative: {"source_mode": value["mode"], "materialized_mode": self._mode(value)}
                for relative, value in host.items()
                if kind(value) == "directory"
            },
        )
        if batch["packages"][package.declaration.id].get("candidate_revision") != revision:
            raise WorkspaceConflictError("frozen package candidate revision is invalid")
        for item in frozen.values():
            changed = not _same(item["host"], item["baseline"])
            if changed and not item.get("charged"):
                raise InputRefreshError("frozen package candidate has no input budget receipt")
            if changed and kind(item["host"]) == "file" and item["candidate"] is None:
                raise InputRefreshError("frozen package candidate bytes are missing")
            if item["candidate"] is not None:
                await self._await(
                    run_sync_owned(_candidate_bytes, self._candidate(item), item["host"]), check
                )
        items = []
        for relative, before, incoming, current, decision in self._decisions(
            baseline,
            _manifest(package.record, materialized=True),
            host,
            workspace,
            preparation=True,
        ):
            if kind(incoming) != "missing" and (
                relative in package.record.get("prepared_files", {})
                or relative in package.record.get("prepared_directories", {})
            ):
                decision = "conflict"
            item = deepcopy(frozen.get(relative)) or {
                "package_id": package.declaration.id,
                "relative": relative,
                "path": (PurePosixPath(package.root) / relative).as_posix(),
                "source": self._source_binding(package, relative),
                "baseline": before,
                "host": incoming,
                "candidate": None,
                "authorization": None,
                "charged": False,
            }
            item.update(
                workspace=current,
                decision=decision,
                status={"unchanged": "unchanged", "keep": "kept", "conflict": "conflict"}.get(
                    decision, "pending"
                ),
            )
            items.append(item)
        return items

    async def plan_preparation(self, batch_id, package_ids, *, recheck):
        check = self._preparation_ticket(recheck)
        async with (
            self.files.snapshot_scope(),
            asyncio.timeout_at(self.budget.operation_deadline(initial=False)),
        ):
            if not self.budget.known:
                raise InputRefreshError("saved input budget is unknown; start a new generation")
            self.files.content.require_export_ready()
            batch = self._batch(batch_id)
            selected = self._preparation_selection(batch, package_ids)
            session = await self._await(self.files.workspace.start(), check)
            planned = {}
            for package in selected:
                if "pending_preparation" in package.record:
                    raise InputRefreshError("pending package preparation cannot be replayed")
                workspace = await self._workspace_tree(package, session, check)
                items = await self._preparation_items(batch, package, workspace, check)
                planned[package.declaration.id] = {
                    "record": deepcopy(package.record),
                    "workspace": workspace,
                    "items": items,
                }
            return {
                "batch_id": batch_id,
                "package_ids": list(package_ids),
                "identity": asdict(self.owner.identity),
                "epoch": self.owner.epoch,
                "policy_digest": self.owner.plan.policy_digest,
                "packages": planned,
            }

    def _pending_preparation(self, package, batch, preparation_id):
        pending = package.record.get("pending_preparation", {})
        preimage = (
            preparation_id + "/" + hashlib.sha256(package.declaration.id.encode()).hexdigest()[:24]
        )
        if (
            pending.get("id") != preparation_id
            or pending.get("batch_id") != batch["id"]
            or pending.get("status") != "applying"
            or pending.get("preimage") != preimage + "/index.json"
            or not any(
                receipt["id"] == preparation_id
                and receipt["batch_id"] == batch["id"]
                and receipt["status"] == "preparing"
                and receipt["identity"] == asdict(self.owner.identity)
                and receipt["policy_digest"] == self.owner.plan.policy_digest
                and package.declaration.id in receipt["packages"]
                for receipt in self.files.content.package_preparations
            )
        ):
            raise PermissionError("package preparation requires its durable workspace preimage")

    async def apply_preparation(self, plan, *, preparation_id, recheck):
        check = self._preparation_ticket(recheck, preparation_id=preparation_id)
        if not _hex(preparation_id, 32):
            raise ValueError("invalid package preparation id")
        if (
            plan["identity"] != asdict(self.owner.identity)
            or plan["epoch"] != self.owner.epoch
            or plan["policy_digest"] != self.owner.plan.policy_digest
        ):
            raise PermissionError("package preparation plan belongs to another maintenance ticket")
        async with (
            self.files.snapshot_scope(),
            asyncio.timeout_at(self.budget.operation_deadline(initial=False)),
        ):
            if not self.budget.known:
                raise InputRefreshError("saved input budget is unknown; start a new generation")
            self.files.content.require_export_ready()
            batch = self._batch(plan["batch_id"])
            selected = self._preparation_selection(batch, plan["package_ids"])
            session = await self._await(self.files.workspace.start(), check)
            for package in selected:
                self._pending_preparation(package, batch, preparation_id)
                planned = plan["packages"][package.declaration.id]
                previous, current = deepcopy(planned["record"]), deepcopy(package.record)
                current.pop("pending_preparation")
                for record in (previous, current):
                    record.pop("preparation_revision", None)
                    record.pop("preparation_context", None)
                if current != previous:
                    raise WorkspaceConflictError(
                        "package record changed after preparation planning"
                    )
                workspace = await self._workspace_tree(package, session, check)
                items = await self._preparation_items(batch, package, workspace, check)
                if workspace != planned["workspace"] or items != planned["items"]:
                    raise WorkspaceConflictError("workspace changed after its preparation preimage")
                conflicts = [item["path"] for item in items if item["status"] == "conflict"]
                if conflicts:
                    raise WorkspaceConflictError(
                        "package preparation conflicts: " + ", ".join(conflicts)
                    )
            for package in selected:
                planned = plan["packages"][package.declaration.id]
                self._workspace_record(package, planned["workspace"])
                batch["packages"][package.declaration.id].update(
                    status="preparing", preparation_id=preparation_id
                )
                batch["items"] = [
                    item for item in batch["items"] if item["package_id"] != package.declaration.id
                ] + deepcopy(planned["items"])
            await self._await(self._save(), check)
            await self._apply(
                batch,
                session,
                check,
                preparation_id=preparation_id,
                package_ids=plan["package_ids"],
            )
            if any(
                item["package_id"] in plan["package_ids"]
                and item["status"] not in {"applied", "kept", "unchanged"}
                for item in batch["items"]
            ):
                raise WorkspaceConflictError("package preparation input writes were not confirmed")
            return deepcopy(batch)

    async def complete_preparation(self, batch_id, package_ids, *, preparation_id, recheck):
        from .package_preparation import validate_preparation_context

        check = self._preparation_ticket(recheck, preparation_id=preparation_id, complete=True)
        async with self.files.snapshot_scope():
            batch = self._batch(batch_id)
            if (
                not package_ids
                or len(package_ids) > 64
                or len(set(package_ids)) != len(package_ids)
            ):
                raise ValueError("package preparation requires a unique package selection")
            preparation = next(
                (
                    receipt
                    for receipt in self.files.content.package_preparations
                    if receipt["id"] == preparation_id
                    and receipt["batch_id"] == batch_id
                    and receipt["status"] == "complete"
                    and receipt["identity"] == asdict(self.owner.identity)
                    and receipt["policy_digest"] == self.owner.plan.policy_digest
                    and set(receipt["packages"]) == set(package_ids)
                ),
                None,
            )
            if preparation is None:
                raise InputRefreshError("package preparation has no completed output receipt")
            for package_id in package_ids:
                package = self._package(package_id)
                receipt = batch["packages"].get(package_id, {})
                context = package.record.get("preparation_context", {})
                output = preparation["packages"][package_id]
                if (
                    receipt.get("status") != "preparing"
                    or receipt.get("preparation_id") != preparation_id
                    or "pending_preparation" in package.record
                    or context.get("id") != preparation_id
                    or context.get("source_revision") != package.record["revision"]
                    or not _hex(package.record.get("preparation_revision"), 64)
                    or output.get("source_revision") != package.record["revision"]
                    or output.get("input_revision") != context.get("input_revision")
                    or output.get("preparation_revision") != package.record["preparation_revision"]
                    or output.get("workspace_revision") != package.record.get("workspace_revision")
                    or any(
                        item["package_id"] == package_id
                        and item["status"] not in {"applied", "kept", "unchanged"}
                        for item in batch["items"]
                    )
                ):
                    raise InputRefreshError("package preparation output is not durably complete")
                validate_preparation_context(
                    package.record,
                    package.declaration,
                    self.packages.runtime,
                    manifest_source=package.manifest_source,
                )
            previous = {
                package_id: deepcopy(batch["packages"][package_id]) for package_id in package_ids
            }
            for package_id in package_ids:
                batch["packages"][package_id].update(
                    status="complete",
                    preparation_revision=self._package(package_id).record["preparation_revision"],
                )
            try:
                await self._await(self._save(), check)
            except BaseException:
                batch["packages"].update(previous)
                raise
            return deepcopy(batch)

    async def apply(self, identifier, *, recheck):
        check = self._ticket(recheck)
        async with (
            self.files.snapshot_scope(),
            asyncio.timeout_at(self.budget.operation_deadline(initial=False)),
        ):
            if not self.budget.known:
                raise InputRefreshError("saved input budget is unknown; start a new generation")
            self.files.content.require_export_ready()
            batch = self._batch(identifier)
            if batch.get("git_fetch") is not None:
                raise InputRefreshError(
                    "Git candidate acquisition is separate from workspace application"
                )
            if any(value["status"] == "preparing" for value in batch["packages"].values()):
                raise InputRefreshError("package preparation cannot be continued by ordinary apply")
            if any(value["status"] == "staging" for value in batch["packages"].values()):
                raise InputRefreshError("incomplete capability candidates require reconciliation")
            if any(item["status"] in {"intent", "unknown", "staging"} for item in batch["items"]):
                raise InputRefreshError("unknown capability refresh writes cannot be replayed")
            session = await self._await(self.files.workspace.start(), check)
            await self._apply(batch, session, check)
            return deepcopy(batch)

    async def _apply(self, batch, session, check, *, preparation_id=None, package_ids=None):
        def order(pair):
            index, item = pair
            return (
                (0, len(PurePosixPath(item["relative"]).parts), index)
                if kind(item["host"]) == "directory"
                else (2, -len(PurePosixPath(item["relative"]).parts), index)
                if kind(item["host"]) == "missing"
                else (1, 0, index)
            )

        for index, item in sorted(enumerate(batch["items"]), key=order):
            if item["status"] != "pending" or (
                package_ids is not None and item["package_id"] not in package_ids
            ):
                continue
            receipt = batch["packages"][item["package_id"]]
            preparing = receipt["status"] == "preparing"
            if preparing:
                if preparation_id is None or receipt["preparation_id"] != preparation_id:
                    continue
                self._pending_preparation(self._package(item["package_id"]), batch, preparation_id)
            elif receipt["status"] not in {"prepared", "complete"}:
                continue
            package = self._item_package(item)
            if not self._binding_matches(package):
                raise PermissionError("capability source binding changed before publication")
            current = await self._workspace_entry(package, item["relative"], session, check)
            if self._frozen_source(item, preparing):
                host = item["host"]
            elif kind(item["host"]) == "file":
                _data, host = await self._host(Path(item["source"]), check)
            else:
                host = await self._host_entry(package, item, check)
            if not _same(host, item["host"]):
                item["status"] = "conflict"
                await self._await(self._save(), check)
                continue
            if not _same(current, item["workspace"]):
                item["status"] = "conflict"
                await self._await(self._save(), check)
                continue
            if item["decision"] == "agree":
                self._applied(item, current)
                await self._await(self._save(), check)
                continue
            await self._authorize_change(item, check)
            await self._approve_transfer(item, check)
            data = (
                await self._await(
                    run_sync_owned(_candidate_bytes, self._candidate(item), item["host"]), check
                )
                if item["candidate"]
                else None
            )
            if preparing and (
                not self._binding_matches(package) or not self._source_bindings_match(package)
            ):
                raise PermissionError("capability source binding changed before publication")
            mode = self._item_mode(item, current)
            item.update(status="intent", materialized_mode=mode)
            package.record.setdefault("refresh_intents", {})[item["relative"]] = {
                "before": current,
                "after": {**item["host"], "mode": mode},
            }
            await self._await(self._save(), check)
            try:
                await self._await(self._event(batch, index, item, "begin"), check)
                if kind(item["host"]) == "directory":
                    await self._await(
                        Dir(group=self.files.user, permissions=Permissions.from_mode(mode)).apply(
                            session, Path(item["path"]), base_dir=self.data_root
                        ),
                        check,
                    )
                elif kind(current) == "directory":
                    await self._rmdir(session, item["path"], check, user=None)
                else:
                    await self._publish(session, item, data, mode, check)
                observed = await self._workspace_entry(package, item["relative"], session, check)
                if not _same(observed, {**item["host"], "mode": mode}):
                    raise InputRefreshError("capability refresh bytes were not confirmed")
                self._applied(item, observed)
                await self._await(self._save(), check)
                await self._await(self._event(batch, index, item, "success"), check)
            except BaseException:
                item["status"] = "unknown"
                package.record.setdefault("refresh_intents", {})[item["relative"]] = {
                    "before": current,
                    "after": {**item["host"], "mode": mode},
                }
                self.owner.revoke_access("input_refresh_unconfirmed")
                try:
                    await self._save()
                except BaseException:
                    pass
                raise
        for package_id, receipt in batch["packages"].items():
            record = self._package(package_id).record
            if "workspace_revision" in record:
                receipt["root_kind"] = (
                    "directory"
                    if "." in record["workspace_directories"]
                    else "file"
                    if "." in record["workspace_files"]
                    else "missing"
                )
            if receipt["status"] == "prepared" and not any(
                item["package_id"] == package_id
                and item["status"] in {"pending", "staging", "intent", "unknown"}
                for item in batch["items"]
            ):
                receipt["status"] = "complete"
        await self._await(self._save(), check)

    async def _authorize_change(self, item, check):
        path = item["path"]
        await self._await(self.authorize_workspace("write_file", {"path": path}), check)
        if kind(item["host"]) == "missing":
            command = "/bin/rmdir" if kind(item["workspace"]) == "directory" else "rm"
            await self._await(
                self.authorize_workspace(
                    "run_shell",
                    {
                        "command": f"{command} -- {shlex.quote(path)}",
                        "_sandbox_path": path,
                    },
                ),
                check,
            )

    async def _publish(self, session, item, data, mode, check):
        """Place trusted inputs through the same SDK identity as initial publication."""
        path = Path(item["path"])
        if data is None:
            await self._await(session.rm(path), check)
            return
        temporary = path.with_name(".koder-package-refresh-" + uuid.uuid4().hex)
        session.register_persist_workspace_skip_path(temporary)
        try:
            await self._await(
                File(
                    content=data, group=self.files.user, permissions=Permissions.from_mode(mode)
                ).apply(session, temporary, base_dir=self.data_root),
                check,
            )
            await self._await(session.mv(temporary, path), check)
        finally:
            from .backend_control import WorkspaceFileOperationsBackend

            if isinstance(self.backend, WorkspaceFileOperationsBackend):
                await await_owned_task(asyncio.create_task(session.rm(temporary)))
            else:
                cleanup = await await_owned_task(
                    asyncio.create_task(session.exec("rm", "-f", "--", temporary, shell=False))
                )
                if not cleanup.ok():
                    raise InputRefreshError("capability temporary input cleanup was not confirmed")

    def _applied(self, item, observed):
        package = self._package(item["package_id"])
        record, relative, host = package.record, item["relative"], item["host"]
        before = _manifest(record).get(relative, missing())
        if not _same(before, item["baseline"]) and not _same(before, host):
            raise WorkspaceConflictError("capability baseline changed before receipt commit")
        for name in ("files", "directories", "workspace_files", "workspace_directories"):
            record[name].pop(relative, None)
        if kind(host) != "missing":
            record["files" if kind(host) == "file" else "directories"][relative] = {
                **_metadata(observed),
                "source_mode": host["mode"],
            }
            record["workspace_files" if kind(observed) == "file" else "workspace_directories"][
                relative
            ] = _metadata(observed)
        record["revision"] = _source_revision(
            record["files"], record["directories"], record.get("git_commit")
        )
        if "preparation_revision" in record and "pending_preparation" not in record:
            record["preparation_revision"] = _digest(
                {
                    "source_revision": record["revision"],
                    "files": record.get("prepared_files", {}),
                    "directories": record.get("prepared_directories", {}),
                }
            )
        record["workspace_revision"] = _digest(
            {
                "source_revision": record["revision"],
                "files": record["workspace_files"],
                "directories": record["workspace_directories"],
            }
        )
        record.get("refresh_intents", {}).pop(relative, None)
        if item["status"] != "applied" and not _same(before, host):
            self.files.content.revision += 1
        item.update(status="applied", revision=self.files.content.revision)
        self.files.read_state.forget_workspace_read(self.files.namespace, item["path"])

    async def reconcile(self, identifier, *, recheck):
        check = self._ticket(recheck)
        async with (
            self.files.snapshot_scope(),
            asyncio.timeout_at(self.budget.operation_deadline(initial=False)),
        ):
            batch = self._batch(identifier)
            session = await self._await(self.files.workspace.start(), check)
            for item in batch["items"]:
                if batch["packages"][item["package_id"]]["status"] == "staging" and item[
                    "status"
                ] not in {"intent", "unknown", "applied"}:
                    item["status"] = "failed"
                    continue
                if item["status"] in {"staging", "pending"} and item["candidate"] is not None:
                    try:
                        await self._await(
                            run_sync_owned(_candidate_bytes, self._candidate(item), item["host"]),
                            check,
                        )
                    except (FileNotFoundError, WorkspaceConflictError):
                        item["status"] = "failed"
                    continue
                if item["status"] not in {"intent", "unknown"}:
                    continue
                package = self._item_package(item)
                current = await self._workspace_entry(package, item["relative"], session, check)
                if _same(current, {**item["host"], "mode": item.get("materialized_mode")}):
                    self._applied(item, current)
            for receipt in batch["packages"].values():
                if receipt["status"] == "staging":
                    receipt.update(status="complete", reason="candidate_preparation_interrupted")
            await self._await(self._save(), check)
            return deepcopy(batch)

"""Freeze and apply new sources for existing capability and manifest views."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

from agents.sandbox import Manifest
from agents.sandbox.entries import Dir, GitRepo, LocalDir, LocalFile
from agents.sandbox.types import Permissions

from koder_agent.utils.async_tasks import run_sync_owned

from .capabilities import (
    MAX_PACKAGE_BYTES,
    MAX_PACKAGE_FILE_BYTES,
    MAX_PACKAGE_FILES,
    _digest,
    _Package,
    _source_revision,
)
from .capability_refresh import _manifest, validate_package_refreshes
from .config import CapabilityPackageConfig
from .configuration_update import WorkspaceRepreparation
from .control import Phase
from .directory_refresh import _baseline, kind
from .git_preparation import GitPreparationRefresh
from .input_refresh import InputRefreshError, _hex, _same, _version
from .manifest import ImportedFile, workspace_relative_path
from .provider_options import resolve_environment_references
from .workspace_io import WorkspaceConflictError, _candidate_bytes


def _binding(package, source):
    return _digest(
        {
            "declaration": asdict(package.declaration),
            "source": source.model_dump(mode="python"),
            "definition": str(package.definition) if package.definition else None,
        }
    )


def _local_source_view(runtime, target, source):
    """Adapt the existing manifest B to the preparation engine without a package copy."""
    baseline, materialized, _ = _baseline(
        SimpleNamespace(files=runtime.files, records=runtime.files.content.refreshes)
    )
    files, directories = {}, {}
    for path, value in baseline.items():
        if not PurePosixPath(path).is_relative_to(target):
            continue
        relative = PurePosixPath(path).relative_to(target).as_posix()
        metadata = {
            "source_mode": value["mode"],
            "materialized_mode": materialized[path]["mode"],
        }
        if kind(value) == "file":
            # ImportedFile deliberately tracks content identity, not historical
            # size. B never grants bytes; H and W are measured independently.
            files[relative] = {**metadata, "sha256": value["sha256"], "size": None}
        elif kind(value) == "directory":
            directories[relative] = metadata
    for path in runtime.prepared.source_roots:
        if PurePosixPath(path).is_relative_to(target):
            relative = PurePosixPath(path).relative_to(target).as_posix()
            directories.setdefault(relative, {"source_mode": None, "materialized_mode": None})
    if "." not in directories:
        raise ValueError("Local source reload requires its saved manifest directory baseline")
    key = "source:" + _digest(target)[:24]
    if key in runtime.capability_packages.packages:
        raise ValueError("Local source transaction id conflicts with a declared capability")
    package = _Package(
        CapabilityPackageConfig(id=key, manifest_target=target),
        target,
        source,
        catalog_enabled=False,
        manifest_source=True,
    )
    package.binding_digest = _binding(package, source)
    package.record = {
        "binding_digest": package.binding_digest,
        "root": target,
        "revision": _source_revision(files, directories),
        "files": files,
        "directories": directories,
        "generation": runtime.control.identity.generation,
        "source_bindings": {},
        "read_only": "cooperative",
        "source_scope": "manifest-source",
    }
    return package


def changed_sources(runtime, policy):
    """Compare declarations only; never discover inputs or follow host paths here."""
    previous = Manifest.model_validate(
        resolve_environment_references(runtime.policy.raw.get("manifest", {}))
    )
    requested = Manifest.model_validate(
        resolve_environment_references(policy.raw.get("manifest", {}))
    )
    if (
        previous.model_copy(update={"entries": {}}) != requested.model_copy(update={"entries": {}})
        or previous.entries.keys() != requested.entries.keys()
    ):
        raise ValueError("Source reload cannot change manifest topology or environment")
    changes = {}
    packages = runtime.capability_packages
    for target, source in requested.entries.items():
        old = previous.entries[target]
        if old == source:
            continue
        if type(old) is not type(source) or not isinstance(source, (LocalDir, GitRepo)):
            raise ValueError(
                "Source reload supports existing LocalDir and GitRepo manifest entries"
            )
        if source.ephemeral:
            raise ValueError("Source reload requires persistent frozen sources")
        fields = {"src"} if isinstance(source, LocalDir) else {"host", "repo", "ref", "subpath"}
        if old.model_dump(exclude=fields) != source.model_dump(exclude=fields):
            raise ValueError("Source reload cannot change entry permissions or execution metadata")
        target = str(target)
        affected = tuple(
            key
            for key, package in packages.packages.items()
            if package.declaration.manifest_target is not None
            and PurePosixPath(package.declaration.manifest_target).is_relative_to(target)
        )
        if any(not packages.packages[key].published for key in affected):
            raise ValueError("Changed sources must belong to existing materialized capabilities")
        local_view = None
        if isinstance(source, GitRepo):
            canonical = packages._git_sources[target].declaration.id
        else:
            canonical = next(
                (
                    key
                    for key in affected
                    if packages.packages[key].declaration.manifest_target == target
                    and packages.packages[key].declaration.resources is None
                ),
                None,
            )
            if canonical is None:
                local_view = _local_source_view(runtime, target, old)
                canonical = local_view.declaration.id
                affected = (*affected, canonical)
            baseline = (local_view or packages.packages[canonical]).record["files"]
            imported = {
                PurePosixPath(path).relative_to(target).as_posix(): item
                for path, item in runtime.prepared.imported.items()
                if PurePosixPath(path).is_relative_to(target) and item.sha256 is not None
            }
            if imported.keys() != baseline.keys() or any(
                item.sha256 != baseline[path]["sha256"] for path, item in imported.items()
            ):
                raise ValueError(
                    "Local manifest and capability source baselines differ; reconcile them before source reload"
                )
        changes[target] = {
            "old": old,
            "source": source,
            "canonical": canonical,
            "packages": affected,
            **({"local_view": local_view} if local_view is not None else {}),
        }
    return requested, changes


def validate_source_update(batch):
    update = batch.get("source_update")
    if update is None:
        return
    if (
        not isinstance(update, dict)
        or update.get("status") not in {"fetching", "frozen", "applied", "complete", "unknown"}
        or not isinstance(update.get("sources"), dict)
        or not update["sources"]
    ):
        raise ValueError("invalid source update receipt")
    for item in update["sources"].values():
        if not isinstance(item, dict) or any(
            not _hex(item.get(key), 64)
            for key in ("previous_binding", "requested_binding", "previous_revision")
        ):
            raise ValueError("invalid source binding update")
        if "workspace_source" in item:
            target = workspace_relative_path(item["workspace_source"]).as_posix()
            baseline = item.get("baseline", {})
            limits = item.get("input_limits", {})
            if (
                set(limits) != {"max_bytes", "max_file_bytes", "max_entries"}
                or any(type(value) is not int or value <= 0 for value in limits.values())
                or baseline.get("root") != target
                or baseline.get("binding_digest") != item["previous_binding"]
                or baseline.get("revision") != item["previous_revision"]
                or baseline.get("source_scope") != "manifest-source"
                or not isinstance(baseline.get("files"), dict)
                or not isinstance(baseline.get("directories"), dict)
                or baseline["revision"]
                != _source_revision(baseline["files"], baseline["directories"])
            ):
                raise ValueError("invalid writable source baseline receipt")
        candidate = item.get("candidate")
        if candidate is not None:
            record = candidate["record"]
            if record["binding_digest"] != item["requested_binding"] or record[
                "revision"
            ] != _source_revision(record["files"], record["directories"], record.get("git_commit")):
                raise ValueError("invalid frozen source update revision")


class SourcePreparationRefresh(GitPreparationRefresh):
    application_key = "source_apply"

    def __init__(self, operation, **kwargs):
        super().__init__(**kwargs)
        self.operation = operation

    def _package(self, package_id):
        if package_id in self.operation.local_sources:
            return self.operation.local_sources[package_id]
        return super()._package(package_id)

    def _item_mode(self, item, current):
        if item["package_id"] in self.operation.local_sources:
            return super()._item_mode({**item, "workspace_target": True}, current)
        return super()._item_mode(item, current)

    async def _workspace(self, session, path, check):
        if not any(
            PurePosixPath(path).is_relative_to(package.root)
            for package in self.operation.local_sources.values()
        ):
            return await super()._workspace(session, path, check)
        await self._new_parents(session, path, check)
        metadata = await self._metadata(session, path, check)
        if metadata is None:
            return _version(None, None)
        if metadata[0] != "-":
            raise InputRefreshError("source comparison requires a regular file")
        maximum = self.budget.limits.max_file_bytes
        data = await self._read_workspace(session, path, maximum + 1, check)
        if len(data) > maximum:
            raise InputRefreshError("source comparison exceeds its configured file limit")
        return _version(data, metadata[1])

    def _batch(self, identifier):
        validate_package_refreshes(self.records)
        batch = next((item for item in self.records if item["id"] == identifier), None)
        if (
            batch is None
            or batch["identity"] != asdict(self.owner.identity)
            or batch["policy_digest"] != self.owner.plan.policy_digest
        ):
            raise PermissionError("source update belongs to another workspace or plan")
        if batch.get("source_update", {}).get("status") not in {"frozen", "applied", "complete"}:
            raise ValueError("source candidates are not frozen; never replay an unknown fetch")
        self.batch, self.views = batch, self.operation.views
        self.sources = {key: key for key in self.operation.selected}
        for package_id in self.sources:
            package = self._package(package_id)
            old = self.operation.baselines[package_id]
            expected = (
                self.views[package_id, False]["record"]
                if batch["source_update"]["status"] in {"applied", "complete"}
                else old
            )
            if (
                package.record["binding_digest"] != expected["binding_digest"]
                or package.record["revision"] != expected["revision"]
            ):
                raise PermissionError("source update lost its frozen baseline")
        return batch

    def _source_binding(self, package, relative):
        view = self.views[package.declaration.id, package.root != package.record["root"]]
        return f"frozen-source:{view['record']['binding_digest']}/{relative}"

    def _source_bindings_match(self, package):
        # _batch binds B and the requested declaration; candidate bytes are already
        # frozen. A retired host source moving or disappearing cannot retarget H.
        return self._binding_matches(package)

    def _pointer(self, item):
        view = self._view(item)
        if (
            item["host"].get("sha256") is None
            or view["staging"] is None
            or _same(item["host"], item["baseline"])
        ):
            return None
        names = sorted(view["record"]["files"])
        return f"{self.batch['id']}/{names.index(item['relative'])}"

    def _candidate(self, item):
        view = self._view(item)
        base = self.packages.runtime.data_root / view["staging"]
        candidate = (
            self.operation.source_candidates[view["root"]]
            if view["writable"]
            else self.operation.candidates.get(item["package_id"])
        )
        path = (
            self.operation.candidate_file(candidate, item["relative"])
            if candidate is not None
            else base / item["relative"]
        )
        if path.resolve(strict=True) != path or not path.is_relative_to(base):
            raise PermissionError("source candidate escaped its frozen staging")
        return path

    async def _finish(self, batch, check, *, preparation_id=None):
        await super()._finish(batch, check, preparation_id=preparation_id)
        if batch[self.application_key]["status"] != "preparing":
            return
        for package_id in self.sources:
            package = self._package(package_id)
            candidate = self.operation.candidates.get(package_id)
            if candidate is None:
                continue
            package.declaration = candidate.declaration
            package.source, package.binding_digest = candidate.source, candidate.binding_digest
            package.definition = candidate.definition
            package.directory, package.staging = candidate.directory, candidate.staging
            for field in ("binding_digest", "source_bindings", "source_scope"):
                package.record[field] = deepcopy(candidate.record[field])
            package.record["pending_source_update"]["status"] = "applied"
            batch["packages"][package_id]["binding_digest"] = package.binding_digest
        self.operation.publish_local_bindings()
        batch["source_update"]["status"] = "applied"
        await self._await(self._save(), check)


class SourceUpdatePreparation(WorkspaceRepreparation):
    def __init__(self, runtime, manifest, changes, package_ids, *, proposed=None):
        super().__init__(runtime, package_ids)
        self.local_sources = {
            value["canonical"]: value["local_view"]
            for value in changes.values()
            if "local_view" in value
        }
        self.proposed = {
            **(proposed or {}),
            # Description validates existing materialization. This transaction
            # view denotes the already materialized writable manifest root;
            # its registry object remains unpublished and absent from saved_state.
            **{
                key: replace(package, published=True) for key, package in self.local_sources.items()
            },
        }
        self.manifest, self.changes = manifest, changes
        self.baselines = {
            key: deepcopy(
                (self.proposed.get(key) or runtime.capability_packages.packages[key]).record
            )
            for key in self.selected
        }
        self.candidates, self.source_candidates, self.views = {}, {}, {}
        # Removed full-root packages carry the writable source view until seal.
        self.retained = set()
        self.additions = {
            key
            for key in self.proposed
            if key not in runtime.capability_packages.packages and key not in self.local_sources
        }
        self.initial_baselines = deepcopy(self.baselines)

    def _service(self):
        if self.service is None:
            options = self.runtime._content_refresh_options()
            options["authorize_transfer"] = self.authorize_transfer
            self.service = SourcePreparationRefresh(
                self,
                **options,
                packages=self.runtime.capability_packages,
                data_root=self.runtime.data_root / "capability-refresh",
                authorize_workspace=self.authorize_workspace,
            )
        return self.service

    async def describe(self):
        result = await super().describe()
        for key in self.additions:
            result["candidates"][key]["source_revision"] = self.initial_baselines[key]["revision"]
        for key in self.retained:
            result["candidates"][key]["steps"] = []
        self._described = deepcopy(result["candidates"])
        result["operation"] = "update_existing_sources"
        result["source_refresh"] = True
        result["sources"] = {
            target: {
                "previous": value["old"].model_dump(mode="json")
                if value["old"] is not None
                else None,
                "requested": value["source"].model_dump(mode="json"),
                "packages": list(value["packages"]),
                "receivers": {
                    key: (
                        self.proposed.get(key) or self.runtime.capability_packages.packages[key]
                    ).root
                    for key in value["packages"]
                },
            }
            for target, value in self.changes.items()
        }
        return result

    async def fetch(self, recheck):
        self._check(recheck, Phase.SETUP, "fetching")
        self.runtime.capability_packages.packages.update(self.local_sources)
        service = self._service()
        batch = {
            "id": self.batch_id,
            "identity": asdict(self._owner.identity),
            "epoch": self._owner.epoch,
            "policy_digest": self._plan.policy_digest,
            "operation": "update_existing_sources",
            "packages": {
                key: {
                    "binding_digest": value["binding_digest"],
                    "source_revision": value["revision"],
                    "status": "requires_setup",
                }
                for key, value in self.baselines.items()
            },
            "items": [],
            "source_update": {"status": "fetching", "sources": {}},
        }
        packages = self.runtime.capability_packages
        for change in self.changes.values():
            source_ids = dict.fromkeys(
                (*change["packages"], *({change["canonical"]} & self.retained))
            )
            for key in source_ids:
                package = packages.packages[key]
                requested = change.get("requested_packages", {}).get(key)
                if requested is None:
                    source = packages._manifest_source(
                        self.manifest, package.declaration.manifest_target
                    )
                    requested = replace(
                        package,
                        declaration=self.declarations.get(key, package.declaration),
                        source=source,
                    )
                source = requested.source
                digest = _binding(requested, source)
                pending = {
                    "id": self.operation_id,
                    "previous_binding": package.binding_digest,
                    "requested_binding": digest,
                    "previous_revision": package.record["revision"],
                    "status": "fetching",
                }
                package.record["pending_source_update"] = deepcopy(pending)
                batch["source_update"]["sources"][key] = {
                    **pending,
                    "previous_source": package.source.model_dump(mode="json"),
                    "requested_source": source.model_dump(mode="json"),
                    **(
                        {
                            "workspace_source": package.root,
                            "baseline": deepcopy(self.baselines[key]),
                            "input_limits": {
                                field: getattr(packages.budget.limits, field)
                                for field in ("max_bytes", "max_file_bytes", "max_entries")
                            },
                        }
                        if key in self.local_sources
                        else {}
                    ),
                }
        self.runtime.files.content.package_refreshes.append(batch)
        self.batch = batch
        await self._save()
        recheck()
        try:
            for target, change in self.changes.items():
                canonical = packages.packages[change["canonical"]]
                full_local_source = (
                    isinstance(change["source"], LocalDir)
                    and change.get("workspace_target", target) is not None
                )
                # The writable manifest keeps its complete source even when the
                # requested package becomes a filtered view or is removed.
                requested = (
                    canonical
                    if full_local_source
                    else change.get("requested_packages", {}).get(canonical.declaration.id)
                )
                if requested is None:
                    requested = replace(
                        canonical,
                        declaration=self.declarations.get(
                            canonical.declaration.id, canonical.declaration
                        ),
                    )
                frozen = replace(
                    requested,
                    source=change["source"],
                    binding_digest=_binding(requested, change["source"]),
                    staging=None,
                    directory=None,
                    record=None,
                    published=False,
                    catalog_enabled=False,
                )
                budget = packages.budget
                deadline = budget.operation_deadline(initial=False)
                async with budget.reserve(deadline):
                    if change.get("reuse"):
                        frozen = await self._reuse_git_source(canonical, frozen, recheck)
                    elif isinstance(frozen.source, GitRepo):
                        from .git_materialization import materialize_git

                        session = await self.runtime.workspace.start()
                        recheck()
                        source, commit = await materialize_git(
                            self.runtime,
                            session,
                            frozen.source,
                            max_entries=budget.remaining_entries(MAX_PACKAGE_FILES),
                            max_bytes=min(
                                MAX_PACKAGE_BYTES,
                                budget.limits.max_bytes - budget.bytes,
                                budget.limits.staging_bytes - budget.staging_bytes,
                            ),
                            max_file_bytes=min(
                                MAX_PACKAGE_FILE_BYTES, budget.limits.max_file_bytes
                            ),
                        )
                        recheck()
                        await packages._freeze_content(
                            frozen, source=source, git_commit=commit, deadline=deadline
                        )
                    else:
                        await packages._freeze_content(frozen, deadline=deadline)
                    recheck()
                    workspace_target = change.get("workspace_target", target)
                    if workspace_target is not None:
                        self.source_candidates[workspace_target] = frozen
                    if canonical.declaration.id in self.retained:
                        batch["source_update"]["sources"][canonical.declaration.id]["candidate"] = {
                            "record": deepcopy(frozen.record),
                            "staging": frozen.staging.relative_to(
                                self.runtime.data_root
                            ).as_posix(),
                        }
                    for key in change["packages"]:
                        if key == canonical.declaration.id and not full_local_source:
                            self.candidates[key] = frozen
                        else:
                            package = packages.packages[key]
                            requested = change.get("requested_packages", {}).get(key) or replace(
                                package,
                                declaration=self.declarations.get(key, package.declaration),
                            )
                            source = packages._manifest_source(
                                self.manifest, requested.declaration.manifest_target
                            )
                            derived = replace(
                                requested,
                                source=source,
                                binding_digest=_binding(requested, source),
                                directory=None,
                                staging=None,
                                record=None,
                                published=False,
                                catalog_enabled=False,
                            )
                            subpath = PurePosixPath(
                                requested.declaration.manifest_target
                            ).relative_to(target)
                            self._derive(derived, frozen, subpath)
                            self.candidates[key] = derived
                        candidate = self.candidates[key]
                        batch["source_update"]["sources"][key]["candidate"] = {
                            "record": deepcopy(candidate.record),
                            "staging": candidate.staging.relative_to(
                                self.runtime.data_root
                            ).as_posix(),
                        }
                    await service._save(budget_changed=True)
                recheck()
            for key in self.selected:
                package = packages.packages[key]
                candidate = self.candidates.get(key)
                record = deepcopy(candidate.record if candidate else self.baselines[key])
                self.views[key, False] = {
                    "package_id": key,
                    "binding_digest": record["binding_digest"],
                    "source_revision": self.baselines[key]["revision"],
                    "package_root": package.root,
                    "root": package.root,
                    "published": True,
                    "writable": False,
                    "root_kind": "directory",
                    "record": record,
                    "staging": candidate.staging.relative_to(self.runtime.data_root).as_posix()
                    if candidate
                    else None,
                }
            for target, change in self.changes.items():
                key = change["canonical"]
                workspace_target = change.get("workspace_target", target)
                if workspace_target is not None and key not in self.local_sources:
                    candidate = self.source_candidates[workspace_target]
                    self.views[key, True] = {
                        **self.views[key, False],
                        "root": workspace_target,
                        "writable": True,
                        "record": deepcopy(candidate.record),
                        "staging": candidate.staging.relative_to(self.runtime.data_root).as_posix(),
                    }
            batch["source_update"]["status"] = "frozen"
            await self._save()
            recheck()
        except BaseException:
            batch["source_update"]["status"] = "unknown"
            packages.budget.known = False
            await self._save()
            raise

    async def _reuse_git_source(self, canonical, frozen, recheck):
        record = canonical.record
        if (
            canonical.source != frozen.source
            or record is None
            or record["binding_digest"] != canonical.binding_digest
            or not record.get("git_commit")
            or record["revision"]
            != _source_revision(record["files"], record["directories"], record["git_commit"])
        ):
            raise ValueError("canonical Git source is not frozen; explicit source refresh required")
        staging_paths = [canonical.staging] if canonical.staging is not None else []
        for batch in reversed(self.runtime.files.content.package_refreshes):
            for field in ("source_update", "git_fetch"):
                receipt = batch.get(field, {})
                if receipt.get("status") not in {"frozen", "ready", "applied", "complete"}:
                    continue
                source = receipt.get("sources", {}).get(canonical.declaration.id, {})
                candidate = source.get("candidate")
                if candidate is not None and all(
                    candidate["record"][key] == record[key]
                    for key in ("binding_digest", "revision")
                ):
                    staging_paths.append(self.runtime.data_root / candidate["staging"])
        for staging in dict.fromkeys(staging_paths):
            try:
                if (
                    not staging.is_relative_to(self.runtime.data_root)
                    or staging.parent.name != "capability-inputs"
                    or staging.resolve(strict=True) != staging
                ):
                    continue
                for relative, metadata in record["files"].items():
                    path = staging / relative
                    if path.resolve(strict=True) != path or not path.is_relative_to(staging):
                        raise WorkspaceConflictError(
                            "canonical Git staging contains a redirected path"
                        )
                    await run_sync_owned(_candidate_bytes, path, metadata)
            except (OSError, WorkspaceConflictError):
                continue
            recheck()
            self._derive(frozen, replace(canonical, staging=staging), PurePosixPath())
            return frozen
        raise ValueError("canonical Git bytes are unavailable; explicit source refresh required")

    def _derive(self, package, frozen, subpath):
        if subpath.as_posix() not in frozen.record["directories"]:
            raise ValueError(
                f"source update requires a directory for capability {package.declaration.id}: "
                f"{package.declaration.manifest_target}"
            )
        selected = package.declaration.resources

        def included(relative):
            return (
                selected is None
                or relative == "."
                or any(
                    PurePosixPath(relative).is_relative_to(path)
                    or PurePosixPath(path).is_relative_to(relative)
                    for path in selected
                )
            )

        record = {
            key: deepcopy(frozen.record[key])
            for key in (
                "binding_digest",
                "root",
                "revision",
                "files",
                "directories",
                "generation",
                "source_bindings",
                "read_only",
                "source_scope",
                "git_commit",
            )
            if key in frozen.record
        }
        for field in ("files", "directories"):
            record[field] = {
                PurePosixPath(path).relative_to(subpath).as_posix(): value
                for path, value in record[field].items()
                if PurePosixPath(path).is_relative_to(subpath)
                and included(PurePosixPath(path).relative_to(subpath).as_posix())
            }
        if selected is not None and any(
            not any(
                PurePosixPath(path).is_relative_to(item)
                for path in (*record["files"], *record["directories"])
            )
            for item in selected
        ):
            raise ValueError("capability resource selection contains a missing or excluded path")
        directories = {
            path: Dir(
                permissions=Permissions.from_mode(metadata["materialized_mode"]),
                group=self.runtime.run_as,
            )
            for path, metadata in record["directories"].items()
        }
        for path, directory in directories.items():
            if path != ".":
                relative = PurePosixPath(path)
                directories[relative.parent.as_posix()].children[relative.name] = directory
        for path, metadata in record["files"].items():
            relative = PurePosixPath(path)
            directories[relative.parent.as_posix()].children[relative.name] = LocalFile(
                src=frozen.staging / subpath / path,
                permissions=Permissions.from_mode(metadata["materialized_mode"]),
                group=self.runtime.run_as,
            )
        record.update(
            binding_digest=package.binding_digest,
            root=package.root,
            revision=_source_revision(
                record["files"], record["directories"], record.get("git_commit")
            ),
            source_scope="declared-resources" if selected is not None else "package-root",
        )
        package.record, package.directory, package.staging = (
            record,
            directories["."],
            frozen.staging / subpath,
        )

    async def prepare_inputs(self, recheck):
        from .package_preparation import PackagePreparationOperation

        self._check(recheck, Phase.SEALING, "quiescing")
        for candidate in (*self.candidates.values(), *self.source_candidates.values()):
            for relative, metadata in candidate.record["files"].items():
                await run_sync_owned(
                    _candidate_bytes, self.candidate_file(candidate, relative), metadata
                )
                recheck()
        for package_id in self.additions:
            package = self.runtime.capability_packages.packages[package_id]
            candidate = self.candidates[package_id]
            for relative in (*candidate.record["directories"], *candidate.record["files"]):
                await self.authorize_workspace(
                    "write_file", {"path": str(PurePosixPath(package.root) / relative)}
                )
                recheck()
            for relative, metadata in _manifest(candidate.record).items():
                details = {
                    "source": {
                        "path": f"frozen-source:{candidate.binding_digest}/{relative}",
                        **metadata,
                    },
                    "destination": {
                        "backend": self._plan.backend,
                        "path": str(PurePosixPath(package.root) / relative),
                    },
                    "identity": asdict(self._owner.identity),
                }
                with self.runtime.approved_operation_scope("sandbox_input_refresh", details):
                    await self.runtime._authorize_input_transfer(details)
                recheck()
            pending = {
                key: package.record[key]
                for key in ("pending_declaration", "pending_source_update")
                if key in package.record
            }
            package.record = {**deepcopy(candidate.record), **pending}
            package.directory, package.staging = candidate.directory, candidate.staging
            await self._save()
            recheck()
            await self.runtime.capability_packages._publish(package, verify=True)
            recheck()
            package.published = True
            self.baselines[package_id] = deepcopy(package.record)
            self.views[package_id, False]["source_revision"] = package.record["revision"]
            await self._save()
            recheck()
        await PackagePreparationOperation.prepare_inputs(self, recheck)

    @staticmethod
    def candidate_file(candidate, relative):
        if relative == "SKILL.md" and candidate.definition is not None:
            relative = candidate.definition.name
        return candidate.staging / relative

    async def authorize_workspace(self, tool, arguments):
        from .package_refresh_runtime import PackageRefreshOperation

        self._check(self.runtime._recheck_operation, Phase.SEALING, "quiescing")
        path = PurePosixPath(arguments.get("path") or arguments.get("_sandbox_path", ""))
        with self.runtime.approved_operation_scope(tool, arguments):
            if any(path.is_relative_to(target) for target in self.changes):
                return await self.runtime._authorize_operation(tool, arguments)
            return await PackageRefreshOperation.authorize_workspace(self, tool, arguments)

    async def authorize_transfer(self, details):
        self._check(self.runtime._recheck_operation, Phase.SEALING, "quiescing")
        for item in self.service.batch["items"]:
            expected = {
                "source": {"path": item["source"], **item["host"]},
                "destination": {"backend": self._plan.backend, "path": item["path"]},
                "identity": asdict(self._owner.identity),
            }
            if details == expected:
                with self.runtime.approved_operation_scope("sandbox_input_refresh", details):
                    return await self.runtime._authorize_input_transfer(details)
        raise PermissionError("source transfer is outside its frozen approval")

    def publish_local_bindings(self):
        prepared = self.runtime.prepared
        for target, change in self.changes.items():
            if change.get("workspace_target", target) is None or not isinstance(
                change["source"], LocalDir
            ):
                continue
            candidate = self.source_candidates[change.get("workspace_target", target)]
            raw = str((self.runtime.origin / change["source"].src).absolute())
            bindings = candidate.record["source_bindings"]

            def pinned(relative):
                path = Path(raw) / relative
                for _ in range(len(bindings) + 1):
                    matches = [
                        (Path(prefix), value)
                        for prefix, value in bindings.items()
                        if path.is_relative_to(prefix)
                    ]
                    if not matches:
                        return path
                    prefix, binding = max(matches, key=lambda pair: len(pair[0].parts))
                    mapped = Path(binding["target"]) / path.relative_to(prefix)
                    if mapped == path:
                        return path
                    path = mapped
                raise ValueError("captured local source bindings contain a cycle")

            for mapping in (prepared.imported, prepared.source_roots):
                for path in tuple(mapping):
                    if PurePosixPath(path).is_relative_to(target):
                        mapping.pop(path)
            for relative, metadata in candidate.record["files"].items():
                prepared.imported[str(PurePosixPath(target) / relative)] = ImportedFile(
                    pinned(relative),
                    metadata["sha256"],
                    metadata["source_mode"],
                    (metadata["source_mode"] & 0o707) | ((metadata["source_mode"] & 0o700) >> 3)
                    if self.runtime.files.user is not None
                    else metadata["source_mode"],
                )
            for relative in candidate.record["directories"]:
                prepared.source_roots[str(PurePosixPath(target) / relative)] = pinned(relative)

    async def setup(self, recheck):
        selected = self.selected
        self.selected = tuple(key for key in selected if key not in self.retained)
        try:
            return await super().setup(recheck)
        finally:
            self.selected = selected

    async def seal(self, recheck):
        await super().seal(recheck)
        for key in self.candidates:
            self.runtime.capability_packages.packages[key].record.pop("pending_source_update", None)
        for key in self.retained:
            # The carrier's package bytes and declaration were never updated.
            # Preserve its prior preparation receipt for normal retirement.
            package = self.runtime.capability_packages.packages[key]
            package.record = {
                **deepcopy(self.initial_baselines[key]),
                "pending_declaration": package.record["pending_declaration"],
            }
        self.selected = tuple(
            key
            for key in self.selected
            if key not in self.retained and key not in self.local_sources
        )
        for key in self.local_sources:
            self.runtime.capability_packages.packages.pop(key)
        self.service.batch["source_update"]["status"] = "complete"
        await self._save()
        recheck()

    async def aclose(self):
        await super().aclose()
        for key, package in self.local_sources.items():
            if self.runtime.capability_packages.packages.get(key) is package:
                self.runtime.capability_packages.packages.pop(key)

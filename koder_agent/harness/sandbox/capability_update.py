"""Explicit capability declaration changes within an existing workspace."""

from __future__ import annotations

import uuid
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path, PurePosixPath

from agents.sandbox import Manifest
from agents.sandbox.entries import GitRepo, LocalDir

from koder_agent.tools.skill import SkillLoader
from koder_agent.utils.async_tasks import run_sync_owned

from .capabilities import _source_revision
from .config import CapabilityPackageConfig
from .provider_options import resolve_environment_references
from .source_update import SourceUpdatePreparation
from .workspace_io import _candidate_bytes


class CapabilityDeclarationUpdate:
    def __init__(self, update):
        self.update, self.runtime = update, update.runtime
        self.packages = self.runtime.capability_packages
        old = {item.id: item for item in self.runtime.policy.enhancement.capabilities}
        requested = update.declarations
        self.changed = {
            key
            for key, item in requested.items()
            if key not in old or replace(item, setup=old[key].setup) != old[key]
        }
        self.removed = set(old) - requested.keys()
        self.operation_id = uuid.uuid4().hex
        self.proposed, self.lazy = {}, {}
        self.previous = dict(self.packages.packages)
        self.local_assignments = {}
        self.retiring = []
        self.manifest = Manifest.model_validate(
            resolve_environment_references(update.policy.raw.get("manifest", {}))
        )
        for key in self.changed:
            declaration = requested[key]
            if declaration.require_read_only:
                raise ValueError("capability requireReadOnly has no verified backend adapter")
            self.packages._check_platform(declaration)
            if declaration.skill_source is not None:
                entry = self.runtime.skills.local.get(declaration.skill_source)
                if entry is None:
                    raise ValueError(f"unknown trusted skillSource: {declaration.skill_source}")
                source, definition = LocalDir(src=entry.package), entry.definition
            else:
                source, definition = (
                    self.packages._manifest_source(self.manifest, declaration.manifest_target),
                    None,
                )
            package = self.packages.make_package(declaration, source, definition)
            if key in self.previous:
                package.record = deepcopy(self.previous[key].record)
                package.published = self.previous[key].published
            elif (retired := self.packages.retired_packages.get(key)) is not None:
                if retired["binding_digest"] != package.binding_digest:
                    raise ValueError(
                        f"Restore capability {key} with its retained declaration before rebinding it"
                    )
                package.record = {
                    field: deepcopy(value)
                    for field, value in retired.items()
                    if field not in {"retired_by", "mcp_pending"}
                }
                package.published = True
                self.previous[key] = package
            else:
                package.record = {
                    "root": package.root,
                    "binding_digest": package.binding_digest,
                    "files": {},
                    "directories": {},
                    "revision": _source_revision({}, {}),
                    "generation": self.runtime.control.identity.generation,
                    "source_bindings": {},
                    "read_only": "cooperative",
                    "source_scope": "package-root",
                    "pending_declaration": {"id": self.operation_id, "action": "add"},
                }
            self.proposed[key] = package
        assigned = {}
        for key, declaration in requested.items():
            if declaration.skill_source is not None:
                if declaration.skill_source in assigned:
                    raise ValueError(
                        "one trusted local skill cannot bind to multiple capability IDs"
                    )
                assigned[declaration.skill_source] = key
        for name, entry in self.runtime.skills.local.items():
            key = assigned.get(name, "skill:" + name)
            self.local_assignments[name] = key
            if (
                entry.capability_id
                and entry.capability_id != key
                and entry.capability_id.startswith("skill:")
            ):
                self.removed.add(entry.capability_id)
            if key.startswith("skill:") and key not in self.previous:
                package = self.packages.make_package(
                    CapabilityPackageConfig(id=key, skill_source=name),
                    LocalDir(src=entry.package),
                    entry.definition,
                )
                retired = self.packages.retired_packages.get(key)
                if retired is not None and retired["binding_digest"] == package.binding_digest:
                    package.record = {
                        field: deepcopy(value)
                        for field, value in retired.items()
                        if field not in {"retired_by", "mcp_pending"}
                    }
                    package.published = True
                    self.proposed[key] = package
                else:
                    self.lazy[key] = package
        self.disabled_mcp = []
        for config in self.runtime._mcp_configurations:
            execution = config.execution
            if execution is not None and execution.package in self.removed:
                if execution.required:
                    raise ValueError(
                        f"required MCP server {config.name} still depends on capability {execution.package}"
                    )
                self.disabled_mcp.append(config)
        self.old_skill_names = {
            name
            for name, key in self.runtime.skills.package_skills.items()
            if key in self.changed | self.removed
        } | {
            name
            for name, entry in self.runtime.skills.local.items()
            if entry.capability_id in self.changed | self.removed
            or self.local_assignments[name] != entry.capability_id
        }

    def configure_preparation(self, source_changes):
        groups = deepcopy(source_changes[1]) if source_changes is not None else {}
        for target in tuple(groups):
            groups[target]["packages"] = tuple(
                key for key in groups[target]["packages"] if key not in self.changed | self.removed
            )
            if not groups[target]["packages"] and not isinstance(
                groups[target]["source"], LocalDir
            ):
                del groups[target]
        for key in self.changed:
            package = self.proposed[key]
            local_target = next(
                (
                    target
                    for target, group in groups.items()
                    if isinstance(group["source"], LocalDir)
                    and package.declaration.manifest_target is not None
                    and PurePosixPath(package.declaration.manifest_target).is_relative_to(target)
                ),
                None,
            )
            if local_target is not None:
                group = groups[local_target]
                group["packages"] = (*group["packages"], key)
                group.setdefault("requested_packages", {})[key] = package
                continue
            if isinstance(package.source, GitRepo):
                target = max(
                    (
                        target
                        for target in self.packages._git_sources
                        if PurePosixPath(package.declaration.manifest_target).is_relative_to(target)
                    ),
                    key=len,
                )
                canonical = self.packages._git_sources[target]
                package.skill_collection = canonical.skill_collection
                group = groups.setdefault(
                    target,
                    {
                        "old": canonical.source,
                        "source": self.packages._manifest_source(self.manifest, target),
                        "canonical": canonical.declaration.id,
                        "packages": (),
                        "workspace_target": None,
                        "reuse": True,
                    },
                )
                group["packages"] = (*group["packages"], key)
                group.setdefault("requested_packages", {})[key] = package
                continue
            groups["package:" + key] = {
                "old": self.previous[key].source if key in self.previous else None,
                "source": package.source,
                "canonical": key,
                "packages": (key,),
                "workspace_target": None,
                "requested_packages": {key: package},
            }
        selected = tuple(
            dict.fromkeys(
                [
                    *(
                        key
                        for key in (
                            self.update.preparation.selected if self.update.preparation else ()
                        )
                        if key not in self.removed
                    ),
                    *self.changed,
                    *(
                        key
                        for key, package in self.proposed.items()
                        if package.published and package.record.get("preparation_context")
                    ),
                    *(key for group in groups.values() for key in group["packages"]),
                    *(
                        group["canonical"]
                        for group in groups.values()
                        if isinstance(group["source"], LocalDir)
                        and group.get("workspace_target", True) is not None
                    ),
                ]
            )
        )
        if groups:
            operation = SourceUpdatePreparation(
                self.runtime, self.manifest, groups, selected, proposed=self.proposed
            )
            operation.operation_id = self.operation_id
            operation.additions = {key for key in self.changed if key not in self.previous}
            operation.retained = self.removed & set(selected)
            self.update.preparation = self.update.source_update = operation
        elif selected:
            from .configuration_update import WorkspaceRepreparation

            self.update.preparation = WorkspaceRepreparation(self.runtime, selected)
            self.update.preparation.operation_id = self.operation_id
            self.update.preparation.proposed = self.proposed
        else:
            self.update.preparation = None

    def describe(self):
        return {
            "packages": {
                key: {
                    "previous": asdict(self.previous[key].declaration)
                    if key in self.previous
                    else None,
                    "requested": asdict(self.proposed[key].declaration),
                    "source": self.proposed[key].source.model_dump(mode="json"),
                    "receiver": self.proposed[key].root,
                }
                for key in sorted(self.changed)
            },
            "removed": {
                key: {"retained_workspace_path": self.previous[key].root}
                for key in sorted(self.removed)
            },
            "paused_optional_mcp": [config.name for config in self.disabled_mcp],
        }

    async def apply_registry(self, recheck):
        for key, package in self.proposed.items():
            if key not in self.packages.packages:
                self.packages.packages[key] = package
                self.packages.retired_packages.pop(key, None)
        self.packages.packages.update(self.lazy)
        for key in self.changed | self.removed:
            package = self.packages.packages[key]
            if package.record is not None:
                package.record["pending_declaration"] = {
                    "id": self.operation_id,
                    "action": "remove" if key in self.removed else "update",
                }
        await self.runtime._save_content_record()
        recheck()

    def capture(self):
        for config in self.disabled_mcp:
            for owner in tuple(self.runtime._mcp_owners):
                if config.name in owner.server_names and not owner.is_closed:
                    self.retiring.append(
                        (
                            owner,
                            config.name,
                            owner.begin_package_unavailable(self.runtime, config.name),
                        )
                    )

    async def wait(self):
        for owner, name, constructing in self.retiring:
            await owner.wait_oauth_migration(name, constructing)

    async def prepare_catalog(self, recheck):
        skills = self.runtime.skills
        operation = self.update.preparation
        approved = {}
        if operation is not None:
            for key in self.changed:
                package = self.packages.packages[key]
                candidate = operation.candidates[key]
                package.skill_collection = self.proposed[key].skill_collection
                definitions = {}
                if package.declaration.skill_source is not None:
                    definitions[package.root] = skills.local[package.declaration.skill_source].skill
                else:
                    for relative in self.packages._definition_paths(package):
                        if relative not in candidate.record["files"]:
                            continue
                        path = str(PurePosixPath(package.root) / PurePosixPath(relative).parent)
                        raw = await run_sync_owned(
                            _candidate_bytes,
                            operation.candidate_file(candidate, relative),
                            candidate.record["files"][relative],
                        )
                        recheck()
                        parsed = SkillLoader(Path(path)).parse_skill(
                            raw.decode(),
                            skill_path=Path(path) / "SKILL.md",
                            base_dir=Path(path),
                            source="sandbox",
                            sandbox_paths=True,
                        )
                        if parsed is not None:
                            definitions[path] = parsed
                if definitions and not await operation.authorize_index(key, package, definitions):
                    raise PermissionError("new capability skill definitions were not authorized")
                recheck()
                approved.update(definitions)
        for name in self.old_skill_names:
            skills.catalog.pop(name, None)
            skills.paths.pop(name, None)
            skills.package_skills.pop(name, None)
        for key in self.removed:
            package = self.packages.packages.pop(key)
            if package.record is not None:
                record = deepcopy(package.record)
                record.pop("pending_declaration", None)
                record["retired_by"] = self.runtime.control.maintenance.operation_id
                record["mcp_pending"] = [
                    config.name for config in self.disabled_mcp if config.execution.package == key
                ]
                self.packages.retired_packages[key] = record
            self.packages._git_bindings.pop(key, None)
        for key in self.changed:
            package = self.packages.packages[key]
            self.packages._git_bindings.pop(key, None)
            if (
                isinstance(package.source, GitRepo)
                and package.declaration.manifest_target is not None
            ):
                target = max(
                    (
                        target
                        for target in self.packages._git_sources
                        if PurePosixPath(package.declaration.manifest_target).is_relative_to(target)
                    ),
                    key=len,
                )
                self.packages._git_bindings[key] = (
                    target,
                    PurePosixPath(package.declaration.manifest_target).relative_to(target),
                )
                canonical = self.packages._git_sources[target]
                canonical.catalog_enabled = False
                canonical.record["catalog_enabled"] = False
                for name, owner in tuple(skills.package_skills.items()):
                    if owner == canonical.declaration.id:
                        skills.package_skills.pop(name)
                        skills.paths.pop(name, None)
                        skills.catalog.pop(name, None)
            for path in tuple(skills.saved_policies):
                if PurePosixPath(path).is_relative_to(package.root):
                    skills.saved_policies.pop(path)
        for path, definition in approved.items():
            skills.saved_policies[path] = skills._policy(definition)
        for name, key in self.local_assignments.items():
            entry = skills.local[name]
            entry.capability_id, entry.path = key, self.packages.packages[key].root
            if key in self.lazy:
                skills.catalog[name] = skills._retain_policy(entry.skill, entry.path)
                skills.paths[name] = entry.path
        await self.runtime._save_content_record()
        recheck()

    async def finish(self, recheck):
        for key in self.changed:
            self.packages.packages[key].record.pop("pending_declaration", None)
        await self.runtime._save_content_record()
        recheck()

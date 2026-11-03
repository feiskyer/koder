"""Frozen capability bytes shared by workspace Skills and MCP processes."""

from __future__ import annotations

import asyncio
import fnmatch
import hashlib
import json
import shutil
import stat
import tempfile
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from pathlib import Path, PurePosixPath

from agents.sandbox import Manifest
from agents.sandbox.entries import Dir, File, GitRepo, LocalDir, LocalFile
from agents.sandbox.errors import WorkspaceReadNotFoundError
from agents.sandbox.files import EntryKind
from agents.sandbox.types import Permissions
from agents.sandbox.workspace_paths import SandboxPathGrant

from koder_agent.tools.skill import SkillLoader
from koder_agent.utils.async_tasks import await_owned_task, run_sync_owned

from .config import CapabilityPackageConfig, InputLimits
from .manifest import (
    DEFAULT_EXCLUDES,
    InputBudget,
    _copy_input,
    _input_children,
    workspace_relative_path,
)
from .provider_options import resolve_environment_references

MAX_PACKAGE_FILES = 2048
MAX_PACKAGE_BYTES = 100 * 1024 * 1024
MAX_PACKAGE_FILE_BYTES = 50 * 1024 * 1024
_RENAME_TIMEOUT_SECONDS = 5
_UNKNOWN_PUBLICATION = (
    "capability publication outcome is unknown; inspect the workspace or start a new generation"
)


def _digest(value) -> str:
    def encode(item):
        if isinstance(item, Path):
            return str(item)
        if isinstance(item, bytes):
            return {"sha256": hashlib.sha256(item).hexdigest(), "size": len(item)}
        raise TypeError("unsupported capability fingerprint value")

    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), default=encode).encode()
    ).hexdigest()


@dataclass
class _Package:
    declaration: CapabilityPackageConfig
    root: str
    source: object
    definition: Path | None = None
    binding_digest: str = ""
    staging: Path | None = None
    directory: Dir | None = None
    record: dict | None = None
    published: bool = False
    skill_collection: bool = False
    catalog_enabled: bool = True
    workspace_target: str | None = None
    target_published: bool = False
    publication_unknown: bool = False
    manifest_source: bool = False


def package_input_limits(package, budget):
    """An internal manifest view retains its already configured input envelope."""
    if package.manifest_source:
        if budget.limits is None:
            raise ValueError("manifest source preparation requires its configured input limits")
        return budget.limits
    return InputLimits(
        max_entries=MAX_PACKAGE_FILES,
        max_bytes=MAX_PACKAGE_BYTES,
        max_file_bytes=MAX_PACKAGE_FILE_BYTES,
    )


def _source_revision(files, directories, git_commit=None):
    value = {"files": files, "directories": directories}
    if git_commit is not None:
        value["git_commit"] = git_commit
    return _digest(value)


class CapabilityPackages:
    def __init__(self, runtime):
        self.runtime = runtime
        self.session = None
        self.packages: dict[str, _Package] = {}
        self.retired_packages: dict[str, dict] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._saved = ((runtime.recovery_record or {}).get("content") or {}).get("packages")
        self._git_sources: dict[str, _Package] = {}
        self._git_bindings: dict[str, tuple[str, PurePosixPath]] = {}
        self._restoring = False
        self._setup_writable: set[str] = set()
        self._preparation_leases = {}
        self._preparation_scope = ContextVar("capability_preparation_scope", default=None)
        self.budget: InputBudget | None = None

    @property
    def owner(self):
        return {"session_id": self.runtime.history.session_id, "node_id": self.runtime.node_id}

    @property
    def generation(self):
        return self.runtime.control.identity.generation

    @property
    def setup_steps(self):
        return tuple(
            (item.declaration.id, step)
            for item in self.packages.values()
            for step in item.declaration.setup
        )

    async def configure(self, raw_manifest, *, eager_ids=(), restoring=False, budget=None):
        self._restoring = restoring
        self.budget = budget or InputBudget(self.runtime.execution_plan.config.limits.inputs)
        manifest = Manifest.model_validate(resolve_environment_references(raw_manifest or {}))
        git_sources = [
            (path.as_posix(), source)
            for path, source in manifest.iter_entries()
            if isinstance(source, GitRepo)
        ]
        if self.runtime.policy.raw.get("importProject", True) and any(
            PurePosixPath(target).is_relative_to("repo") for target, _ in git_sources
        ):
            raise ValueError("Git manifest sources under repo conflict with importProject")
        declared = self.runtime.policy.enhancement.capabilities
        for declaration in declared:
            if declaration.require_read_only:
                raise ValueError(
                    "capability requireReadOnly has no verified backend adapter; default read-only is cooperative"
                )
            self._check_platform(declaration)
            definition = None
            if declaration.skill_source is not None:
                entry = self.runtime.skills.local.get(declaration.skill_source)
                if entry is None:
                    raise ValueError(f"unknown capability skillSource: {declaration.skill_source}")
                definition = entry.definition
                source = LocalDir(src=entry.package)
            else:
                source = self._manifest_source(manifest, declaration.manifest_target)
            package = self._declare(declaration, source, definition)
            if declaration.skill_source is not None:
                self._attach_skill(self.runtime.skills.local[declaration.skill_source], package)
        for target, source in git_sources:
            matches = [
                package
                for package in self.packages.values()
                if isinstance(package.source, GitRepo)
                and package.declaration.manifest_target is not None
                and PurePosixPath(package.declaration.manifest_target).is_relative_to(target)
            ]
            source_package = self._declare(
                CapabilityPackageConfig(id="git:" + target, manifest_target=target),
                source,
                None,
            )
            source_package.workspace_target = target
            source_package.catalog_enabled = not matches
            source_package.skill_collection = target == self.runtime.skills.git_path
            self._git_sources[target] = source_package
            for package in matches:
                package.skill_collection = target == self.runtime.skills.git_path
                self._git_bindings[package.declaration.id] = (
                    target,
                    PurePosixPath(package.declaration.manifest_target).relative_to(target),
                )
        # The inherited metadata catalog is a restricted set of source bindings.
        # Merely resolving one later cannot add setup or a new MCP declaration.
        for entry in self.runtime.skills.local.values():
            if entry.capability_id is not None:
                continue
            declaration = CapabilityPackageConfig(
                id="skill:" + entry.skill.name, skill_source=entry.skill.name
            )
            package = self._declare(declaration, LocalDir(src=entry.package), entry.definition)
            self._attach_skill(entry, package)
        if set(eager_ids) - self.packages.keys():
            raise ValueError("workspace MCP references an undeclared capability package")
        if restoring:
            self._load_saved(
                required={item.id for item in declared}
                | set(eager_ids)
                | {
                    item.declaration.id
                    for item in self.packages.values()
                    if isinstance(item.source, GitRepo)
                }
            )
        else:
            for declaration in declared:
                package = self.packages[declaration.id]
                if not isinstance(package.source, GitRepo):
                    await self._freeze(package)
            for package_id in eager_ids:
                if not isinstance(self.packages[package_id].source, GitRepo):
                    await self._freeze(self.packages[package_id])

        def passive(entries):
            return {
                key: value.model_copy(update={"children": passive(value.children)})
                if isinstance(value, Dir)
                else value
                for key, value in entries.items()
                if not isinstance(value, GitRepo)
            }

        return {**dict(raw_manifest or {}), "entries": passive(manifest.entries)}

    def _declare(self, declaration, source, definition):
        if declaration.id in self.packages:
            raise ValueError("duplicate capability package id")
        package = self.make_package(declaration, source, definition)
        self.packages[declaration.id] = package
        return package

    @staticmethod
    def make_package(declaration, source, definition):
        root = ".koder/capabilities/" + hashlib.sha256(declaration.id.encode()).hexdigest()[:24]
        source_data = source.model_dump(mode="python")
        package = _Package(
            declaration,
            root,
            source,
            definition,
            _digest(
                {
                    "declaration": asdict(declaration),
                    "source": source_data,
                    "definition": str(definition) if definition else None,
                }
            ),
        )
        return package

    @staticmethod
    def _attach_skill(entry, package):
        entry.capability_id = package.declaration.id
        entry.path = package.root

    def _check_platform(self, declaration):
        platform = (
            "darwin"
            if self.runtime.state.backend == "unix-local" and self.runtime.state.platform == "macos"
            else "linux"
        )
        if declaration.platform and platform not in declaration.platform:
            raise ValueError(
                f"capability {declaration.id} is incompatible with the selected {platform} platform"
            )

    def _manifest_source(self, manifest, target):
        path = workspace_relative_path(target)
        if path.parts[0] == "repo" and self.runtime.policy.raw.get("importProject", True):
            entry, consumed = LocalDir(src=self.runtime.origin), 1
        else:
            matches = [
                (key, entry)
                for key, entry in manifest.entries.items()
                if path.is_relative_to(PurePosixPath(str(key)))
            ]
            if not matches:
                raise ValueError(f"capability manifestTarget does not exist: {target}")
            key, entry = max(matches, key=lambda item: len(PurePosixPath(str(item[0])).parts))
            consumed = len(PurePosixPath(str(key)).parts)
        for part in path.parts[consumed:]:
            if isinstance(entry, LocalDir) and entry.src is not None:
                entry = LocalDir(src=entry.src / part)
            elif isinstance(entry, Dir) and part in entry.children:
                entry = entry.children[part]
            elif isinstance(entry, GitRepo):
                entry = entry.model_copy(
                    update={"subpath": str(PurePosixPath(entry.subpath or "") / part)}
                )
            else:
                raise ValueError(
                    "capability manifestTarget must identify a declared static directory"
                )
        if not isinstance(entry, (Dir, LocalDir, GitRepo)):
            raise ValueError(
                "capability requires static directory bytes; prepare active/Git sources through SETUP first"
            )
        return entry

    async def prepare_sources(self, session):
        from .git_materialization import materialize_git

        for target, package in self._git_sources.items():
            if package.record is not None:
                continue
            budget = self.budget
            deadline = budget.deadline
            async with budget.reserve(deadline):
                maximum = min(
                    MAX_PACKAGE_BYTES,
                    budget.limits.max_bytes - budget.bytes,
                    budget.limits.staging_bytes - budget.staging_bytes,
                )
                count = budget.remaining_entries(MAX_PACKAGE_FILES)
                if maximum <= 0 or count <= 0:
                    raise ValueError("Git package exceeds the remaining workspace input budget")
                source, commit = await materialize_git(
                    self.runtime,
                    session,
                    package.source,
                    max_entries=count,
                    max_bytes=maximum,
                    max_file_bytes=min(MAX_PACKAGE_FILE_BYTES, budget.limits.max_file_bytes),
                )
                await self._freeze_content(
                    package, source=source, git_commit=commit, deadline=deadline
                )
            for package_id, (source_target, subpath) in self._git_bindings.items():
                if source_target == target:
                    self._derive_git_package(self.packages[package_id], package, subpath)

    async def freeze_git_candidate(self, canonical_id, session, *, deadline, recheck):
        """Freeze one detached canonical input under the caller's budget reservation."""
        from .git_materialization import materialize_git

        package = next(
            (item for item in self._git_sources.values() if item.declaration.id == canonical_id),
            None,
        )
        if package is None:
            raise ValueError("Git candidate requires a declared canonical source package")
        candidate = replace(
            package,
            staging=None,
            directory=None,
            record=None,
            published=False,
            target_published=False,
            publication_unknown=False,
            catalog_enabled=False,
        )
        budget = self.budget
        maximum = min(
            MAX_PACKAGE_BYTES,
            budget.limits.max_bytes - budget.bytes,
            budget.limits.staging_bytes - budget.staging_bytes,
        )
        count = budget.remaining_entries(MAX_PACKAGE_FILES)
        if maximum <= 0 or count <= 0:
            raise ValueError("Git package exceeds the remaining workspace input budget")
        try:
            async with asyncio.timeout_at(deadline):
                recheck()
                source, commit = await materialize_git(
                    self.runtime,
                    session,
                    package.source,
                    max_entries=count,
                    max_bytes=maximum,
                    max_file_bytes=min(MAX_PACKAGE_FILE_BYTES, budget.limits.max_file_bytes),
                )
                recheck()
                await self._freeze_content(
                    candidate, source=source, git_commit=commit, deadline=deadline
                )
                recheck()
            return {
                "record": candidate.record,
                "staging": candidate.staging.relative_to(self.runtime.data_root).as_posix(),
            }
        except BaseException:
            if candidate.staging is not None:
                shutil.rmtree(candidate.staging)
            raise

    def _derive_git_package(self, package, frozen, subpath):
        """Select a package view from the one frozen source without rereading it."""
        source = frozen.directory
        for part in subpath.parts:
            if not isinstance(source, Dir) or part not in source.children:
                raise ValueError("Git capability manifestTarget does not identify a directory")
            source = source.children[part]
        if not isinstance(source, Dir):
            raise ValueError("Git capability manifestTarget does not identify a directory")
        selected = package.declaration.resources
        files, directories = {}, {}

        def select(directory, relative):
            children = {}
            source_path = (subpath / relative).as_posix()
            directories[relative.as_posix()] = deepcopy(frozen.record["directories"][source_path])
            for name, entry in directory.children.items():
                path = relative / name
                if selected is not None and not any(
                    path == PurePosixPath(item)
                    or path.is_relative_to(item)
                    or isinstance(entry, Dir)
                    and PurePosixPath(item).is_relative_to(path)
                    for item in selected
                ):
                    continue
                if isinstance(entry, Dir):
                    children[name] = select(entry, path)
                else:
                    children[name] = entry
                    files[path.as_posix()] = deepcopy(
                        frozen.record["files"][(subpath / path).as_posix()]
                    )
            return directory.model_copy(update={"children": children})

        package.directory = select(source, PurePosixPath())
        if selected is not None and any(
            not any(
                path == item or PurePosixPath(path).is_relative_to(item)
                for path in (*files, *directories)
            )
            for item in selected
        ):
            raise ValueError("capability resource selection contains a missing or excluded path")
        package.staging = frozen.staging / subpath
        package.record = {
            **deepcopy(frozen.record),
            "binding_digest": package.binding_digest,
            "root": package.root,
            "files": files,
            "directories": directories,
            "revision": _source_revision(files, directories, frozen.record["git_commit"]),
            "source_scope": "declared-resources" if selected is not None else "package-root",
        }
        self._register_definition(package)

    async def _freeze(self, package, *, deadline=None):
        if package.record is not None:
            return
        if isinstance(package.source, GitRepo):
            raise ValueError(
                "Git capability sources must be frozen during initial SETUP; start a new generation"
            )
        deadline = self.budget.deadline if deadline is None else deadline
        async with self.budget.reserve(deadline):
            await self._freeze_content(package, deadline=deadline)

    async def _freeze_content(self, package, *, deadline, source=None, git_commit=None):
        staging_parent = self.runtime.data_root / "capability-inputs"
        staging_parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        staging = Path(tempfile.mkdtemp(prefix="package-", dir=staging_parent))
        files, directories = {}, {}
        source_bindings = {}
        capture_bindings = source is None
        limits = package_input_limits(package, self.budget)
        remaining = limits.max_bytes
        visited = 0
        budget = self.budget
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

        def included(relative, *, directory=False):
            text = relative.as_posix()
            if any(
                fnmatch.fnmatchcase(part, pattern)
                for part in relative.parts
                for pattern in DEFAULT_EXCLUDES
            ):
                return False
            if selected is None or text == ".":
                return True
            return any(
                relative == PurePosixPath(item)
                or relative.is_relative_to(item)
                or directory
                and PurePosixPath(item).is_relative_to(relative)
                for item in selected
            )

        def materialized_mode(mode, *, directory=False):
            if self.runtime.run_as is not None:
                mode = (mode & 0o707) | ((mode & 0o700) >> 3)
            return (mode & 0o555) | (0o700 if directory else 0)

        def count_entries(count):
            nonlocal visited
            if visited + count > limits.max_entries:
                raise ValueError("capability package exceeds its entry limit")
            budget.count_entries(count)
            visited += count

        async def compile_entry(entry, relative, *, boundary=None, ancestors=frozenset()):
            nonlocal remaining
            if capture_bindings and isinstance(entry, (LocalDir, LocalFile)):
                raw = (self.runtime.origin / entry.src).absolute()
                if boundary is None or raw.is_symlink():
                    binding = {
                        "location": str(raw.parent.resolve(strict=True) / raw.name),
                        "target": str(raw.resolve(strict=True)),
                    }
                    if source_bindings.setdefault(str(raw), binding) != binding:
                        raise ValueError("capability source binding changed while freezing")
            if isinstance(entry, LocalDir) and entry.src is not None:
                path = (self.runtime.origin / entry.src).resolve(strict=True)
                if boundary is not None and not path.is_relative_to(boundary):
                    raise PermissionError("capability symlink escapes its declared source root")
                if path in ancestors:
                    raise ValueError("capability source contains a directory cycle")
                await self.runtime._read_source(path)
                mode = stat.S_IMODE(path.stat().st_mode)
                children = {}
                paths = await run_sync_owned(
                    _input_children,
                    path,
                    budget.remaining_entries(limits.max_entries - visited),
                    deadline,
                )
                count_entries(len(paths))
                for child in paths:
                    child_relative = relative / child.name
                    if not included(child_relative, directory=child.is_dir()):
                        continue
                    source = LocalDir(src=child) if child.is_dir() else LocalFile(src=child)
                    children[child.name] = await compile_entry(
                        source,
                        child_relative,
                        boundary=boundary or path,
                        ancestors=ancestors | {path},
                    )
                entry = Dir(children=children)
            elif isinstance(entry, Dir):
                mode = entry.permissions.to_mode() & 0o777
                children = {}
                count_entries(len(entry.children))
                for name, child in entry.children.items():
                    relative_name = workspace_relative_path(str(name))
                    child_relative = relative / relative_name
                    if included(child_relative, directory=isinstance(child, (Dir, LocalDir))):
                        children[str(name)] = await compile_entry(
                            child, child_relative, boundary=boundary, ancestors=ancestors
                        )
                entry = Dir(children=children)
            else:
                destination = staging / relative
                for parent in relative.parents:
                    if parent == PurePosixPath():
                        continue
                    directories.setdefault(
                        parent.as_posix(), {"source_mode": 0o755, "materialized_mode": 0o755}
                    )
                if len(files) + len(directories) >= limits.max_entries:
                    raise ValueError("capability package exceeds its entry limit")
                destination.parent.mkdir(parents=True, exist_ok=True)
                if isinstance(entry, LocalFile):
                    source = (self.runtime.origin / entry.src).resolve(strict=True)
                    if boundary is not None and not source.is_relative_to(boundary):
                        raise PermissionError("capability symlink escapes its declared source root")
                    await self.runtime._read_source(source)
                    digest, mode = await run_sync_owned(
                        _copy_input,
                        source,
                        destination,
                        budget.maximum_file_bytes(min(remaining, limits.max_file_bytes)),
                        deadline,
                    )
                    size = destination.stat().st_size
                elif isinstance(entry, File):
                    size = len(entry.content)
                    if size > budget.maximum_file_bytes(min(remaining, limits.max_file_bytes)):
                        raise ValueError("capability package exceeds its byte limit")
                    destination.write_bytes(entry.content)
                    digest, mode = (
                        hashlib.sha256(entry.content).hexdigest(),
                        entry.permissions.to_mode() & 0o777,
                    )
                else:
                    raise ValueError("capability source contains an active or unsupported entry")
                remaining -= size
                budget.count_file(size)
                files[relative.as_posix()] = {
                    "sha256": digest,
                    "size": size,
                    "source_mode": mode,
                    "materialized_mode": materialized_mode(mode),
                }
                return LocalFile(
                    src=destination,
                    permissions=Permissions.from_mode(materialized_mode(mode)),
                    group=self.runtime.run_as,
                )
            directories[relative.as_posix()] = {
                "source_mode": mode,
                "materialized_mode": materialized_mode(mode, directory=True),
            }
            entry.permissions = Permissions.from_mode(materialized_mode(mode, directory=True))
            entry.group = self.runtime.run_as
            return entry

        try:
            count_entries(1)
            directory = await compile_entry(source or package.source, PurePosixPath())
            if flat:
                original = directory.children.get(package.definition.name)
                if original is None:
                    raise ValueError("capability resources excluded the selected skill definition")
                directory.children["SKILL.md"] = original
                if (
                    remaining < files[package.definition.name]["size"]
                    or len(files) + len(directories) >= limits.max_entries
                ):
                    raise ValueError("capability package exceeds its byte or entry limit")
                count_entries(1)
                budget.count_file(files[package.definition.name]["size"], staged=False)
                files["SKILL.md"] = dict(files[package.definition.name])
            if selected is not None and any(
                not any(
                    path == item or PurePosixPath(path).is_relative_to(item)
                    for path in (*files, *directories)
                )
                for item in selected
            ):
                raise ValueError(
                    "capability resource selection contains a missing or excluded path"
                )
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("sandbox input preparation timed out")
            package.directory, package.staging = directory, staging
            package.record = {
                "binding_digest": package.binding_digest,
                "root": package.root,
                "revision": _source_revision(files, directories, git_commit),
                "files": files,
                "directories": directories,
                "generation": self.generation,
                "source_bindings": source_bindings,
                "read_only": "cooperative",
                "source_scope": "definition-only"
                if flat and package.declaration.resources is None
                else "declared-resources"
                if selected is not None
                else "package-root",
            }
            if git_commit is not None:
                package.record["git_commit"] = git_commit
            self._register_definition(package)
        except BaseException:
            package.directory = package.staging = package.record = None
            shutil.rmtree(staging)
            raise

    def _register_definition(self, package):
        if package.declaration.skill_source is not None or package.directory is None:
            return
        for relative in self._definition_paths(package):
            definition = package.staging / relative
            skill = SkillLoader(package.staging).load_skill(definition, source="sandbox")
            if skill is not None:
                self.runtime.skills.register_package_skill(
                    skill,
                    package.declaration.id,
                    str(PurePosixPath(package.root) / PurePosixPath(relative).parent),
                )

    @staticmethod
    def _definition_paths(package):
        if not package.catalog_enabled:
            return []
        return [
            path
            for path in package.record.get("workspace_files", package.record["files"])
            if path == "SKILL.md"
            or package.skill_collection
            and len(PurePosixPath(path).parts) == 2
            and PurePosixPath(path).name == "SKILL.md"
        ]

    def _load_saved(self, *, required):
        if self._saved is None:
            if self.runtime.recovery_record is not None:
                raise ValueError("sandbox capability recovery manifest is missing")
            return
        if (
            not isinstance(self._saved, dict)
            or self._saved.get("version") != 1
            or self._saved.get("owner") != self.owner
            or not isinstance(self._saved.get("packages"), dict)
        ):
            raise ValueError("capability recovery belongs to another owner or has invalid format")
        previous_generation = (
            ((self.runtime.recovery_record or {}).get("control") or {})
            .get("identity", {})
            .get("generation")
        )
        if required - self._saved["packages"].keys():
            raise ValueError("required capability recovery manifest is incomplete")
        retired = self._saved.get("retired_packages", {})
        if not isinstance(retired, dict) or set(retired) & self._saved["packages"].keys():
            raise ValueError("invalid retained capability records")
        for package_id, record in retired.items():
            root = ".koder/capabilities/" + hashlib.sha256(package_id.encode()).hexdigest()[:24]
            if (
                not isinstance(record, dict)
                or record.get("root") != root
                or not record.get("retired_by")
            ):
                raise ValueError("invalid retained capability root")
        self.retired_packages = deepcopy(retired)
        for package_id, record in self._saved["packages"].items():
            package = self.packages.get(package_id)
            if isinstance(record, dict) and record.get("pending_declaration"):
                raise ValueError(
                    "capability declaration update is pending; do not replay its materialization or setup"
                )
            if isinstance(record, dict) and record.get("pending_source_update") is not None:
                raise ValueError(
                    "capability source update is pending; inspect its retained candidates and preimages, never replay unknown setup"
                )
            if (
                package is None
                or not isinstance(record, dict)
                or record.get("binding_digest") != package.binding_digest
                or record.get("root") != package.root
            ):
                raise ValueError("capability source binding changed; start a new generation")
            if (
                record.get("generation") != previous_generation
                or not isinstance(record.get("files"), dict)
                or not isinstance(record.get("directories"), dict)
            ):
                raise ValueError("capability recovery has an invalid generation or file manifest")
            if len(record["files"]) + len(
                record["directories"]
            ) > MAX_PACKAGE_FILES + 1 or record.get("revision") != _source_revision(
                record["files"], record["directories"], record.get("git_commit")
            ):
                raise ValueError("capability recovery manifest is invalid")
            if isinstance(package.source, GitRepo):
                import re

                if not re.fullmatch(r"[0-9a-f]{40}", record.get("git_commit", "")):
                    raise ValueError("Git capability recovery commit is missing or invalid")
            prepared_files = record.get("prepared_files", {})
            prepared_dirs = record.get("prepared_directories", {})
            pending = record.get("pending_preparation")
            if pending is not None:
                from .package_preparation import validate_pending_preparation

                validate_pending_preparation(pending)
            if not isinstance(prepared_files, dict) or not isinstance(prepared_dirs, dict):
                raise ValueError("invalid capability preparation manifest")
            if (
                (
                    package.declaration.setup
                    or "prepared_files" in record
                    or "prepared_directories" in record
                )
                and "preparation_revision" not in record
                and pending is None
            ):
                raise ValueError("capability preparation revision is missing")
            if set(prepared_files) & set(record["files"]) or set(prepared_dirs) & set(
                record["directories"]
            ):
                raise ValueError("prepared outputs cannot replace frozen source entries")
            if (
                len(record["files"])
                + len(record["directories"])
                + len(prepared_files)
                + len(prepared_dirs)
                > MAX_PACKAGE_FILES + 1
            ):
                raise ValueError("capability preparation exceeds its entry limit")
            if "preparation_context" in record:
                from .package_preparation import validate_preparation_context

                validate_preparation_context(record, package.declaration, self.runtime)
            elif "preparation_revision" in record and record["preparation_revision"] != _digest(
                {
                    "source_revision": record["revision"],
                    "files": prepared_files,
                    "directories": prepared_dirs,
                }
            ):
                raise ValueError("capability preparation revision is invalid")
            for relative in (*prepared_files, *prepared_dirs):
                workspace_relative_path(relative)
            for relative in (*record["files"], *record["directories"]):
                if relative != ".":
                    workspace_relative_path(relative)
            if "workspace_revision" in record:
                files, directories = (
                    record.get("workspace_files"),
                    record.get("workspace_directories"),
                )
                if (
                    not isinstance(files, dict)
                    or not isinstance(directories, dict)
                    or len(files) + len(directories) > MAX_PACKAGE_FILES + 1
                    or record["workspace_revision"]
                    != _digest(
                        {
                            "source_revision": record["revision"],
                            "files": files,
                            "directories": directories,
                        }
                    )
                ):
                    raise ValueError("invalid capability workspace refresh manifest")
                for relative in (*files, *directories):
                    if relative != ".":
                        workspace_relative_path(relative)
            elif "workspace_files" in record or "workspace_directories" in record:
                raise ValueError("capability workspace refresh revision is missing")
            sources = record.get("source_bindings")
            if sources is not None:
                if not isinstance(sources, dict) or len(sources) > MAX_PACKAGE_FILES + 1:
                    raise ValueError("invalid capability source bindings")
                for raw, binding in sources.items():
                    if (
                        not isinstance(raw, str)
                        or not Path(raw).is_absolute()
                        or not isinstance(binding, dict)
                        or set(binding) != {"location", "target"}
                        or any(
                            not isinstance(value, str) or not Path(value).is_absolute()
                            for value in binding.values()
                        )
                    ):
                        raise ValueError("invalid capability source binding")
            intents = record.get("refresh_intents", {})
            if not isinstance(intents, dict) or len(intents) > MAX_PACKAGE_FILES + 1:
                raise ValueError("invalid capability refresh intents")
            if intents and "workspace_revision" not in record:
                raise ValueError("capability refresh intent has no workspace preimage")
            for relative, intent in intents.items():
                if relative != ".":
                    workspace_relative_path(relative)
                if not isinstance(intent, dict) or set(intent) != {"before", "after"}:
                    raise ValueError("invalid capability refresh intent")
                from .capability_refresh import validate_intent

                validate_intent(intent)
            package.record = deepcopy(record)
            package.catalog_enabled = package.catalog_enabled and record.get(
                "catalog_enabled", True
            )

    async def bind(self, session):
        self.session = session
        for package in self.packages.values():
            if package.record is not None:
                if self.unavailable(package):
                    await self._verify(package)
                    package.published = True
                    package.record["generation"] = self.generation
                    await self.runtime._save_content_record()
                    continue
                await self.path_for(package.declaration.id)
                if (
                    package.workspace_target is not None
                    and not self._restoring
                    and not package.target_published
                ):
                    await self._publish_workspace_target(package)
                    package.target_published = True

    @staticmethod
    def unavailable(package):
        return (
            package.record is not None
            and "workspace_revision" in package.record
            and "." not in package.record["workspace_directories"]
        )

    async def path_for(self, package_id):
        package = self.packages.get(package_id)
        if package is None:
            raise ValueError("capability package was not included in the trusted execution plan")
        if self.session is None:
            raise ValueError("capability workspace is not bound")
        if package.publication_unknown:
            raise ValueError(_UNKNOWN_PUBLICATION)
        if self.unavailable(package):
            raise ValueError(
                "capability workspace root is missing or not a directory; refresh it first"
            )
        from .control import Phase

        control = self.runtime.control
        maintenance = getattr(control, "_maintenance_active", False)
        initial = not maintenance and getattr(control, "phase", None) in {
            Phase.STARTING,
            Phase.SETUP,
            Phase.SEALING,
        }
        deadline = self.budget.operation_deadline(initial=initial)
        if maintenance and (remaining := control.remaining_lease_seconds()) is not None:
            lease_deadline = time.monotonic() + remaining
            deadline = lease_deadline if deadline is None else min(deadline, lease_deadline)
        async with asyncio.timeout_at(deadline):
            async with self._locks.setdefault(package_id, asyncio.Lock()):
                if package.record is None:
                    await self._freeze(package, deadline=deadline)
                if package.record.get("pending_preparation"):
                    self._require_preparation_lease(package)
                    await self._verify_preparation_inputs(
                        package, lambda: self._require_preparation_lease(package)
                    )
                if not package.published:
                    if package.directory is not None:
                        await self._publish(package, verify=True)
                    else:
                        await self._verify(package)
                    if package.directory is None and package.declaration.skill_source is None:
                        for relative in self._definition_paths(package):
                            path = str(PurePosixPath(package.root) / PurePosixPath(relative).parent)
                            if (
                                package.record.get("workspace_revision")
                                and path not in self.runtime.skills.saved_policies
                            ):
                                continue
                            skill = await self.runtime.skills._read_definition(
                                path, session=self.session
                            )
                            if skill is not None:
                                self.runtime.skills.register_package_skill(skill, package_id, path)
                    package.published = True
                    package.record["generation"] = self.generation
                    await self.runtime._save_content_record()
                return str(PurePosixPath(self.session.state.manifest.root) / package.root)

    async def _publish_workspace_target(self, package):
        def writable_copy(entry, relative=PurePosixPath()):
            metadata = package.record["directories" if isinstance(entry, Dir) else "files"][
                relative.as_posix()
            ]
            mode = metadata["source_mode"]
            if self.runtime.run_as is not None:
                mode = (mode & 0o707) | ((mode & 0o700) >> 3)
            values = {"permissions": Permissions.from_mode(mode)}
            if isinstance(entry, Dir):
                values["children"] = {
                    name: writable_copy(child, relative / name)
                    for name, child in entry.children.items()
                }
            return entry.model_copy(update=values)

        await self._publish(
            package, target=package.workspace_target, directory=writable_copy(package.directory)
        )

    async def _publish(self, package, *, target=None, directory=None, verify=False):
        root = Path(self.session.state.manifest.root)
        destination = root / (target or package.root)
        temporary = destination.with_name(".loading-" + uuid.uuid4().hex)
        self.session.register_persist_workspace_skip_path(temporary.relative_to(root))
        grant = SandboxPathGrant(path=str(package.staging), read_only=True)
        existed = grant in self.session.state.manifest.extra_path_grants
        if not existed:
            self.session.state.manifest.extra_path_grants = (
                *self.session.state.manifest.extra_path_grants,
                grant,
            )
        published = False
        try:
            await (directory or package.directory).apply(
                self.session, temporary, base_dir=package.staging
            )

            async def rename():
                from .backend_control import PackagePublicationBackend

                async with asyncio.timeout(_RENAME_TIMEOUT_SECONDS):
                    backend = self.runtime.backend_control
                    if isinstance(backend, PackagePublicationBackend):
                        return await backend.publish_directory(self.session, temporary, destination)
                    return await self.session.exec(
                        "sh",
                        "-c",
                        'test ! -e "$2" && mv -- "$1" "$2"',
                        "koder-capability-publish",
                        str(temporary),
                        str(destination),
                        shell=False,
                        timeout=_RENAME_TIMEOUT_SECONDS,
                    )

            task = asyncio.create_task(rename())
            try:
                result = await await_owned_task(task)
            finally:
                try:
                    outcome = task.result()
                except BaseException:
                    package.publication_unknown = True
                else:
                    published = outcome.exit_code == 0
            if result.exit_code:
                raise ValueError("capability package could not be published atomically")
            if verify:
                await self._verify(package)
        except BaseException as error:
            if published:
                await await_owned_task(
                    asyncio.create_task(self.session.rm(destination, recursive=True))
                )
            elif package.publication_unknown and not isinstance(error, asyncio.CancelledError):
                raise ValueError(_UNKNOWN_PUBLICATION) from None
            raise
        finally:
            try:
                await await_owned_task(
                    asyncio.create_task(self.session.rm(temporary, recursive=True))
                )
            finally:
                if not existed:
                    self.session.state.manifest.extra_path_grants = tuple(
                        item
                        for item in self.session.state.manifest.extra_path_grants
                        if item != grant
                    )

    @staticmethod
    def _setup_directories(package):
        source = package.record["directories"]
        current = (
            package.record["workspace_directories"]
            if "workspace_revision" in package.record
            else source
        )
        return {relative: current[relative] for relative in source if relative in current}

    async def enable_setup_writes(self, package_id, recheck):
        """Give the declared setup user temporary directory access for its build."""
        if self.runtime.run_as is None or package_id in self._setup_writable:
            return
        package = self.packages[package_id]
        await self._verify(package)
        recheck()
        self._setup_writable.add(package_id)
        for relative, metadata in self._setup_directories(package).items():
            await Dir(
                group=self.runtime.run_as,
                permissions=Permissions.from_mode(metadata["materialized_mode"] | 0o020),
            ).apply(self.session, Path(package.root) / relative, base_dir=self.runtime.data_root)
            recheck()

    async def seal_preparation(self):
        """Record installation outputs only after the setup process domain stopped."""
        for package in self.packages.values():
            if package.published:
                await self._verify(
                    package,
                    capture_outputs="workspace_revision" not in package.record,
                    setup_writable=package.declaration.id in self._setup_writable,
                )
                if package.declaration.id in self._setup_writable:
                    for relative, metadata in self._setup_directories(package).items():
                        await Dir(
                            group=self.runtime.run_as,
                            permissions=Permissions.from_mode(metadata["materialized_mode"]),
                        ).apply(
                            self.session,
                            Path(package.root) / relative,
                            base_dir=self.runtime.data_root,
                        )
                    await self._verify(package)
                    self._setup_writable.remove(package.declaration.id)
                package.record["generation"] = self.generation
        await self.runtime._save_content_record()

    async def _root_version(self, root):
        from .backend_control import WorkspaceFileOperationsBackend
        from .directory_refresh import directory, missing
        from .input_refresh import _version

        backend = self.runtime.backend_control
        if isinstance(backend, WorkspaceFileOperationsBackend):
            metadata = await backend.workspace_metadata(
                self.session, Path(root), user=self.runtime.run_as
            )
            if metadata is None:
                return missing()
            kind, mode = metadata
        else:
            result = await self.session.exec(
                "ls", "-ldn", "--", Path(root), shell=False, user=self.runtime.run_as
            )
            if not result.ok():
                try:
                    with await self.session.read(Path(root), user=self.runtime.run_as):
                        pass
                except WorkspaceReadNotFoundError:
                    return missing()
                raise ValueError("capability root absence could not be verified")
            mode_text = result.stdout.split(None, 1)[0].decode("ascii")
            kind, mode = mode_text[0], Permissions.from_str(mode_text).to_mode() & 0o777
        if kind == "d":
            return directory(mode)
        if kind == "-":
            with await self.session.read(Path(root), user=self.runtime.run_as) as stream:
                data = stream.read(MAX_PACKAGE_FILE_BYTES + 1)
            if len(data) > MAX_PACKAGE_FILE_BYTES:
                raise ValueError("capability root file exceeds its byte limit")
            return _version(data, mode)
        raise ValueError("capability root is a link or unsupported file type")

    async def _verify(self, package, *, capture_outputs=False, setup_writable=False):
        if package.record.get("pending_preparation"):
            if capture_outputs:
                raise ValueError("pending capability requires its explicit preparation seal")
            self._require_preparation_lease(package)
            await self._verify_preparation_inputs(
                package, lambda: self._require_preparation_lease(package)
            )
            return
        if "preparation_context" in package.record:
            from .package_preparation import current_preparation_environment

            current = await current_preparation_environment(self.runtime)
            if current != package.record["preparation_context"]["environment"]:
                raise ValueError("capability preparation execution environment changed")
        source_files, source_dirs = package.record["files"], package.record["directories"]
        expected_files = {**source_files, **package.record.get("prepared_files", {})}
        expected_dirs = {**source_dirs, **package.record.get("prepared_directories", {})}
        intents = package.record.get("refresh_intents", {})
        if "workspace_revision" in package.record:
            if capture_outputs:
                raise ValueError("refreshed capabilities require explicit NEXT-03 preparation")
            expected_files = deepcopy(package.record["workspace_files"])
            expected_dirs = deepcopy(package.record["workspace_directories"])
        if setup_writable:
            expected_dirs = {
                relative: {
                    **metadata,
                    "materialized_mode": metadata["materialized_mode"] | 0o020,
                }
                if relative in source_dirs
                else metadata
                for relative, metadata in expected_dirs.items()
            }
        seen_files, seen_dirs, total = set(), {"."}, 0
        root = PurePosixPath(self.session.state.manifest.root) / package.root

        if "." not in expected_dirs or "." in intents:
            from .capability_refresh import _metadata
            from .directory_refresh import kind
            from .input_refresh import _same

            current = await self._root_version(root)
            if "." in intents:
                if not any(
                    _same(current, version)
                    and current["mode"] == version["mode"]
                    and current["size"] == version["size"]
                    for version in intents["."].values()
                ):
                    raise ValueError("capability root differs from both recorded intent versions")
                expected_files.pop(".", None)
                expected_dirs.pop(".", None)
                if kind(current) != "missing":
                    (expected_dirs if kind(current) == "directory" else expected_files)["."] = (
                        _metadata(current)
                    )
            if kind(current) == "missing":
                if not expected_files and not expected_dirs:
                    return
                raise ValueError("capability root unexpectedly missing")
            if kind(current) == "file":
                if expected_files == {".": _metadata(current)} and not expected_dirs:
                    return
                raise ValueError("capability root file changed")
            if "." not in expected_dirs:
                raise ValueError("capability root type changed")

        async def walk(directory):
            nonlocal total
            for item in await self.session.ls(str(directory), user=self.runtime.run_as):
                path = PurePosixPath(item.path)
                if path.name in {".", ".."}:
                    continue
                if not path.is_absolute():
                    path = directory / path
                if not path.is_relative_to(root):
                    raise ValueError("capability listing escaped its workspace root")
                relative = path.relative_to(root).as_posix()
                if path.name == "__pycache__":
                    self.session.register_persist_workspace_skip_path(
                        path.relative_to(PurePosixPath(self.session.state.manifest.root))
                    )
                    continue
                if relative in intents:
                    from .capability_refresh import matching_intent_metadata

                    metadata = await matching_intent_metadata(
                        self.session, item, path, intents[relative], user=self.runtime.run_as
                    )
                    if item.kind == EntryKind.DIRECTORY:
                        expected_dirs[relative] = metadata
                    else:
                        expected_files[relative] = metadata
                if item.kind == EntryKind.DIRECTORY:
                    if capture_outputs and relative not in expected_dirs:
                        expected_dirs[relative] = {
                            "materialized_mode": item.permissions.to_mode() & 0o777
                        }
                    if relative not in expected_dirs or relative in seen_dirs:
                        raise ValueError("capability directory manifest changed")
                    seen_dirs.add(relative)
                    if (
                        item.permissions.to_mode() & 0o777
                        != expected_dirs[relative]["materialized_mode"]
                    ):
                        raise ValueError(
                            f"capability directory mode changed at {relative!r}: "
                            f"expected {expected_dirs[relative]['materialized_mode']:04o}, "
                            f"found {item.permissions.to_mode() & 0o777:04o}"
                        )
                    await walk(path)
                elif item.kind == EntryKind.FILE:
                    expected = expected_files.get(relative)
                    if (
                        (expected is None and not capture_outputs)
                        or relative in seen_files
                        or (expected is not None and item.size != expected["size"])
                    ):
                        raise ValueError("capability file manifest changed")
                    total += item.size
                    if total > MAX_PACKAGE_BYTES or item.size > MAX_PACKAGE_FILE_BYTES:
                        raise ValueError("capability recovery exceeds its byte limit")
                    with await self.session.read(Path(path), user=self.runtime.run_as) as stream:
                        data = stream.read(item.size + 1)
                    if expected is None:
                        expected = {
                            "size": item.size,
                            "sha256": hashlib.sha256(data).hexdigest(),
                            "materialized_mode": item.permissions.to_mode() & 0o777,
                        }
                        expected_files[relative] = expected
                    if (
                        len(data) != item.size
                        or hashlib.sha256(data).hexdigest() != expected["sha256"]
                        or item.permissions.to_mode() & 0o777 != expected["materialized_mode"]
                    ):
                        raise ValueError("capability content or executable mode changed")
                    seen_files.add(relative)
                else:
                    raise ValueError("capability contains an unsupported link or file type")
                if len(seen_files) + len(seen_dirs) > MAX_PACKAGE_FILES + 1:
                    raise ValueError("prepared capability exceeds its entry limit")

        await walk(root)
        for relative, intent in intents.items():
            if (
                relative not in seen_files
                and relative not in seen_dirs
                and any(
                    value.get("sha256") is None and value.get("kind", "missing") == "missing"
                    for value in intent.values()
                )
            ):
                expected_files.pop(relative, None)
                expected_dirs.pop(relative, None)
        if seen_files != set(expected_files) or seen_dirs != set(expected_dirs):
            raise ValueError("capability package is incomplete")
        for relative in seen_dirs:
            self.session.register_persist_workspace_skip_path(
                Path(package.root) / relative / "__pycache__"
            )
        if capture_outputs:
            prepared_files = {
                key: value for key, value in expected_files.items() if key not in source_files
            }
            prepared_dirs = {
                key: value for key, value in expected_dirs.items() if key not in source_dirs
            }
            package.record["prepared_files"] = prepared_files
            package.record["prepared_directories"] = prepared_dirs
            package.record["preparation_revision"] = _digest(
                {
                    "source_revision": package.record["revision"],
                    "files": prepared_files,
                    "directories": prepared_dirs,
                }
            )

    def acquire_preparation_lease(self, package_id, operation_id):
        control = self.runtime.control
        if (
            package_id in self._preparation_leases
            or not control._maintenance_active
            or control.maintenance.operation_id != operation_id
            or self.packages[package_id].record["pending_preparation"]["id"] != operation_id
        ):
            raise PermissionError("capability preparation lease does not match maintenance")
        lease = (package_id, operation_id, control, control._maintenance_identity, control.identity)
        self._preparation_leases[package_id] = lease
        return lease

    def release_preparation_lease(self, lease):
        if self._preparation_leases.get(lease[0]) is lease:
            del self._preparation_leases[lease[0]]

    @contextmanager
    def preparation_scope(self, operation_id):
        token = self._preparation_scope.set((operation_id, asyncio.current_task()))
        try:
            yield
        finally:
            self._preparation_scope.reset(token)

    def _require_preparation_lease(self, package):
        from .control import Phase

        control = self.runtime.control
        pending = package.record["pending_preparation"]
        lease = self._preparation_leases.get(package.declaration.id)
        if (
            lease is None
            or lease[1] != pending["id"]
            or lease[2] is not control
            or lease[3] is not control._maintenance_identity
            or lease[4] != control.identity
            or not control._maintenance_active
            or control.maintenance.operation_id != pending["id"]
            or control.phase != Phase.SETUP
            or pending["status"] != "setup"
            or self._preparation_scope.get() != (pending["id"], asyncio.current_task())
        ):
            raise PermissionError("pending capability requires its owned SETUP preparation lease")
        control.capture(setup=True)

    async def preparation_tree(
        self, package, recheck, *, capture_bytes=False, include_ignored=False
    ):
        """Read the bounded actual W tree, including the root directory mode."""
        files, directories, bodies = {}, {}, {}
        root = PurePosixPath(self.session.state.manifest.root) / package.root
        total = 0
        limits = package_input_limits(package, self.budget)

        async def visit(item, path):
            nonlocal total
            recheck()
            relative = path.relative_to(root).as_posix()
            if path.name == "__pycache__" and not include_ignored:
                self.session.register_persist_workspace_skip_path(
                    path.relative_to(PurePosixPath(self.session.state.manifest.root))
                )
                return
            metadata = {"materialized_mode": item.permissions.to_mode() & 0o777}
            if item.kind == EntryKind.DIRECTORY:
                directories[relative] = metadata
            elif item.kind == EntryKind.FILE:
                total += item.size
                if item.size > limits.max_file_bytes or total > limits.max_bytes:
                    raise ValueError("prepared capability exceeds its byte limit")
                with await self.session.read(Path(path), user=self.runtime.run_as) as stream:
                    data = stream.read(item.size + 1)
                recheck()
                if len(data) != item.size:
                    raise ValueError("capability W changed while reading preparation inputs")
                files[relative] = {
                    **metadata,
                    "size": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                }
                if capture_bytes:
                    bodies[relative] = data
            else:
                raise ValueError("capability preparation contains an unsupported link or file")
            if len(files) + len(directories) > limits.max_entries + (not package.manifest_source):
                raise ValueError("prepared capability exceeds its entry limit")
            if item.kind == EntryKind.DIRECTORY:
                children = await self.session.ls(str(path), user=self.runtime.run_as)
                recheck()
                for child in children:
                    child_path = PurePosixPath(child.path)
                    if child_path.name in {".", ".."}:
                        continue
                    if not child_path.is_absolute():
                        child_path = path / child_path
                    if child_path.parent != path or not child_path.is_relative_to(root):
                        raise ValueError("capability listing escaped its workspace root")
                    await visit(child, child_path)

        recheck()
        roots = await self.session.ls(str(root.parent), user=self.runtime.run_as)
        recheck()
        entry = next((item for item in roots if PurePosixPath(item.path).name == root.name), None)
        if entry is None or entry.kind != EntryKind.DIRECTORY:
            raise ValueError("capability preparation root is missing or not a directory")
        await visit(entry, root)
        return files, directories, bodies

    async def _verify_preparation_inputs(self, package, recheck):
        pending = package.record["pending_preparation"]
        files, directories, _ = await self.preparation_tree(package, recheck)
        for path, expected in pending["input_files"].items():
            if files.get(path) != expected:
                raise ValueError(f"protected capability preparation input changed: {path}")
        for path, expected in pending["input_directories"].items():
            mode = expected["materialized_mode"]
            if (
                package.declaration.id in self._setup_writable
                and path in package.record["directories"]
            ):
                mode |= 0o020
            if directories.get(path) != {"materialized_mode": mode}:
                raise ValueError(
                    f"protected capability preparation input directory changed: {path}"
                )
        # A W-side source deletion is also an input decision. Setup cannot fill
        # that hole and relabel the frozen source as a generated output.
        for name, current, inputs in (
            ("files", files, pending["input_files"]),
            ("directories", directories, pending["input_directories"]),
        ):
            if (set(package.record[name]) - set(inputs)) & set(current):
                raise ValueError("preparation recreated a protected missing source input")
        return files, directories

    async def finish_preparation(self, package_id, operation_id, recheck, *, expected_environment):
        from .control import Phase
        from .package_preparation import (
            current_preparation_environment,
            preparation_revision,
            validate_preparation_context,
        )

        package = self.packages[package_id]
        control = self.runtime.control
        pending = package.record["pending_preparation"]
        lease = self._preparation_leases.get(package_id)
        if (
            lease is None
            or lease[1] != operation_id
            or lease[2] is not control
            or lease[3] is not control._maintenance_identity
            or lease[4] != control.identity
            or pending["id"] != operation_id
            or pending["status"] != "setup"
            or control.phase != Phase.SEALING
            or control.maintenance.stage != "sealing"
            or control.maintenance.cleanup_outcome != "confirmed"
            or control.maintenance.setup_outcome != "success"
            or control.maintenance.exit_code != 0
        ):
            raise PermissionError("capability preparation seal requires its stopped SETUP domain")
        environment = await current_preparation_environment(self.runtime)
        recheck()
        if environment != expected_environment:
            raise ValueError("capability preparation execution environment changed during setup")
        files, directories = await self._verify_preparation_inputs(package, recheck)
        if package_id in self._setup_writable:
            for relative, metadata in self._setup_directories(package).items():
                await Dir(
                    group=self.runtime.run_as,
                    permissions=Permissions.from_mode(metadata["materialized_mode"]),
                ).apply(
                    self.session, Path(package.root) / relative, base_dir=self.runtime.data_root
                )
                recheck()
            self._setup_writable.remove(package_id)
            files, directories = await self._verify_preparation_inputs(package, recheck)
        record = package.record
        record["prepared_files"] = {
            path: value for path, value in files.items() if path not in pending["input_files"]
        }
        record["prepared_directories"] = {
            path: value
            for path, value in directories.items()
            if path not in pending["input_directories"]
        }
        record["preparation_context"] = {
            "version": 2,
            "id": operation_id,
            "source_revision": record["revision"],
            "input_files": deepcopy(pending["input_files"]),
            "input_directories": deepcopy(pending["input_directories"]),
            "input_revision": pending["input_revision"],
            "recipe_digest": _digest([asdict(step) for step in package.declaration.setup]),
            "environment": environment,
            "environment_digest": _digest(environment),
        }
        record["preparation_revision"] = preparation_revision(record)
        record["workspace_files"], record["workspace_directories"] = files, directories
        record["workspace_revision"] = _digest(
            {"source_revision": record["revision"], "files": files, "directories": directories}
        )
        validate_preparation_context(
            record, package.declaration, self.runtime, manifest_source=package.manifest_source
        )
        pending["status"] = "prepared"

    def saved_state(self):
        return {
            "version": 1,
            "owner": self.owner,
            "packages": {
                package_id: deepcopy(package.record)
                for package_id, package in self.packages.items()
                if package.published or package.record and package.record.get("pending_declaration")
            },
            **(
                {"retired_packages": deepcopy(self.retired_packages)}
                if self.retired_packages
                else {}
            ),
        }

    def cleanup(self):
        for package in self.packages.values():
            if package.staging is not None:
                shutil.rmtree(package.staging, ignore_errors=True)

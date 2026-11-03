"""Authorized host inputs compiled into a portable SDK workspace manifest."""

from __future__ import annotations

import asyncio
import fnmatch
import hashlib
import os
import shutil
import stat
import tempfile
import time
from collections.abc import Awaitable, Callable, Mapping
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import Any

from agents.sandbox import Manifest
from agents.sandbox.entries import BaseEntry, Dir, File, GitRepo, LocalDir, LocalFile
from agents.sandbox.manifest import Environment
from agents.sandbox.types import Permissions, User
from agents.sandbox.workspace_paths import SandboxPathGrant

from koder_agent.utils.async_tasks import run_sync_owned

from .config import InputLimits
from .git_entry import WorkspaceGitRepo
from .provider_options import has_environment_reference, resolve_environment_references

AuthorizePath = Callable[[Path], Awaitable[None]]
DEFAULT_EXCLUDES = (
    ".git",
    ".koder",
    ".agents",
    ".codex",
    ".venv",
    "node_modules",
    "__pycache__",
    ".env",
    ".env.*",
)
MAX_INPUT_FILE_BYTES = 50 * 1024 * 1024


def workspace_relative_path(value: str) -> PurePosixPath:
    """Parse a model/config path without resolving it against the host."""
    path = PurePosixPath(value)
    if not value or not path.parts or path.is_absolute() or ".." in path.parts:
        raise ValueError("sandbox paths must be nonempty and workspace-relative")
    if "\\" in value or "\0" in value or ":" in path.parts[0]:
        raise ValueError("sandbox paths must use relative POSIX path syntax")
    return path


def acknowledge_mount_credentials(manifest: Manifest, configuration) -> Manifest:
    """Bind exact trusted settings to the SDK's runtime-only credential policy."""
    if configuration is None:
        return manifest
    methods = {
        "mountScoped": "with_in_container_mount_credential_exposure_acknowledged",
        "broad": "with_in_container_mount_broad_credential_exposure_acknowledged",
    }
    if not isinstance(configuration, Mapping) or set(configuration) - methods.keys():
        raise ValueError("mountCredentialExposure accepts mountScoped and broad path arrays")
    targets = {path.as_posix() for _mount, path in manifest.mount_targets()}
    for authority, paths in configuration.items():
        if not isinstance(paths, list) or any(not isinstance(path, str) for path in paths):
            raise ValueError(f"mountCredentialExposure.{authority} must be an array of paths")
        for path in paths:
            relative = workspace_relative_path(path)
            if (PurePosixPath(manifest.root) / relative).as_posix() not in targets:
                raise ValueError("mountCredentialExposure paths must identify configured mounts")
        if paths:
            manifest = getattr(manifest, methods[authority])(*paths)
    return manifest


@dataclass(frozen=True)
class ImportedFile:
    source: Path
    sha256: str | None
    mode: int
    materialized_mode: int | None = None

    @property
    def source_mode(self) -> int:
        return self.mode


@dataclass
class InputBudget:
    """One generation's input usage, shared by its manifest and frozen packages."""

    limits: InputLimits | None = None
    bytes: int = 0
    files: int = 0
    entries: int = 0
    staging_bytes: int = 0
    deadline: float | None = None
    known: bool = True
    migrated_from: str | None = None
    migration_source_format: str | None = None
    migration_algorithm_version: int | None = None
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)

    def __post_init__(self):
        if self.limits is not None and self.deadline is None:
            self.deadline = time.monotonic() + self.limits.timeout_seconds

    def remaining_entries(self, maximum: int | None = None) -> int | None:
        if self.limits is None:
            return maximum
        available = self.limits.max_entries - self.entries
        return available if maximum is None else min(maximum, available)

    def maximum_file_bytes(self, maximum: int, *, staged=True) -> int:
        if self.limits is None:
            return maximum
        return min(
            maximum,
            self.limits.max_file_bytes,
            self.limits.max_bytes - self.bytes,
            self.limits.staging_bytes - self.staging_bytes if staged else maximum,
        )

    def count_entries(self, count: int) -> None:
        if self.limits is not None and self.entries + count > self.limits.max_entries:
            raise ValueError("sandbox input exceeds its entry limit")
        self.entries += count

    def count_file(self, size: int, *, staged=True) -> None:
        if self.limits is not None and size > self.maximum_file_bytes(size, staged=staged):
            raise ValueError("sandbox input exceeds its byte or staging limit")
        self.bytes += size
        self.files += 1
        if staged:
            self.staging_bytes += size

    def operation_deadline(self, *, initial=True) -> float | None:
        if initial or self.limits is None:
            return self.deadline
        return time.monotonic() + self.limits.timeout_seconds

    def restore(self, summary, *, require_complete=True) -> None:
        self.known = False
        self.migrated_from = None
        self.migration_source_format = None
        self.migration_algorithm_version = None
        if not isinstance(summary, dict) or any(
            type(summary.get(key)) is not int or summary[key] < 0
            for key in ("bytes", "files", "entries")
        ):
            return
        self.bytes, self.files, self.entries = (
            summary[key] for key in ("bytes", "files", "entries")
        )
        staging_known = type(summary.get("staging_bytes")) is int and summary["staging_bytes"] >= 0
        if staging_known:
            self.staging_bytes = summary["staging_bytes"]
        self.known = not require_complete or (
            summary.get("scope") == "generation-inputs" and staging_known
        )
        provenance = summary.get("migrated_from")
        if provenance is not None:
            if (
                not isinstance(provenance, str)
                or len(provenance) != 64
                or any(char not in "0123456789abcdef" for char in provenance)
            ):
                self.known = False
                return
            self.migrated_from = provenance
        source = summary.get("migration_source_format")
        version = summary.get("migration_algorithm_version")
        if source is not None or version is not None:
            if (
                provenance is None
                or not isinstance(source, str)
                or not source
                or type(version) is not int
                or version < 1
            ):
                self.known = False
                return
            self.migration_source_format = source
            self.migration_algorithm_version = version

    def summary(self) -> dict[str, int | str] | None:
        """Serialize known generation usage without discarding migration provenance."""
        if not self.known:
            return None
        result = {
            "scope": "generation-inputs",
            "bytes": self.bytes,
            "files": self.files,
            "entries": self.entries,
            "staging_bytes": self.staging_bytes,
        }
        if self.migrated_from is not None:
            result["migrated_from"] = self.migrated_from
        if self.migration_source_format is not None:
            result["migration_source_format"] = self.migration_source_format
            result["migration_algorithm_version"] = self.migration_algorithm_version
        return result

    @asynccontextmanager
    async def reserve(self, deadline: float | None):
        # Different lazy packages can be requested concurrently. Hold the shared
        # reservation until the copy either completes or its staging is removed.
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("sandbox input preparation timed out")
        async with asyncio.timeout_at(deadline):
            async with self._lock:
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError("sandbox input preparation timed out")
                if not self.known:
                    raise ValueError("saved input budget is unknown; start a new generation")
                previous = self.bytes, self.files, self.entries, self.staging_bytes
                try:
                    yield
                except BaseException:
                    self.bytes, self.files, self.entries, self.staging_bytes = previous
                    raise


@dataclass
class PreparedManifest:
    origin: Path
    manifest: Manifest
    staging: Path
    imported: dict[str, ImportedFile]
    excluded: tuple[str, ...]
    source_roots: dict[str, Path]
    input_budget: InputBudget = field(default_factory=InputBudget)

    @property
    def input_bytes(self):
        return self.input_budget.bytes

    @property
    def input_files(self):
        return self.input_budget.files

    @property
    def input_entries(self):
        return self.input_budget.entries

    @property
    def input_staging_bytes(self):
        return self.input_budget.staging_bytes

    @property
    def input_deadline(self):
        return self.input_budget.deadline

    @property
    def input_summary_known(self):
        return self.input_budget.known

    def host_path(self, relative: str) -> Path:
        return self.source_path(workspace_relative_path(relative))

    def source_path(self, path: PurePosixPath) -> Path:
        """Map an already normalized workspace-relative path to its host source."""
        imported = self.imported.get(path.as_posix())
        if imported is not None:
            return imported.source
        for prefix, source in sorted(
            self.source_roots.items(),
            key=lambda item: len(PurePosixPath(item[0]).parts),
            reverse=True,
        ):
            if path.is_relative_to(PurePosixPath(prefix)):
                return source.joinpath(*path.relative_to(prefix).parts)
        return self.origin.joinpath(*path.parts)

    def cleanup(self) -> None:
        """Release owned input staging after its workspace is durably closed."""
        with suppress(FileNotFoundError):
            shutil.rmtree(self.staging)


def _copy_input(
    source: Path, destination: Path, maximum: int, deadline: float | None = None
) -> tuple[str, int]:
    mode = source.stat().st_mode
    if not stat.S_ISREG(mode):
        raise ValueError(f"sandbox input is not a regular file: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    size = 0
    with source.open("rb") as reader, destination.open("xb") as writer:
        while block := reader.read(1024 * 1024):
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("sandbox input preparation timed out")
            size += len(block)
            if size > maximum:
                raise ValueError(f"sandbox input exceeds {maximum} bytes: {source}")
            digest.update(block)
            writer.write(block)
    destination.chmod(stat.S_IMODE(mode))
    return digest.hexdigest(), stat.S_IMODE(mode)


def _input_children(source: Path, maximum: int | None, deadline: float | None) -> list[Path]:
    children = []
    with os.scandir(source) as entries:
        for entry in entries:
            if deadline is not None and time.monotonic() >= deadline:
                raise TimeoutError("sandbox input preparation timed out")
            if maximum is not None and len(children) >= maximum:
                raise ValueError("sandbox input exceeds its entry limit")
            children.append(Path(entry.path))
    return sorted(children)


async def prepare_manifest(
    *,
    origin: Path,
    staging_parent: Path,
    authorize_read: AuthorizePath,
    manifest_data: Mapping[str, Any] | None = None,
    environment: Mapping[str, str] | None = None,
    import_project: bool = True,
    import_user: User | None = None,
    mount_credential_exposure: Mapping[str, Any] | None = None,
    excludes: tuple[str, ...] = DEFAULT_EXCLUDES,
    max_file_bytes: int = MAX_INPUT_FILE_BYTES,
    input_limits: InputLimits | None = None,
    input_budget: InputBudget | None = None,
) -> PreparedManifest:
    """Freeze permitted local inputs before creating any provider resource.

    Local sources become SDK LocalFile entries pointing only to owned staging.
    This preserves binary inputs without embedding their bytes in JSON session
    state. An SDK read-only path grant covers that staging directory only.
    """
    origin = origin.resolve(strict=True)
    payload = resolve_environment_references(dict(manifest_data or {}))
    unknown = set(payload) - set(Manifest.model_fields)
    if unknown:
        raise ValueError(f"unknown sandbox manifest fields: {', '.join(sorted(unknown))}")
    if payload.get("extra_path_grants"):
        raise ValueError("host path grants must be authorized through local source entries")
    manifest = Manifest.model_validate(payload)
    merged_env = {**dict(environment or {}), **manifest.environment.value}
    manifest.environment = Environment(value=merged_env)
    raw_environment = (manifest_data or {}).get("environment", {}).get("value", {})
    normalized_environment = manifest.environment.normalized()
    for name, value in raw_environment.items():
        if has_environment_reference(value):
            manifest.environment.value[name] = normalized_environment[name].model_copy(
                update={"ephemeral": True}
            )
    if import_project:
        if "repo" in manifest.entries:
            raise ValueError("manifest.entries.repo conflicts with import_project")
        manifest.entries["repo"] = LocalDir(src=origin)
    # Validate all destinations before reading any local input.
    manifest.validated_entries()
    staging_parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix="sandbox-input-", dir=staging_parent)).resolve()
    imported: dict[str, ImportedFile] = {}
    omitted: list[str] = []
    source_roots: dict[str, Path] = {}
    budget = input_budget or InputBudget(input_limits)
    if input_limits is not None and budget.limits != input_limits:
        raise ValueError("manifest input limits do not match its shared budget")
    input_limits = budget.limits
    deadline = budget.deadline
    if input_limits is not None:
        max_file_bytes = input_limits.max_file_bytes

    def metadata(entry: BaseEntry) -> dict[str, Any]:
        return {
            "description": entry.description,
            "ephemeral": entry.ephemeral,
            "group": entry.group,
            "permissions": entry.permissions,
        }

    def excluded(path: PurePosixPath) -> bool:
        return any(
            fnmatch.fnmatchcase(path.as_posix(), pattern)
            or any(fnmatch.fnmatchcase(part, pattern) for part in path.parts)
            for pattern in excludes
        )

    async def file_entry(source: Path, target: PurePosixPath, entry: BaseEntry) -> LocalFile:
        source = source.resolve(strict=True)
        await authorize_read(source)
        destination = staging.joinpath(*target.parts)
        maximum = budget.maximum_file_bytes(max_file_bytes)
        digest, mode = await run_sync_owned(_copy_input, source, destination, maximum, deadline)
        size = destination.stat().st_size
        budget.count_file(size)
        imported[target.as_posix()] = ImportedFile(
            source=source, sha256=digest, mode=mode, materialized_mode=mode & 0o777
        )
        attributes = metadata(entry)
        attributes["permissions"] = Permissions.from_mode(mode)
        return LocalFile(src=destination, **attributes)

    async def directory_entry(
        source: Path,
        target: PurePosixPath,
        entry: BaseEntry,
        ancestors: frozenset[Path],
        source_relative: PurePosixPath = PurePosixPath(),
    ) -> Dir:
        source = source.resolve(strict=True)
        await authorize_read(source)
        if source in ancestors:
            raise ValueError(f"recursive sandbox input directory: {source}")
        source_roots[target.as_posix()] = source
        children: dict[str, BaseEntry] = {}
        children_paths = await run_sync_owned(
            _input_children,
            source,
            budget.remaining_entries(),
            deadline,
        )
        budget.count_entries(len(children_paths))
        for child in children_paths:
            relative = target / child.name
            source_child = source_relative / child.name
            if excluded(source_child):
                omitted.append(relative.as_posix())
                continue
            if child.is_dir():
                children[child.name] = await directory_entry(
                    child, relative, Dir(), ancestors | {source}, source_child
                )
            else:
                children[child.name] = await file_entry(child, relative, entry)
        attributes = metadata(entry)
        attributes["permissions"] = Permissions.from_mode(source.stat().st_mode)
        return Dir(children=children, **attributes)

    async def compile_entry(entry: BaseEntry, target: PurePosixPath) -> BaseEntry:
        budget.count_entries(1)
        if isinstance(entry, GitRepo) and not isinstance(entry, WorkspaceGitRepo):
            return WorkspaceGitRepo.model_validate({**entry.model_dump(), "type": "koder_git_repo"})
        if isinstance(entry, LocalFile):
            return await file_entry(origin / entry.src.expanduser(), target, entry)
        if isinstance(entry, LocalDir) and entry.src is not None:
            return await directory_entry(
                origin / entry.src.expanduser(), target, entry, frozenset()
            )
        if isinstance(entry, Dir):
            children = {
                key: await compile_entry(value, target / workspace_relative_path(str(key)))
                for key, value in entry.children.items()
            }
            return entry.model_copy(update={"children": children})
        if isinstance(entry, File):
            size = len(entry.content)
            if input_limits is not None and size > budget.maximum_file_bytes(
                max_file_bytes, staged=False
            ):
                raise ValueError("sandbox inline input exceeds its byte limit")
            budget.count_file(size, staged=False)
        return entry

    try:
        async with budget.reserve(deadline):
            manifest.entries = {
                key: await compile_entry(value, workspace_relative_path(str(key)))
                for key, value in manifest.entries.items()
            }
        if import_project and import_user is not None:

            def grant_import_user(entry):
                entry.group = import_user
                entry.permissions = entry.permissions.model_copy(
                    update={"group": entry.permissions.owner}
                )
                if isinstance(entry, Dir):
                    for child in entry.children.values():
                        grant_import_user(child)

            grant_import_user(manifest.entries["repo"])
            for path, item in imported.items():
                if PurePosixPath(path).is_relative_to("repo"):
                    imported[path] = replace(
                        item, materialized_mode=(item.mode & 0o707) | ((item.mode & 0o700) >> 3)
                    )
        if imported:
            manifest.extra_path_grants = (SandboxPathGrant(path=str(staging), read_only=True),)
        manifest = acknowledge_mount_credentials(manifest, mount_credential_exposure)
        return PreparedManifest(
            origin,
            manifest,
            staging,
            imported,
            tuple(omitted),
            source_roots,
            budget,
        )
    except BaseException:
        shutil.rmtree(staging)
        raise

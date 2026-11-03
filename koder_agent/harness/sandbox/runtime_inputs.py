"""Narrow runtime file access for toolchains and declared mount credentials."""

from pathlib import Path, PurePosixPath

from agents.sandbox import Manifest
from agents.sandbox.entries import BaseEntry, Dir, GitRepo
from agents.sandbox.workspace_paths import SandboxPathGrant

from .manifest import acknowledge_mount_credentials
from .provider_options import resolve_environment_references

UNIX_RUNTIME_INPUTS = frozenset({"/private/etc/ssl/openssl.cnf"})


def _uses_git(value):
    if isinstance(value, GitRepo):
        return True
    if isinstance(value, Dir):
        return any(_uses_git(child) for child in value.children.values())
    if isinstance(value, BaseEntry):
        return False
    if isinstance(value, dict):
        return value.get("type") in {"git_repo", "koder_git_repo"} or any(
            _uses_git(child) for child in value.values()
        )
    return False


async def runtime_path_grants(backend, authorize_read, manifest, *, mount_credential_exposure=None):
    grants = []
    if backend == "unix-local" and _uses_git((manifest or {}).get("entries", {})):
        for value in sorted(UNIX_RUNTIME_INPUTS):
            path = Path(value)
            if not path.is_file() or path.is_symlink():
                continue
            try:
                await authorize_read(path)
            except PermissionError:
                continue
            grants.append(SandboxPathGrant(path=value, read_only=True))
    if mount_credential_exposure:
        parsed = acknowledge_mount_credentials(
            Manifest.model_validate(resolve_environment_references(manifest or {})),
            mount_credential_exposure,
        )
        root = PurePosixPath(parsed.root)
        acknowledged = {root / path for path in mount_credential_exposure.get("broad", [])}
        paths = set()
        for mount, target in parsed.mount_targets():
            if PurePosixPath(target) not in acknowledged:
                continue
            pattern = getattr(mount.mount_strategy, "pattern", None)
            for value in (
                getattr(pattern, "config_file_path", None),
                getattr(mount, "service_account_file", None),
                getattr(mount, "box_config_file", None),
            ):
                if value is not None:
                    path = PurePosixPath(value)
                    if path.is_absolute() and not path.is_relative_to(root):
                        paths.add(path)
        for path in sorted(paths):
            if backend == "unix-local":
                await authorize_read(Path(path))
            grants.append(SandboxPathGrant(path=path.as_posix(), read_only=True))
    return tuple(grants)

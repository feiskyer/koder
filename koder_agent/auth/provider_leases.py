"""Keep selected legacy provider use visible until its consumers have retired."""

from __future__ import annotations

import asyncio
import errno
import os
import re
import stat
import uuid
from pathlib import Path

from filelock import Timeout as FileLockTimeout

from koder_agent.utils.async_tasks import run_sync_owned

from .constants import SUPPORTED_PROVIDERS
from .token_storage import TokenStorage

if os.name == "nt":  # pragma: no cover - Windows
    import msvcrt
else:
    import fcntl


def _require_provider(provider: str) -> None:
    if provider not in SUPPORTED_PROVIDERS:
        raise ValueError("Unsupported legacy OAuth provider")


def _same_file(left: os.stat_result, right: os.stat_result) -> bool:
    return (left.st_dev, left.st_ino) == (right.st_dev, right.st_ino)


def _validate_metadata(metadata: os.stat_result) -> None:
    if (
        not stat.S_ISREG(metadata.st_mode)
        or metadata.st_nlink != 1
        or getattr(metadata, "st_file_attributes", 0)
        & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
    ):
        raise OSError("Provider legacy lease is not a single-link regular file; preserved it")
    if os.name == "posix" and (
        stat.S_IMODE(metadata.st_mode) != 0o600 or metadata.st_uid != os.geteuid()
    ):
        raise PermissionError("Provider legacy lease is not owner-only; preserved it")


def _validate_lease(path: Path, descriptor: int) -> os.stat_result:
    metadata, current = os.fstat(descriptor), path.lstat()
    _validate_metadata(metadata)
    _validate_metadata(current)
    if not _same_file(metadata, current):
        raise OSError("Provider legacy lease changed; preserved it")
    os.lseek(descriptor, 0, os.SEEK_SET)
    allowed = (b"", b"\0") if os.name == "nt" else (b"",)
    if metadata.st_size > 1 or os.read(descriptor, 2) not in allowed:
        raise ValueError("Invalid provider legacy lease content; preserved it")
    return metadata


def _open_lease(path: Path, *, create: bool) -> int:
    flags = (
        os.O_RDWR
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_BINARY", 0)
    )
    if create:
        flags |= os.O_CREAT | os.O_EXCL
    else:
        _validate_metadata(path.lstat())
    descriptor = os.open(path, flags, 0o600)
    try:
        metadata, current = os.fstat(descriptor), path.lstat()
        _validate_metadata(metadata)
        _validate_metadata(current)
        if not _same_file(metadata, current):
            raise OSError("Provider legacy lease changed; preserved it")
        if create and os.name == "nt":  # pragma: no cover - Windows
            os.write(descriptor, b"\0")
        return descriptor
    except BaseException:
        os.close(descriptor)
        raise


def _try_lock(descriptor: int) -> bool:
    if os.name != "nt":
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return True
    os.lseek(descriptor, 0, os.SEEK_SET)  # pragma: no cover - Windows
    try:  # pragma: no cover - Windows
        msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
    except OSError as error:  # pragma: no cover - Windows
        if error.errno in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
            return False
        raise
    return True  # pragma: no cover - Windows


def _unlock(descriptor: int) -> None:
    if os.name != "nt":
        fcntl.flock(descriptor, fcntl.LOCK_UN)
    else:  # pragma: no cover - Windows
        os.lseek(descriptor, 0, os.SEEK_SET)
        msvcrt.locking(descriptor, msvcrt.LK_UNLCK, 1)


def _remove_lease(path: Path, expected: os.stat_result) -> None:
    try:
        descriptor = _open_lease(path, create=False)
    except FileNotFoundError:
        return
    try:
        metadata = _validate_lease(path, descriptor)
        if not _same_file(metadata, expected):
            raise OSError("Provider legacy lease changed; preserved it")
    finally:
        os.close(descriptor)
    path.unlink()
    try:
        path.lstat()
    except FileNotFoundError:
        return
    raise OSError("Provider legacy lease removal was not confirmed; preserved it")


class ProviderLegacyLease:
    """A consumer releases this only after its actual credential use stops.

    Admission and checks share TokenStorage's short provider lock with pending
    route publication. The lifetime lock is independent of network refresh.
    """

    def __init__(self, source: TokenStorage, provider: str):
        _require_provider(provider)
        self.source = source
        self.provider = provider
        self.name = f".{provider}.use-{uuid.uuid4().hex}.lock"
        self._descriptor: int | None = None
        self._metadata: os.stat_result | None = None

    def acquire(self) -> None:
        with self.source._provider_lock(self.provider):
            if self._metadata is not None:
                raise RuntimeError("Provider legacy lease is already acquired")
            self.source._require_legacy(self.provider)
            path = self.source.base_dir / self.name
            descriptor = _open_lease(path, create=True)
            try:
                if not _try_lock(descriptor):
                    raise RuntimeError("Provider legacy lease is busy")
                metadata = _validate_lease(path, descriptor)
            except BaseException:
                os.close(descriptor)
                raise
            self._descriptor = descriptor
            self._metadata = metadata

    def check(self) -> None:
        with self.source._provider_lock(self.provider):
            if self._descriptor is None:
                raise RuntimeError("Provider legacy lease is not acquired")
            self.source._require_legacy(self.provider)
            _validate_lease(self.source.base_dir / self.name, self._descriptor)

    def _release_descriptor(self) -> None:
        if self._descriptor is not None:
            descriptor, self._descriptor = self._descriptor, None
            try:
                _unlock(descriptor)
            finally:
                os.close(descriptor)

    def close(self) -> None:
        if self._metadata is None:
            return
        try:
            with self.source._provider_lock(self.provider):
                if self._metadata is None:
                    return
                # Windows requires closing before deletion. The short provider
                # lock excludes other cooperating admissions and probes here.
                self._release_descriptor()
                _remove_lease(self.source.base_dir / self.name, self._metadata)
                self._metadata = None
        finally:
            self._release_descriptor()


def _provider_legacy_idle(source: TokenStorage, provider: str) -> bool:
    prefix = f".{provider}.use-"
    pattern = re.compile(re.escape(prefix) + r"[0-9a-f]{32}\.lock")
    try:
        with source._provider_lock(provider):
            idle = True
            for name in os.listdir(source.base_dir):
                if not name.startswith(prefix):
                    continue
                if not pattern.fullmatch(name):
                    raise ValueError("Invalid provider legacy lease name; preserved it")
                path = source.base_dir / name
                try:
                    descriptor = _open_lease(path, create=False)
                except FileNotFoundError:
                    continue
                acquired = False
                try:
                    acquired = _try_lock(descriptor)
                    if not acquired:
                        idle = False
                        continue
                    metadata = _validate_lease(path, descriptor)
                finally:
                    try:
                        if acquired:
                            _unlock(descriptor)
                    finally:
                        os.close(descriptor)
                _remove_lease(path, metadata)
            return idle
    except FileLockTimeout:
        return False


async def wait_provider_legacy_idle(
    source: TokenStorage, provider: str, *, timeout: float = 30.0
) -> None:
    """Wait after pending publication, without sleeping under the provider lock."""
    from .oauth_vault import OAuthMigrationError

    _require_provider(provider)
    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        try:
            if await run_sync_owned(_provider_legacy_idle, source, provider):
                return
        except (OSError, ValueError) as error:
            raise OAuthMigrationError("Invalid provider legacy lease; preserved it") from error
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise OAuthMigrationError(
                "Legacy provider consumers are still active; retry after they retire"
            )
        await asyncio.sleep(min(0.05, remaining))

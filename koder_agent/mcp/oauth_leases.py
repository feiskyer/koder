"""Keep legacy workspace MCP consumers visible until their owners retire them."""

from __future__ import annotations

import asyncio
import os
import re
import uuid

from koder_agent.utils.async_tasks import run_sync_owned

from .oauth import (
    OAuthCacheIdentity,
    _lock_file,
    _locked_token_store,
    _LockUnavailableError,
    _open_non_posix_lock_file,
    _open_posix_lock_file,
    _same_file,
    _TokenStore,
    _unlock_file,
    _validate_opened_named_file,
)

_LEASE_NAME = re.compile(r"legacy-use-[0-9a-f]{32}\.lock")


def _open_lease(store: _TokenStore, name: str, *, create: bool) -> int:
    if store.parent_fd is not None:
        return _open_posix_lock_file(store.parent_fd, name, store.capabilities, lock_create=create)
    assert store.parent_path is not None and store.parent_stat is not None
    return _open_non_posix_lock_file(
        store.identity, store.parent_path, store.parent_stat, name, lock_create=create
    )


def _validate_lease(store: _TokenStore, name: str, descriptor: int) -> os.stat_result:
    metadata = os.fstat(descriptor)
    _validate_opened_named_file(
        metadata,
        store._path_stat(name),
        label="legacy consumer lease",
        enforce_mode=store.capabilities.enforce_posix_modes,
    )
    # Windows byte-range locking initializes one zero byte. Neither platform
    # stores credentials or process metadata in these records.
    allowed = (b"",) if store.capabilities.enforce_posix_modes else (b"", b"\0")
    os.lseek(descriptor, 0, os.SEEK_SET)
    if metadata.st_size > 1 or os.read(descriptor, 2) not in allowed:
        raise ValueError("Invalid MCP OAuth legacy consumer lease; preserved it")
    return metadata


def _remove_lease(store: _TokenStore, name: str, expected: os.stat_result) -> None:
    try:
        descriptor = store._open_named_readonly(name)
    except FileNotFoundError:
        return
    try:
        metadata = _validate_lease(store, name, descriptor)
        if not _same_file(metadata, expected):
            raise OSError("MCP OAuth legacy consumer lease changed; preserved it")
    finally:
        os.close(descriptor)
    store._unlink_name(name)


class LegacyMCPLease:
    """An owner releases this only after its actual consumers have stopped.

    Acquire and check share the short token lock with route publication. The
    lifetime lock is independent of both the token lock and refresh grant.
    """

    def __init__(self, identity: OAuthCacheIdentity):
        self.identity = identity
        self.name = f"legacy-use-{uuid.uuid4().hex}.lock"
        self._descriptor: int | None = None
        self._metadata: os.stat_result | None = None

    def acquire(self) -> None:
        with _locked_token_store(self.identity, create=True, sweep_temps=False) as store:
            assert store is not None
            if self._metadata is not None:
                raise RuntimeError("Legacy MCP consumer lease is already acquired")
            store.require_legacy()
            descriptor = _open_lease(store, self.name, create=True)
            try:
                _validate_lease(store, self.name, descriptor)
                if not _lock_file(descriptor, blocking=False):
                    raise _LockUnavailableError("Legacy MCP consumer lease is busy")
                metadata = os.fstat(descriptor)
            except BaseException:
                os.close(descriptor)
                raise
            self._descriptor = descriptor
            self._metadata = metadata

    def check(self) -> None:
        with _locked_token_store(self.identity, create=False, sweep_temps=False) as store:
            if self._descriptor is None:
                raise RuntimeError("Legacy MCP consumer lease is not acquired")
            if store is None:
                raise OSError("MCP OAuth legacy consumer cache disappeared")
            store.require_legacy()
            _validate_lease(store, self.name, self._descriptor)

    def _release_descriptor(self) -> None:
        if self._descriptor is not None:
            descriptor, self._descriptor = self._descriptor, None
            try:
                _unlock_file(descriptor)
            finally:
                os.close(descriptor)

    def close(self) -> None:
        if self._metadata is None:
            return
        try:
            with _locked_token_store(self.identity, create=False, sweep_temps=False) as store:
                if self._metadata is None:
                    return
                self._release_descriptor()
                if store is None:
                    raise OSError("MCP OAuth legacy consumer cache disappeared")
                # Release and close before unlinking, including on Windows.
                # The token lock excludes admission and migration's probes.
                _remove_lease(store, self.name, self._metadata)
                self._metadata = None
        finally:
            self._release_descriptor()


def _legacy_mcp_idle(identity: OAuthCacheIdentity) -> bool:
    try:
        with _locked_token_store(
            identity, create=False, sweep_temps=False, lock_blocking=False
        ) as store:
            if store is None:
                return True
            if store.parent_fd is not None:
                names = os.listdir(store.parent_fd)
            else:
                store._validate_non_posix_parent()
                assert store.parent_path is not None
                names = [path.name for path in store.parent_path.iterdir()]
            idle = True
            for name in names:
                if not _LEASE_NAME.fullmatch(name):
                    continue
                try:
                    descriptor = _open_lease(store, name, create=False)
                except FileNotFoundError:
                    continue
                acquired = False
                try:
                    acquired = _lock_file(descriptor, blocking=False)
                    if not acquired:
                        idle = False
                        continue
                    metadata = _validate_lease(store, name, descriptor)
                finally:
                    try:
                        if acquired:
                            _unlock_file(descriptor)
                    finally:
                        os.close(descriptor)
                _remove_lease(store, name, metadata)
            return idle
    except _LockUnavailableError:
        return False


async def wait_legacy_mcp_idle(identity: OAuthCacheIdentity, *, timeout: float = 30.0) -> None:
    """Wait after publishing pending, without holding the token lock asleep."""
    from .oauth_vault import MCPOAuthMigrationError

    deadline = asyncio.get_running_loop().time() + timeout
    while True:
        try:
            if await run_sync_owned(_legacy_mcp_idle, identity):
                return
        except (OSError, ValueError) as error:
            raise MCPOAuthMigrationError(
                "Invalid MCP OAuth legacy consumer lease; preserved it"
            ) from error
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise MCPOAuthMigrationError(
                "Legacy MCP consumers are still active; retry after they retire"
            )
        await asyncio.sleep(min(0.05, remaining))

"""Migration drains native leases before short locks and rejects late publication."""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import pytest
from filelock import FileLock
from filelock import Timeout as FileLockTimeout

from koder_agent.auth import client_integration, copilot_native, github_copilot
from koder_agent.auth.oauth_vault import OAuthMigrationError
from koder_agent.auth.token_storage import OAuthVaultRequiredError
from koder_agent.utils.async_tasks import run_sync_owned
from tests.auth.test_copilot_vault import cache as cache
from tests.auth.test_oauth_vault import setup as setup

pytestmark = pytest.mark.asyncio
PROVIDER = "github_copilot"


def authenticator(cache):
    return SimpleNamespace(
        token_dir=str(cache.paths.token_dir),
        access_token_file=str(cache.paths.access_token_file),
        api_key_file=str(cache.paths.api_key_file),
    )


async def test_busy_migration_preserves_sources_then_resumes_after_native_lease(cache, monkeypatch):
    c = cache
    monkeypatch.setattr(client_integration, "get_token_storage", lambda: c.source)
    path, lease = copilot_native._new_lease(c.source)
    wait = copilot_native.wait_native_idle

    async def bounded_wait(source):
        # Migration excludes new admissions, but leaves short storage locks free.
        refresh = source.refresh_lock(PROVIDER)
        with pytest.raises(FileLockTimeout):
            refresh.acquire(timeout=0)
        for name in (source.base_dir / f".{PROVIDER}.lock", c.paths.lock_path):
            with FileLock(str(name), timeout=0):
                pass
        await wait(source, timeout=0.03)

    monkeypatch.setattr(copilot_native, "wait_native_idle", bounded_wait)
    try:
        with pytest.raises(OAuthMigrationError, match="still active"):
            await c.adapter.migrate(PROVIDER)
        assert not c.source.vault_route_path(PROVIDER).exists()
        assert await c.vault.list() == ()
        assert c.paths.access_token_file.read_bytes() == c.access_raw
        assert c.paths.api_key_file.read_bytes() == c.api_raw
    finally:
        copilot_native._release_lease(path, lease)
    receipt = await c.adapter.migrate(PROVIDER)
    assert receipt.cleanup_complete
    assert not c.paths.access_token_file.exists() and not c.paths.api_key_file.exists()
    with pytest.raises(OAuthVaultRequiredError):
        github_copilot._publish_cache(authenticator(c), "late-github-token", c.info)
    assert not c.paths.access_token_file.exists() and not c.paths.api_key_file.exists()


async def test_migration_wait_does_not_block_owned_publication_from_finishing(cache, monkeypatch):
    c = cache
    monkeypatch.setattr(client_integration, "get_token_storage", lambda: c.source)
    path, lease = copilot_native._new_lease(c.source)
    writing, draining = asyncio.Event(), asyncio.Event()
    release = threading.Event()
    loop = asyncio.get_running_loop()
    write = github_copilot.write_text_atomic
    wait = copilot_native.wait_native_idle

    def blocked_write(target, value):
        if target == c.paths.access_token_file:
            loop.call_soon_threadsafe(writing.set)
            assert release.wait(timeout=3), "test did not release its publication"
        write(target, value)

    async def observed_wait(source):
        draining.set()
        await wait(source, timeout=2)

    monkeypatch.setattr(github_copilot, "write_text_atomic", blocked_write)
    monkeypatch.setattr(copilot_native, "wait_native_idle", observed_wait)
    info = {**c.info, "token": "synthetic-last-native-token"}

    async def publish():
        try:
            await run_sync_owned(
                github_copilot._publish_cache, authenticator(c), "synthetic-last-github-token", info
            )
        finally:
            copilot_native._release_lease(path, lease)

    publisher = asyncio.create_task(publish())
    migration = None
    try:
        await asyncio.wait_for(writing.wait(), 2)
        migration = asyncio.create_task(c.adapter.migrate(PROVIDER))
        await asyncio.wait_for(draining.wait(), 2)
        assert not migration.done() and not c.source.vault_route_path(PROVIDER).exists()
        release.set()
        await asyncio.wait_for(publisher, 2)
        receipt = await asyncio.wait_for(migration, 2)
        assert receipt.cleanup_complete
        loaded = await c.adapter.load(PROVIDER)
        assert loaded.tokens.access_token == info["token"]
        assert loaded.tokens.extra["copilot_github_token"] == "synthetic-last-github-token"
    finally:
        release.set()
        await asyncio.gather(
            publisher, *([migration] if migration is not None else []), return_exceptions=True
        )


async def test_route_created_while_publisher_waits_blocks_write_and_new_login(cache, monkeypatch):
    c = cache
    monkeypatch.setattr(client_integration, "get_token_storage", lambda: c.source)
    blocked = asyncio.Event()
    loop = asyncio.get_running_loop()
    held = FileLock(str(c.paths.lock_path), thread_local=False)
    held.acquire(timeout=0)

    class ObservedLock(FileLock):
        def acquire(self, *args, **kwargs):
            loop.call_soon_threadsafe(blocked.set)
            return super().acquire(*args, **kwargs)

    monkeypatch.setattr(github_copilot, "FileLock", ObservedLock)
    publisher = asyncio.create_task(
        run_sync_owned(github_copilot._publish_cache, authenticator(c), "late-github", c.info)
    )
    try:
        await asyncio.wait_for(blocked.wait(), 2)
        # Even an incomplete/corrupt persistent marker forbids a native fallback.
        c.source.vault_route_path(PROVIDER).write_text("incomplete-route")
    finally:
        held.release()
    with pytest.raises(OAuthVaultRequiredError):
        await publisher
    assert c.paths.access_token_file.read_bytes() == c.access_raw
    assert c.paths.api_key_file.read_bytes() == c.api_raw

    from litellm.llms.github_copilot.authenticator import Authenticator

    attempts = []

    def forbidden(*args, **kwargs):
        attempts.append(True)
        raise AssertionError("Native authentication constructed after route switch")

    monkeypatch.setattr(Authenticator, "__init__", forbidden)
    with pytest.raises(OAuthVaultRequiredError):
        await github_copilot.login(1, on_device_code=lambda *_: pytest.fail("device flow started"))
    assert attempts == []

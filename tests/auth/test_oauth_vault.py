"""Real encrypted files and synthetic Keychain records; never real accounts."""

from __future__ import annotations

import asyncio
import json
import stat
import threading
from dataclasses import replace

import pytest
import pytest_asyncio

from koder_agent.auth import oauth_vault
from koder_agent.auth.base import OAuthTokens
from koder_agent.auth.oauth_vault import OAuthMigrationError, ProviderOAuthVault
from koder_agent.auth.token_storage import OAuthVaultRequiredError, TokenStorage
from koder_agent.auth.vault import (
    CredentialRecord,
    SecretStore,
    UnlockSource,
    VaultError,
    VaultLockedError,
)
from tests.auth.test_vault import FakeKeychain

pytestmark = pytest.mark.asyncio


class Keychain(FakeKeychain):
    def delete_checked(self, service, account):
        self.calls.append(("delete", service, account))
        return self.values.pop((service, account), None) is not None


@pytest_asyncio.fixture
async def setup(tmp_path, monkeypatch):
    secure = Keychain()
    monkeypatch.setattr("koder_agent.auth.token_storage.SecureStorage", lambda: secure)
    source = TokenStorage(tmp_path / "tokens")
    source._use_keychain = False
    vault = SecretStore(tmp_path / "vault" / "vault.enc", secure_storage=secure)
    await vault.unlock(UnlockSource.keychain())
    yield source, vault, secure
    await vault.lock()


def token(provider="google", value="old"):
    return OAuthTokens(
        provider,
        f"sentinel-access-{value}",
        f"sentinel-refresh-{value}",
        9_999_999_999_999,
        email="synthetic@example.invalid",
        extra={"account_id": "synthetic-account"},
        models=["synthetic-model"],
        models_fetched_at=1_000,
    )


@pytest.mark.parametrize("provider", ["google", "claude", "chatgpt", "antigravity"])
async def test_selected_provider_migrates_and_survives_vault_reopen(setup, provider):
    source, vault, secure = setup
    original = token(provider)
    source.save(original)
    migration = ProviderOAuthVault(source, vault)
    receipt = await migration.migrate(provider)
    assert receipt.cleanup_complete and receipt.retained_sources == ()
    assert not source._get_token_path(provider).exists()
    assert provider in source.list_providers()
    assert b"sentinel" not in vault.path.read_bytes()
    assert b"sentinel" not in source.vault_route_path(provider).read_bytes()
    assert stat.S_IMODE(source.vault_route_path(provider).stat().st_mode) == 0o600
    reopened = SecretStore(vault.path, secure_storage=secure)
    await reopened.unlock(UnlockSource.keychain())
    try:
        loaded = await ProviderOAuthVault(source, reopened).load(provider)
        assert loaded.tokens == original
        assert loaded.record.revision == receipt.revision
        assert "sentinel" not in repr(loaded)
        assert "sentinel" not in repr(receipt)
    finally:
        await reopened.lock()


async def test_unmigrated_record_and_historical_backup_remain_unchanged(setup):
    source, vault, _ = setup
    source.save(token("google"))
    other = token("claude")
    source.save(other)
    backup = source.base_dir / "google.json.backup"
    backup.write_bytes(source._get_token_path("google").read_bytes())
    before = backup.read_bytes()
    await ProviderOAuthVault(source, vault).migrate("google")
    assert source.load("claude") == other
    source.save(token("claude", "replacement"))
    assert source.delete("claude")
    assert backup.read_bytes() == before


@pytest.mark.parametrize("operation", ["load", "save", "delete", "cas", "update"])
async def test_legacy_entrypoints_never_fallback_after_route_switch(setup, operation):
    source, vault, _ = setup
    old = token()
    source.save(old)
    await ProviderOAuthVault(source, vault).migrate("google")
    # A stale process or restored backup can leave plaintext behind. Its mere
    # presence must not become a fallback, including after Vault logout/lock.
    path = source._get_token_path("google")
    path.write_text(json.dumps(old.to_dict()))
    await vault.lock()
    before = path.read_bytes()
    with pytest.raises(OAuthVaultRequiredError):
        if operation == "load":
            source.load("google")
        elif operation == "save":
            source.save(token(value="new"))
        elif operation == "delete":
            source.delete("google")
        elif operation == "cas":
            source.save_if_current(old, token(value="new"))
        else:
            source.update_access_token("google", "new", 1)
    assert path.read_bytes() == before


@pytest.mark.parametrize("stage", ["pending", "vault", "active", "cleanup"])
async def test_migration_resumes_after_each_committed_step_without_duplicate_secret(
    setup, monkeypatch, stage
):
    source, vault, _ = setup
    source.save(token())
    adapter = ProviderOAuthVault(source, vault)
    write_route, put, cleanup = oauth_vault._write_route, vault.put, adapter._cleanup_legacy
    interrupted = False

    def write(storage, route):
        nonlocal interrupted
        write_route(storage, route)
        if not interrupted and route.phase == stage:
            interrupted = True
            raise RuntimeError("synthetic interruption")

    async def write_secret(*args, **kwargs):
        nonlocal interrupted
        result = await put(*args, **kwargs)
        if stage == "vault" and not interrupted:
            interrupted = True
            raise RuntimeError("synthetic interruption")
        return result

    def remove_legacy(route):
        nonlocal interrupted
        result = cleanup(route)
        if stage == "cleanup" and not interrupted:
            interrupted = True
            raise RuntimeError("synthetic interruption")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(oauth_vault, "_write_route", write)
        patch.setattr(vault, "put", write_secret)
        patch.setattr(adapter, "_cleanup_legacy", remove_legacy)
        with pytest.raises(RuntimeError, match="synthetic interruption"):
            await adapter.migrate("google")
    assert interrupted
    with pytest.raises(OAuthVaultRequiredError):
        source.load("google")
    receipt = await adapter.migrate("google")
    again = await adapter.migrate("google")
    assert again == receipt and receipt.cleanup_complete
    assert len(await vault.list()) == 1
    assert (await adapter.load("google")).tokens == token()


async def test_changed_pending_source_is_preserved_and_not_reencrypted(setup, monkeypatch):
    source, vault, _ = setup
    source.save(token())
    adapter = ProviderOAuthVault(source, vault)
    put = vault.put

    async def stop(*_args, **_kwargs):
        raise RuntimeError("synthetic interruption")

    with monkeypatch.context() as patch:
        patch.setattr(vault, "put", stop)
        with pytest.raises(RuntimeError):
            await adapter.migrate("google")
    changed = json.dumps(token(value="concurrent").to_dict())
    source._get_token_path("google").write_text(changed)
    with pytest.raises(OAuthMigrationError, match="source changed"):
        await adapter.migrate("google")
    assert source._get_token_path("google").read_text() == changed
    assert await vault.list() == ()
    assert vault.put == put


async def test_cleanup_retains_changed_duplicate_keychain_record(setup):
    source, vault, secure = setup
    source.save(token())
    secure.values[("koder-oauth", "google")] = json.dumps(token(value="different").to_dict())
    source._use_keychain = True
    adapter = ProviderOAuthVault(source, vault)
    receipt = await adapter.migrate("google")
    assert receipt.retained_sources == ("keychain",)
    assert not receipt.cleanup_complete
    assert "different" in secure.values[("koder-oauth", "google")]
    assert (await adapter.load("google")).tokens == token()
    assert not source._get_token_path("google").exists()


async def test_matching_keychain_source_is_removed_only_after_verified_vault_switch(setup):
    source, vault, secure = setup
    source._use_keychain = True
    source.save(token())
    receipt = await ProviderOAuthVault(source, vault).migrate("google")
    assert receipt.cleanup_complete
    assert ("koder-oauth", "google") not in secure.values
    assert (await vault.get(receipt.ref)).revision == receipt.revision


async def test_cas_rejects_removed_or_recreated_revision_with_identical_token_bytes(setup):
    source, vault, _ = setup
    source.save(token())
    adapter = ProviderOAuthVault(source, vault)
    await adapter.migrate("google")
    previous = await adapter.load("google")
    assert await adapter.remove(previous)
    assert await adapter.load("google") is None
    assert not await adapter.replace(previous, token(value="late"))
    await vault.put(
        CredentialRecord(
            previous.record.ref, previous.record.value, metadata=previous.record.metadata
        )
    )
    recreated = await adapter.load("google")
    assert recreated.tokens == previous.tokens
    assert recreated.record.revision != previous.record.revision
    assert not await adapter.replace(previous, token(value="late"))
    assert await adapter.replace(recreated, token(value="rotated"))
    assert (await adapter.load("google")).tokens == token(value="rotated")


async def test_vault_lock_damage_and_wrong_identity_never_load_plaintext(setup):
    source, vault, secure = setup
    source.save(token())
    adapter = ProviderOAuthVault(source, vault)
    await adapter.migrate("google")
    source._get_token_path("google").write_text(json.dumps(token(value="stale").to_dict()))
    await vault.lock()
    with pytest.raises(VaultLockedError):
        await adapter.load("google")
    await vault.unlock(UnlockSource.keychain())
    other = SecretStore(vault.path.with_name("another.enc"), secure_storage=secure)
    with pytest.raises(OAuthMigrationError, match="different Vault"):
        await ProviderOAuthVault(source, other).load("google")
    vault.path.write_bytes(b"damaged")
    with pytest.raises(VaultError):
        await adapter.load("google")


@pytest.mark.parametrize("content", ["{}", '{"version":99}', "not-json"])
async def test_invalid_route_blocks_all_legacy_reads(setup, content):
    source, vault, _ = setup
    source.save(token())
    source.vault_route_path("google").write_text(content)
    with pytest.raises(OAuthVaultRequiredError):
        source.load("google")
    with pytest.raises(OAuthMigrationError, match="invalid"):
        await ProviderOAuthVault(source, vault).load("google")


async def test_cancelled_encryption_is_joined_then_resumed_without_replay(setup, monkeypatch):
    source, vault, _ = setup
    source.save(token())
    adapter = ProviderOAuthVault(source, vault)
    entered, release = threading.Event(), threading.Event()
    write = vault._write

    def held(*args):
        write(*args)
        entered.set()
        assert release.wait(5)

    with monkeypatch.context() as patch:
        patch.setattr(vault, "_write", held)
        work = asyncio.create_task(adapter.migrate("google"))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            work.cancel()
            await asyncio.sleep(0)
            assert not work.done()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await work
    assert source._get_token_path("google").exists()
    receipt = await adapter.migrate("google")
    assert receipt.cleanup_complete
    assert len(await vault.list()) == 1


async def test_migration_waits_for_existing_refresh_without_holding_provider_write_lock(setup):
    source, vault, _ = setup
    source.save(token())
    lock = source.refresh_lock("google")
    lock.acquire()
    work = asyncio.create_task(ProviderOAuthVault(source, vault).migrate("google"))
    try:
        await asyncio.sleep(0.1)
        assert not work.done()
        refreshed = replace(token(), access_token="sentinel-rotated-before-migration")
        assert source.save_if_current(token(), refreshed)
    finally:
        lock.release()
    await work
    assert (await ProviderOAuthVault(source, vault).load("google")).tokens == refreshed


async def test_cancellation_during_lease_acquisition_releases_the_acquired_lock(setup, monkeypatch):
    source, vault, _ = setup
    source.save(token())
    lock = source.refresh_lock("google")
    entered, release = threading.Event(), threading.Event()
    acquire = lock.acquire

    def held_acquire(*args, **kwargs):
        result = acquire(*args, **kwargs)
        entered.set()
        assert release.wait(5)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(source, "refresh_lock", lambda _provider: lock)
        patch.setattr(lock, "acquire", held_acquire)
        work = asyncio.create_task(ProviderOAuthVault(source, vault).migrate("google"))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            work.cancel()
            await asyncio.sleep(0)
            assert not work.done()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await work
    assert not lock.is_locked
    assert not source.vault_route_path("google").exists()
    receipt = await ProviderOAuthVault(source, vault).migrate("google")
    assert receipt.cleanup_complete


async def test_locked_vault_does_not_start_a_new_migration(setup):
    source, vault, _ = setup
    source.save(token())
    await vault.lock()
    with pytest.raises(VaultLockedError):
        await ProviderOAuthVault(source, vault).migrate("google")
    assert not source.vault_route_path("google").exists()
    assert source.load("google") == token()

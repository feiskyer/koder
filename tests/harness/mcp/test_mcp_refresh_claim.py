"""Durable MCP refresh claims using real legacy writers and encrypted Vaults."""

from __future__ import annotations

import asyncio
import json
import sys
from dataclasses import replace

import pytest
import pytest_asyncio
from mcp.shared.auth import OAuthToken

from koder_agent.auth.vault import SecretStore, UnlockSource, VaultRevisionError
from koder_agent.mcp import oauth
from koder_agent.mcp.oauth_vault import MCPOAuthMigrationError, MCPOAuthVault, MCPVaultTokenStorage
from tests.auth.test_vault import FakeKeychain
from tests.harness.mcp.test_oauth_vault import ISSUER_METADATA, identity, route_path, tokens

pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
async def storage(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    secure = FakeKeychain()
    vault = SecretStore(tmp_path / "vault" / "vault.enc", secure_storage=secure)
    await vault.unlock(UnlockSource.keychain())
    selected = identity()
    # The production writer persists real four-field fingerprints and legacy expiry.
    oauth.save_tokens(selected, tokens())
    adapter = MCPOAuthVault(selected, vault)
    await adapter.migrate()
    original = await adapter.load()
    await vault.put_record(
        replace(original.record, metadata={**original.record.metadata, "label": "keep-label"}),
        expected_revision=original.record.revision,
    )
    yield adapter, secure
    await vault.lock()


async def test_claim_reopens_as_unknown_and_does_not_change_migration_marker(storage):
    adapter, secure = storage
    before = await adapter.load()
    marker = route_path(adapter).read_bytes()
    assert not before.refresh_pending
    claim = await adapter.claim_refresh(before)
    assert claim.refresh_pending and claim.record.revision > before.record.revision
    assert claim.tokens == before.tokens
    assert route_path(adapter).read_bytes() == marker
    assert b"oauth_refresh_claim" not in adapter.vault.path.read_bytes()
    await adapter.vault.lock()
    reopened = SecretStore(adapter.vault.path, secure_storage=secure)
    await reopened.unlock(UnlockSource.keychain())
    try:
        resumed = MCPOAuthVault(adapter.identity, reopened)
        loaded = await resumed.load()
        assert loaded == claim and loaded.refresh_pending
        with pytest.raises(MCPOAuthMigrationError, match="unsettled"):
            await resumed.claim_refresh(loaded)
        with pytest.raises(MCPOAuthMigrationError, match="unsettled"):
            await MCPVaultTokenStorage(resumed).get_tokens()
        assert (await resumed.load()).record == claim.record
    finally:
        await reopened.lock()


async def test_fresh_process_loads_pending_without_replay(storage, tmp_path):
    adapter, secure = storage
    claim = await adapter.claim_refresh(await adapter.load())
    key_file = tmp_path / "synthetic-keychain.json"
    key_file.write_text(json.dumps([[*key, value] for key, value in secure.values.items()]))
    key_file.chmod(0o600)
    script = """
import asyncio, json, sys
from pathlib import Path
from koder_agent.auth.vault import SecretStore, UnlockSource
from koder_agent.mcp.oauth_vault import MCPOAuthVault, MCPOAuthMigrationError
from tests.auth.test_vault import FakeKeychain
from tests.harness.mcp.test_oauth_vault import identity
async def main():
    secure = FakeKeychain()
    secure.values = {(s, a): v for s, a, v in json.loads(Path(sys.argv[2]).read_text())}
    vault = SecretStore(Path(sys.argv[1]), secure_storage=secure)
    await vault.unlock(UnlockSource.keychain())
    try:
        adapter = MCPOAuthVault(identity(), vault)
        current = await adapter.load()
        assert current.refresh_pending
        try:
            await adapter.claim_refresh(current)
        except MCPOAuthMigrationError:
            pass
        else:
            raise AssertionError('pending grant was replayable')
        print(current.record.revision)
    finally:
        await vault.lock()
asyncio.run(main())
"""
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-c",
        script,
        str(adapter.vault.path),
        str(key_file),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=15)
    assert process.returncode == 0, stderr.decode()
    assert int(stdout) == claim.record.revision
    assert (await adapter.load()).record == claim.record


async def test_separate_stores_compete_for_one_claim(storage):
    adapter, secure = storage
    other = SecretStore(adapter.vault.path, secure_storage=secure)
    await other.unlock(UnlockSource.keychain())
    try:
        sibling = MCPOAuthVault(adapter.identity, other)
        first, second = await adapter.load(), await sibling.load()
        outcomes = await asyncio.gather(
            adapter.claim_refresh(first), sibling.claim_refresh(second), return_exceptions=True
        )
        assert sum(isinstance(value, VaultRevisionError) for value in outcomes) == 1
        assert (await adapter.load()).refresh_pending
    finally:
        await other.lock()


async def test_completion_preserves_metadata_and_returns_exact_successor(storage, monkeypatch):
    adapter, _ = storage
    claim = await adapter.claim_refresh(await adapter.load())
    put = adapter.vault.put_record
    own_revision = None

    async def competing_write(record, expected_revision=None):
        nonlocal own_revision
        own = await put(record, expected_revision)
        own_revision = own.revision
        await put(replace(own, metadata={**own.metadata, "competitor": "later"}), own.revision)
        return own

    monkeypatch.setattr(adapter.vault, "put_record", competing_write)
    fresh = await adapter.complete_refresh(
        claim, {**tokens("new"), "custom_metadata": {"server_policy": "discard-response"}}
    )
    assert fresh.record.revision == own_revision
    assert not fresh.refresh_pending
    assert fresh.record.metadata["label"] == "keep-label"
    assert "competitor" not in fresh.record.metadata
    assert fresh.tokens["custom_metadata"] == tokens()["custom_metadata"]
    assert fresh.tokens["access_token"] == tokens("new")["access_token"]
    assert fresh.tokens["refresh_token"] == tokens("new")["refresh_token"]
    assert fresh.tokens[oauth._SERVER_BINDING_KEY] == tokens()[oauth._SERVER_BINDING_KEY]
    assert fresh.record.revision < (await adapter.load()).record.revision


async def test_cancel_before_send_preserves_grant_and_allows_new_claim(storage):
    adapter, _ = storage
    before = await adapter.load()
    claim = await adapter.claim_refresh(before)
    restored = await adapter.cancel_refresh(claim)
    assert not restored.refresh_pending
    assert restored.record.value == before.record.value
    assert restored.record.metadata == before.record.metadata
    assert restored.record.revision > claim.record.revision
    with pytest.raises(VaultRevisionError):
        await adapter.complete_refresh(claim, tokens("late"))
    assert (await adapter.claim_refresh(restored)).refresh_pending


@pytest.mark.parametrize("operation", ["replace", "sdk-get", "sdk-set", "sdk-client", "sdk-dcr"])
async def test_unsettled_claim_blocks_generic_and_sdk_operations(storage, operation):
    adapter, _ = storage
    sdk = MCPVaultTokenStorage(adapter, discovered_issuer=ISSUER_METADATA["issuer"])
    client = await sdk.get_client_info()
    claim = await adapter.claim_refresh(await adapter.load())
    sdk = MCPVaultTokenStorage(adapter, discovered_issuer=ISSUER_METADATA["issuer"])
    calls = {
        "replace": lambda: adapter.replace(claim, tokens("bypass")),
        "sdk-get": sdk.get_tokens,
        "sdk-set": lambda: sdk.set_tokens(OAuthToken(access_token="sentinel-bypass")),
        "sdk-client": sdk.get_client_info,
        "sdk-dcr": lambda: sdk.set_client_info(client),
    }
    with pytest.raises(MCPOAuthMigrationError, match="unsettled"):
        await calls[operation]()
    assert (await adapter.load()).record == claim.record


@pytest.mark.parametrize(
    "mutation", ["delete", "same-value-recreate", "external-replace", "cancel", "complete"]
)
@pytest.mark.parametrize("operation", ["complete", "cancel"])
async def test_late_claim_cannot_rebase_after_revocation_or_replacement(
    storage, mutation, operation
):
    adapter, _ = storage
    claim = await adapter.claim_refresh(await adapter.load())
    if mutation in {"delete", "same-value-recreate"}:
        await adapter.remove(claim)
        if mutation == "same-value-recreate":
            await adapter.vault.put(replace(claim.record, revision=0))
    elif mutation == "external-replace":
        await adapter.vault.put_record(claim.record, claim.record.revision)
    elif mutation == "cancel":
        await adapter.cancel_refresh(claim)
    else:
        await adapter.complete_refresh(claim, tokens("first"))
    before = adapter.vault.path.read_bytes()
    with pytest.raises(VaultRevisionError):
        if operation == "complete":
            await adapter.complete_refresh(claim, tokens("late"))
        else:
            await adapter.cancel_refresh(claim)
    assert adapter.vault.path.read_bytes() == before


@pytest.mark.parametrize(
    "field",
    ["authorization_server", "authorization_endpoint", "token_endpoint", "registration_endpoint"],
)
async def test_response_cannot_change_any_issuer_fingerprint(storage, field):
    adapter, _ = storage
    claim = await adapter.claim_refresh(await adapter.load())
    response = tokens("new")
    response[oauth._SERVER_BINDING_KEY][field] = "f" * 64
    with pytest.raises(MCPOAuthMigrationError, match="identity changed"):
        await adapter.complete_refresh(claim, response)
    assert (await adapter.load()).record == claim.record


@pytest.mark.parametrize(
    "field", ["client_id", "client_secret", "redirect_uri", "resource", "_sdk_client_info"]
)
async def test_response_cannot_change_client_or_resource(storage, field):
    adapter, _ = storage
    claim = await adapter.claim_refresh(await adapter.load())
    with pytest.raises(MCPOAuthMigrationError, match="identity changed"):
        await adapter.complete_refresh(claim, {**tokens("new"), field: "sentinel-other"})
    assert (await adapter.load()).record == claim.record


@pytest.mark.parametrize(
    "metadata",
    [
        {"oauth_refresh_claim": ""},
        {"oauth_refresh_claim": "unknown"},
        {"oauth_refresh_claim": "f" * 31},
        {"oauth_refresh_claim": "F" * 32},
        {"oauth_identity": "other"},
        {"oauth_kind": "provider"},
        {"migration_source_digest": "f" * 64},
    ],
)
async def test_malformed_pending_or_changed_source_metadata_fails_closed(storage, metadata):
    adapter, _ = storage
    old = await adapter.load()
    await adapter.vault.put_record(
        replace(old.record, metadata={**old.record.metadata, **metadata}), old.record.revision
    )
    before = adapter.vault.path.read_bytes()
    with pytest.raises(MCPOAuthMigrationError):
        await adapter.load()
    assert adapter.vault.path.read_bytes() == before


@pytest.mark.parametrize("operation", ["claim", "complete", "cancel"])
@pytest.mark.parametrize("committed", [False, True])
async def test_persistence_failure_keeps_actual_durable_state(
    storage, monkeypatch, operation, committed
):
    adapter, secure = storage
    previous = await adapter.load()
    if operation != "claim":
        previous = await adapter.claim_refresh(previous)
    write = adapter.vault._write

    def fail_write(*args):
        if committed:
            write(*args)
        raise OSError("synthetic persistence failure")

    with monkeypatch.context() as patch:
        patch.setattr(adapter.vault, "_write", fail_write)
        with pytest.raises(OSError, match="synthetic persistence failure"):
            if operation == "claim":
                await adapter.claim_refresh(previous)
            elif operation == "complete":
                await adapter.complete_refresh(previous, tokens("new"))
            else:
                await adapter.cancel_refresh(previous)
    await adapter.vault.lock()
    reopened = SecretStore(adapter.vault.path, secure_storage=secure)
    await reopened.unlock(UnlockSource.keychain())
    try:
        durable = await MCPOAuthVault(adapter.identity, reopened).load()
        if not committed:
            assert durable.record == previous.record
        else:
            assert durable.record.revision > previous.record.revision
            assert durable.refresh_pending == (operation == "claim")
            assert (
                durable.tokens["access_token"]
                == tokens("new" if operation == "complete" else "old")["access_token"]
            )
    finally:
        await reopened.lock()


async def test_missing_response_expiry_remains_unknown_and_omitted_refresh_token_survives(storage):
    adapter, _ = storage
    claim = await adapter.claim_refresh(await adapter.load())
    fresh = await adapter.complete_refresh(claim, {"access_token": "sentinel-new"})
    assert fresh.tokens["refresh_token"] == tokens()["refresh_token"]
    assert not {"expires_in", "expires_at", "obtained_at"} & fresh.tokens.keys()
    assert (await MCPVaultTokenStorage(adapter).get_tokens()).expires_in == 0


async def test_changed_snapshot_metadata_cannot_strip_pending(storage):
    adapter, _ = storage
    claim = await adapter.claim_refresh(await adapter.load())
    metadata = dict(claim.record.metadata)
    del metadata["oauth_refresh_claim"]
    fake = replace(claim, record=replace(claim.record, metadata=metadata))
    with pytest.raises(VaultRevisionError):
        await adapter.replace(fake, tokens("bypass"))
    assert (await adapter.load()).record == claim.record


@pytest.mark.parametrize("operation", ["claim", "cancel"])
async def test_claim_and_cancel_return_their_own_atomic_receipt(storage, monkeypatch, operation):
    adapter, _ = storage
    previous = await adapter.load()
    if operation == "cancel":
        previous = await adapter.claim_refresh(previous)
    put = adapter.vault.put_record
    own_revision = None

    async def competing_write(record, expected_revision=None):
        nonlocal own_revision
        own = await put(record, expected_revision)
        own_revision = own.revision
        await put(replace(own, metadata={**own.metadata, "competitor": "later"}), own.revision)
        return own

    monkeypatch.setattr(adapter.vault, "put_record", competing_write)
    result = await (
        adapter.claim_refresh(previous)
        if operation == "claim"
        else adapter.cancel_refresh(previous)
    )
    assert result.record.revision == own_revision
    assert result.refresh_pending == (operation == "claim")
    assert "competitor" not in result.record.metadata
    assert (await adapter.load()).record.revision > result.record.revision

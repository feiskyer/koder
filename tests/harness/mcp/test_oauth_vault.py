"""MCP OAuth migration with real encrypted files and synthetic credentials."""

from __future__ import annotations

import json
import stat
from dataclasses import replace

import pytest
import pytest_asyncio
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken

from koder_agent.auth.vault import (
    CredentialRecord,
    SecretRef,
    SecretStore,
    UnlockSource,
    VaultError,
    VaultLockedError,
    VaultRevisionError,
)
from koder_agent.mcp import oauth, oauth_vault
from koder_agent.mcp.oauth_vault import MCPOAuthMigrationError, MCPOAuthVault, MCPVaultTokenStorage
from tests.auth.test_vault import FakeKeychain

pytestmark = pytest.mark.asyncio

ISSUER_METADATA = {
    "issuer": "https://issuer.example.invalid/",
    "authorization_endpoint": "https://issuer.example.invalid/authorize",
    "token_endpoint": "https://issuer.example.invalid/token",
    "registration_endpoint": "https://issuer.example.invalid/register",
}


def identity(name="selected", url="https://mcp.example.invalid/resource"):
    return oauth.OAuthCacheIdentity.create(
        name,
        url,
        oauth.MCPOAuthConfig(scopes=["read"]),
        client_secret=None,
        callback_port=None,
    )


def tokens(value="old"):
    flow = oauth.MCPOAuthFlow(
        "selected", "https://mcp.example.invalid/resource", oauth.MCPOAuthConfig(scopes=["read"])
    )
    return oauth._bound_tokens(
        {
            "access_token": f"sentinel-access-{value}",
            "refresh_token": f"sentinel-refresh-{value}",
            "token_type": "Bearer",
            "obtained_at": 1_000,
            "expires_in": 9_999_998_999,
            "client_id": "synthetic-dcr-client",
            "client_secret": "sentinel-dcr-secret",
            "redirect_uri": "http://127.0.0.1:8765/callback",
            "resource": "https://mcp.example.invalid/resource",
            "scope": "read",
            "custom_metadata": {"server_policy": "keep"},
        },
        flow._server_binding(ISSUER_METADATA),
    )


@pytest_asyncio.fixture
async def setup(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    secure = FakeKeychain()
    vault = SecretStore(tmp_path / "vault" / "vault.enc", secure_storage=secure)
    await vault.unlock(UnlockSource.keychain())
    selected = identity()
    oauth.save_tokens(selected, tokens())
    yield MCPOAuthVault(selected, vault), secure
    await vault.lock()


def route_path(adapter):
    return oauth._token_dir(adapter.identity) / oauth._VAULT_ROUTE_NAME


async def test_explicit_selection_preserves_full_record_and_reopens(setup):
    adapter, secure = setup
    other = identity("other")
    oauth.save_tokens(other, tokens("other"))
    backup = oauth._token_file(adapter.identity).with_suffix(".backup")
    backup.write_bytes(oauth._token_file(adapter.identity).read_bytes())
    original = backup.read_bytes()
    receipt = await adapter.migrate()
    assert receipt.cleanup_complete and receipt.retained_sources == ()
    assert not oauth._token_file(adapter.identity).exists()
    assert oauth.load_tokens(other) == tokens("other")
    assert backup.read_bytes() == original
    assert b"sentinel" not in adapter.vault.path.read_bytes()
    assert b"sentinel" not in route_path(adapter).read_bytes()
    assert stat.S_IMODE(route_path(adapter).stat().st_mode) == 0o600
    reopened = SecretStore(adapter.vault.path, secure_storage=secure)
    await reopened.unlock(UnlockSource.keychain())
    try:
        loaded = await MCPOAuthVault(adapter.identity, reopened).load()
        assert loaded.tokens == tokens()
        assert loaded.record.revision == receipt.revision
        assert "sentinel" not in repr(loaded)
        assert "sentinel" not in repr(receipt)
    finally:
        await reopened.lock()


@pytest.mark.parametrize("stage", ["pending", "vault", "active", "cleanup"])
async def test_recovers_each_committed_migration_step(setup, monkeypatch, stage):
    adapter, _ = setup
    write, put, cleanup = oauth_vault._write_route, adapter.vault.put, adapter._cleanup
    stopped = False

    def write_route(store, route):
        nonlocal stopped
        write(store, route)
        if route.phase == stage and not stopped:
            stopped = True
            raise RuntimeError("synthetic interruption")

    async def write_secret(*args, **kwargs):
        nonlocal stopped
        result = await put(*args, **kwargs)
        if stage == "vault" and not stopped:
            stopped = True
            raise RuntimeError("synthetic interruption")
        return result

    def remove_source(route):
        nonlocal stopped
        result = cleanup(route)
        if stage == "cleanup" and not stopped:
            stopped = True
            raise RuntimeError("synthetic interruption")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(oauth_vault, "_write_route", write_route)
        patch.setattr(adapter.vault, "put", write_secret)
        patch.setattr(adapter, "_cleanup", remove_source)
        with pytest.raises(RuntimeError, match="synthetic interruption"):
            await adapter.migrate()
    assert stopped
    with pytest.raises(oauth.OAuthVaultRequiredError):
        oauth.load_tokens(adapter.identity)
    receipt = await adapter.migrate()
    assert await adapter.migrate() == receipt
    assert receipt.cleanup_complete
    assert len(await adapter.vault.list()) == 1
    assert (await adapter.load()).tokens == tokens()


@pytest.mark.parametrize("operation", ["load", "save", "clear", "update", "bound", "refresh"])
async def test_legacy_operations_fail_closed_after_migration(setup, operation):
    adapter, _ = setup
    await adapter.migrate()
    source = oauth._token_file(adapter.identity)
    source.write_text(json.dumps(tokens()))
    await adapter.vault.lock()
    binding = oauth._OAuthServerBinding(**tokens()[oauth._SERVER_BINDING_KEY])
    snapshot = oauth._RefreshRecordSnapshot(
        binding, tokens()["refresh_token"], oauth._token_record_digest(tokens())
    )
    calls = {
        "load": lambda: oauth.load_tokens(adapter.identity),
        "save": lambda: oauth.save_tokens(adapter.identity, tokens("late")),
        "clear": lambda: oauth.clear_tokens(adapter.identity),
        "update": lambda: oauth._update_tokens(adapter.identity, lambda _: tokens("late")),
        "bound": lambda: oauth._load_bound_tokens(adapter.identity, binding),
        "refresh": lambda: oauth._commit_refreshed_tokens(
            adapter.identity, tokens("late"), snapshot
        ),
    }
    before = source.read_bytes()
    with pytest.raises(oauth.OAuthVaultRequiredError):
        calls[operation]()
    assert source.read_bytes() == before


@pytest.mark.parametrize("failure", ["locked", "missing", "file_missing", "corrupt", "marker"])
async def test_active_route_never_uses_restored_plaintext(setup, failure):
    adapter, _ = setup
    receipt = await adapter.migrate()
    oauth._token_file(adapter.identity).write_text(json.dumps(tokens("restored")))
    if failure == "locked":
        await adapter.vault.lock()
    elif failure == "missing":
        await adapter.vault.remove(receipt.ref, receipt.revision)
    elif failure == "file_missing":
        adapter.vault.path.unlink()
    elif failure == "corrupt":
        adapter.vault.path.write_text("corrupt encrypted envelope")
    else:
        route_path(adapter).write_text("bad marker")
    with pytest.raises(VaultError):
        await adapter.load()
    with pytest.raises(oauth.OAuthVaultRequiredError):
        oauth.load_tokens(adapter.identity)


async def test_readback_is_required_before_active_and_cleanup(setup, monkeypatch):
    adapter, _ = setup
    put = adapter.vault.put

    async def replace_written(record, *args, **kwargs):
        return await put(replace(record, value=json.dumps(tokens("wrong"))), *args, **kwargs)

    monkeypatch.setattr(adapter.vault, "put", replace_written)
    with pytest.raises(MCPOAuthMigrationError, match="read-back"):
        await adapter.migrate()
    assert json.loads(route_path(adapter).read_text())["phase"] == "pending"
    assert oauth._token_file(adapter.identity).exists()


async def test_changed_pending_source_is_retained(setup, monkeypatch):
    adapter, _ = setup

    async def stop(*args, **kwargs):
        raise RuntimeError("synthetic interruption")

    with monkeypatch.context() as patch:
        patch.setattr(adapter.vault, "put", stop)
        with pytest.raises(RuntimeError):
            await adapter.migrate()
    source = oauth._token_file(adapter.identity)
    source.write_text(json.dumps(tokens("changed")))
    before = source.read_bytes()
    with pytest.raises(MCPOAuthMigrationError, match="source changed"):
        await adapter.migrate()
    assert source.read_bytes() == before
    assert await adapter.vault.list() == ()


async def test_cleanup_preserves_changed_source(setup, monkeypatch):
    adapter, _ = setup
    cleanup = adapter._cleanup

    def change(route):
        oauth._token_file(adapter.identity).write_text(json.dumps(tokens("changed")))
        return cleanup(route)

    monkeypatch.setattr(adapter, "_cleanup", change)
    receipt = await adapter.migrate()
    assert not receipt.cleanup_complete and receipt.retained_sources == ("cache",)
    assert (await adapter.load()).tokens == tokens()
    assert "changed" in oauth._token_file(adapter.identity).read_text()


async def test_sdk_storage_reads_writes_and_retains_identity(setup, monkeypatch):
    adapter, _ = setup
    await adapter.migrate()
    sdk = MCPVaultTokenStorage(adapter, discovered_issuer=ISSUER_METADATA["issuer"])
    monkeypatch.setattr(oauth_vault.time, "time", lambda: 1_000)
    assert (await sdk.get_tokens()).access_token == tokens()["access_token"]
    client = await sdk.get_client_info()
    assert isinstance(client, OAuthClientInformationFull)
    assert client.client_secret == tokens()["client_secret"]
    assert client.issuer == ISSUER_METADATA["issuer"]
    assert str(client.redirect_uris[0]) == tokens()["redirect_uri"]
    updated = client.model_copy(update={"client_name": "synthetic-client-name"})
    await sdk.set_client_info(updated)
    await sdk.set_tokens(OAuthToken(access_token="sentinel-new", expires_in=100))
    loaded = await adapter.load()
    assert loaded.tokens["resource"] == tokens()["resource"]
    assert loaded.tokens[oauth._SERVER_BINDING_KEY] == tokens()[oauth._SERVER_BINDING_KEY]
    assert loaded.tokens["refresh_token"] == tokens()["refresh_token"]
    assert loaded.tokens["custom_metadata"] == tokens()["custom_metadata"]
    assert loaded.tokens["expires_at"] == 1_100
    assert (await sdk.get_client_info()).client_name == "synthetic-client-name"
    assert (await sdk.get_tokens()).expires_in == 100


@pytest.mark.parametrize("recreate", [False, True])
async def test_sdk_late_refresh_cannot_resurrect_deleted_credentials(setup, recreate):
    adapter, _ = setup
    await adapter.migrate()
    sdk = MCPVaultTokenStorage(adapter)
    await sdk.get_tokens()
    old = await adapter.load()
    await adapter.remove(old)
    if recreate:
        await adapter.vault.put(
            CredentialRecord(old.record.ref, old.record.value, metadata=old.record.metadata)
        )
    with pytest.raises(VaultRevisionError):
        await sdk.set_tokens(OAuthToken(access_token="sentinel-late"))
    if recreate:
        assert (await adapter.load()).tokens == tokens()
    else:
        assert await adapter.vault.list() == ()
    with pytest.raises(oauth.OAuthVaultRequiredError):
        oauth.load_tokens(adapter.identity)


async def test_sdk_competing_snapshot_cannot_overwrite_new_revision(setup):
    adapter, _ = setup
    await adapter.migrate()
    first, second = MCPVaultTokenStorage(adapter), MCPVaultTokenStorage(adapter)
    await first.get_tokens()
    await second.get_tokens()
    await first.set_tokens(OAuthToken(access_token="sentinel-winner"))
    with pytest.raises(VaultRevisionError):
        await second.set_tokens(OAuthToken(access_token="sentinel-late"))
    assert (await adapter.load()).tokens["access_token"] == "sentinel-winner"


async def test_dcr_cannot_change_issuer(setup):
    adapter, _ = setup
    await adapter.migrate()
    sdk = MCPVaultTokenStorage(adapter, discovered_issuer=ISSUER_METADATA["issuer"])
    with pytest.raises(MCPOAuthMigrationError, match="issuer"):
        await sdk.set_client_info(
            OAuthClientInformationFull(
                client_id="different", issuer="https://other.example.invalid/"
            )
        )
    assert (await adapter.load()).tokens == tokens()


async def test_locked_migration_does_not_publish_route(setup):
    adapter, _ = setup
    await adapter.vault.lock()
    with pytest.raises(VaultLockedError):
        await adapter.migrate()
    assert not route_path(adapter).exists()
    assert oauth.load_tokens(adapter.identity) == tokens()


async def test_same_server_different_resource_is_not_selected(setup):
    adapter, _ = setup
    other = identity(url="https://mcp.example.invalid/other-resource")
    oauth.save_tokens(other, tokens("other"))
    await adapter.migrate()
    assert oauth.load_tokens(other) == tokens("other")
    assert not route_path(MCPOAuthVault(other, adapter.vault)).exists()


async def test_sdk_dcr_change_cannot_rebind_existing_tokens(setup):
    adapter, _ = setup
    await adapter.migrate()
    sdk = MCPVaultTokenStorage(adapter, discovered_issuer=ISSUER_METADATA["issuer"])
    client = await sdk.get_client_info()
    with pytest.raises(MCPOAuthMigrationError, match="client changed"):
        await sdk.set_client_info(client.model_copy(update={"client_id": "new-client"}))
    assert (await adapter.load()).tokens == tokens()


async def test_corrupt_expiry_is_rejected_without_secret_in_error(setup):
    adapter, _ = setup
    invalid = {**tokens(), "expires_at": "sentinel-bad-expiry"}
    oauth.save_tokens(adapter.identity, invalid)
    with pytest.raises(MCPOAuthMigrationError) as error:
        await adapter.migrate()
    assert "sentinel" not in str(error.value)
    assert not route_path(adapter).exists()
    assert oauth.load_tokens(adapter.identity) == invalid


async def test_adapter_refuses_a_different_vault(setup, tmp_path):
    adapter, _ = setup
    await adapter.migrate()
    other = MCPOAuthVault(adapter.identity, SecretStore(tmp_path / "other/vault.enc"))
    with pytest.raises(MCPOAuthMigrationError, match="different Vault"):
        await other.load()


@pytest.mark.parametrize(
    ("expiry", "expected_seconds"),
    [
        pytest.param({"obtained_at": 800, "expires_in": 900}, 670, id="unexpired"),
        pytest.param({"obtained_at": 100, "expires_in": 800}, 0, id="expired"),
        pytest.param({"obtained_at": 1_000, "expires_in": 20}, 0, id="within-grace"),
        pytest.param({}, 0, id="missing-both"),
        pytest.param({"obtained_at": 800}, 0, id="missing-duration"),
        pytest.param({"expires_in": 900}, 0, id="missing-obtained-at"),
        pytest.param({"obtained_at": None, "expires_in": 900}, 0, id="null-obtained-at"),
        pytest.param({"obtained_at": 800, "expires_in": None}, 0, id="null-duration"),
        pytest.param(
            {"obtained_at": "sentinel-bad-time", "expires_in": 900},
            0,
            id="invalid-obtained-at",
        ),
        pytest.param({"obtained_at": float("nan"), "expires_in": 900}, 0, id="nan-obtained-at"),
        pytest.param({"obtained_at": True, "expires_in": 900}, 0, id="bool-obtained-at"),
        pytest.param(
            {"obtained_at": 800, "expires_in": "sentinel-bad-duration"},
            0,
            id="invalid-duration",
        ),
        pytest.param({"obtained_at": 800, "expires_in": float("inf")}, 0, id="infinite-duration"),
        pytest.param({"obtained_at": 800, "expires_in": True}, 0, id="bool-duration"),
    ],
)
async def test_sdk_projects_real_legacy_expiry_conservatively(
    setup, monkeypatch, expiry, expected_seconds
):
    adapter, _ = setup
    # Both legacy authorization and refresh write obtained_at + expires_in,
    # never expires_at. Keep their on-disk shape through migration.
    legacy = tokens()
    legacy.pop("obtained_at")
    legacy.pop("expires_in")
    legacy.update(expiry)
    oauth.save_tokens(adapter.identity, legacy)
    monkeypatch.setattr(oauth_vault.time, "time", lambda: 1_000)
    await adapter.migrate()
    before = (await adapter.load()).record.value
    sdk_tokens = await MCPVaultTokenStorage(adapter).get_tokens()
    assert sdk_tokens.expires_in == expected_seconds
    assert sdk_tokens.access_token == legacy["access_token"]
    assert sdk_tokens.refresh_token == legacy["refresh_token"]
    assert (await adapter.load()).record.value == before


@pytest.mark.parametrize("operation", ["migrate", "load", "sdk-client"])
async def test_actual_writer_fingerprint_contract(setup, operation):
    adapter, _ = setup
    original = tokens()
    # Exercise the production writer's output, including its hashed binding.
    assert oauth.load_tokens(adapter.identity) == original
    binding = original[oauth._SERVER_BINDING_KEY]
    assert all(len(value) == 64 for value in binding.values() if value is not None)
    assert ISSUER_METADATA["issuer"] not in json.dumps(original)
    if operation == "migrate":
        receipt = await adapter.migrate()
        assert receipt.cleanup_complete
    else:
        # Seed the encrypted side independently so load/projection failures are
        # visible even when migration itself rejects the real legacy format.
        ref = SecretRef("oauth/mcp/actual-writer-fixture")
        route = oauth_vault.MCPVaultRoute(
            1,
            adapter.identity.cache_key(),
            str(adapter.vault.path.absolute()),
            ref.uri,
            oauth._token_record_digest(original),
            phase="active",
        )
        await adapter.vault.put(
            CredentialRecord(ref, json.dumps(original), metadata=adapter._metadata(route))
        )
        with oauth._locked_token_store(adapter.identity, create=False) as store:
            oauth_vault._write_route(store, route)
    if operation == "sdk-client":
        sdk = MCPVaultTokenStorage(adapter, discovered_issuer=ISSUER_METADATA["issuer"])
        client = await sdk.get_client_info()
        assert client.issuer == ISSUER_METADATA["issuer"]
        assert client.client_id == original["client_id"]
        assert client.client_secret == original["client_secret"]
    else:
        assert (await adapter.load()).tokens == original


@pytest.mark.parametrize(
    "discovered_issuer",
    [None, "https://other.example.invalid/", "f" * 64, "https://issuer.example.invalid/#fragment"],
    ids=["undiscovered", "different-server", "hash-is-not-url", "fragment"],
)
async def test_sdk_client_projection_requires_matching_discovered_issuer(setup, discovered_issuer):
    adapter, _ = setup
    await adapter.migrate()
    sdk = MCPVaultTokenStorage(adapter, discovered_issuer=discovered_issuer)
    before = (await adapter.load()).record
    with pytest.raises(MCPOAuthMigrationError, match="issuer"):
        await sdk.get_client_info()
    assert (await adapter.load()).record == before
    # Token storage itself does not invent an issuer or perform discovery.
    assert (await sdk.get_tokens()).access_token == tokens()["access_token"]


async def test_sdk_discovered_issuer_uses_same_transport_normalization_as_writer(setup):
    adapter, _ = setup
    await adapter.migrate()
    sdk = MCPVaultTokenStorage(adapter, discovered_issuer="https://ISSUER.EXAMPLE.INVALID:443/")
    client = await sdk.get_client_info()
    assert client.issuer == ISSUER_METADATA["issuer"]
    await sdk.set_client_info(client)
    assert (await adapter.load()).tokens[oauth._SERVER_BINDING_KEY] == tokens()[
        oauth._SERVER_BINDING_KEY
    ]
    # Previously saved client-info metadata is not evidence of fresh discovery.
    with pytest.raises(MCPOAuthMigrationError, match="freshly discovered"):
        await MCPVaultTokenStorage(adapter).get_client_info()


@pytest.mark.parametrize(
    "invalid_binding",
    [
        {"authorization_server": ISSUER_METADATA["issuer"]},
        {"authorization_endpoint": "f" * 63},
        {"token_endpoint": "G" * 64},
        {"authorization_server": None},
        {"registration_endpoint": ISSUER_METADATA["registration_endpoint"]},
    ],
    ids=[
        "raw-issuer-url",
        "short-auth-hash",
        "non-hex-token-hash",
        "missing-issuer",
        "raw-registration-url",
    ],
)
async def test_storage_rejects_non_fingerprint_binding_without_publication(setup, invalid_binding):
    adapter, _ = setup
    invalid = tokens()
    invalid[oauth._SERVER_BINDING_KEY].update(invalid_binding)
    oauth.save_tokens(adapter.identity, invalid)
    with pytest.raises(MCPOAuthMigrationError, match="binding"):
        await adapter.migrate()
    assert not route_path(adapter).exists()
    assert oauth.load_tokens(adapter.identity) == invalid
    assert await adapter.vault.list() == ()


async def test_actual_writer_allows_absent_registration_endpoint(setup):
    adapter, _ = setup
    metadata = {
        key: value for key, value in ISSUER_METADATA.items() if key != "registration_endpoint"
    }
    flow = oauth.MCPOAuthFlow(
        "selected", "https://mcp.example.invalid/resource", oauth.MCPOAuthConfig(scopes=["read"])
    )
    original = oauth._bound_tokens(tokens(), flow._server_binding(metadata))
    assert original[oauth._SERVER_BINDING_KEY]["registration_endpoint"] is None
    oauth.save_tokens(adapter.identity, original)
    await adapter.migrate()
    assert (await adapter.load()).tokens == original

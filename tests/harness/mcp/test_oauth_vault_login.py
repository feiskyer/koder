"""Explicit MCP authorization publication with real encrypted Vault CAS."""

import asyncio
import json
from dataclasses import replace

import pytest
import pytest_asyncio

from koder_agent.auth.vault import CredentialRecord, SecretStore, UnlockSource, VaultRevisionError
from koder_agent.mcp import oauth, oauth_vault
from koder_agent.mcp.oauth_vault import MCPOAuthMigrationError, MCPOAuthVault
from tests.harness.mcp.test_oauth_vault import route_path, tokens
from tests.harness.mcp.test_oauth_vault import setup as setup

pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
async def login_stores(setup):
    adapter, secure = setup
    await adapter.migrate()
    reopened = SecretStore(adapter.vault.path, secure_storage=secure)
    await reopened.unlock(UnlockSource.keychain())
    try:
        yield adapter, MCPOAuthVault(adapter.identity, reopened)
    finally:
        await reopened.lock()


async def test_existing_token_survives_until_login_and_late_refresh_cannot_replace_it(
    login_stores,
):
    adapter, other = login_stores
    original = await adapter.load()
    claim = await adapter.claim_refresh(original)
    entered, release = asyncio.Event(), asyncio.Event()

    async def delayed_refresh():
        entered.set()
        await release.wait()
        return await other.complete_refresh(claim, tokens("late-refresh"))

    refresh = asyncio.create_task(delayed_refresh())
    try:
        await entered.wait()
        attempt = await adapter.begin_login()
        assert not attempt.created_pending
        assert (await other.load()).record == claim.record
        # A separately opened adapter can take the transaction lock while the
        # caller waits for authorization. No write lock spans that network wait.
        async with oauth._locked_refresh_grant(adapter.identity):
            assert (await other.load()).tokens == original.tokens
        candidate = tokens("new-authorization")
        candidate[oauth._SERVER_BINDING_KEY]["authorization_server"] = "f" * 64
        candidate["client_id"] = "new-dynamic-client"
        published = await other.complete_login(attempt, candidate)
        assert published.tokens == candidate
        assert published.record.ref == original.record.ref
        assert published.record.metadata == original.record.metadata
        assert not published.refresh_pending
        release.set()
        with pytest.raises(VaultRevisionError):
            await refresh
        assert await adapter.complete_login(attempt, tokens("replayed")) is None
        assert (await adapter.load()).record == published.record
    finally:
        release.set()
        await asyncio.gather(refresh, return_exceptions=True)


@pytest.mark.parametrize("missing", [False, True], ids=["existing", "absent"])
@pytest.mark.parametrize("interference", ["delete", "update", "delete-recreate-delete"])
async def test_late_login_cannot_overwrite_mutation_or_resurrect_delete(
    login_stores, missing, interference
):
    adapter, other = login_stores
    original = await adapter.load()
    if missing:
        await adapter.remove(original)
    attempt = await adapter.begin_login()
    assert attempt.expected_revision > 0
    assert attempt.created_pending is missing
    if missing:
        with pytest.raises(MCPOAuthMigrationError, match="login is pending"):
            await other.load()
    if interference == "update":
        await other.vault.put_record(
            CredentialRecord(
                original.record.ref,
                json.dumps(tokens("external")),
                metadata=original.record.metadata,
            ),
            expected_revision=attempt.expected_revision,
        )
    else:
        await other.vault.remove(attempt.ref, attempt.expected_revision)
        if interference == "delete-recreate-delete":
            recreated = await other.vault.put_record(
                CredentialRecord(
                    original.record.ref, original.record.value, metadata=original.record.metadata
                )
            )
            await other.vault.remove(recreated.ref, recreated.revision)
    assert await adapter.complete_login(attempt, tokens("late")) is None
    if interference == "update":
        assert (await adapter.load()).tokens == tokens("external")
    else:
        assert await adapter.vault.list() == ()


@pytest.mark.parametrize("missing", [False, True], ids=["existing", "absent"])
async def test_competing_login_nonces_and_cancel_preserve_other_owner(login_stores, missing):
    adapter, other = login_stores
    original = await adapter.load()
    if missing:
        await adapter.remove(original)
    first, second = await asyncio.gather(adapter.begin_login(), other.begin_login())
    active_nonce = json.loads(route_path(adapter).read_text())["login_nonce"]
    winner, loser = (first, second) if first.nonce == active_nonce else (second, first)
    assert winner.nonce != loser.nonce
    assert not await adapter.cancel_login(loser)
    assert await other.complete_login(loser, tokens("loser")) is None
    assert await adapter.cancel_login(winner)
    assert await other.complete_login(winner, tokens("cancelled")) is None
    if missing:
        assert winner.expected_revision > loser.expected_revision
        assert await adapter.vault.list() == ()
    else:
        assert (await other.load()).record == original.record


async def test_pending_cancel_does_not_remove_externally_replaced_record(login_stores):
    adapter, other = login_stores
    original = await adapter.load()
    await adapter.remove(original)
    attempt = await adapter.begin_login()
    external = await other.vault.put_record(
        CredentialRecord(
            original.record.ref, original.record.value, metadata=original.record.metadata
        ),
        expected_revision=attempt.expected_revision,
    )
    assert await adapter.cancel_login(attempt)
    assert (await other.load()).record == external


async def test_nonce_and_pending_revision_reopen_with_legacy_route_format(login_stores):
    adapter, other = login_stores
    path = route_path(adapter)
    legacy = json.loads(path.read_text())
    assert "login_nonce" not in legacy
    original = await other.load()
    await adapter.remove(original)
    attempt = await adapter.begin_login()
    persisted = json.loads(path.read_text())
    assert persisted == {**legacy, "login_nonce": attempt.nonce}
    assert "sentinel" not in path.read_text()
    assert b"sentinel" not in adapter.vault.path.read_bytes()
    published = await other.complete_login(attempt, tokens("reopened"))
    assert published.record.revision > attempt.expected_revision
    assert (await adapter.load()).record == published.record
    assert json.loads(path.read_text()) == legacy


@pytest.mark.parametrize("nonce", ["bad-nonce", 123])
async def test_invalid_persistent_login_nonce_fails_closed(login_stores, nonce):
    adapter, _ = login_stores
    path = route_path(adapter)
    route = json.loads(path.read_text())
    path.write_text(json.dumps({**route, "login_nonce": nonce}))
    with pytest.raises(MCPOAuthMigrationError, match="route is invalid"):
        await adapter.begin_login()


@pytest.mark.parametrize("changed", ["source_digest", "ref"])
async def test_late_login_cannot_change_route_identity(login_stores, changed):
    adapter, _ = login_stores
    original = await adapter.load()
    attempt = await adapter.begin_login()
    path = route_path(adapter)
    route = json.loads(path.read_text())
    route[changed] = "0" * 64 if changed == "source_digest" else "vault://other/record"
    path.write_text(json.dumps(route))
    assert await adapter.complete_login(attempt, tokens("late")) is None
    assert not await adapter.cancel_login(attempt)
    assert await adapter.vault.get(original.record.ref) == original.record
    assert json.loads(path.read_text()) == route


@pytest.mark.parametrize(
    "invalid",
    ["client-only", "binding", "access-type", "expiry", "duration", "oversize", "non-json"],
)
async def test_invalid_candidate_keeps_record_and_publication_right(login_stores, invalid):
    adapter, other = login_stores
    original = await adapter.load()
    attempt = await adapter.begin_login()
    candidate = tokens("invalid")
    if invalid == "client-only":
        del candidate["access_token"]
    elif invalid == "binding":
        candidate[oauth._SERVER_BINDING_KEY]["token_endpoint"] = "invalid-binding"
    elif invalid == "access-type":
        candidate["access_token"] = 123
    elif invalid == "expiry":
        candidate["expires_at"] = float("nan")
    elif invalid == "duration":
        candidate["expires_in"] = float("nan")
    elif invalid == "oversize":
        candidate["access_token"] = "x" * (64 * 1024)
    else:
        candidate["unexpected"] = object()
    with pytest.raises(MCPOAuthMigrationError):
        await other.complete_login(attempt, candidate)
    assert (await adapter.load()).record == original.record
    assert json.loads(route_path(adapter).read_text())["login_nonce"] == attempt.nonce
    assert (await adapter.complete_login(attempt, tokens("valid"))).tokens == tokens("valid")


@pytest.mark.parametrize("committed", [False, True], ids=["before-cas", "after-cas"])
async def test_consumed_nonce_never_replays_uncertain_publication(
    login_stores, monkeypatch, committed
):
    adapter, other = login_stores
    original = await adapter.load()
    attempt = await adapter.begin_login()
    put = adapter.vault.put_record
    calls = []

    async def interrupted(*args, **kwargs):
        calls.append(True)
        if committed:
            await put(*args, **kwargs)
        raise OSError("synthetic publication interruption")

    with monkeypatch.context() as patch:
        patch.setattr(adapter.vault, "put_record", interrupted)
        with pytest.raises(OSError, match="interruption"):
            await adapter.complete_login(attempt, tokens("new"))
        assert await adapter.complete_login(attempt, tokens("late")) is None
    assert calls == [True]
    assert not await other.cancel_login(attempt)
    assert (await other.load()).tokens == (tokens("new") if committed else original.tokens)


async def test_placeholder_interrupted_before_route_write_recovers_on_new_login(
    login_stores, monkeypatch
):
    adapter, other = login_stores
    await adapter.remove(await adapter.load())

    def interrupted(*args):
        raise OSError("synthetic route interruption")

    with monkeypatch.context() as patch:
        patch.setattr(oauth_vault, "_write_route", interrupted)
        with pytest.raises(OSError, match="interruption"):
            await adapter.begin_login()
    pending = (await other.vault.list())[0]
    with pytest.raises(MCPOAuthMigrationError, match="login is pending"):
        await other.load()
    attempt = await other.begin_login()
    assert attempt.created_pending and attempt.expected_revision > pending.revision
    assert (await adapter.complete_login(attempt, tokens("recovered"))).tokens == tokens(
        "recovered"
    )


async def test_malformed_pending_record_is_not_adopted(login_stores):
    adapter, _ = login_stores
    original = await adapter.load()
    malformed = await adapter.vault.put_record(
        replace(
            original.record, metadata={**original.record.metadata, "oauth_login_claim": "a" * 32}
        ),
        expected_revision=original.record.revision,
    )
    with pytest.raises(MCPOAuthMigrationError, match="login record"):
        await adapter.begin_login()
    assert await adapter.vault.get(malformed.ref) == malformed

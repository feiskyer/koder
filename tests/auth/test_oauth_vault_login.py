"""Explicit login publication uses one-shot route identity and real Vault CAS."""

import json
from dataclasses import replace

import pytest
import pytest_asyncio

from koder_agent.auth.oauth_session import OAuthConsumerDeniedError, ProviderOAuthConsumer
from koder_agent.auth.oauth_vault import OAuthMigrationError, ProviderOAuthVault
from koder_agent.auth.vault import CredentialRecord
from tests.auth.test_oauth_vault import setup as setup
from tests.auth.test_oauth_vault import token

pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
async def login_store(setup):
    source, vault, _ = setup
    source.save(token())
    adapter = ProviderOAuthVault(source, vault)
    await adapter.migrate("google")
    return adapter


async def test_existing_token_stays_valid_until_login_cas_then_requires_rebind(login_store):
    adapter = login_store
    old = await adapter.load("google")
    consumer = ProviderOAuthConsumer(adapter, lambda: None)
    try:
        await consumer.bind("google", origins=("https://example.invalid",))
        attempt = await adapter.begin_login("google")
        assert not attempt.created_pending
        assert (await adapter.load("google")).record == old.record
        assert (await consumer.tokens("google")).access_token == old.tokens.access_token
        result = await adapter.complete_login(attempt, token(value="new"))
        assert result.tokens.access_token == "sentinel-access-new"
        with pytest.raises(OAuthConsumerDeniedError):
            await consumer.tokens("google")
        assert await adapter.complete_login(attempt, token(value="late")) is None
        assert "sentinel" not in adapter.source.vault_route_path("google").read_text()
    finally:
        await consumer.aclose()


async def test_absent_login_survives_neither_generic_aba_nor_explicit_revoke(login_store):
    adapter = login_store
    original = await adapter.load("google")
    assert await adapter.remove(original)
    attempt = await adapter.begin_login("google")
    assert attempt.created_pending
    with pytest.raises(OAuthMigrationError, match="login is pending"):
        await adapter.load("google")
    await adapter.vault.remove(attempt.ref, attempt.expected_revision)
    recreated = await adapter.vault.put_record(
        CredentialRecord(
            original.record.ref, original.record.value, metadata=original.record.metadata
        )
    )
    await adapter.vault.remove(recreated.ref, recreated.revision)
    assert await adapter.complete_login(attempt, token(value="late")) is None
    assert await adapter.load("google") is None
    pending = await adapter.begin_login("google")
    receipt = await adapter.revoke("google")
    assert receipt.removed and receipt.cancelled_login and receipt.tokens is None
    assert await adapter.complete_login(pending, token(value="late")) is None
    assert await adapter.load("google") is None


async def test_latest_login_nonce_wins_and_cancel_only_removes_own_pending(login_store):
    adapter = login_store
    first = await adapter.begin_login("google")
    second = await adapter.begin_login("google")
    assert not await adapter.cancel_login(first)
    assert await adapter.complete_login(first, token(value="first")) is None
    assert (
        await adapter.complete_login(second, token(value="second"))
    ).tokens.access_token.endswith("second")
    removed = await adapter.revoke("google")
    assert removed.tokens.access_token.endswith("second")
    first = await adapter.begin_login("google")
    second = await adapter.begin_login("google")
    assert second.expected_revision > first.expected_revision
    assert not await adapter.cancel_login(first)
    assert await adapter.cancel_login(second)
    assert await adapter.load("google") is None


async def test_consumed_nonce_does_not_replay_failed_publication(login_store, monkeypatch):
    adapter = login_store
    attempt = await adapter.begin_login("google")
    original = adapter.vault.put_record
    calls = []

    async def fail(*args, **kwargs):
        calls.append(True)
        raise OSError("synthetic interrupted publication")

    with monkeypatch.context() as patch:
        patch.setattr(adapter.vault, "put_record", fail)
        with pytest.raises(OSError, match="interrupted"):
            await adapter.complete_login(attempt, token(value="new"))
        assert await adapter.complete_login(attempt, token(value="new")) is None
    assert len(calls) == 1
    assert (await adapter.load("google")).tokens.access_token == "sentinel-access-old"
    again = await adapter.begin_login("google")
    assert (
        await adapter.complete_login(again, token(value="new"))
    ).record.revision > attempt.expected_revision
    assert adapter.vault.put_record == original


async def test_pending_record_left_before_nonce_write_is_recovered_by_new_login(
    login_store, monkeypatch
):
    from koder_agent.auth import oauth_vault

    adapter = login_store
    assert await adapter.remove(await adapter.load("google"))

    def interrupted(*args):
        raise OSError("synthetic route publication interruption")

    with monkeypatch.context() as patch:
        patch.setattr(oauth_vault, "_write_route", interrupted)
        with pytest.raises(OSError, match="interruption"):
            await adapter.begin_login("google")
    with pytest.raises(OAuthMigrationError, match="login is pending"):
        await adapter.load("google")
    attempt = await adapter.begin_login("google")
    assert (
        await adapter.complete_login(attempt, token(value="recovered"))
    ).tokens.access_token.endswith("recovered")


async def test_login_ticket_cannot_rebind_changed_route_identity(login_store):
    adapter = login_store
    attempt = await adapter.begin_login("google")
    path = adapter.source.vault_route_path("google")
    route = json.loads(path.read_text())
    route["source_digest"] = "0" * 64
    path.write_text(json.dumps(route))
    assert await adapter.complete_login(attempt, token(value="new")) is None
    assert not await adapter.cancel_login(attempt)


async def test_invalid_login_result_preserves_previous_credential_and_publication_right(
    login_store,
):
    adapter = login_store
    before = await adapter.load("google")
    attempt = await adapter.begin_login("google")
    with pytest.raises(TypeError, match="finite"):
        await adapter.complete_login(
            attempt, replace(token(value="invalid"), expires_at=float("nan"))
        )
    assert (await adapter.load("google")).record == before.record
    route = json.loads(adapter.source.vault_route_path("google").read_text())
    assert route["login_nonce"] == attempt.nonce
    assert await adapter.cancel_login(attempt)

"""Controlled Provider continuation uses exact facts over real verified TLS."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest

from koder_agent.auth.oauth_session import (
    OAuthConsumerDeniedError,
    OAuthRefreshUncertainError,
    ProviderOAuthConsumer,
    oauth_client_session,
)
from koder_agent.auth.oauth_vault import _read_route, _write_route
from koder_agent.auth.vault import CredentialRecord, SecretStore, UnlockSource, VaultError
from tests.auth.test_oauth_vault_lineage import active, grants
from tests.auth.test_oauth_vault_refresh import intercept_refresh_connection, tokens
from tests.auth.test_oauth_vault_refresh import server as server
from tests.auth.test_oauth_vault_refresh import setup as setup

pytestmark = [pytest.mark.asyncio, pytest.mark.parametrize("server", [True], indirect=True)]


async def assert_retired(consumer):
    with pytest.raises(OAuthConsumerDeniedError):
        await consumer.tokens("google")
    assert consumer._watcher is None or consumer._watcher.done()
    assert not consumer._sessions and not consumer._close_tasks


async def call_userinfo(consumer, server):
    with consumer.scope():
        token = await consumer.tokens("google")
        async with oauth_client_session("google", token.access_token) as client:
            async with client.get(
                server.base + "/userinfo", headers={"Authorization": f"Bearer {token.access_token}"}
            ) as response:
                assert response.status == 200
                assert (await response.json())["email"] == "synthetic@example.invalid"


async def test_checkpoint_closes_old_stream_without_reopening_model_admission(
    setup, server, monkeypatch
):
    adapter, old, _clock = await active(setup, server, monkeypatch)
    original = old._bindings["google"]
    successor = ProviderOAuthConsumer(adapter, lambda: None)
    blocked_load = AsyncMock(side_effect=AssertionError("checkpoint or exact bind loaded latest"))
    monkeypatch.setattr(adapter, "load", blocked_load)
    try:
        with old.scope():
            async with oauth_client_session("google", original.tokens.access_token) as client:
                async with client.get(
                    server.base + "/slow",
                    headers={"Authorization": f"Bearer {original.tokens.access_token}"},
                ) as response:
                    assert await response.content.readline() == b"first\n"

                    def model_gate_closed():
                        raise PermissionError("controlled transition has closed the model gate")

                    old.check_owner = model_gate_closed
                    checkpoints = await old.checkpoint_and_close()
                    assert client.closed and checkpoints["google"] == original
        await assert_retired(old)
        assert await old.checkpoint_and_close() == checkpoints
        await successor.bind(
            "google", origins=(server.base,), expected_snapshot=checkpoints["google"]
        )
        await call_userinfo(successor, server)
        blocked_load.assert_not_awaited()
        assert server.tls
    finally:
        server.stream_release.set()
        await old.aclose()
        await successor.aclose()


@pytest.mark.parametrize("shared", [False, True])
async def test_sent_rotation_is_checkpointed_after_its_owner_closes(
    setup, server, monkeypatch, shared
):
    adapter, old, clock = await active(setup, server, monkeypatch)
    peer = ProviderOAuthConsumer(adapter, lambda: None) if shared else None
    if peer is not None:
        await peer.bind("google", origins=(server.base,))
    fresh = ProviderOAuthConsumer(adapter, lambda: None)
    previous = old._bindings["google"]
    clock.now += 90
    server.token_release.clear()
    work = asyncio.create_task(old.tokens("google"))
    checkpoint = None
    try:
        await asyncio.wait_for(server.token_started.wait(), 3)
        flight = old._refreshing["google"]
        if peer is not None:
            assert peer._refreshing["google"] is flight
        checkpoint = asyncio.create_task(old.checkpoint_and_close())
        await asyncio.sleep(0)
        assert old._revoked and not checkpoint.done()
        server.token_release.set()
        saved = (await checkpoint)["google"]
        with pytest.raises(OAuthConsumerDeniedError):
            await work
        assert saved == flight.settled.successor
        assert flight.settled.previous_revision == previous.record.revision
        assert flight.settled.claim_revision == flight.claim.record.revision
        assert not saved.refresh_pending and len(grants(server)) == 1
        await assert_retired(old)
        if peer is not None:
            assert (await peer.tokens("google")).access_token == saved.tokens.access_token
        await fresh.bind("google", origins=(server.base,), expected_snapshot=saved)
        await call_userinfo(fresh, server)
        assert len(grants(server)) == 1
    finally:
        server.token_release.set()
        await asyncio.gather(work, *([checkpoint] if checkpoint else []), return_exceptions=True)
        await old.aclose()
        await fresh.aclose()
        if peer is not None:
            await peer.aclose()


async def test_prewrite_cancellation_returns_actual_cas_receipt(setup, server, monkeypatch):
    adapter, old, clock = await active(setup, server, monkeypatch)
    previous = old._bindings["google"]
    connected, release = asyncio.Event(), asyncio.Event()

    async def hold_connection():
        connected.set()
        await release.wait()

    intercept_refresh_connection(monkeypatch, hold_connection)
    receipts = []
    cancel = adapter.cancel_refresh

    async def record_cancel(claim):
        result = await cancel(claim)
        receipts.append(result)
        return result

    monkeypatch.setattr(adapter, "cancel_refresh", record_cancel)
    clock.now += 90
    work = asyncio.create_task(old.tokens("google"))
    checkpoint = None
    fresh = ProviderOAuthConsumer(adapter, lambda: None)
    try:
        await asyncio.wait_for(connected.wait(), 3)
        checkpoint = asyncio.create_task(old.checkpoint_and_close())
        await asyncio.sleep(0)
        assert old._revoked
        release.set()
        saved = (await checkpoint)["google"]
        with pytest.raises(OAuthConsumerDeniedError):
            await work
        assert receipts == [saved] and saved.record.value == previous.record.value
        assert saved.record.revision != previous.record.revision and not saved.refresh_pending
        assert grants(server) == []
        await fresh.bind("google", origins=(server.base,), expected_snapshot=saved)
        assert len(grants(server)) == 1
        await call_userinfo(fresh, server)
    finally:
        release.set()
        await asyncio.gather(work, *([checkpoint] if checkpoint else []), return_exceptions=True)
        await old.aclose()
        await fresh.aclose()


async def test_unknown_sent_rotation_has_no_checkpoint_and_never_replays(
    setup, server, monkeypatch
):
    adapter, old, clock = await active(setup, server, monkeypatch)
    clock.now += 90
    server.drop_token = True
    server.token_release.clear()
    work = asyncio.create_task(old.tokens("google"))
    checkpoint = None
    fresh = ProviderOAuthConsumer(adapter, lambda: None)
    try:
        await asyncio.wait_for(server.token_started.wait(), 3)
        checkpoint = asyncio.create_task(old.checkpoint_and_close())
        await asyncio.sleep(0)
        server.token_release.set()
        with pytest.raises(OAuthRefreshUncertainError):
            await checkpoint
        with pytest.raises(OAuthRefreshUncertainError):
            await old.checkpoint_and_close()
        await asyncio.gather(work, return_exceptions=True)
        assert (await adapter.load("google")).refresh_pending
        with pytest.raises(OAuthRefreshUncertainError):
            await fresh.bind("google", origins=(server.base,))
        assert len(grants(server)) == 1
    finally:
        server.token_release.set()
        await asyncio.gather(work, *([checkpoint] if checkpoint else []), return_exceptions=True)
        await old.aclose()
        await fresh.aclose()


@pytest.mark.parametrize("change", ["replace", "delete-recreate", "route", "checkpoint"])
async def test_external_change_cannot_be_adopted_by_exact_bind(setup, server, monkeypatch, change):
    adapter, old, _clock = await active(setup, server, monkeypatch)
    expected = (await old.checkpoint_and_close())["google"]
    other = SecretStore(adapter.vault.path, secure_storage=setup[2])
    await other.unlock(UnlockSource.keychain())
    fresh = ProviderOAuthConsumer(adapter, lambda: None)
    try:
        if change == "route":
            route = _read_route(adapter.source, "google")
            _write_route(adapter.source, replace(route, source_digest="a" * 64))
        elif change == "checkpoint":
            expected = replace(expected, record=replace(expected.record, value="different"))
        else:
            if change == "delete-recreate":
                await other.remove(expected.record.ref, expected.record.revision)
            await other.put_record(
                CredentialRecord(
                    expected.record.ref, expected.record.value, metadata=expected.record.metadata
                ),
                expected_revision=expected.record.revision if change == "replace" else None,
            )
        with pytest.raises(VaultError):
            await fresh.bind("google", origins=(server.base,), expected_snapshot=expected)
        assert server.requests == []
    finally:
        await old.aclose()
        await fresh.aclose()
        await other.lock()


async def test_continued_consumer_can_rotate_twice_without_pinning_future_loads(
    setup, server, monkeypatch
):
    adapter, old, clock = await active(setup, server, monkeypatch)
    expected = (await old.checkpoint_and_close())["google"]
    fresh = ProviderOAuthConsumer(adapter, lambda: None)
    load = AsyncMock(wraps=adapter.load)
    monkeypatch.setattr(adapter, "load", load)
    try:
        await fresh.bind("google", origins=(server.base,), expected_snapshot=expected)
        load.assert_not_awaited()
        clock.now += 90
        first = await fresh.tokens("google")
        first_revision = fresh._bindings["google"].record.revision
        clock.now += 3590
        second = await fresh.tokens("google")
        assert fresh._bindings["google"].record.revision > first_revision
        assert first.access_token == second.access_token
        assert [item["body"]["refresh_token"] for item in grants(server)] == [
            "fixture-old-refresh",
            "fixture-fresh-refresh",
        ]
        assert load.await_count == 2
        await call_userinfo(fresh, server)
    finally:
        await old.aclose()
        await fresh.aclose()


async def test_cancelling_checkpoint_still_joins_and_preserves_its_receipt(
    setup, server, monkeypatch
):
    _adapter, old, clock = await active(setup, server, monkeypatch)
    clock.now += 90
    server.token_release.clear()
    work = asyncio.create_task(old.tokens("google"))
    checkpoint = None
    try:
        await asyncio.wait_for(server.token_started.wait(), 3)
        checkpoint = asyncio.create_task(old.checkpoint_and_close())
        await asyncio.sleep(0)
        checkpoint.cancel()
        await asyncio.sleep(0)
        checkpoint.cancel()
        await asyncio.sleep(0)
        assert not checkpoint.done() and old._revoked
        server.token_release.set()
        with pytest.raises(asyncio.CancelledError):
            await checkpoint
        saved = await old.checkpoint_and_close()
        assert saved["google"].tokens.refresh_token == "fixture-fresh-refresh"
        assert old._checkpoint_task.done()
        await assert_retired(old)
        await asyncio.gather(work, return_exceptions=True)
    finally:
        server.token_release.set()
        await asyncio.gather(work, *([checkpoint] if checkpoint else []), return_exceptions=True)
        await old.aclose()


async def test_revoked_consumer_cannot_checkpoint_stale_bindings(setup, server, monkeypatch):
    _adapter, old, _clock = await active(setup, server, monkeypatch)
    old.revoke()
    try:
        with pytest.raises(OAuthConsumerDeniedError):
            await old.checkpoint_and_close()
        assert server.requests == []
    finally:
        await old.aclose()


async def test_start_checkpoint_captures_multiple_consumers_before_any_await(
    setup, server, monkeypatch
):
    adapter, first, _clock = await active(setup, server, monkeypatch)
    second = ProviderOAuthConsumer(adapter, lambda: None)
    await second.bind("google", origins=(server.base,))

    def gate_closed():
        raise PermissionError("the shared model gate is closed for the transition")

    first.check_owner = second.check_owner = gate_closed
    blocked = AsyncMock(side_effect=AssertionError("metadata/start_checkpoint read secret"))
    monkeypatch.setattr(adapter.vault, "get", blocked)
    assert first.bound_providers == second.bound_providers == {"google"}
    tasks = [consumer.start_checkpoint() for consumer in (first, second)]
    assert all(consumer._revoked for consumer in (first, second))
    assert first.bound_providers == second.bound_providers == frozenset()
    assert first.start_checkpoint() is tasks[0]
    try:
        checkpoints = await asyncio.gather(*tasks)
        assert checkpoints[0] == checkpoints[1]
        assert server.requests == []
        blocked.assert_not_awaited()
        await assert_retired(first)
        await assert_retired(second)
    finally:
        await first.aclose()
        await second.aclose()


async def test_expired_exact_peers_restore_before_shared_refresh_and_keep_rotating(
    setup, server, monkeypatch
):
    adapter, old, clock = await active(setup, server, monkeypatch)
    clock.now += 130
    expected = (await old.checkpoint_and_close())["google"]
    first = ProviderOAuthConsumer(adapter, lambda: None)
    second = ProviderOAuthConsumer(adapter, lambda: None)
    work = []
    try:
        for consumer in (first, second):
            await consumer.bind(
                "google", origins=(server.base,), expected_snapshot=expected, defer_refresh=True
            )
        assert server.requests == []
        server.token_release.clear()
        work.append(asyncio.create_task(first.tokens("google")))
        await asyncio.wait_for(server.token_started.wait(), 3)
        work.append(asyncio.create_task(second.tokens("google")))
        await asyncio.sleep(0)
        assert first._refreshing["google"] is second._refreshing["google"]
        server.token_release.set()
        results = await asyncio.gather(*work)
        assert results[0].access_token == results[1].access_token
        revisions = [first._bindings["google"].record.revision]
        for _ in range(2):
            clock.now += 3590
            assert (await first.tokens("google")).access_token == results[0].access_token
            assert (await second.tokens("google")).access_token == results[0].access_token
            revisions.append(first._bindings["google"].record.revision)
        assert revisions[0] < revisions[1] < revisions[2]
        assert [item["body"]["refresh_token"] for item in grants(server)] == [
            "fixture-old-refresh",
            "fixture-fresh-refresh",
            "fixture-fresh-refresh",
        ]
        await call_userinfo(first, server)
    finally:
        server.token_release.set()
        await asyncio.gather(*work, return_exceptions=True)
        await old.aclose()
        await first.aclose()
        await second.aclose()


async def test_deferred_bind_never_accepts_an_unsettled_claim(setup, server, monkeypatch):
    adapter, old, _clock = await active(setup, server, monkeypatch)
    claim = await adapter.claim_refresh(old._bindings["google"])
    fresh = ProviderOAuthConsumer(adapter, lambda: None)
    try:
        with pytest.raises(OAuthRefreshUncertainError):
            await fresh.bind(
                "google", origins=(server.base,), expected_snapshot=claim, defer_refresh=True
            )
        assert server.requests == []
    finally:
        await old.aclose()
        await fresh.aclose()


async def test_invalid_provider_is_absent_from_metadata_and_checkpoint(setup, server, monkeypatch):
    adapter, old, _clock = await active(setup, server, monkeypatch)
    adapter.source.save(tokens("claude", fresh=True))
    await adapter.migrate("claude")
    await old.bind("claude", origins=(server.base,))
    assert old.bound_providers == {"google", "claude"}
    previous = old._bindings["google"]
    await adapter.vault.remove(previous.record.ref, previous.record.revision)
    assert old.bound_providers == {"claude"}
    try:
        assert set(await old.checkpoint_and_close()) == {"claude"}
        assert not old.bound_providers
        assert server.requests == []
    finally:
        await old.aclose()


async def test_checkpoint_preserves_cas_fact_but_cannot_adopt_a_later_external_write(
    setup, server, monkeypatch
):
    adapter, old, clock = await active(setup, server, monkeypatch)
    other = SecretStore(adapter.vault.path, secure_storage=setup[2])
    await other.unlock(UnlockSource.keychain())
    complete = adapter.complete_refresh
    receipts = []

    async def replace_after_cas(claim, fresh):
        receipt = await complete(claim, fresh)
        receipts.append(receipt)
        await other.put_record(
            CredentialRecord(
                receipt.record.ref, receipt.record.value, metadata=receipt.record.metadata
            ),
            receipt.record.revision,
        )
        return receipt

    monkeypatch.setattr(adapter, "complete_refresh", replace_after_cas)
    clock.now += 90
    server.token_release.clear()
    work = asyncio.create_task(old.tokens("google"))
    checkpoint = None
    new = ProviderOAuthConsumer(adapter, lambda: None)
    try:
        await asyncio.wait_for(server.token_started.wait(), 3)
        checkpoint = asyncio.create_task(old.checkpoint_and_close())
        await asyncio.sleep(0)
        server.token_release.set()
        expected = (await checkpoint)["google"]
        assert receipts == [expected]
        with pytest.raises(VaultError):
            await new.bind("google", origins=(server.base,), expected_snapshot=expected)
        assert len(grants(server)) == 1
    finally:
        server.token_release.set()
        await asyncio.gather(work, *([checkpoint] if checkpoint else []), return_exceptions=True)
        await old.aclose()
        await new.aclose()
        await other.lock()

"""Only a proven rotating grant may advance a live consumer's revision."""

from __future__ import annotations

import asyncio
import time
from dataclasses import replace
from types import SimpleNamespace

import pytest
from filelock import FileLock

from koder_agent.agentic.agent import RetryingLitellmModel
from koder_agent.auth import client_integration, oauth_session, providers
from koder_agent.auth.oauth_session import (
    OAuthConsumerDeniedError,
    OAuthRefreshUncertainError,
    ProviderOAuthConsumer,
    oauth_client_session,
)
from koder_agent.auth.oauth_vault import ProviderOAuthVault
from koder_agent.auth.vault import CredentialRecord, SecretStore, UnlockSource, VaultError
from tests.auth.providers.test_stream_usage import HANDLERS, MODELS, _wrapper_call_args
from tests.auth.providers.test_stream_usage import sdk_logging as sdk_logging
from tests.auth.providers.test_stream_usage import sdk_state as sdk_state
from tests.auth.providers.test_stream_usage import (
    unexpected_native_calls as unexpected_native_calls,
)
from tests.auth.test_oauth_vault_refresh import intercept_refresh_connection, tokens
from tests.auth.test_oauth_vault_refresh import server as server
from tests.auth.test_oauth_vault_refresh import setup as setup

pytestmark = pytest.mark.asyncio


async def active(setup, server, monkeypatch, provider="google"):
    source, vault, _ = setup
    clock = SimpleNamespace(now=time.time())
    source.save(replace(tokens(provider), expires_at=int((clock.now + 120) * 1000)))
    adapter = ProviderOAuthVault(source, vault)
    await adapter.migrate(provider)
    monkeypatch.setattr(client_integration, "get_token_storage", lambda: source)
    consumer = ProviderOAuthConsumer(adapter, lambda: None)
    await consumer.bind(provider, origins=(server.base,))
    assert server.requests == []  # The explicitly bound token is not near expiry yet.
    monkeypatch.setattr("koder_agent.auth.base.time.time", lambda: clock.now)
    return adapter, consumer, clock


async def sdk_request(consumer, provider, *, stream=False):
    with consumer.scope():
        model = RetryingLitellmModel(model=MODELS[provider], context_window=200_000)
        if stream:
            events = [event async for event in model.stream_response(**_wrapper_call_args())]
            assert events[-1].type == "response.completed"
            return events[-1].response
        return await model.get_response(**_wrapper_call_args())


def grants(server):
    return [request for request in server.requests if request["path"].startswith("/token/")]


@pytest.mark.parametrize("provider", ["google", "claude", "chatgpt", "antigravity"])
@pytest.mark.parametrize("stream", [False, True])
async def test_live_sdk_request_refreshes_near_expiry_without_rebinding(
    setup, server, monkeypatch, sdk_state, provider, stream
):
    adapter, consumer, clock = await active(setup, server, monkeypatch, provider)
    monkeypatch.setattr(providers, f"_{provider}_oauth_llm", HANDLERS[provider]())
    previous = await adapter.load(provider)
    clock.now += 90
    try:
        result = await sdk_request(consumer, provider, stream=stream)
        assert result.usage.input_tokens > 0
        current = await adapter.load(provider)
        assert current.record.revision > previous.record.revision
        assert not current.refresh_pending
        assert (await consumer.tokens(provider)).access_token == tokens(
            provider, fresh=True
        ).access_token
        assert len(grants(server)) == 1
        assert grants(server)[0]["body"]["refresh_token"] == "fixture-old-refresh"
        model_requests = [r for r in server.requests if r["path"].startswith(f"/model/{provider}")]
        assert model_requests and all(
            r["auth"] == f"Bearer {tokens(provider, fresh=True).access_token}"
            for r in model_requests
        )
    finally:
        await consumer.aclose()


@pytest.mark.parametrize("provider", ["google", "claude"])
async def test_shared_active_refresh_survives_claim_watch_and_owner_revocation(
    setup, server, monkeypatch, sdk_state, provider
):
    adapter, first, clock = await active(setup, server, monkeypatch, provider)
    monkeypatch.setattr(providers, f"_{provider}_oauth_llm", HANDLERS[provider]())
    other = SecretStore(adapter.vault.path, secure_storage=setup[2])
    await other.unlock(UnlockSource.keychain())
    peer_adapter = ProviderOAuthVault(adapter.source, other)
    second = ProviderOAuthConsumer(peer_adapter, lambda: None)
    passive = ProviderOAuthConsumer(peer_adapter, lambda: None)
    await second.bind(provider, origins=(server.base,))
    await passive.bind(provider, origins=(server.base,))
    clock.now += 90
    server.token_release.clear()
    task_a = asyncio.create_task(sdk_request(first, provider))
    task_b = None
    try:
        await asyncio.wait_for(server.token_started.wait(), 3)
        task_b = asyncio.create_task(sdk_request(second, provider, stream=True))
        await asyncio.sleep(1.15)  # Both independent-store watchers observe the pending claim.
        first.revoke()
        server.token_release.set()
        with pytest.raises(Exception):
            await task_a
        assert (await task_b).usage.input_tokens > 0
        assert len(grants(server)) == 1
        assert (await passive.tokens(provider)).access_token == tokens(
            provider, fresh=True
        ).access_token
        with pytest.raises(OAuthConsumerDeniedError):
            await first.tokens(provider)
    finally:
        server.token_release.set()
        await asyncio.gather(task_a, *([task_b] if task_b else []), return_exceptions=True)
        await first.aclose()
        await second.aclose()
        await passive.aclose()
        await other.lock()


async def test_all_cancelled_live_waiters_still_preserve_a_sent_rotation(
    setup, server, monkeypatch, sdk_state
):
    adapter, first, clock = await active(setup, server, monkeypatch)
    second = ProviderOAuthConsumer(adapter, lambda: None)
    await second.bind("google", origins=(server.base,))
    monkeypatch.setattr(providers, "_google_oauth_llm", HANDLERS["google"]())
    clock.now += 90
    server.token_release.clear()
    calls = [
        asyncio.create_task(sdk_request(first, "google")),
        asyncio.create_task(sdk_request(second, "google")),
    ]
    try:
        await asyncio.wait_for(server.token_started.wait(), 3)
        for task in calls:
            task.cancel()
        first.revoke()
        second.revoke()
        server.token_release.set()
        for task in calls:
            with pytest.raises(asyncio.CancelledError):
                await task
        current = await adapter.load("google")
        assert current.tokens.refresh_token == "fixture-fresh-refresh"
        assert not current.refresh_pending
        assert len(grants(server)) == 1
        assert not any(r["path"].startswith("/model/") for r in server.requests)
    finally:
        server.token_release.set()
        await asyncio.gather(*calls, return_exceptions=True)
        await first.aclose()
        await second.aclose()


@pytest.mark.parametrize("mutation", ["same-bytes", "delete", "delete-recreate", "cleared-claim"])
async def test_external_mutation_is_not_a_refresh_successor(setup, server, monkeypatch, mutation):
    adapter, consumer, clock = await active(setup, server, monkeypatch)
    other = SecretStore(adapter.vault.path, secure_storage=setup[2])
    await other.unlock(UnlockSource.keychain())
    external = ProviderOAuthVault(adapter.source, other)
    old = await external.load("google")
    try:
        if mutation == "same-bytes":
            await other.put(
                CredentialRecord(old.record.ref, old.record.value, metadata=old.record.metadata),
                old.record.revision,
            )
        elif mutation == "cleared-claim":
            claim = await external.claim_refresh(old)
            assert await external.replace(claim, claim.tokens)
        else:
            assert await external.remove(old)
            if mutation == "delete-recreate":
                await other.put(
                    CredentialRecord(old.record.ref, old.record.value, metadata=old.record.metadata)
                )
        clock.now += 90
        with consumer.scope(), pytest.raises(OAuthConsumerDeniedError):
            await client_integration.async_get_oauth_token("google")
        assert grants(server) == []
    finally:
        await consumer.aclose()
        await other.lock()


async def test_external_write_after_successor_commit_cannot_be_adopted(setup, server, monkeypatch):
    adapter, consumer, clock = await active(setup, server, monkeypatch)
    other = SecretStore(adapter.vault.path, secure_storage=setup[2])
    await other.unlock(UnlockSource.keychain())
    complete = adapter.complete_refresh
    observed = []

    async def compete(claim, fresh):
        receipt = await complete(claim, fresh)
        replacement = await other.put_record(
            CredentialRecord(
                receipt.record.ref, receipt.record.value, metadata=receipt.record.metadata
            ),
            receipt.record.revision,
        )
        observed.append((receipt.record.revision, replacement.revision))
        return receipt

    monkeypatch.setattr(adapter, "complete_refresh", compete)
    clock.now += 90
    try:
        with consumer.scope(), pytest.raises((OAuthConsumerDeniedError, VaultError)):
            await client_integration.async_get_oauth_token("google")
        assert len(grants(server)) == 1
        assert observed[0][0] < observed[0][1]
        with consumer.scope(), pytest.raises(OAuthConsumerDeniedError):
            await client_integration.async_get_oauth_token("google")
        assert len(grants(server)) == 1
    finally:
        await consumer.aclose()
        await other.lock()


async def test_an_expired_live_binding_can_refresh_after_the_watcher_closes_old_use(
    setup, server, monkeypatch, sdk_state
):
    adapter, consumer, clock = await active(setup, server, monkeypatch)
    monkeypatch.setattr(providers, "_google_oauth_llm", HANDLERS["google"]())
    clock.now += 130
    try:
        await asyncio.sleep(1.15)
        assert (await sdk_request(consumer, "google")).usage.input_tokens > 0
        assert not (await adapter.load("google")).refresh_pending
        assert len(grants(server)) == 1
    finally:
        await consumer.aclose()


async def test_two_live_rotations_follow_cas_lineage_even_with_identical_successor_bytes(
    setup, server, monkeypatch, sdk_state
):
    adapter, consumer, clock = await active(setup, server, monkeypatch)
    monkeypatch.setattr(providers, "_google_oauth_llm", HANDLERS["google"]())
    clock.now += 90
    try:
        await sdk_request(consumer, "google")
        first = await adapter.load("google")
        clock.now += 3590
        await sdk_request(consumer, "google", stream=True)
        second = await adapter.load("google")
        assert second.record.revision > first.record.revision
        assert second.tokens.access_token == first.tokens.access_token
        assert [r["body"]["refresh_token"] for r in grants(server)] == [
            "fixture-old-refresh",
            "fixture-fresh-refresh",
        ]
    finally:
        await consumer.aclose()


async def test_refresh_never_broadens_a_peer_consumers_origins(setup, server, monkeypatch):
    adapter, first, clock = await active(setup, server, monkeypatch)
    second = ProviderOAuthConsumer(adapter, lambda: None)
    await second.bind("google", origins=("https://different.invalid",))
    clock.now += 90
    try:
        with first.scope():
            fresh = await client_integration.async_get_oauth_token("google")
        assert (await second.tokens("google")).access_token == fresh.access_token
        with second.scope(), pytest.raises(OAuthConsumerDeniedError):
            async with oauth_client_session("google", fresh.access_token) as session:
                await session.get(
                    server.base + "/slow", headers={"Authorization": f"Bearer {fresh.access_token}"}
                )
        assert not any(r["path"] == "/slow" for r in server.requests)
    finally:
        await first.aclose()
        await second.aclose()


async def test_active_rotation_failure_never_replays_the_old_grant(setup, server, monkeypatch):
    adapter, consumer, clock = await active(setup, server, monkeypatch)
    clock.now += 90
    server.drop_token = True
    try:
        with consumer.scope(), pytest.raises(OAuthRefreshUncertainError):
            await client_integration.async_get_oauth_token("google")
        assert (await adapter.load("google")).refresh_pending
        with consumer.scope(), pytest.raises(OAuthConsumerDeniedError):
            await client_integration.async_get_oauth_token("google")
        assert len(grants(server)) == 1
    finally:
        await consumer.aclose()


async def test_vault_lock_failure_during_a_valid_flight_invalidates_every_participant(
    setup, server, monkeypatch
):
    adapter, first, clock = await active(setup, server, monkeypatch)
    second = ProviderOAuthConsumer(adapter, lambda: None)
    await second.bind("google", origins=(server.base,))
    clock.now += 90
    server.token_release.clear()

    async def acquire():
        with first.scope():
            return await client_integration.async_get_oauth_token("google")

    work = asyncio.create_task(acquire())
    lease = FileLock(str(adapter.vault.path.parent / ".vault.lock"), timeout=0, thread_local=False)
    try:
        await asyncio.wait_for(server.token_started.wait(), 3)
        lease.acquire()
        server.token_release.set()
        with pytest.raises(OAuthRefreshUncertainError):
            await asyncio.wait_for(work, 8)
    finally:
        lease.release()
        server.token_release.set()
        await asyncio.gather(work, return_exceptions=True)
    try:
        assert (await adapter.load("google")).refresh_pending
        for consumer in (first, second):
            with (
                consumer.scope(),
                pytest.raises((OAuthConsumerDeniedError, OAuthRefreshUncertainError)),
            ):
                await client_integration.async_get_oauth_token("google")
        assert len(grants(server)) == 1
        assert not any(r["path"].startswith("/model/") for r in server.requests)
    finally:
        await first.aclose()
        await second.aclose()


async def test_cancelling_one_waiter_keeps_another_waiter_for_the_same_consumer(
    setup, server, monkeypatch
):
    adapter, consumer, clock = await active(setup, server, monkeypatch)
    clock.now += 90
    connected, release = asyncio.Event(), asyncio.Event()
    second_started, cancellation_joined = asyncio.Event(), asyncio.Event()

    async def hold_connection():
        connected.set()
        await release.wait()

    original_join = oauth_session.await_owned_task

    async def observe_cancellation_join(task):
        cancellation_joined.set()
        return await original_join(task)

    async def second_request():
        second_started.set()
        return await consumer.tokens("google")

    intercept_refresh_connection(monkeypatch, hold_connection)
    monkeypatch.setattr(oauth_session, "await_owned_task", observe_cancellation_join)
    first = asyncio.create_task(consumer.tokens("google"))
    second = None
    try:
        await asyncio.wait_for(connected.wait(), 3)
        second = asyncio.create_task(second_request())
        await asyncio.wait_for(second_started.wait(), 3)
        first.cancel()
        await asyncio.wait_for(cancellation_joined.wait(), 3)
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await first
        fresh = await second
        assert fresh.access_token == tokens("google", fresh=True).access_token
        assert len(grants(server)) == 1
        assert not (await adapter.load("google")).refresh_pending
    finally:
        release.set()
        await asyncio.gather(first, *([second] if second else []), return_exceptions=True)
        await consumer.aclose()


async def test_pending_refresh_does_not_block_other_provider_idle_stream_revocation(
    setup, server, monkeypatch
):
    adapter, consumer, clock = await active(setup, server, monkeypatch)
    adapter.source.save(tokens("claude", fresh=True))
    await adapter.migrate("claude")
    await consumer.bind("claude", origins=(server.base,))
    other = SecretStore(adapter.vault.path, secure_storage=setup[2])
    await other.unlock(UnlockSource.keychain())
    work = None
    try:
        with consumer.scope():
            access = (await consumer.tokens("claude")).access_token
            async with oauth_client_session("claude", access) as session:
                async with session.get(
                    server.base + "/slow", headers={"Authorization": f"Bearer {access}"}
                ) as response:
                    assert await response.content.readline() == b"first\n"
                    clock.now += 90
                    server.token_release.clear()
                    work = asyncio.create_task(consumer.tokens("google"))
                    await asyncio.wait_for(server.token_started.wait(), 3)
                    await asyncio.sleep(1.15)
                    external = ProviderOAuthVault(adapter.source, other)
                    assert await external.remove(await external.load("claude"))
                    async with asyncio.timeout(2.5):
                        while not session.closed:
                            await asyncio.sleep(0.02)
                    assert not work.done()
                    assert not server.token_release.is_set()
                    assert session.closed
    finally:
        server.token_release.set()
        server.stream_release.set()
        if work is not None:
            await asyncio.gather(work, return_exceptions=True)
        await consumer.aclose()
        await other.lock()

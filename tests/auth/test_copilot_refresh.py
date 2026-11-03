"""Copilot token GETs use real TLS and the existing encrypted refresh lineage."""

from __future__ import annotations

import asyncio
import json
import ssl
import time
from types import SimpleNamespace

import aiohttp
import pytest
import pytest_asyncio
from aiohttp import web

from koder_agent.auth.oauth_session import (
    OAuthConsumerDeniedError,
    OAuthRefreshUncertainError,
    ProviderOAuthConsumer,
)
from koder_agent.auth.oauth_vault import ProviderOAuthVault
from koder_agent.auth.vault import CredentialRecord, SecretStore, UnlockSource
from koder_agent.harness.sandbox.proxy import _RuntimeCA
from tests.auth.test_oauth_vault import setup as setup

pytestmark = pytest.mark.asyncio
PROVIDER = "github_copilot"
GITHUB_TOKEN = "synthetic-github-refresh-credential"


@pytest_asyncio.fixture
async def exchange(setup, tmp_path, monkeypatch):
    from koder_agent.litellm_cost_map import get_litellm

    get_litellm()
    from litellm.llms.github_copilot.authenticator import Authenticator

    source, vault, secure = setup
    state = SimpleNamespace(
        calls=[], arrived=asyncio.Event(), release=asyncio.Event(), drop=False, traces=[]
    )
    state.release.set()

    async def handle(request):
        state.calls.append(
            (
                request.method,
                request.path,
                {name.lower(): value for name, value in request.headers.items()},
                await request.read(),
            )
        )
        state.arrived.set()
        await state.release.wait()
        if state.drop:
            request.transport.close()
            return web.Response()
        return web.json_response(
            {
                "token": "synthetic-copilot-successor",
                "expires_at": int(time.time()) + 7200,
                "refresh_in": 1800,
                "endpoints": {"api": state.base + "/api/v1"},
                "extra_server_field": {"preserved": True},
            }
        )

    directory = tmp_path / "ca"
    directory.mkdir(mode=0o700)
    ca = _RuntimeCA(directory, maximum_hosts=1)
    client_context = ssl.create_default_context(cafile=ca.ca_certificate)
    session_type = aiohttp.ClientSession

    def verified_session(**kwargs):
        kwargs.setdefault("connector", aiohttp.TCPConnector(ssl=client_context))
        kwargs["trace_configs"] = [*kwargs.get("trace_configs", ()), *state.traces]
        return session_type(**kwargs)

    monkeypatch.setattr(aiohttp, "ClientSession", verified_session)
    app = web.Application()
    app.router.add_get("/copilot_internal/v2/token", handle)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0, ssl_context=ca.context("127.0.0.1")).start()
    state.base = f"https://127.0.0.1:{runner.addresses[0][1]}"
    state.url = state.base + "/copilot_internal/v2/token"
    cache = tmp_path / "native"
    cache.mkdir()
    (cache / "access-token").write_text(GITHUB_TOKEN)
    (cache / "api-key.json").write_text(
        json.dumps({"token": "synthetic-copilot-original", "expires_at": int(time.time()) + 3600})
    )
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(cache))
    monkeypatch.setenv("GITHUB_COPILOT_ACCESS_TOKEN_FILE", "access-token")
    monkeypatch.setenv("GITHUB_COPILOT_API_KEY_FILE", "api-key.json")
    monkeypatch.setenv("GITHUB_COPILOT_API_KEY_URL", state.url)
    state.adapter = ProviderOAuthVault(source, vault)
    await state.adapter.migrate(PROVIDER)
    state.original = await state.adapter.load(PROVIDER)
    state.secure, state.cache = secure, cache
    state.consumers = []

    async def consumer():
        owner = SimpleNamespace(active=True)

        def check():
            if not owner.active:
                raise PermissionError("synthetic owner revoked")

        value = ProviderOAuthConsumer(state.adapter, check)
        state.consumers.append(value)
        await value.bind(PROVIDER, origins=(state.base,))
        return value, owner

    state.consumer = consumer

    def forbidden(*args, **kwargs):
        raise AssertionError(
            "Managed refresh must not construct or use native cache authentication"
        )

    monkeypatch.setattr(Authenticator, "__init__", forbidden)
    monkeypatch.setattr(Authenticator, "get_api_key", forbidden)
    try:
        yield state
    finally:
        state.release.set()
        for consumer in state.consumers:
            await consumer.aclose()
        await runner.cleanup()
        assert not runner.sites


async def test_copilot_shared_exchange_keeps_other_owner_and_frozen_issuer(exchange, monkeypatch):
    first, owner = await exchange.consumer()
    second, _ = await exchange.consumer()
    exchange.release.clear()
    # An environment change cannot redirect the already migrated GitHub grant.
    monkeypatch.setenv("GITHUB_COPILOT_API_KEY_URL", "https://unapproved.invalid/token")
    refresh = asyncio.create_task(first.bind(PROVIDER, origins=(exchange.base,), refresh=True))
    await asyncio.wait_for(exchange.arrived.wait(), 2)
    follower = asyncio.create_task(second.tokens(PROVIDER))
    owner.active = False
    first.revoke()
    exchange.release.set()
    with pytest.raises(OAuthConsumerDeniedError):
        await refresh
    tokens = await follower
    assert tokens.access_token == "synthetic-copilot-successor"
    assert tokens.refresh_token == "" and tokens.extra["copilot_github_token"] == GITHUB_TOKEN
    assert tokens.extra["copilot_exchange_url"] == exchange.url
    assert tokens.extra["copilot_api_key_info"]["extra_server_field"] == {"preserved": True}
    assert len(exchange.calls) == 1
    method, path, headers, body = exchange.calls[0]
    assert method == "GET" and path == "/copilot_internal/v2/token" and body == b""
    assert headers["authorization"] == "token " + GITHUB_TOKEN
    assert headers["editor-version"].startswith("vscode/")
    assert not (exchange.cache / "access-token").exists()
    assert not (exchange.cache / "api-key.json").exists()


async def test_disconnected_get_is_not_replayed_even_after_vault_reopen(exchange):
    consumer, _ = await exchange.consumer()
    exchange.drop = True
    with pytest.raises(OAuthRefreshUncertainError):
        await consumer.bind(PROVIDER, origins=(exchange.base,), refresh=True)
    assert len(exchange.calls) == 1
    assert (await exchange.adapter.load(PROVIDER)).refresh_pending
    reopened = SecretStore(exchange.adapter.vault.path, secure_storage=exchange.secure)
    await reopened.unlock(UnlockSource.keychain())
    replacement = ProviderOAuthConsumer(
        ProviderOAuthVault(exchange.adapter.source, reopened), lambda: None
    )
    try:
        with pytest.raises(OAuthRefreshUncertainError):
            await replacement.bind(PROVIDER, origins=(exchange.base,))
        assert len(exchange.calls) == 1
    finally:
        await replacement.aclose()
        await reopened.lock()


@pytest.mark.parametrize("recreate", [False, True])
async def test_late_copilot_exchange_cannot_resurrect_removed_revision(exchange, recreate):
    consumer, _ = await exchange.consumer()
    exchange.release.clear()
    refresh = asyncio.create_task(consumer.bind(PROVIDER, origins=(exchange.base,), refresh=True))
    await asyncio.wait_for(exchange.arrived.wait(), 2)
    claim = await exchange.adapter.load(PROVIDER)
    assert claim.refresh_pending and await exchange.adapter.remove(claim)
    if recreate:
        original = exchange.original.record
        await exchange.adapter.vault.put_record(
            CredentialRecord(original.ref, original.value, metadata=original.metadata)
        )
    exchange.release.set()
    with pytest.raises(OAuthConsumerDeniedError):
        await refresh
    current = await exchange.adapter.load(PROVIDER)
    if recreate:
        assert current.tokens.access_token == "synthetic-copilot-original"
    else:
        assert current is None
    assert len(exchange.calls) == 1


async def test_copilot_owner_revoke_after_tls_cancels_unsent_claim(exchange):
    consumer, owner = await exchange.consumer()
    connected, release = asyncio.Event(), asyncio.Event()
    trace = aiohttp.TraceConfig()

    async def wait_after_tls(*_):
        connected.set()
        await release.wait()

    trace.on_connection_create_end.append(wait_after_tls)
    exchange.traces.append(trace)
    refresh = asyncio.create_task(consumer.bind(PROVIDER, origins=(exchange.base,), refresh=True))
    await asyncio.wait_for(connected.wait(), 2)
    owner.active = False
    release.set()
    with pytest.raises(OAuthConsumerDeniedError):
        await refresh
    assert exchange.calls == []
    current = await exchange.adapter.load(PROVIDER)
    assert not current.refresh_pending
    assert current.tokens.access_token == "synthetic-copilot-original"

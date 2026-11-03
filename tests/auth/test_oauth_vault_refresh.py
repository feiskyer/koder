"""Migrated provider requests use real local HTTP and the installed Agents SDK."""

from __future__ import annotations

import asyncio
import base64
import json
import ssl
from contextlib import suppress
from dataclasses import replace
from types import SimpleNamespace

import aiohttp
import pytest
import pytest_asyncio
from aiohttp import web
from filelock import FileLock

from koder_agent.agentic.agent import RetryingLitellmModel
from koder_agent.auth import client_integration, providers
from koder_agent.auth.base import OAuthTokens
from koder_agent.auth.oauth_session import (
    OAuthConsumerDeniedError,
    OAuthRefreshUncertainError,
    ProviderOAuthConsumer,
    oauth_client_session,
    provider_oauth_scope,
)
from koder_agent.auth.oauth_vault import ProviderOAuthVault
from koder_agent.auth.token_storage import OAuthVaultRequiredError
from koder_agent.auth.vault import SecretStore, UnlockSource
from koder_agent.utils.client import replay_vetoed
from tests.auth.providers.test_stream_usage import (
    ANTHROPIC_RAW,
    GEMINI_RAW,
    HANDLERS,
    MODELS,
    RESPONSES_RAW,
    _claude_events,
    _codex_events,
    _gemini_response,
    _sse,
    _wrapper_call_args,
)
from tests.auth.providers.test_stream_usage import sdk_logging as sdk_logging
from tests.auth.providers.test_stream_usage import sdk_state as sdk_state
from tests.auth.providers.test_stream_usage import (
    unexpected_native_calls as unexpected_native_calls,
)
from tests.auth.test_oauth_vault import setup as setup

pytestmark = pytest.mark.asyncio


def tokens(provider, *, fresh=False, account="fixture-account"):
    payload = (
        base64.urlsafe_b64encode(
            json.dumps({"https://api.openai.com/auth": {"chatgpt_account_id": account}}).encode()
        )
        .decode()
        .rstrip("=")
    )
    return OAuthTokens(
        provider,
        f"fixture.{payload}.{'fresh' if fresh else 'old'}",
        "fixture-fresh-refresh" if fresh else "fixture-old-refresh",
        4_000_000_000_000 if fresh else 1,
        extra={"project_id": "fixture-project"},
    )


@pytest_asyncio.fixture
async def server(monkeypatch, tmp_path, request):
    state = SimpleNamespace(
        requests=[],
        token_started=asyncio.Event(),
        token_release=asyncio.Event(),
        stream_started=asyncio.Event(),
        stream_release=asyncio.Event(),
        drop_token=False,
        drop_model=False,
        stall_model=False,
        project="fixture-project",
    )
    state.token_release.set()

    async def handle(request):
        body = (
            await request.json()
            if request.content_type == "application/json"
            else dict(await request.post())
        )
        state.requests.append(
            {
                "path": request.path,
                "auth": request.headers.get("Authorization"),
                "body": body,
                "account": request.headers.get("chatgpt-account-id"),
            }
        )
        if request.path.startswith("/token/"):
            state.token_started.set()
            await state.token_release.wait()
            if state.drop_token:
                request.transport.close()
                return web.Response()
            fresh = tokens(request.path.rsplit("/", 1)[1], fresh=True)
            return web.json_response(
                {
                    "access_token": fresh.access_token,
                    "refresh_token": fresh.refresh_token,
                    "expires_in": 3600,
                }
            )
        if request.path == "/userinfo":
            return web.json_response({"email": "synthetic@example.invalid"})
        if request.path == "/project" or request.path.endswith(":loadCodeAssist"):
            return web.json_response({"cloudaicompanionProject": state.project})
        if request.path == "/slow":
            response = web.StreamResponse()
            await response.prepare(request)
            await response.write(b"first\n")
            state.stream_started.set()
            await state.stream_release.wait()
            with suppress(ConnectionResetError):
                await response.write_eof()
            return response
        if state.drop_model:
            request.transport.close()
            return web.Response()
        if request.path.startswith("/model/chatgpt"):
            lines = _codex_events(RESPONSES_RAW)
        elif request.path.startswith("/model/claude"):
            if not body.get("stream"):
                return web.json_response(
                    {
                        "id": "msg_fixture",
                        "content": [{"type": "text", "text": "Hello"}],
                        "stop_reason": "end_turn",
                        "usage": ANTHROPIC_RAW,
                    }
                )
            lines = _claude_events(ANTHROPIC_RAW, {"output_tokens": 40})
        elif ":streamGenerateContent" in request.path:
            lines = _sse([_gemini_response(GEMINI_RAW)])
        else:
            return web.json_response(_gemini_response(GEMINI_RAW))
        if state.stall_model:
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            boundary = lines.index("") + 1
            await response.write(("\n".join(lines[:boundary]) + "\n").encode())
            state.stream_started.set()
            await state.stream_release.wait()
            with suppress(ConnectionError):
                await response.write_eof()
            return response
        return web.Response(text="\n".join(lines) + "\n", content_type="text/event-stream")

    app = web.Application()
    app.router.add_route("*", "/{tail:.*}", handle)
    runner = web.AppRunner(app)
    await runner.setup()
    tls = bool(getattr(request, "param", False))
    ca = None
    server_context = None
    if tls:
        from koder_agent.harness.sandbox.proxy import _RuntimeCA

        directory = tmp_path / "provider-ca"
        directory.mkdir(mode=0o700)
        ca = _RuntimeCA(directory, maximum_hosts=1)
        server_context = ca.context("127.0.0.1")
        client_context = ssl.create_default_context(cafile=str(ca.ca_certificate))
        session_type = aiohttp.ClientSession

        def verified_session(**kwargs):
            kwargs.setdefault("connector", aiohttp.TCPConnector(ssl=client_context))
            return session_type(**kwargs)

        monkeypatch.setattr(aiohttp, "ClientSession", verified_session)
    site = web.TCPSite(runner, "127.0.0.1", 0, ssl_context=server_context)
    await site.start()
    state.base = f"{'https' if tls else 'http'}://127.0.0.1:{runner.addresses[0][1]}"
    state.tls = tls
    for provider, provider_type in (
        ("google", providers.GoogleOAuthProvider),
        ("claude", providers.ClaudeOAuthProvider),
        ("chatgpt", providers.ChatGPTOAuthProvider),
        ("antigravity", providers.AntigravityOAuthProvider),
    ):
        monkeypatch.setattr(provider_type, "token_url", f"{state.base}/token/{provider}")
    monkeypatch.setattr(
        "koder_agent.auth.providers.google.GOOGLE_USERINFO_URL", state.base + "/userinfo"
    )
    monkeypatch.setattr(
        "koder_agent.auth.providers.antigravity.GOOGLE_USERINFO_URL", state.base + "/userinfo"
    )
    monkeypatch.setattr(
        "koder_agent.auth.providers.antigravity.LOAD_CODE_ASSIST_URL", state.base + "/project"
    )
    monkeypatch.setattr(
        "koder_agent.auth.providers.google.GEMINI_CODE_ASSIST_ENDPOINT",
        state.base + "/model/google",
    )
    monkeypatch.setattr(
        "koder_agent.auth.providers.claude.ANTHROPIC_API_BASE", state.base + "/model/claude"
    )
    monkeypatch.setattr(
        "koder_agent.auth.providers.chatgpt.CHATGPT_CODEX_BASE", state.base + "/model/chatgpt"
    )
    monkeypatch.setattr(
        "koder_agent.auth.providers.antigravity.ANTIGRAVITY_ENDPOINT_FALLBACKS",
        [state.base + "/model/antigravity"],
    )
    monkeypatch.setattr(
        "koder_agent.auth.providers.antigravity.CLAUDE_ENDPOINT_FALLBACKS",
        [state.base + "/model/antigravity"],
    )
    try:
        yield state
    finally:
        state.token_release.set()
        state.stream_release.set()
        await runner.cleanup()
        if ca is not None:
            ca.ca_certificate.unlink()
            ca.directory.rmdir()


async def migrated(setup, monkeypatch, provider="google", *, fresh=False):
    source, vault, _ = setup
    source.save(tokens(provider, fresh=fresh))
    adapter = ProviderOAuthVault(source, vault)
    await adapter.migrate(provider)
    monkeypatch.setattr(client_integration, "get_token_storage", lambda: source)
    return adapter


@pytest.mark.parametrize("provider", ["google", "claude", "chatgpt", "antigravity"])
@pytest.mark.parametrize("stream", [False, True])
async def test_real_sdk_uses_migrated_revision_for_each_provider(
    setup, server, monkeypatch, sdk_state, provider, stream
):
    adapter = await migrated(setup, monkeypatch, provider)
    consumer = ProviderOAuthConsumer(adapter, lambda: None)
    monkeypatch.setattr(providers, f"_{provider}_oauth_llm", HANDLERS[provider]())
    try:
        await consumer.bind(provider, origins=(server.base,))
        with consumer.scope():
            model = RetryingLitellmModel(model=MODELS[provider], context_window=200_000)
            if stream:
                events = [event async for event in model.stream_response(**_wrapper_call_args())]
                assert events[-1].type == "response.completed"
                assert events[-1].response.usage.input_tokens > 0
            else:
                result = await model.get_response(**_wrapper_call_args())
                assert result.output[0].content[0].text == "Hello"
                assert result.usage.input_tokens > 0
        token_calls = [r for r in server.requests if r["path"].startswith("/token/")]
        model_calls = [r for r in server.requests if r["path"].startswith(f"/model/{provider}")]
        assert len(token_calls) == 1
        assert token_calls[0]["body"]["refresh_token"] == "fixture-old-refresh"
        assert model_calls and all(
            r["auth"] == f"Bearer {tokens(provider, fresh=True).access_token}" for r in model_calls
        )
        assert not (await adapter.load(provider)).refresh_pending
        assert not adapter.source._get_token_path(provider).exists()
    finally:
        await consumer.aclose()


@pytest.mark.parametrize("cancel", [False, True], ids=["owner-revoked", "waiter-cancelled"])
async def test_shared_refresh_survives_one_owner_leaving(setup, server, monkeypatch, cancel):
    adapter = await migrated(setup, monkeypatch)
    live = True

    def check():
        if not live:
            raise PermissionError("synthetic owner revoked")

    first = ProviderOAuthConsumer(adapter, check)
    second = ProviderOAuthConsumer(adapter, lambda: None)
    server.token_release.clear()
    task_a = asyncio.create_task(first.bind("google", origins=(server.base,)))
    task_b = None
    try:
        await asyncio.wait_for(server.token_started.wait(), 3)
        task_b = asyncio.create_task(second.bind("google", origins=(server.base,)))
        await asyncio.sleep(0.05)
        if cancel:
            task_a.cancel()
        else:
            live = False
        server.token_release.set()
        with pytest.raises(asyncio.CancelledError if cancel else OAuthConsumerDeniedError):
            await task_a
        await task_b
        assert (await second.tokens("google")).access_token == tokens(
            "google", fresh=True
        ).access_token
        assert len([r for r in server.requests if r["path"].startswith("/token/")]) == 1
    finally:
        server.token_release.set()
        await asyncio.gather(task_a, *([task_b] if task_b else []), return_exceptions=True)
        await first.aclose()
        await second.aclose()


async def test_logout_during_refresh_prevents_late_result_from_resurrecting(
    setup, server, monkeypatch
):
    adapter = await migrated(setup, monkeypatch)
    consumer = ProviderOAuthConsumer(adapter, lambda: None)
    server.token_release.clear()
    work = asyncio.create_task(consumer.bind("google", origins=(server.base,)))
    try:
        await asyncio.wait_for(server.token_started.wait(), 3)
        claim = await adapter.load("google")
        assert claim.refresh_pending
        assert await adapter.remove(claim)
        server.token_release.set()
        with pytest.raises(OAuthConsumerDeniedError):
            await work
        assert await adapter.load("google") is None
    finally:
        server.token_release.set()
        await asyncio.gather(work, return_exceptions=True)
        await consumer.aclose()


async def test_lost_refresh_response_is_not_replayed_after_reopen(setup, server, monkeypatch):
    adapter = await migrated(setup, monkeypatch)
    server.drop_token = True
    first = ProviderOAuthConsumer(adapter, lambda: None)
    try:
        with pytest.raises(OAuthRefreshUncertainError):
            await first.bind("google", origins=(server.base,))
        assert (await adapter.load("google")).refresh_pending
    finally:
        await first.aclose()
    reopened = SecretStore(adapter.vault.path, secure_storage=setup[2])
    await reopened.unlock(UnlockSource.keychain())
    second = ProviderOAuthConsumer(ProviderOAuthVault(adapter.source, reopened), lambda: None)
    try:
        with pytest.raises(OAuthRefreshUncertainError):
            await second.bind("google", origins=(server.base,))
        assert len([r for r in server.requests if r["path"].startswith("/token/")]) == 1
    finally:
        await second.aclose()
        await reopened.lock()


async def test_no_scope_or_silent_revision_change_can_obtain_tokens(setup, server, monkeypatch):
    adapter = await migrated(setup, monkeypatch, fresh=True)
    consumer = ProviderOAuthConsumer(adapter, lambda: None)
    try:
        with pytest.raises(OAuthVaultRequiredError):
            await client_integration.async_get_oauth_token("google")
        await consumer.bind("google", origins=(server.base,))
        previous = await adapter.load("google")
        assert await adapter.replace(previous, tokens("google", fresh=True, account="another"))
        with consumer.scope(), pytest.raises(OAuthConsumerDeniedError):
            await client_integration.async_get_oauth_token("google")
        await consumer.bind("google", origins=(server.base,))
        with consumer.scope():
            actual = await client_integration.async_get_oauth_token("google")
        assert actual.access_token == tokens("google", fresh=True, account="another").access_token
    finally:
        await consumer.aclose()


async def test_revocation_after_connection_before_headers_sends_no_request(
    setup, server, monkeypatch
):
    adapter = await migrated(setup, monkeypatch, fresh=True)
    consumer = ProviderOAuthConsumer(adapter, lambda: None)
    await consumer.bind("google", origins=(server.base,))
    trace = aiohttp.TraceConfig()

    async def connected(*_):
        consumer.revoke()

    trace.on_connection_create_end.append(connected)
    try:
        with consumer.scope(), pytest.raises(OAuthConsumerDeniedError):
            async with oauth_client_session(
                "google", tokens("google", fresh=True).access_token, trace_configs=[trace]
            ) as session:
                await session.get(
                    server.base + "/slow",
                    headers={
                        "Authorization": f"Bearer {tokens('google', fresh=True).access_token}"
                    },
                )
        assert server.requests == []
    finally:
        await consumer.aclose()


async def test_external_vault_change_closes_an_idle_live_stream(setup, server, monkeypatch):
    adapter = await migrated(setup, monkeypatch, fresh=True)
    consumer = ProviderOAuthConsumer(adapter, lambda: None)
    await consumer.bind("google", origins=(server.base,))
    second = SecretStore(adapter.vault.path, secure_storage=setup[2])
    await second.unlock(UnlockSource.keychain())
    try:
        with consumer.scope():
            token = tokens("google", fresh=True).access_token
            async with oauth_client_session("google", token) as session:
                async with session.get(
                    server.base + "/slow", headers={"Authorization": f"Bearer {token}"}
                ) as response:
                    assert await response.content.readline() == b"first\n"
                    snapshot = await ProviderOAuthVault(adapter.source, second).load("google")
                    assert await ProviderOAuthVault(adapter.source, second).remove(snapshot)
                    async with asyncio.timeout(3):
                        while not session.closed:
                            await asyncio.sleep(0.02)
                    assert session.closed
        assert len(server.requests) == 1
    finally:
        server.stream_release.set()
        await consumer.aclose()
        await second.lock()


@pytest.mark.parametrize("failure", ["file-lock", "file-permissions"])
async def test_vault_verification_storage_failure_revokes_idle_stream(
    setup, server, monkeypatch, failure
):
    adapter = await migrated(setup, monkeypatch, fresh=True)
    consumer = ProviderOAuthConsumer(adapter, lambda: None)
    await consumer.bind("google", origins=(server.base,))
    lock = FileLock(adapter.vault.path.parent / ".vault.lock")
    mode = adapter.vault.path.stat().st_mode & 0o777
    try:
        with consumer.scope():
            token = tokens("google", fresh=True).access_token
            async with oauth_client_session("google", token) as session:
                async with session.get(
                    server.base + "/slow", headers={"Authorization": f"Bearer {token}"}
                ) as response:
                    assert await response.content.readline() == b"first\n"
                    if failure == "file-lock":
                        lock.acquire(timeout=0)
                    else:
                        adapter.vault.path.chmod(0)
                    async with asyncio.timeout(8):
                        while not session.closed:
                            await asyncio.sleep(0.02)
                    assert session.closed
                    assert not consumer._watcher.done()
                    with pytest.raises(OAuthConsumerDeniedError):
                        await consumer.tokens("google")
        assert len(server.requests) == 1
    finally:
        lock.release()
        adapter.vault.path.chmod(mode)
        server.stream_release.set()
        await consumer.aclose()


async def test_unbound_child_scope_cannot_inherit_parent_oauth(setup, server, monkeypatch):
    adapter = await migrated(setup, monkeypatch, fresh=True)
    consumer = ProviderOAuthConsumer(adapter, lambda: None)
    await consumer.bind("google", origins=(server.base,))
    release = asyncio.Event()

    async def child():
        await release.wait()
        with pytest.raises(OAuthVaultRequiredError):
            await client_integration.async_get_oauth_token("google")

    try:
        with consumer.scope():
            with provider_oauth_scope(None):
                task = asyncio.create_task(child())
            assert (await client_integration.async_get_oauth_token("google")).provider == "google"
            release.set()
            await task
        assert server.requests == []
    finally:
        await consumer.aclose()


@pytest.mark.parametrize("stream", [False, True])
async def test_antigravity_unknown_model_result_is_not_replayed_on_other_endpoints(
    setup, server, monkeypatch, sdk_state, stream
):
    adapter = await migrated(setup, monkeypatch, "antigravity", fresh=True)
    consumer = ProviderOAuthConsumer(adapter, lambda: None)
    server.drop_model = True
    monkeypatch.setattr(providers, "_antigravity_oauth_llm", HANDLERS["antigravity"]())
    monkeypatch.setattr(
        "koder_agent.auth.providers.antigravity.ANTIGRAVITY_ENDPOINT_FALLBACKS",
        [server.base + "/model/antigravity", server.base + "/model/another"],
    )
    try:
        await consumer.bind("antigravity", origins=(server.base,))
        with consumer.scope(), pytest.raises(Exception) as error:
            model = RetryingLitellmModel(model=MODELS["antigravity"], context_window=200_000)
            if stream:
                async for _event in model.stream_response(**_wrapper_call_args()):
                    pass
            else:
                await model.get_response(**_wrapper_call_args())
        assert replay_vetoed(error.value)
        assert len([r for r in server.requests if r["path"].startswith("/model/")]) == 1
    finally:
        await consumer.aclose()


async def test_rebinding_chatgpt_drops_previous_account_hint(setup, server, monkeypatch):
    adapter = await migrated(setup, monkeypatch, "chatgpt", fresh=True)
    consumer = ProviderOAuthConsumer(adapter, lambda: None)
    handler = HANDLERS["chatgpt"]()
    handler._account_id = "legacy-unrelated-account"
    try:
        await consumer.bind("chatgpt", origins=(server.base,))
        with consumer.scope():
            await handler.acompletion(MODELS["chatgpt"], [{"role": "user", "content": "hello"}])
        previous = await adapter.load("chatgpt")
        assert await adapter.replace(
            previous, tokens("chatgpt", fresh=True, account="next-account")
        )
        await consumer.bind("chatgpt", origins=(server.base,))
        with consumer.scope():
            await handler.acompletion(MODELS["chatgpt"], [{"role": "user", "content": "hello"}])
        assert [r["account"] for r in server.requests] == ["fixture-account", "next-account"]
        assert handler._account_id == "legacy-unrelated-account"
    finally:
        await consumer.aclose()


@pytest.mark.parametrize("provider", ["google", "antigravity"])
async def test_rebinding_drops_previous_project_hint(setup, server, monkeypatch, provider):
    adapter = await migrated(setup, monkeypatch, provider, fresh=True)
    consumer = ProviderOAuthConsumer(adapter, lambda: None)
    handler = HANDLERS[provider]()
    handler._managed_project_id = "legacy-unrelated-project"
    try:
        await consumer.bind(provider, origins=(server.base,))
        with consumer.scope():
            await handler.acompletion(MODELS[provider], [{"role": "user", "content": "hello"}])
        previous = await adapter.load(provider)
        assert await adapter.replace(
            previous, replace(previous.tokens, extra={"project_id": "next-project"})
        )
        server.project = "next-project"
        await consumer.bind(provider, origins=(server.base,))
        with consumer.scope():
            await handler.acompletion(MODELS[provider], [{"role": "user", "content": "hello"}])
        model_calls = [r for r in server.requests if r["path"].endswith(":generateContent")]
        assert [r["body"]["project"] for r in model_calls] == ["fixture-project", "next-project"]
        assert handler._managed_project_id == "legacy-unrelated-project"
    finally:
        await consumer.aclose()


async def test_refresh_timeout_retains_claim_and_does_not_implicitly_retry(
    setup, server, monkeypatch
):
    adapter = await migrated(setup, monkeypatch)
    consumer = ProviderOAuthConsumer(adapter, lambda: None)
    server.token_release.clear()
    monkeypatch.setattr(client_integration, "OAUTH_REFRESH_TIMEOUT_SECONDS", 0.15)
    try:
        with pytest.raises(OAuthRefreshUncertainError):
            await consumer.bind("google", origins=(server.base,))
        assert server.token_started.is_set()
        assert (await adapter.load("google")).refresh_pending
        with pytest.raises(OAuthRefreshUncertainError):
            await consumer.bind("google", origins=(server.base,))
        assert len([r for r in server.requests if r["path"].startswith("/token/")]) == 1
    finally:
        server.token_release.set()
        await consumer.aclose()


async def test_revoked_owner_waiting_for_refresh_lease_never_sends(setup, server, monkeypatch):
    adapter = await migrated(setup, monkeypatch)
    consumer = ProviderOAuthConsumer(adapter, lambda: None)
    initial = await adapter.load("google")
    lease = adapter.source.refresh_lock("google")
    lease.acquire()
    work = asyncio.create_task(consumer.bind("google", origins=(server.base,)))
    try:
        await asyncio.sleep(0.05)
        consumer.revoke()
    finally:
        lease.release()
    try:
        with pytest.raises(OAuthConsumerDeniedError):
            await work
        assert server.requests == []
        assert (await adapter.load("google")).record.revision == initial.record.revision
    finally:
        await consumer.aclose()


@pytest.mark.parametrize("change", ["origin", "auth"])
async def test_final_request_cannot_change_destination_or_authorization(
    setup, server, monkeypatch, change
):
    adapter = await migrated(setup, monkeypatch, fresh=True)
    consumer = ProviderOAuthConsumer(adapter, lambda: None)
    await consumer.bind("google", origins=(server.base,))
    value = tokens("google", fresh=True).access_token
    url = server.base.replace("127.0.0.1", "localhost") if change == "origin" else server.base
    headers = {"Authorization": "Bearer other" if change == "auth" else f"Bearer {value}"}
    try:
        with consumer.scope(), pytest.raises(OAuthConsumerDeniedError):
            async with oauth_client_session("google", value) as session:
                await session.get(url + "/slow", headers=headers)
        assert server.requests == []
    finally:
        await consumer.aclose()


def intercept_refresh_connection(monkeypatch, callback):
    """Pause a real TCP connection via aiohttp's public connection-end trace."""
    session_type = aiohttp.ClientSession

    def session(**kwargs):
        trace = aiohttp.TraceConfig()

        async def request_start(_session, context, params):
            context.refresh = params.url.path.startswith("/token/")

        async def connected(_session, context, _params):
            if context.refresh:
                await callback()

        trace.on_request_start.append(request_start)
        trace.on_connection_create_end.append(connected)
        kwargs["trace_configs"] = [trace, *kwargs.get("trace_configs", ())]
        return session_type(**kwargs)

    monkeypatch.setattr(aiohttp, "ClientSession", session)


@pytest.mark.parametrize("provider", ["google", "claude", "chatgpt", "antigravity"])
async def test_refresh_rechecks_owner_after_tcp_connect_before_writing(
    setup, server, monkeypatch, provider
):
    adapter = await migrated(setup, monkeypatch, provider)
    consumer = ProviderOAuthConsumer(adapter, lambda: None)
    connected = asyncio.Event()
    previous = await adapter.load(provider)

    async def revoke_after_connect():
        connected.set()
        consumer.revoke()

    intercept_refresh_connection(monkeypatch, revoke_after_connect)
    try:
        with pytest.raises(OAuthConsumerDeniedError):
            await consumer.bind(provider, origins=(server.base,))
        assert connected.is_set()
        assert server.requests == []
        current = await adapter.load(provider)
        assert current.tokens == previous.tokens
        assert not current.refresh_pending
    finally:
        await consumer.aclose()


@pytest.mark.parametrize("provider", ["google", "claude"])
async def test_refresh_send_can_use_another_owner_when_initiator_leaves_after_connect(
    setup, server, monkeypatch, provider
):
    adapter = await migrated(setup, monkeypatch, provider)
    first = ProviderOAuthConsumer(adapter, lambda: None)
    connected, release, second_ready = asyncio.Event(), asyncio.Event(), asyncio.Event()
    checks = 0

    def second_owner():
        nonlocal checks
        checks += 1
        if checks >= 2:
            second_ready.set()

    second = ProviderOAuthConsumer(adapter, second_owner)

    async def hold_connection():
        connected.set()
        await release.wait()

    intercept_refresh_connection(monkeypatch, hold_connection)
    task_a = asyncio.create_task(first.bind(provider, origins=(server.base,)))
    task_b = None
    try:
        await asyncio.wait_for(connected.wait(), 3)
        task_b = asyncio.create_task(second.bind(provider, origins=(server.base,)))
        await asyncio.wait_for(second_ready.wait(), 3)
        first.revoke()
        release.set()
        with pytest.raises(OAuthConsumerDeniedError):
            await task_a
        await task_b
        current = await adapter.load(provider)
        assert not current.refresh_pending
        assert current.tokens.access_token == tokens(provider, fresh=True).access_token
        assert (await second.tokens(provider)).access_token == current.tokens.access_token
        assert len([r for r in server.requests if r["path"].startswith("/token/")]) == 1
    finally:
        release.set()
        await asyncio.gather(task_a, *([task_b] if task_b else []), return_exceptions=True)
        await first.aclose()
        await second.aclose()


@pytest.mark.parametrize("provider", ["google", "claude"])
async def test_sent_refresh_commits_rotation_even_when_its_only_owner_is_revoked(
    setup, server, monkeypatch, provider
):
    adapter = await migrated(setup, monkeypatch, provider)
    consumer = ProviderOAuthConsumer(adapter, lambda: None)
    server.token_release.clear()
    work = asyncio.create_task(consumer.bind(provider, origins=(server.base,)))
    try:
        await asyncio.wait_for(server.token_started.wait(), 3)
        consumer.revoke()
        server.token_release.set()
        with pytest.raises(OAuthConsumerDeniedError):
            await work
        current = await adapter.load(provider)
        assert current.tokens.access_token == tokens(provider, fresh=True).access_token
        assert current.tokens.refresh_token == "fixture-fresh-refresh"
        assert not current.refresh_pending
        assert len([r for r in server.requests if r["path"].startswith("/token/")]) == 1
    finally:
        server.token_release.set()
        await asyncio.gather(work, return_exceptions=True)
        await consumer.aclose()

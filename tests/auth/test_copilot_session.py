"""Real TLS joins the native Copilot SDK to an exact Vault consumer."""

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

from koder_agent.auth import client_integration, copilot_model, copilot_session
from koder_agent.auth.copilot_session import call_copilot, uses_vault_copilot
from koder_agent.auth.oauth_session import OAuthConsumerDeniedError, ProviderOAuthConsumer
from koder_agent.auth.oauth_vault import ProviderOAuthVault
from koder_agent.auth.token_storage import OAuthVaultRequiredError
from koder_agent.auth.vault import SecretStore, UnlockSource
from koder_agent.harness.sandbox.proxy import _RuntimeCA
from koder_agent.utils.client import replay_vetoed
from tests.auth.test_copilot_model import response_payload
from tests.auth.test_oauth_vault import setup as setup

pytestmark = pytest.mark.asyncio
TOKEN = "synthetic-held-copilot-model-token"


@pytest_asyncio.fixture
async def bound_copilot(setup, tmp_path, monkeypatch):
    source, vault, secure = setup
    state = SimpleNamespace(
        source=source,
        vault=vault,
        secure=secure,
        requests=[],
        active=True,
        hold=False,
        release=asyncio.Event(),
        first=asyncio.Event(),
        traces=[],
        drop=False,
    )

    async def handle(request):
        body = await request.json()
        state.requests.append(
            {
                "path": request.path,
                "query": request.query_string,
                "body": body,
                "headers": dict(request.headers),
            }
        )
        if state.drop:
            request.transport.close()
            return web.Response()
        message = {
            "id": "msg_owned",
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "vault reply", "annotations": []}],
        }
        is_chat = request.path == "/chat/completions"
        if not body.get("stream"):
            payload = (
                {
                    "id": "chat_owned",
                    "object": "chat.completion",
                    "created": 1,
                    "model": body["model"],
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "vault reply"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
                }
                if is_chat
                else response_payload(output=[message])
            )
            return web.json_response(payload, headers={"Set-Cookie": "auth=held-cookie"})
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        if is_chat:
            events = [
                {
                    "id": "chat_owned",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": body["model"],
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"role": "assistant", "content": "vault reply"},
                            "finish_reason": None,
                        }
                    ],
                },
                {
                    "id": "chat_owned",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": body["model"],
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                },
                {
                    "id": "chat_owned",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": body["model"],
                    "choices": [],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
                },
            ]
        else:
            pending = {**response_payload(), "status": "in_progress"}
            events = [
                {"type": "response.created", "sequence_number": 0, "response": pending},
                {
                    "type": "response.output_item.added",
                    "sequence_number": 1,
                    "output_index": 0,
                    "item": {**message, "content": [], "status": "in_progress"},
                },
                {
                    "type": "response.content_part.added",
                    "sequence_number": 2,
                    "output_index": 0,
                    "content_index": 0,
                    "item_id": "msg_owned",
                    "part": {"type": "output_text", "text": "", "annotations": []},
                },
                {
                    "type": "response.output_text.delta",
                    "sequence_number": 3,
                    "output_index": 0,
                    "content_index": 0,
                    "item_id": "msg_owned",
                    "delta": "vault reply",
                    "logprobs": [],
                },
                {
                    "type": "response.output_text.done",
                    "sequence_number": 4,
                    "output_index": 0,
                    "content_index": 0,
                    "item_id": "msg_owned",
                    "text": "vault reply",
                    "logprobs": [],
                },
                {
                    "type": "response.output_item.done",
                    "sequence_number": 5,
                    "output_index": 0,
                    "item": message,
                },
                {
                    "type": "response.completed",
                    "sequence_number": 6,
                    "response": response_payload(output=[message]),
                },
            ]
        try:
            for index, event in enumerate(events):
                await response.write(("data: " + json.dumps(event) + "\n\n").encode())
                if index == 0:
                    state.first.set()
                    if state.hold:
                        await state.release.wait()
            if is_chat:
                await response.write(b"data: [DONE]\n\n")
            await response.write_eof()
        except ConnectionError:
            pass
        return response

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
    app.router.add_post("/{tail:.*}", handle)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0, ssl_context=ca.context("127.0.0.1")).start()
    state.base = f"https://127.0.0.1:{runner.addresses[0][1]}"
    cache = tmp_path / "native"
    cache.mkdir()
    (cache / "access-token").write_text("synthetic-held-github-token")
    (cache / "api-key.json").write_text(
        json.dumps(
            {
                "token": TOKEN,
                "expires_at": int(time.time()) + 3600,
                "endpoints": {"api": state.base},
            }
        )
    )
    monkeypatch.setenv("GITHUB_COPILOT_TOKEN_DIR", str(cache))
    monkeypatch.setenv("GITHUB_COPILOT_ACCESS_TOKEN_FILE", "access-token")
    monkeypatch.setenv("GITHUB_COPILOT_API_KEY_FILE", "api-key.json")
    monkeypatch.setenv("GITHUB_COPILOT_API_KEY_URL", state.base + "/token")
    monkeypatch.setattr(client_integration, "get_token_storage", lambda: source)
    state.adapter = ProviderOAuthVault(source, vault)
    await state.adapter.migrate("github_copilot")

    def check():
        if not state.active:
            raise PermissionError("synthetic owner revoked")

    state.consumer = ProviderOAuthConsumer(state.adapter, check)
    await state.consumer.bind("github_copilot", origins=(state.base,))
    attempts = []

    def forbidden(*args, **kwargs):
        attempts.append(True)
        raise AssertionError("Native Copilot cache must not be opened")

    monkeypatch.setattr(
        "litellm.llms.github_copilot.authenticator.Authenticator.__init__", forbidden
    )
    try:
        yield state
    finally:
        state.release.set()
        await state.consumer.aclose()
        await runner.cleanup()
        assert not state.consumer._sessions and not runner.sites and not attempts


@pytest.mark.parametrize("kind", ["chat", "responses"])
async def test_native_sdk_receives_only_marker_and_rejects_unbound_or_overridden_request(
    bound_copilot, kind, monkeypatch
):
    state = bound_copilot
    name = "chat_completion" if kind == "chat" else "responses"
    original = getattr(copilot_model, name)
    sdk_keys = []

    async def observe(*args, **kwargs):
        sdk_keys.append(kwargs["api_key"])
        assert TOKEN not in repr(kwargs)
        return await original(*args, **kwargs)

    monkeypatch.setattr(copilot_model, name, observe)
    model = "github_copilot/gpt-4.1" if kind == "chat" else "github_copilot/gpt-5.1-codex"
    payload = (
        {"messages": [{"role": "user", "content": "hello"}]}
        if kind == "chat"
        else {"input": "hello"}
    )
    assert uses_vault_copilot(model)
    with pytest.raises(OAuthVaultRequiredError):
        await call_copilot(kind, model=model, **payload)
    with state.consumer.scope():
        result = await call_copilot(
            kind,
            model=model,
            num_retries=0,
            temperature=None,
            extra_query={"intent": "conversation", "tag": ["one", "two"]},
            **payload,
        )
        assert result.usage is not None
        with pytest.raises(OAuthConsumerDeniedError):
            await call_copilot(kind, model=model, api_base="https://other.invalid", **payload)
    assert len(sdk_keys) == len(state.requests) == 1
    assert sdk_keys[0].startswith("koder-copilot-") and sdk_keys[0] != TOKEN
    assert state.requests[0]["headers"]["Authorization"] == "Bearer " + TOKEN
    assert state.requests[0]["query"] == "intent=conversation&tag=one&tag=two"
    assert "extra_query" not in state.requests[0]["body"]
    assert not state.consumer._sessions


@pytest.mark.parametrize("revocation", ["owner", "vault"])
async def test_model_stream_closes_on_owner_or_persistent_revision_change(
    bound_copilot, revocation, monkeypatch
):
    state = bound_copilot
    state.hold = True
    reading = asyncio.Event()
    original_handle = copilot_session._Transport.handle_async_request
    original_read = aiohttp.StreamReader.readany
    reads = {}

    async def observed(reader):
        if reader in reads:
            reads[reader] += 1
            if reads[reader] == 2:
                reading.set()
        return await original_read(reader)

    async def observe_read(transport, request):
        response = await original_handle(transport, request)
        reads[response.stream.response.content] = 0
        return response

    monkeypatch.setattr(aiohttp.StreamReader, "readany", observed)
    monkeypatch.setattr(copilot_session._Transport, "handle_async_request", observe_read)
    with state.consumer.scope():
        stream = await call_copilot(
            "chat",
            model="github_copilot/gpt-4.1",
            messages=[{"role": "user", "content": "hello"}],
            stream=True,
        )
        try:
            await anext(stream)
            pending = asyncio.create_task(anext(stream))
            await asyncio.wait_for(reading.wait(), 2)
            if revocation == "owner":
                state.active = False
                state.consumer.revoke()
            else:
                current = await state.adapter.load("github_copilot")
                writer = SecretStore(state.vault.path, secure_storage=state.secure)
                await writer.unlock(UnlockSource.keychain())
                try:
                    await writer.remove(current.record.ref, current.record.revision)
                finally:
                    await writer.lock()
            with pytest.raises(Exception) as stopped:
                await asyncio.wait_for(pending, 3)
            assert not isinstance(stopped.value, TimeoutError)
            assert replay_vetoed(stopped.value)
        finally:
            await stream.aclose()
    assert len(state.requests) == 1 and not state.consumer._sessions


async def test_vault_revocation_after_tls_sends_no_model_request(bound_copilot):
    state = bound_copilot
    connected, release = asyncio.Event(), asyncio.Event()
    trace = aiohttp.TraceConfig()

    async def hold(*_):
        connected.set()
        await release.wait()

    trace.on_connection_create_end.append(hold)
    state.traces.append(trace)
    with state.consumer.scope():
        sending = asyncio.create_task(
            call_copilot("responses", model="github_copilot/gpt-5.1-codex", input="hello")
        )
        await asyncio.wait_for(connected.wait(), 2)
        await state.adapter.remove(await state.adapter.load("github_copilot"))
        release.set()
        with pytest.raises(Exception) as denied:
            await sending
        assert replay_vetoed(denied.value)
    assert state.requests == [] and not state.consumer._sessions

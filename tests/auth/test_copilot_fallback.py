"""Mixed Chat fallback retains SDK attempts and a real Vault/TLS Copilot leaf."""

from __future__ import annotations

import asyncio
import json
import ssl
from copy import deepcopy

import aiohttp
import httpx
import pytest
import pytest_asyncio
from litellm.integrations.custom_logger import CustomLogger
from openai import AsyncOpenAI

from koder_agent.auth import providers
from koder_agent.auth.copilot_fallback import managed_fallback, needs_managed_fallback
from koder_agent.litellm_cost_map import get_litellm
from koder_agent.utils.client import replay_vetoed
from tests.auth.providers.test_stream_usage import GEMINI_RAW, Observer
from tests.auth.test_copilot_session import TOKEN
from tests.auth.test_copilot_session import bound_copilot as bound_copilot
from tests.auth.test_copilot_session import setup as setup
from tests.auth.test_oauth_vault_refresh import server as server
from tests.auth.test_oauth_vault_refresh import tokens

pytestmark = pytest.mark.asyncio
COPILOT = "github_copilot/gpt-4.1"
GOOGLE = "google/gemini-2.5-pro"


@pytest_asyncio.fixture
async def mixed_oauth(bound_copilot, server, tmp_path, monkeypatch):
    # Both live TLS fixtures wrap aiohttp. Give the outermost wrapper one
    # connector trusting both CAs so their independent defaults cannot clash.
    context = ssl.create_default_context(cafile=str(tmp_path / "ca" / "ca.pem"))
    context.load_verify_locations(cafile=str(tmp_path / "provider-ca" / "ca.pem"))
    session_type = aiohttp.ClientSession

    def verified_session(**kwargs):
        kwargs.setdefault("connector", aiohttp.TCPConnector(ssl=context))
        return session_type(**kwargs)

    monkeypatch.setattr(aiohttp, "ClientSession", verified_session)
    monkeypatch.setattr(get_litellm(), "model_fallbacks", None)
    bound_copilot.source.save(tokens("google", fresh=True))
    await bound_copilot.adapter.migrate("google")
    await bound_copilot.consumer.bind("google", origins=(server.base,))
    monkeypatch.setattr(providers, "_google_oauth_llm", providers.GoogleOAuthLLM())
    return bound_copilot, server


@pytest.mark.parametrize("server", [True], indirect=True)
async def test_oauth_primary_in_copilot_fallback_uses_its_vault_tls_handler(mixed_oauth):
    copilot, google = mixed_oauth
    with copilot.consumer.scope():
        result = await managed_fallback(
            model=GOOGLE,
            messages=[{"role": "user", "content": "hello"}],
            fallbacks=[COPILOT],
            num_retries=0,
            max_retries=0,
        )
    assert result.model == GOOGLE
    assert result.choices[0].message.content == "Hello"
    assert copilot.requests == []
    assert sum(r["path"].endswith(":generateContent") for r in google.requests) == 1
    assert all(
        r["auth"] == "Bearer " + tokens("google", fresh=True).access_token for r in google.requests
    )
    assert not copilot.consumer._sessions


@pytest.mark.parametrize("server", [True], indirect=True)
@pytest.mark.parametrize("stream", [False, True])
async def test_api_to_oauth_fallback_keeps_observer_out_of_sdk_and_preserves_raw_usage(
    mixed_oauth, primary, monkeypatch, stream
):
    copilot, google = mixed_oauth
    client, requests, _ = primary
    observer = Observer()
    sdk = get_litellm()
    complete = sdk.acompletion
    sdk_models = []

    async def observed_sdk(**kwargs):
        assert "koder_usage_observer" not in kwargs
        assert "koder_observation" not in kwargs
        sdk_models.append(kwargs["model"])
        return await complete(**kwargs)

    monkeypatch.setattr(sdk, "acompletion", observed_sdk)
    with copilot.consumer.scope():
        result = await managed_fallback(
            model="openai/gpt-4.1",
            messages=[{"role": "user", "content": "hello"}],
            fallbacks=[GOOGLE, COPILOT],
            client=client,
            extra_headers={"Authorization": "Bearer synthetic-primary-only"},
            num_retries=0,
            max_retries=0,
            stream=stream,
            stream_options={"include_usage": True} if stream else None,
            koder_usage_observer=observer,
        )
        if stream:
            try:
                chunks = [chunk async for chunk in result]
            finally:
                await result.aclose()
            assert all(chunk.model == GOOGLE for chunk in chunks)
            usage = next(chunk.usage for chunk in reversed(chunks) if chunk.usage)
        else:
            assert result.model == GOOGLE
            usage = result.usage
    assert usage.prompt_tokens == 9312 and usage.completion_tokens == 10
    assert observer.reports == [("gemini", GEMINI_RAW)]
    assert observer.finals == [True]
    assert len(requests) == 1 and not copilot.requests
    assert sdk_models[0] == "openai/gpt-4.1"
    assert sdk_models[1].startswith("koder_oauth_google/") and len(sdk_models) == 2
    assert "synthetic-primary" not in repr(google.requests)
    assert "koder_usage_observer" not in repr(google.requests) + repr(requests)
    assert result._hidden_params["additional_headers"]["x-litellm-attempted-fallbacks"] == 1
    assert not copilot.consumer._sessions


@pytest.mark.parametrize("server", [True], indirect=True)
async def test_oauth_replay_veto_closes_attempt_without_falling_back_to_copilot(mixed_oauth):
    copilot, google = mixed_oauth
    google.drop_model = True
    with copilot.consumer.scope(), pytest.raises(Exception) as failed:
        await managed_fallback(
            model=GOOGLE,
            messages=[{"role": "user", "content": "hello"}],
            fallbacks=[COPILOT],
            stream=True,
            num_retries=0,
            max_retries=0,
        )
    assert replay_vetoed(failed.value)
    assert sum(r["path"].endswith(":streamGenerateContent") for r in google.requests) == 1
    assert copilot.requests == []
    assert not copilot.consumer._sessions


@pytest.mark.parametrize("server", [True], indirect=True)
async def test_oauth_fallback_stream_early_close_joins_the_held_tls_session(mixed_oauth, primary):
    copilot, google = mixed_oauth
    client, _, _ = primary
    google.stall_model = True
    with copilot.consumer.scope():
        stream = await managed_fallback(
            model="openai/gpt-4.1",
            messages=[{"role": "user", "content": "hello"}],
            fallbacks=[GOOGLE, COPILOT],
            client=client,
            stream=True,
            num_retries=0,
            max_retries=0,
        )
        try:
            first = await anext(stream)
            assert first.model == GOOGLE
            assert google.stream_started.is_set()
            assert copilot.consumer._sessions
        finally:
            await stream.aclose()
    assert copilot.requests == []
    assert not copilot.consumer._sessions


class Callbacks(CustomLogger):
    def __init__(self):
        self.calls = []

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        self.calls.append(("success", kwargs["model"]))
        assert TOKEN not in repr(kwargs)

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time):
        self.calls.append(("failure", kwargs["model"]))
        assert TOKEN not in repr(kwargs)


@pytest_asyncio.fixture
async def primary(monkeypatch):
    sdk = get_litellm()
    callbacks = Callbacks()
    monkeypatch.setattr(sdk, "model_fallbacks", None)
    for name in (
        "callbacks",
        "success_callback",
        "failure_callback",
        "input_callback",
        "_async_success_callback",
        "_async_failure_callback",
        "_async_input_callback",
    ):
        monkeypatch.setattr(sdk, name, [])
    monkeypatch.setattr(sdk, "callbacks", [callbacks])
    calls = []

    async def respond(request):
        payload = json.loads(request.content)
        calls.append(payload)
        return httpx.Response(503, json={"error": {"message": "synthetic primary failure"}})

    client = AsyncOpenAI(
        api_key="synthetic-primary-key",
        base_url="https://primary.invalid/v1",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
    )
    try:
        yield client, calls, callbacks
    finally:
        await client.close()


async def test_primary_failure_reaches_vault_leaf_with_callbacks_and_fallback_count(
    bound_copilot, primary
):
    client, requests, callbacks = primary
    kwargs = {
        "model": "openai/gpt-4.1",
        "messages": [{"role": "user", "content": "hello"}],
        "fallbacks": [
            {
                "model": COPILOT,
                "temperature": 0.25,
                "messages": [{"role": "user", "content": "fallback-specific input"}],
                "extra_headers": {"X-Request-ID": "owned-fallback"},
            }
        ],
        "client": client,
        "api_key": "synthetic-primary-key",
        "api_base": "https://primary.invalid/v1",
        "extra_headers": {"Authorization": "Bearer synthetic-primary-only"},
        "num_retries": 0,
        "max_retries": 0,
    }
    fallbacks = deepcopy(kwargs["fallbacks"])
    assert needs_managed_fallback(kwargs["model"], kwargs)
    with bound_copilot.consumer.scope():
        result = await managed_fallback(**kwargs)
    assert result.choices[0].message.content == "vault reply"
    assert result.model == COPILOT
    assert len(requests) == len(bound_copilot.requests) == 1
    sent = bound_copilot.requests[0]
    assert sent["body"]["temperature"] == 0.25
    assert sent["body"]["messages"][-1]["content"] == "fallback-specific input"
    assert sent["headers"]["Authorization"] == "Bearer " + TOKEN
    assert sent["headers"]["X-Request-ID"] == "owned-fallback"
    assert "synthetic-primary" not in repr(sent)
    assert kwargs["fallbacks"] == fallbacks
    assert result._hidden_params["additional_headers"]["x-litellm-attempted-fallbacks"] == 1
    async with asyncio.timeout(2):
        while not {kind for kind, _ in callbacks.calls} >= {"failure", "success"}:
            await asyncio.sleep(0.01)
    assert not bound_copilot.consumer._sessions


async def test_missing_scope_never_falls_back_to_native_copilot_cache(bound_copilot, primary):
    client, requests, _ = primary
    with pytest.raises(Exception):
        await managed_fallback(
            model="openai/gpt-4.1",
            messages=[{"role": "user", "content": "hello"}],
            fallbacks=[COPILOT],
            client=client,
            num_retries=0,
        )
    assert len(requests) == 1 and bound_copilot.requests == []


@pytest.mark.parametrize(
    "override, message",
    [
        ({"num_retries": 3}, "retries are managed"),
        ({"_skip_mcp_handler": False}, "MCP interception"),
    ],
)
async def test_explicit_copilot_control_override_is_not_silently_replaced(
    bound_copilot, primary, override, message
):
    client, requests, _ = primary
    with bound_copilot.consumer.scope(), pytest.raises(Exception) as rejected:
        await managed_fallback(
            model="openai/gpt-4.1",
            messages=[{"role": "user", "content": "hello"}],
            fallbacks=[{"model": COPILOT, **override}],
            client=client,
            num_retries=0,
        )
    assert message in str(rejected.value)
    assert replay_vetoed(rejected.value)
    assert len(requests) == 1 and bound_copilot.requests == []


async def test_uncertain_copilot_request_stops_before_third_model(bound_copilot, primary):
    client, requests, _ = primary
    bound_copilot.drop = True
    with bound_copilot.consumer.scope(), pytest.raises(Exception) as failed:
        await managed_fallback(
            model="openai/gpt-4.1",
            messages=[{"role": "user", "content": "hello"}],
            fallbacks=[COPILOT, "openai/gpt-4.1-mini"],
            client=client,
            num_retries=0,
        )
    assert replay_vetoed(failed.value)
    assert len(requests) == len(bound_copilot.requests) == 1
    assert not bound_copilot.consumer._sessions


async def test_fallback_stream_keeps_native_usage_and_closes_vault_transport(
    bound_copilot, primary
):
    client, requests, _ = primary
    with bound_copilot.consumer.scope():
        stream = await managed_fallback(
            model="openai/gpt-4.1",
            messages=[{"role": "user", "content": "hello"}],
            fallbacks=[COPILOT],
            client=client,
            num_retries=0,
            stream=True,
            stream_options={"include_usage": True},
        )
        try:
            chunks = [chunk async for chunk in stream]
        finally:
            await stream.aclose()
    assert len(requests) == len(bound_copilot.requests) == 1
    assert (
        "".join(choice.delta.content or "" for chunk in chunks for choice in chunk.choices)
        == "vault reply"
    )
    usage = next(chunk.usage for chunk in reversed(chunks) if chunk.usage)
    assert usage.prompt_tokens == 12 and usage.completion_tokens == 3
    assert not bound_copilot.consumer._sessions


async def test_global_sdk_fallback_is_not_silently_changed(bound_copilot, primary, monkeypatch):
    client, requests, _ = primary
    global_value = ["openai/gpt-4.1-mini"]
    monkeypatch.setattr(get_litellm(), "model_fallbacks", global_value)
    with bound_copilot.consumer.scope(), pytest.raises(ValueError, match="deprecated global"):
        await managed_fallback(
            model="openai/gpt-4.1",
            messages=[{"role": "user", "content": "hello"}],
            fallbacks=[COPILOT],
            client=client,
        )
    assert get_litellm().model_fallbacks is global_value
    assert requests == bound_copilot.requests == []

"""Native model dispatch stays inside its cache-use lease without changing SDK calls."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
import pytest_asyncio
from agents import ModelSettings
from agents.extensions.models.litellm_model import LitellmModel

from koder_agent.agentic.request_context import ChatRequest
from koder_agent.auth import client_integration
from koder_agent.auth.copilot_native import wait_native_idle
from koder_agent.auth.oauth_vault import OAuthMigrationError
from tests.agentic.test_copilot_vault_entries import _invoke
from tests.agentic.test_oauth_model_request import adapter, request, response
from tests.auth.test_copilot_model import response_payload
from tests.auth.test_oauth_vault import setup as setup
from tests.test_llm_completion_responses import _write_config
from tests.test_llm_completion_responses import isolate_config as isolate_config

pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
async def native_source(setup, monkeypatch):
    source, _, _ = setup
    monkeypatch.setattr(client_integration, "get_token_storage", lambda: source)
    yield source
    with source.refresh_lock("github_copilot"):
        await wait_native_idle(source, timeout=1)


async def assert_busy(source):
    with source.refresh_lock("github_copilot"):
        with pytest.raises(OAuthMigrationError, match="still active"):
            await wait_native_idle(source, timeout=0.01)


async def wait_for_dispatch(task, entered):
    waiter = asyncio.create_task(entered.wait())
    try:
        done, _ = await asyncio.wait(
            (task, waiter), timeout=35, return_when=asyncio.FIRST_COMPLETED
        )
        if task in done and not entered.is_set():
            await task
            raise AssertionError("model finished before dispatch")
        if waiter not in done:
            current = task.get_coro()
            frames = []
            for _ in range(24):
                frame = getattr(current, "cr_frame", None)
                if frame is not None:
                    frames.append((frame.f_code.co_name, frame.f_lineno))
                current = getattr(current, "cr_await", None)
                if current is None:
                    break
            print("native entry wait:", frames)
        assert waiter in done, "model did not reach dispatch"
    finally:
        waiter.cancel()
        await asyncio.gather(waiter, return_exceptions=True)


@pytest.mark.parametrize("entry", ["main", "auxiliary"])
@pytest.mark.parametrize("surface", ["chat", "responses"])
async def test_four_native_dispatches_hold_lease_and_preserve_requests(
    native_source, monkeypatch, tmp_path, entry, surface
):
    _write_config(tmp_path, {"model": {"name": "gpt-4.1", "provider": "github_copilot"}})
    entered, release = asyncio.Event(), asyncio.Event()
    captured = []

    async def dispatch(**kwargs):
        captured.append(kwargs)
        entered.set()
        await release.wait()
        if surface == "chat":
            return response()
        payload = response_payload(
            output=[
                {
                    "id": "msg_native",
                    "type": "message",
                    "status": "completed",
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "synthetic answer", "annotations": []}
                    ],
                }
            ]
        )
        return SimpleNamespace(**payload)

    method = "acompletion" if surface == "chat" else "aresponses"
    monkeypatch.setattr("litellm." + method, dispatch)
    task = asyncio.create_task(_invoke(entry, surface))
    try:
        await wait_for_dispatch(task, entered)
        await assert_busy(native_source)
    finally:
        release.set()
        await task
    assert await task == "synthetic answer"
    assert len(captured) == 1
    sent = captured[0]
    assert sent["model"] == "github_copilot/" + (
        "gpt-4.1" if surface == "chat" else "gpt-5.1-codex"
    )
    assert sent["input" if surface == "responses" else "messages"]
    assert sent.get("stream", False) is False
    assert sent.get("api_key") is None


@pytest.mark.parametrize("explicit_provider", [False, True])
async def test_sdk_fast_path_stream_keeps_tuple_and_lease_until_close(
    native_source, monkeypatch, explicit_provider
):
    marker = object()

    class Stream:
        closed = False

        def __aiter__(self):
            return self

        async def __anext__(self):
            return "sdk chunk"

        async def aclose(self):
            self.closed = True

    stream = Stream()
    captured = []

    async def fetch(instance, *args, **kwargs):
        captured.append((args, kwargs))
        return marker, stream

    monkeypatch.setattr(LitellmModel, "_fetch_response", fetch)
    name = "gpt-4.1" if explicit_provider else "github_copilot/gpt-4.1"
    settings = ModelSettings(
        extra_args={"custom_llm_provider": "github_copilot"} if explicit_provider else None
    )
    args = request(stream=True, model_settings=settings)
    result = await adapter(name)._fetch_response(**args)
    assert isinstance(result, tuple) and result[0] is marker
    assert captured[0][0][2] is settings
    assert captured[0][1] == {"stream": True, "prompt": args["prompt"]}
    try:
        await assert_busy(native_source)
        assert await anext(result[1]) == "sdk chunk"
    finally:
        await result[1].aclose()
    assert stream.closed


async def test_rendered_main_chat_dispatch_keeps_the_same_native_lease(native_source, monkeypatch):
    captured = []
    entered, release = asyncio.Event(), asyncio.Event()
    model = adapter("github_copilot/gpt-4.1")

    class Binding:
        def render_chat(self, _input, messages, tools, _settings, **kwargs):
            return ChatRequest(messages, tools)

    monkeypatch.setattr(model, "_request_binding", lambda: Binding())

    async def dispatch(**kwargs):
        captured.append(kwargs)
        entered.set()
        await release.wait()
        return response()

    monkeypatch.setattr("litellm.acompletion", dispatch)
    task = asyncio.create_task(model._fetch_response(**request()))
    try:
        await wait_for_dispatch(task, entered)
        await assert_busy(native_source)
    finally:
        release.set()
        await task
    result = await task
    assert result.choices[0].message.content == "synthetic answer"
    assert len(captured) == 1
    assert captured[0]["messages"] == [
        {"role": "system", "content": "Be precise."},
        {"role": "user", "content": "Hello"},
    ]

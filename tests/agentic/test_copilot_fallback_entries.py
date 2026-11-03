"""Main Chat conversion and stream ownership retain a controlled fallback leaf."""

from __future__ import annotations

from copy import deepcopy

import pytest
from agents import ModelSettings
from agents.models.interface import ModelTracing

from koder_agent.agentic.agent import RetryingLitellmModel
from koder_agent.agentic.request_context import ChatRequest
from koder_agent.core.usage_collector import MAIN, UsageOwner, usage_scope
from koder_agent.core.usage_tracker import UsageTracker
from koder_agent.utils.client import replay_vetoed
from tests.auth.test_copilot_fallback import COPILOT, GOOGLE
from tests.auth.test_copilot_fallback import mixed_oauth as mixed_oauth
from tests.auth.test_copilot_fallback import primary as primary
from tests.auth.test_copilot_session import bound_copilot as bound_copilot
from tests.auth.test_copilot_session import setup as setup
from tests.auth.test_oauth_vault_refresh import server as server

pytestmark = pytest.mark.asyncio


@pytest.mark.parametrize("server", [True], indirect=True)
@pytest.mark.parametrize("stream, reported", [(False, True), (True, True), (True, False)])
async def test_api_to_oauth_fallback_records_native_usage_for_actual_route(
    mixed_oauth, primary, monkeypatch, stream, reported
):
    copilot, google = mixed_oauth
    client, primary_requests, _ = primary
    if not reported:
        monkeypatch.setattr("tests.auth.test_oauth_vault_refresh.GEMINI_RAW", None)
    owner = UsageOwner(tracker=UsageTracker(), session_id="mixed-fallback-owner")
    model = RetryingLitellmModel(model="openai/gpt-4.1", context_window=100_000)
    kwargs = dict(
        system_instructions="Be brief.",
        input="hello",
        model_settings=ModelSettings(
            include_usage=True, extra_args={"fallbacks": [GOOGLE, COPILOT], "client": client}
        ),
        tools=[],
        output_schema=None,
        handoffs=[],
        tracing=ModelTracing.DISABLED,
    )
    with copilot.consumer.scope(), usage_scope(owner, MAIN):
        if stream:
            events = [event async for event in model.stream_response(**kwargs)]
            sdk_usage = events[-1].response.usage
        else:
            sdk_usage = (await model.get_response(**kwargs)).usage
    (record,) = owner.tracker.recent_requests()
    assert record["public_model"] == GOOGLE
    assert record["transport_kind"] == "oauth"
    assert record["status"] == "completed"
    assert len(primary_requests) == 1 and copilot.requests == []
    assert not copilot.consumer._sessions
    if reported:
        assert (sdk_usage.input_tokens, sdk_usage.output_tokens) == (9312, 10)
        assert record["usage_quality"] == "reported"
        assert (record["input_total"], record["cache_read"], record["output_total"]) == (
            9312,
            9000,
            10,
        )
        # This native Gemini meter does not survive LiteLLM's Chat conversion.
        assert record["extra_usage"] == {"tool_use_prompt_tokens": 20}
    else:
        assert sdk_usage.input_tokens > 0  # The SDK still manufactures a local estimate.
        assert record["usage_quality"] == "missing"
        assert record["input_total"] is None and record["output_total"] is None
        assert record["extra_usage"] == {}


@pytest.mark.parametrize("rendered", [False, True])
@pytest.mark.parametrize("stream", [False, True])
async def test_main_chat_fallback_preserves_conversion_usage_and_stream_close(
    bound_copilot, primary, monkeypatch, rendered, stream
):
    client, primary_requests, _ = primary
    model = RetryingLitellmModel(model="openai/gpt-4.1", context_window=100_000)
    renders = []

    class Binding:
        def render_chat(self, input, messages, tools, settings, **kwargs):
            renders.append(messages)
            return ChatRequest(messages, tools)

    if rendered:
        monkeypatch.setattr(model, "_request_binding", lambda: Binding())
    fallbacks = [{"model": COPILOT, "temperature": 0.25}]
    original = deepcopy(fallbacks)
    settings = ModelSettings(
        max_tokens=32,
        include_usage=True,
        extra_args={"fallbacks": fallbacks, "client": client},
    )
    kwargs = dict(
        system_instructions="synthetic system",
        input="synthetic fallback request",
        model_settings=settings,
        tools=[],
        output_schema=None,
        handoffs=[],
        tracing=ModelTracing.DISABLED,
    )
    with bound_copilot.consumer.scope():
        if stream:
            events = [event async for event in model.stream_response(**kwargs)]
            completed = [event.response for event in events if event.type == "response.completed"]
            assert len(completed) == 1
            assert completed[0].usage.input_tokens == 12
            assert completed[0].usage.output_tokens == 3
        else:
            result = await model.get_response(**kwargs)
            assert result.output[0].content[0].text == "vault reply"
            assert result.usage.input_tokens == 12 and result.usage.output_tokens == 3
    assert len(primary_requests) == len(bound_copilot.requests) == 1
    sent = bound_copilot.requests[0]["body"]
    assert sent["temperature"] == 0.25
    assert sent["messages"][-1]["content"] == "synthetic fallback request"
    assert fallbacks == original
    assert bool(renders) == rendered
    assert not bound_copilot.consumer._sessions
    bound_copilot.drop = True
    with bound_copilot.consumer.scope(), pytest.raises(Exception) as failed:
        if stream:
            async for _ in model.stream_response(**kwargs):
                pass
        else:
            await model.get_response(**kwargs)
    assert replay_vetoed(failed.value)
    assert len(primary_requests) == len(bound_copilot.requests) == 2
    assert not bound_copilot.consumer._sessions

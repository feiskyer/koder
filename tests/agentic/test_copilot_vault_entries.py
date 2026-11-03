"""Four public model entrypoints consume the bound Vault through real SDK/TLS."""

from __future__ import annotations

import pytest
from agents import ModelSettings
from agents.models.interface import ModelTracing

from koder_agent.agentic.agent import RetryingLitellmModel
from koder_agent.auth.oauth_session import OAuthConsumerDeniedError
from koder_agent.auth.token_storage import OAuthVaultRequiredError
from koder_agent.core.usage_collector import MAIN, UsageOwner, usage_scope
from koder_agent.core.usage_tracker import UsageTracker
from koder_agent.utils.client import llm_completion, replay_vetoed
from tests.auth.test_copilot_session import bound_copilot as bound_copilot
from tests.auth.test_copilot_session import setup as setup
from tests.test_llm_completion_responses import _write_config
from tests.test_llm_completion_responses import isolate_config as isolate_config


def _model_name(surface):
    return "github_copilot/" + ("gpt-4.1" if surface == "chat" else "gpt-5.1-codex")


def _text(output):
    return "".join(
        part.text
        for item in output
        if item.type == "message"
        for part in item.content
        if part.type == "output_text"
    )


async def _invoke(entry, surface):
    name = _model_name(surface)
    if entry == "auxiliary":
        return await llm_completion(
            [{"role": "user", "content": "synthetic entry request"}],
            model=name,
            response_reserve=32,
        )
    model = RetryingLitellmModel(model=name, context_window=100_000)
    response = await model.get_response(
        "synthetic system",
        "synthetic entry request",
        ModelSettings(max_tokens=32),
        [],
        None,
        [],
        ModelTracing.DISABLED,
    )
    assert response.usage.input_tokens > 0 and response.usage.output_tokens > 0
    return _text(response.output)


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["main", "auxiliary"])
@pytest.mark.parametrize("surface", ["chat", "responses"])
async def test_four_entries_use_bound_sdk_and_refuse_unbound_fallback(
    bound_copilot,
    tmp_path,
    entry,
    surface,
):
    _write_config(tmp_path, {"model": {"name": "gpt-4.1", "provider": "github_copilot"}})
    owner = UsageOwner(tracker=UsageTracker(), session_id="copilot-entry")
    with bound_copilot.consumer.scope(), usage_scope(owner, MAIN, agent_run=True) as scope:
        text = await _invoke(entry, surface)
    assert text == "vault reply"
    assert owner.tracker.summary().model_request_count == 1
    assert (
        owner.tracker.session_usage.input_tokens,
        owner.tracker.session_usage.output_tokens,
    ) == (
        12,
        3,
    )
    if entry == "main":
        (record,) = scope.run.records
        assert record.transport_kind == (
            "litellm_chat" if surface == "chat" else "litellm_responses"
        )
    else:
        assert not scope.run.records
    assert len(bound_copilot.requests) == 1
    request = bound_copilot.requests[0]
    assert request["path"] == ("/chat/completions" if surface == "chat" else "/responses")
    body = request["body"]
    assert body["model"] == _model_name(surface).split("/", 1)[1]
    assert ("messages" if surface == "chat" else "input") in body
    with pytest.raises((OAuthConsumerDeniedError, OAuthVaultRequiredError)):
        await _invoke(entry, surface)
    assert len(bound_copilot.requests) == 1
    bound_copilot.drop = True
    with bound_copilot.consumer.scope(), pytest.raises(Exception) as failure:
        await _invoke(entry, surface)
    assert replay_vetoed(failure.value)
    assert len(bound_copilot.requests) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("surface", ["chat", "responses"])
async def test_main_bound_stream_keeps_terminal_usage_and_closes(bound_copilot, surface):
    model = RetryingLitellmModel(model=_model_name(surface), context_window=100_000)
    owner = UsageOwner(tracker=UsageTracker(), session_id="copilot-stream")
    with bound_copilot.consumer.scope(), usage_scope(owner, MAIN, agent_run=True) as scope:
        events = [
            event
            async for event in model.stream_response(
                "synthetic system",
                "synthetic entry request",
                ModelSettings(max_tokens=32, include_usage=True),
                [],
                None,
                [],
                ModelTracing.DISABLED,
            )
        ]
    assert len(bound_copilot.requests) == 1
    assert bound_copilot.requests[0]["body"]["stream"] is True
    completed = [event for event in events if event.type == "response.completed"]
    assert len(completed) == 1 and _text(completed[0].response.output)
    assert completed[0].response.usage.input_tokens > 0
    assert completed[0].response.usage.output_tokens > 0
    (record,) = scope.run.records
    assert (record.input_total, record.output_total) == (12, 3)
    assert record.transport_kind == ("litellm_chat" if surface == "chat" else "litellm_responses")
    assert not bound_copilot.consumer._sessions

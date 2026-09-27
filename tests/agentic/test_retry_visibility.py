"""Provider retries are visible, honor server hints and never nest (WP4, D9)."""

from __future__ import annotations

import asyncio
import email.utils
import time
from types import SimpleNamespace

import httpx
import litellm.exceptions
import pytest
from agents import ModelSettings
from agents.models.interface import ModelTracing

from koder_agent.agentic import agent as agent_module
from koder_agent.agentic.agent import (
    MAX_RETRY_AFTER_SECONDS,
    RetryingLitellmModel,
    _log_api_error_on_retry,
    _retry_reason,
    _retry_wait_seconds,
    retry_after_seconds,
)
from koder_agent.core.working_indicator import WorkingIndicator


def _rate_limit(message="Rate limit reached", headers=None):
    response = httpx.Response(
        429,
        headers=headers or {},
        request=httpx.Request("POST", "http://fixture.invalid/v1/chat/completions"),
    )
    return litellm.exceptions.RateLimitError(
        message=message, model="fixture", llm_provider="openai", response=response
    )


def _server_error():
    return litellm.exceptions.InternalServerError(
        message="synthetic retry failure", model="fixture", llm_provider="fixture"
    )


@pytest.fixture
def indicator(monkeypatch):
    fresh = WorkingIndicator()
    monkeypatch.setattr(agent_module, "working_indicator", fresh)
    fresh.begin()
    return fresh


# --- hint parsing ---------------------------------------------------------


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        ("Please try again in 20s.", 20.0),
        ("Please try again in 1.5s", 1.5),
        ("Please try again in 250ms.", 0.25),
        ("please try again in 1m30s", 90.0),
        ("Try again in 12 seconds", 12.0),
        ("retry after 7 seconds", 7.0),
        ("Rate limit reached for requests", None),
    ],
)
def test_retry_after_from_message(message, expected):
    assert retry_after_seconds(_rate_limit(message)) == expected


def test_retry_after_header_seconds_wins_over_message():
    error = _rate_limit("Please try again in 20s.", headers={"retry-after": "3"})
    assert retry_after_seconds(error) == 3.0


def test_retry_after_ms_header():
    error = _rate_limit(headers={"retry-after-ms": "1500"})
    assert retry_after_seconds(error) == 1.5


def test_retry_after_http_date_header():
    when = email.utils.formatdate(time.time() + 30, usegmt=True)
    value = retry_after_seconds(_rate_limit(headers={"retry-after": when}))
    assert value is not None and 25 <= value <= 31


def test_retry_after_ignores_garbage():
    assert retry_after_seconds(_rate_limit(headers={"retry-after": "soon"})) is None
    assert retry_after_seconds(ValueError("plain")) is None


# --- wait computation -----------------------------------------------------


def test_wait_honors_hint(monkeypatch):
    monkeypatch.setattr(agent_module.random, "uniform", lambda _low, high: high)
    assert _retry_wait_seconds(_rate_limit("Please try again in 20s."), 1) == 20.0


def test_wait_without_hint_keeps_full_jitter_backoff(monkeypatch):
    monkeypatch.setattr(agent_module.random, "uniform", lambda _low, high: high)
    assert [_retry_wait_seconds(_server_error(), attempt) for attempt in (1, 2, 3, 4)] == [
        1.0,
        2.0,
        4.0,
        8.0,
    ]


def test_hint_beyond_cap_stops_retrying():
    error = _rate_limit(f"Please try again in {int(MAX_RETRY_AFTER_SECONDS) + 1}s.")
    assert _retry_wait_seconds(error, 1) is None


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (_rate_limit(), "rate limited"),
        (_server_error(), "server error"),
        (TimeoutError("timed out"), "timed out"),
        (ConnectionError("connection reset"), "connection lost"),
    ],
)
def test_retry_reason_is_short_and_human(error, reason):
    assert _retry_reason(error) == reason


# --- visibility -----------------------------------------------------------


def test_log_hook_emits_retry_event(indicator):
    _log_api_error_on_retry({"exception": _rate_limit(), "tries": 1, "max_tries": 5, "wait": 8.0})
    state = indicator.retry_state()
    assert (state.attempt, state.max_attempts, state.wait_seconds, state.reason) == (
        2,
        5,
        8.0,
        "rate limited",
    )
    assert "retrying 2/5 in 8s · rate limited" in indicator.status_text()


def test_log_hook_without_wait_only_logs(indicator):
    _log_api_error_on_retry({"exception": _rate_limit(), "tries": 2, "max_tries": 5})
    assert indicator.retry_state() is None


def _stream_model(monkeypatch, request):
    monkeypatch.setattr(agent_module.litellm, "aresponses", request)
    model = RetryingLitellmModel(model="github_copilot/gpt-5.1-codex", context_window=4096)
    args = (None, "fixture", ModelSettings(max_tokens=16), [], None, [], ModelTracing.DISABLED)
    return model, args


@pytest.mark.asyncio
async def test_stream_retry_shows_countdown_then_clears(monkeypatch, indicator):
    seen = []
    attempts = []

    async def sleep(seconds):
        seen.append((seconds, indicator.status_text()))

    async def request(**_kwargs):
        attempts.append(True)
        if len(attempts) < 3:
            raise _rate_limit("Please try again in 2s.")
        raise ValueError("stop here")  # non-retryable: ends the loop

    monkeypatch.setattr(asyncio, "sleep", sleep)
    model, args = _stream_model(monkeypatch, request)
    with pytest.raises(ValueError):
        [event async for event in model.stream_response(*args)]

    assert [seconds for seconds, _ in seen] == [2.0, 2.0]
    assert "retrying 2/5 in 2s · rate limited" in seen[0][1]
    assert "retrying 3/5 in 2s · rate limited" in seen[1][1]
    assert indicator.retry_state() is None


@pytest.mark.asyncio
async def test_stream_gives_up_immediately_on_long_hint(monkeypatch, indicator):
    attempts = []

    async def request(**_kwargs):
        attempts.append(True)
        raise _rate_limit("You exceeded your quota. Please try again in 3600s.")

    async def unexpected_sleep(_seconds):
        raise AssertionError("waited for an unreachable retry")

    monkeypatch.setattr(asyncio, "sleep", unexpected_sleep)
    model, args = _stream_model(monkeypatch, request)
    with pytest.raises(litellm.exceptions.RateLimitError):
        [event async for event in model.stream_response(*args)]
    assert len(attempts) == 1
    assert indicator.retry_state() is None


@pytest.mark.asyncio
async def test_stream_disables_provider_managed_retries(monkeypatch, indicator):
    """The outer loop is the only retry owner: no LiteLLM/OpenAI SDK nesting."""
    calls = []

    async def request(**kwargs):
        calls.append(kwargs)
        raise ValueError("stop")

    model, args = _stream_model(monkeypatch, request)
    with pytest.raises(ValueError):
        [event async for event in model.stream_response(*args)]
    assert calls[0]["num_retries"] == 0
    assert calls[0]["max_retries"] == 0


@pytest.mark.asyncio
async def test_chat_stream_disables_provider_managed_retries(monkeypatch, indicator):
    captured = []

    async def fake_acompletion(**kwargs):
        captured.append(kwargs)
        raise ValueError("stop")

    monkeypatch.setattr(
        "agents.extensions.models.litellm_model.litellm.acompletion", fake_acompletion
    )
    model = RetryingLitellmModel(model="openai/koder-fixture", context_window=100_000)
    monkeypatch.setattr(model, "_should_use_responses_api", lambda: False)
    args = (None, "fixture", ModelSettings(max_tokens=16), [], None, [], ModelTracing.DISABLED)
    with pytest.raises(ValueError):
        [event async for event in model.stream_response(*args)]
    assert captured and captured[0]["num_retries"] == 0
    assert captured[0]["max_retries"] == 0


@pytest.mark.asyncio
async def test_nonstream_retry_honors_hint_and_emits(monkeypatch, indicator):
    waits = []
    snapshots = []
    attempts = []

    async def sleep(seconds):
        waits.append(float(seconds))
        snapshots.append(indicator.status_text())

    async def request(**_kwargs):
        attempts.append(True)
        if len(attempts) < 2:
            raise _rate_limit("Please try again in 4s.")
        return SimpleNamespace(id="r", status="completed", usage=None, output=[])

    monkeypatch.setattr(asyncio, "sleep", sleep)
    model, args = _stream_model(monkeypatch, request)
    await model.get_response(*args)
    assert waits == [4.0]
    assert "retrying 2/3 in 4s · rate limited" in snapshots[0]
    assert indicator.retry_state() is None


@pytest.mark.asyncio
async def test_nonstream_long_hint_is_not_retried(monkeypatch, indicator):
    attempts = []

    async def request(**_kwargs):
        attempts.append(True)
        raise _rate_limit("Please try again in 3600s.")

    async def unexpected_sleep(_seconds):
        raise AssertionError("waited for an unreachable retry")

    monkeypatch.setattr(asyncio, "sleep", unexpected_sleep)
    model, args = _stream_model(monkeypatch, request)
    with pytest.raises(litellm.exceptions.RateLimitError):
        await model.get_response(*args)
    assert len(attempts) == 1

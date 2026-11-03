"""Final turn errors read as two actionable lines (§11.5, D9)."""

from __future__ import annotations

from unittest.mock import patch

import httpx
import litellm.exceptions
import pytest
from agents import RawResponsesStreamEvent
from openai.types.responses.response_text_delta_event import ResponseTextDeltaEvent

from koder_agent.core.scheduler import _execution_error_copy
from tests.core.test_scheduler_streaming_overflow import (
    _FakeStreamingUI,
    _FakeStreamResult,
    _make_streaming_scheduler,
    _patched_scheduler_env,
    _SuccessfulEventStream,
)


def _status_error(status: int, message: str) -> Exception:
    error = Exception(message)
    error.status_code = status
    return error


def test_workspace_oauth_error_names_vault_recovery_instead_of_server_retry():
    from koder_agent.auth.token_storage import OAuthVaultRequiredError

    error = _status_error(500, "SDK wrapper")
    error.original_exception = OAuthVaultRequiredError("explicit binding required")
    result = _execution_error_copy(error)
    assert result.headline == "Provider OAuth binding required"
    assert "/vault unlock" in result.hint and "/vault bind-provider" in result.hint
    assert "Try again" not in result.hint


def _litellm_rate_limit() -> Exception:
    response = httpx.Response(
        429, request=httpx.Request("POST", "http://fixture.invalid/v1/chat/completions")
    )
    return litellm.exceptions.RateLimitError(
        message=(
            "Rate limit reached for gpt-4.1 in organization org-xxx on tokens per min "
            "(TPM): Limit 30000, Used 29999. Please try again in 20s."
        ),
        model="gpt-4.1",
        llm_provider="openai",
        response=response,
    )


@pytest.mark.parametrize(
    ("error", "headline", "hint"),
    [
        (
            _litellm_rate_limit(),
            "Rate limited by provider",
            "Wait 20s, then send again · /model to switch",
        ),
        (
            _status_error(429, "slow down"),
            "Rate limited by provider",
            "Wait a moment, then send again · /model to switch",
        ),
        (
            _status_error(529, "overloaded"),
            "Provider is overloaded",
            "Try again shortly · /model to switch",
        ),
        (
            _status_error(503, "upstream unavailable"),
            "Provider server error",
            "Try again shortly · /model to switch",
        ),
        (
            _status_error(401, "bad key"),
            "Authentication failed",
            "Check your API key, or run koder auth login",
        ),
        (
            Exception("This model's maximum context length is 200000 tokens"),
            "Context window is full",
            "Run /compact, then send again",
        ),
        (
            _status_error(404, "model does not exist"),
            "Model not found",
            "Check KODER_MODEL · /model to switch",
        ),
        (
            TimeoutError("synthetic timeout detail"),
            "Request timed out",
            "Send again · check your network or endpoint",
        ),
        (
            ConnectionError("connection refused"),
            "Could not reach the provider",
            "Check your network and KODER_BASE_URL, then send again",
        ),
        (
            Exception("boom"),
            "Request failed: boom",
            "Send again, or tell Koder what to do differently",
        ),
    ],
)
def test_error_copy_is_what_then_how(error, headline, hint):
    copy = _execution_error_copy(error)
    assert (copy.headline, copy.hint) == (headline, hint)
    assert copy.notice == f"■ {headline}\n{hint}"
    assert "litellm." not in copy.notice
    assert "Exception -" not in copy.notice


def test_raw_chain_is_kept_for_details():
    copy = _execution_error_copy(_litellm_rate_limit())
    assert "litellm.RateLimitError" in copy.details
    assert "Please try again in 20s" in copy.details


def test_unknown_error_strips_provider_prefix_chain():
    copy = _execution_error_copy(
        Exception("litellm.APIError: APIError: OpenAIException - upstream said no")
    )
    assert copy.headline == "Request failed: upstream said no"


def test_unknown_error_prefers_embedded_provider_message():
    copy = _execution_error_copy(
        Exception(
            "Responses stream ended with terminal event `response.failed`. status=failed; "
            "error=ResponseError(code='server_error', message='J07: controlled failure')"
        )
    )
    assert copy.headline == "Request failed: J07: controlled failure"
    assert "response.failed" in copy.details


def test_unknown_error_headline_is_one_bounded_line():
    copy = _execution_error_copy(Exception("first line\nsecond line " + "x" * 400))
    assert "\n" not in copy.headline
    assert len(copy.headline) <= 120


def test_copilot_auth_keeps_its_guidance():
    copy = _execution_error_copy(
        Exception("github_copilot: Failed to refresh API key for copilot_internal/v2/token")
    )
    assert copy.headline == "GitHub Copilot sign-in expired"
    assert "koder auth login github_copilot" in copy.hint


class _RecordingSemanticUI(_FakeStreamingUI):
    def __init__(self):
        super().__init__()
        self.finished = []

    def finish_sections(self, *args, **kwargs):
        self.finished.append((args, kwargs))


class _PartialThenRateLimit:
    final_output = None

    async def stream_events(self):
        yield RawResponsesStreamEvent(
            data=ResponseTextDeltaEvent(
                content_index=0,
                delta="partial",
                item_id="msg_1",
                logprobs=[],
                output_index=0,
                sequence_number=1,
                type="response.output_text.delta",
            )
        )
        raise _litellm_rate_limit()


@pytest.mark.asyncio
async def test_next_renderer_notice_uses_two_line_copy(monkeypatch):
    monkeypatch.delenv("KODER_UI_DEBUG", raising=False)
    with _patched_scheduler_env():
        scheduler = _make_streaming_scheduler()
        ui = _RecordingSemanticUI()
        with patch(
            "koder_agent.core.scheduler.Runner.run_streamed",
            return_value=_PartialThenRateLimit(),
        ):
            result = await scheduler._handle_streaming("hi", streaming_ui=ui)

    (_args, kwargs), *_ = ui.finished
    assert kwargs["notice"] == (
        "■ Rate limited by provider\nWait 20s, then send again · /model to switch"
    )
    # The returned turn text keeps the raw chain for history, hooks and headless use.
    assert "Execution error" in result
    assert "litellm.RateLimitError" in result
    assert scheduler._last_turn_errored is True


@pytest.mark.asyncio
async def test_next_renderer_debug_notice_appends_details(monkeypatch):
    monkeypatch.setenv("KODER_UI_DEBUG", "1")
    with _patched_scheduler_env():
        scheduler = _make_streaming_scheduler()
        ui = _RecordingSemanticUI()
        with patch(
            "koder_agent.core.scheduler.Runner.run_streamed",
            return_value=_FakeStreamResult(Exception("boom")),
        ):
            await scheduler._handle_streaming("hi", streaming_ui=ui)

    (_args, kwargs), *_ = ui.finished
    lines = kwargs["notice"].splitlines()
    assert lines[:2] == [
        "■ Request failed: boom",
        "Send again, or tell Koder what to do differently",
    ]
    assert lines[2] == "Details: boom"


class _ReasoningDelta:
    type = "response.reasoning_summary_text.delta"
    delta = "hmm " * 10


def _text_delta(text):
    return RawResponsesStreamEvent(
        data=ResponseTextDeltaEvent(
            content_index=0,
            delta=text,
            item_id="msg_1",
            logprobs=[],
            output_index=0,
            sequence_number=1,
            type="response.output_text.delta",
        )
    )


async def _stream_into_fresh_indicator(monkeypatch, events):
    from koder_agent.core import scheduler as scheduler_module
    from koder_agent.core.working_indicator import WorkingIndicator

    indicator = WorkingIndicator()
    monkeypatch.setattr(scheduler_module, "working_indicator", indicator)
    indicator.begin(now=0.0)
    with _patched_scheduler_env():
        scheduler = _make_streaming_scheduler()
        with patch(
            "koder_agent.core.scheduler.Runner.run_streamed",
            return_value=_SuccessfulEventStream(events),
        ):
            await scheduler._handle_streaming("hi", streaming_ui=_FakeStreamingUI())
    return indicator.status_parts(now=60.0)[1]


@pytest.mark.asyncio
async def test_stream_output_feeds_spinner_token_count(monkeypatch):
    detail = await _stream_into_fresh_indicator(
        monkeypatch, [RawResponsesStreamEvent(data=_ReasoningDelta()), _text_delta("x" * 400)]
    )
    # 40 reasoning chars (~10 tokens) + 400 text chars (~100 tokens).
    assert "↓ 110 tokens" in detail
    assert "thinking" not in detail


@pytest.mark.asyncio
async def test_reasoning_stream_shows_thinking(monkeypatch):
    detail = await _stream_into_fresh_indicator(
        monkeypatch, [RawResponsesStreamEvent(data=_ReasoningDelta())]
    )
    assert "thinking" in detail


@pytest.mark.parametrize(
    ("message", "hint"),
    [
        ("Please try again in 20s.", "Wait 20s, then send again · /model to switch"),
        ("Please try again in 90s.", "Wait 1m 30s, then send again · /model to switch"),
        ("Please try again in 3600s.", "Wait 1h 00m, then send again · /model to switch"),
        ("Please try again in 200ms.", "Wait a moment, then send again · /model to switch"),
    ],
)
def test_rate_limit_hint_uses_readable_wait(message, hint):
    assert _execution_error_copy(_status_error(429, message)).hint == hint

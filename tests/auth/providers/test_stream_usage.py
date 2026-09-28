"""OAuth adapters surface provider-reported usage once per physical response.

Streams reduce their protocol's cumulative usage events and publish the final
values on the last chunk in LiteLLM canonical form, so LiteLLM never replaces
reported usage with its local estimate. The raw usage goes to the request's
usage observer, which must never reach the provider request. A response that
fails, or a stream cut off, reports the usage known by then and raises instead
of finishing (design 5.4, S03). All transports are synthetic; nothing leaves
the process.
"""

from __future__ import annotations

import asyncio
import atexit
import importlib
import json
import time
import traceback
from types import SimpleNamespace

import aiohttp
import pytest
import pytest_asyncio
from agents import ModelBehaviorError, ModelSettings
from agents.models.chatcmpl_stream_handler import ChatCmplStreamHandler
from agents.models.fake_id import FAKE_RESPONSES_ID
from agents.models.interface import ModelTracing
from openai.types.responses import Response

from koder_agent.agentic.agent import RetryingLitellmModel
from koder_agent.agentic.oauth_model import OAuthAwareLitellmModel
from koder_agent.auth import oauth_routing, providers
from koder_agent.auth.providers.antigravity import AntigravityOAuthLLM
from koder_agent.auth.providers.chatgpt import ChatGPTOAuthLLM
from koder_agent.auth.providers.claude import ClaudeOAuthLLM
from koder_agent.auth.providers.google import GoogleOAuthLLM
from koder_agent.core.usage_collector import MAIN, TITLE, UsageOwner, usage_scope
from koder_agent.core.usage_tracker import UsageTracker
from koder_agent.utils import client

PROVIDERS = ["claude", "chatgpt", "google", "antigravity"]
MODELS = {
    "claude": "claude/claude-sonnet-4-5",
    "chatgpt": "chatgpt/gpt-5.1-codex",
    "google": "google/gemini-2.5-pro",
    "antigravity": "antigravity/gemini-3-flash",
}
HANDLERS = {
    "claude": ClaudeOAuthLLM,
    "chatgpt": ChatGPTOAuthLLM,
    "google": GoogleOAuthLLM,
    "antigravity": AntigravityOAuthLLM,
}
PROTOCOLS = {
    "claude": "anthropic",
    "chatgpt": "responses",
    "google": "gemini",
    "antigravity": "gemini",
}
MESSAGES = [{"role": "user", "content": "hello"}]

# One request's usage in each protocol's native fields: 9312 prompt tokens in
# total, 9000 of them read from cache (and, where reported, 300 written).
ANTHROPIC_START_USAGE = {
    "input_tokens": 12,
    "cache_read_input_tokens": 9000,
    "cache_creation_input_tokens": 300,
    "cache_creation": {"ephemeral_5m_input_tokens": 100, "ephemeral_1h_input_tokens": 200},
    "output_tokens": 1,  # message_start placeholder, superseded by message_delta
    "service_tier": "standard",
}
ANTHROPIC_RAW = {
    "input_tokens": 12,
    "cache_read_input_tokens": 9000,
    "cache_creation_input_tokens": 300,
    "cache_creation": {"ephemeral_5m_input_tokens": 100, "ephemeral_1h_input_tokens": 200},
    "output_tokens": 40,
}
RESPONSES_RAW = {
    "input_tokens": 9312,
    "input_tokens_details": {"cached_tokens": 9000, "cache_write_tokens": 300},
    "output_tokens": 40,
    "output_tokens_details": {"reasoning_tokens": 12},
}
GEMINI_RAW = {
    "promptTokenCount": 9312,
    "cachedContentTokenCount": 9000,
    "candidatesTokenCount": 7,
    "thoughtsTokenCount": 3,
    "toolUsePromptTokenCount": 20,
    "totalTokenCount": 9342,
}
RAW_REPORTS = {
    "claude": ANTHROPIC_RAW,
    "chatgpt": RESPONSES_RAW,
    "google": GEMINI_RAW,
    "antigravity": GEMINI_RAW,
}
GEMINI_CANONICAL = {
    "prompt_tokens": 9312,  # tool-use prompt tokens are a separate meter
    "completion_tokens": 10,  # candidates + thoughts
    "total_tokens": 9322,
    "prompt_tokens_details": {"cached_tokens": 9000, "cache_write_tokens": 0},
    "completion_tokens_details": {"reasoning_tokens": 3},
}
CANONICAL = {
    "claude": {
        "prompt_tokens": 9312,
        "completion_tokens": 40,
        "total_tokens": 9352,
        "prompt_tokens_details": {"cached_tokens": 9000, "cache_write_tokens": 300},
    },
    "chatgpt": {
        "prompt_tokens": 9312,
        "completion_tokens": 40,
        "total_tokens": 9352,
        "prompt_tokens_details": {"cached_tokens": 9000, "cache_write_tokens": 300},
        "completion_tokens_details": {"reasoning_tokens": 12},
    },
    "google": GEMINI_CANONICAL,
    "antigravity": GEMINI_CANONICAL,
}


class Observer:
    """Records the reports of one provider request."""

    def __init__(self):
        self.reports = []
        self.finals = []

    def report(self, protocol, raw_usage, *, final=True):
        self.reports.append((protocol, raw_usage))
        self.finals.append(final)


class _Content:
    """The aiohttp StreamReader subset the adapters read: lines and chunks.

    ``error`` (an exception type or factory) is raised after the last line, as
    when the connection is lost or the request is cancelled mid-body.
    """

    def __init__(self, lines, error=None):
        self._chunks = [f"{line}\n".encode() for line in lines]
        self._error = error

    def __aiter__(self):
        return self._iterate()

    def iter_chunked(self, _size):
        return self._iterate()

    async def _iterate(self):
        for chunk in self._chunks:
            yield chunk
        if self._error is not None:
            raise self._error()


class _Response:
    def __init__(self, *, lines=(), payload=None, error=None):
        self.status = 200
        self.ok = True
        self.headers = {}
        self.content = _Content(lines, error)
        self._payload = payload

    async def json(self):
        return self._payload

    async def text(self):
        return json.dumps(self._payload)

    def release(self):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_exc_info):
        return False


class _Post:
    """Like aiohttp's request context: both awaitable and an async context manager."""

    def __init__(self, response):
        self._response = response

    def __await__(self):
        return self._resolve().__await__()

    async def _resolve(self):
        return self._response

    async def __aenter__(self):
        return self._response

    async def __aexit__(self, *_exc_info):
        return False


class Transport:
    """Stands in for aiohttp.ClientSession and records every outgoing request."""

    def __init__(self, response):
        self.response = response
        self.requests = []

    def __call__(self, *_args, **_kwargs):
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_exc_info):
        return False

    def post(self, url, json=None, headers=None, **_kwargs):
        self.requests.append({"url": url, "json": json, "headers": dict(headers or {})})
        return _Post(self.response)


def _sse(events, *, named=False):
    lines = []
    for event in events:
        if named:
            lines.append(f"event: {event['type']}")
        lines += [f"data: {json.dumps(event)}", ""]
    return lines


def _claude_events(start_usage=None, *delta_usages):
    message = {"id": "msg_fixture", "type": "message", "role": "assistant", "content": []}
    if start_usage is not None:
        message["usage"] = start_usage
    deltas = [
        {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": usage}
        for usage in delta_usages
    ] or [{"type": "message_delta", "delta": {"stop_reason": "end_turn"}}]
    return _sse(
        [
            {"type": "message_start", "message": message},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text"}},
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": "Hello"},
            },
            {"type": "content_block_stop", "index": 0},
            *deltas,
            {"type": "message_stop"},
        ],
        named=True,
    )


def _codex_events(usage):
    output = [
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Hello"}],
        }
    ]
    return _sse(
        [
            {"type": "response.created", "response": {"id": "resp_fixture", "usage": None}},
            {"type": "response.output_text.delta", "delta": "Hello"},
            {
                "type": "response.completed",
                "response": {"id": "resp_fixture", "output": output, "usage": usage},
            },
        ],
        named=True,
    )


def _gemini_chunks(tail_usage):
    """Code Assist wrapped chunks; the final counts arrive in a usage-only tail."""
    return _sse(
        [
            {
                "response": {
                    "candidates": [{"content": {"role": "model", "parts": [{"text": "Hel"}]}}],
                    "usageMetadata": {
                        "promptTokenCount": 9312,
                        "cachedContentTokenCount": 9000,
                        "totalTokenCount": 9312,
                    },
                }
            },
            {
                "response": {
                    "candidates": [
                        {
                            "content": {"role": "model", "parts": [{"text": "lo"}]},
                            "finishReason": "STOP",
                        }
                    ],
                    "usageMetadata": {
                        "promptTokenCount": 9312,
                        "cachedContentTokenCount": 9000,
                        "candidatesTokenCount": 5,
                        "totalTokenCount": 9317,
                    },
                }
            },
            {"response": {"usageMetadata": tail_usage, "modelVersion": "gemini-fixture"}},
        ]
    )


def _gemini_response(usage):
    candidate = {"content": {"role": "model", "parts": [{"text": "Hello"}]}, "finishReason": "STOP"}
    response = {"candidates": [candidate]}
    if usage is not None:
        response["usageMetadata"] = usage
    return {"response": response}


def _stream_response(provider, *, reported=True):
    """A provider stream carrying the fixture usage, or no usage at all."""
    if provider == "claude":
        if reported:
            return _Response(lines=_claude_events(ANTHROPIC_START_USAGE, {"output_tokens": 40}))
        return _Response(lines=_claude_events())
    if provider == "chatgpt":
        return _Response(lines=_codex_events(RESPONSES_RAW if reported else None))
    if reported:
        return _Response(lines=_gemini_chunks(GEMINI_RAW))
    return _Response(lines=_sse([_gemini_response(None)]))


def _complete_response(provider, *, reported=True):
    """A provider's non-streaming reply carrying the fixture usage, or no usage at all."""
    if provider == "claude":
        payload = {
            "id": "msg_fixture",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-5",
            "content": [{"type": "text", "text": "Hello"}],
            "stop_reason": "end_turn",
        }
        if reported:
            payload["usage"] = {**ANTHROPIC_START_USAGE, "output_tokens": 40}
        return _Response(payload=payload)
    if provider == "chatgpt":
        # The Codex backend answers even non-streaming requests with SSE.
        return _Response(lines=_codex_events(RESPONSES_RAW if reported else None))
    return _Response(payload=_gemini_response(GEMINI_RAW if reported else None))


def _handler(provider, monkeypatch, response):
    """A real adapter with synthetic credentials and transport."""
    llm = HANDLERS[provider]()

    async def token():
        return "synthetic-access-token"

    async def project(*_args, **_kwargs):
        return "synthetic-project"

    monkeypatch.setattr(llm, "_require_access_token", token)
    if provider == "chatgpt":
        llm._account_id = "synthetic-account"
    elif provider in ("google", "antigravity"):
        monkeypatch.setattr(llm, "_ensure_project_context", project)
    transport = Transport(response)
    monkeypatch.setattr("aiohttp.ClientSession", transport)
    return llm, transport


async def _collect(stream):
    return [chunk async for chunk in stream]


def _assert_request_hygiene(transport, observer):
    """The observer and its key must never reach the provider request."""
    assert transport.requests
    for request in transport.requests:
        body = json.dumps(request["json"])  # a leaked observer is not serializable
        assert "koder_usage_observer" not in body
        assert "koder_usage_observer" not in json.dumps(request["headers"])
        assert repr(observer) not in body


def _usage_view(usage):
    """The canonical usage fields the Agents SDK reads."""
    prompt_details = usage.prompt_tokens_details
    completion_details = usage.completion_tokens_details
    return {
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
        "cached_tokens": getattr(prompt_details, "cached_tokens", None),
        "cache_write_tokens": getattr(prompt_details, "cache_write_tokens", None),
        "reasoning_tokens": getattr(completion_details, "reasoning_tokens", None),
    }


def _canonical_view(canonical):
    return {
        "prompt_tokens": canonical["prompt_tokens"],
        "completion_tokens": canonical["completion_tokens"],
        "total_tokens": canonical["total_tokens"],
        "cached_tokens": canonical.get("prompt_tokens_details", {}).get("cached_tokens"),
        "cache_write_tokens": canonical.get("prompt_tokens_details", {}).get("cache_write_tokens"),
        "reasoning_tokens": canonical.get("completion_tokens_details", {}).get("reasoning_tokens"),
    }


# ---------------------------------------------------------------------------
# S01: Anthropic message_start / message_delta / message_stop
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "delta_usages",
    [
        [{"output_tokens": 40}],
        # Several deltas each repeat the running total; they must not be summed.
        [{"output_tokens": 25}, {"output_tokens": 40}],
        # Newer deltas also repeat the cumulative input and cache counts.
        [
            {
                "input_tokens": 12,
                "cache_read_input_tokens": 9000,
                "cache_creation_input_tokens": 300,
                "output_tokens": 40,
            }
        ],
    ],
    ids=["single-delta", "cumulative-deltas", "delta-repeats-input"],
)
async def test_claude_stream_reports_cumulative_usage_once_on_the_final_chunk(
    monkeypatch, delta_usages
):
    lines = _claude_events(ANTHROPIC_START_USAGE, *delta_usages)
    llm, transport = _handler("claude", monkeypatch, _Response(lines=lines))
    observer = Observer()

    chunks = await _collect(
        llm.astreaming(MODELS["claude"], MESSAGES, koder_usage_observer=observer)
    )

    assert [chunk["text"] for chunk in chunks] == ["Hello", ""]
    assert [chunk["usage"] for chunk in chunks[:-1]] == [None]
    assert chunks[-1]["is_finished"] and chunks[-1]["finish_reason"] == "stop"
    assert chunks[-1]["usage"] == CANONICAL["claude"]
    assert observer.reports == [("anthropic", ANTHROPIC_RAW)]
    _assert_request_hygiene(transport, observer)


@pytest.mark.asyncio
async def test_claude_stream_without_delta_usage_leaves_output_unknown(monkeypatch):
    # A stream that ends before message_delta never reports its output count;
    # message_start's placeholder must not stand in for it.
    llm, _ = _handler("claude", monkeypatch, _Response(lines=_claude_events(ANTHROPIC_START_USAGE)))
    observer = Observer()

    chunks = await _collect(
        llm.astreaming(MODELS["claude"], MESSAGES, koder_usage_observer=observer)
    )

    raw_input = {name: value for name, value in ANTHROPIC_RAW.items() if name != "output_tokens"}
    assert observer.reports == [("anthropic", raw_input)]
    assert chunks[-1]["usage"] == {
        **CANONICAL["claude"],
        "completion_tokens": 0,
        "total_tokens": 9312,
    }


# ---------------------------------------------------------------------------
# S02: Gemini wrapped responses with usageMetadata (Google and Antigravity)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["google", "antigravity"])
async def test_gemini_stream_keeps_the_last_counts_including_a_usage_only_tail(
    monkeypatch, provider
):
    llm, transport = _handler(provider, monkeypatch, _Response(lines=_gemini_chunks(GEMINI_RAW)))
    observer = Observer()

    chunks = await _collect(
        llm.astreaming(MODELS[provider], MESSAGES, koder_usage_observer=observer)
    )

    assert "".join(chunk["text"] for chunk in chunks) == "Hello"
    assert all(chunk["usage"] is None for chunk in chunks[:-1])
    assert chunks[-1]["is_finished"]
    assert chunks[-1]["usage"] == GEMINI_CANONICAL
    assert observer.reports == [("gemini", GEMINI_RAW)]
    _assert_request_hygiene(transport, observer)


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["google", "antigravity"])
@pytest.mark.parametrize(
    "chunk",
    [
        # OpenAI-style usage in a Gemini envelope is not a known Gemini shape.
        {"response": {"usage": {"prompt_tokens": 9312, "completion_tokens": 10}}},
        {"response": {"usageMetadata": [9312, 10]}},
        {"response": {"usageMetadata": {"prompt_tokens": 9312}}},
    ],
    ids=["foreign-usage-key", "non-object-metadata", "foreign-field-names"],
)
async def test_gemini_stream_does_not_guess_usage_from_unknown_shapes(monkeypatch, provider, chunk):
    lines = _sse([_gemini_response(None), chunk])
    llm, _ = _handler(provider, monkeypatch, _Response(lines=lines))
    observer = Observer()

    chunks = await _collect(
        llm.astreaming(MODELS[provider], MESSAGES, koder_usage_observer=observer)
    )

    assert chunks[-1]["is_finished"] and chunks[-1]["usage"] is None
    assert observer.reports == []


# ---------------------------------------------------------------------------
# Responses (ChatGPT) terminal events
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_chatgpt_stream_reads_usage_from_the_completed_event(monkeypatch):
    llm, transport = _handler("chatgpt", monkeypatch, _stream_response("chatgpt"))
    observer = Observer()

    chunks = await _collect(
        llm.astreaming(MODELS["chatgpt"], MESSAGES, koder_usage_observer=observer)
    )

    assert [chunk["usage"] for chunk in chunks[:-1]] == [None]
    assert chunks[-1]["usage"] == CANONICAL["chatgpt"]
    # total_tokens is derived, not a metered field.
    assert observer.reports == [("responses", RESPONSES_RAW)]
    _assert_request_hygiene(transport, observer)


# ---------------------------------------------------------------------------
# S03: responses that fail, and streams cut off, keep their known usage
# ---------------------------------------------------------------------------

# Provider text in a failure; failure messages carry only machine-readable codes.
PROVIDER_TEXT = "provider text that must not reach the error message"
# message_start's input and cache counts: what a Claude stream knows before output.
ANTHROPIC_STARTED = {
    name: value for name, value in ANTHROPIC_RAW.items() if name != "output_tokens"
}
GEMINI_STARTED = {
    "promptTokenCount": 9312,
    "cachedContentTokenCount": 9000,
    "candidatesTokenCount": 2,
    "totalTokenCount": 9314,
}


def _codex_started(*tail):
    return [
        {"type": "response.created", "response": {"id": "resp_fixture", "usage": None}},
        {"type": "response.output_text.delta", "delta": "Hel"},
        *tail,
    ]


def _codex_unfinished(event_type, **response):
    event = {"id": "resp_fixture", "usage": RESPONSES_RAW, **response}
    return _codex_started({"type": event_type, "response": event})


def _claude_started(*tail):
    message = {
        "id": "msg_fixture",
        "type": "message",
        "role": "assistant",
        "content": [],
        "usage": ANTHROPIC_START_USAGE,
    }
    return [
        {"type": "message_start", "message": message},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text"}},
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "Hel"},
        },
        *tail,
    ]


def _gemini_started(*tail):
    part = {"content": {"role": "model", "parts": [{"text": "Hel"}]}}
    return [{"response": {"candidates": [part], "usageMetadata": GEMINI_STARTED}}, *tail]


def _started_lines(provider, *tail):
    """A stream that started answering, then ``tail``; and the usage reported by then."""
    if provider == "claude":
        return _sse(_claude_started(*tail), named=True), [("anthropic", ANTHROPIC_STARTED)]
    if provider == "chatgpt":
        # Responses streams carry usage only in their terminal event.
        return _sse(_codex_started(*tail), named=True), []
    return _sse(_gemini_started(*tail)), [("gemini", GEMINI_STARTED)]


async def _collect_until_error(stream):
    chunks = []
    with pytest.raises(BaseException) as caught:
        async for chunk in stream:
            chunks.append(chunk)
    return chunks, caught.value


def _assert_provider_failure(error, *fragments):
    """A provider failure names its codes but no provider text, and is never replayed."""
    assert isinstance(error, ModelBehaviorError)
    assert error.unsafe_to_replay is True
    for fragment in fragments:
        assert fragment in str(error)
    assert PROVIDER_TEXT not in str(error)


def _assert_failed_before_finishing(chunks):
    """Text already streamed stays; no final chunk turns the failure into a stop."""
    assert [chunk["text"] for chunk in chunks] == ["Hel"]
    assert not any(chunk["is_finished"] for chunk in chunks)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("event_type", "response", "code"),
    [
        (
            "response.failed",
            {"status": "failed", "error": {"code": "server_error", "message": PROVIDER_TEXT}},
            "server_error",
        ),
        (
            "response.incomplete",
            {"status": "incomplete", "incomplete_details": {"reason": "max_output_tokens"}},
            "max_output_tokens",
        ),
        # A final response is judged by its status, whatever event carried it.
        (
            "response.completed",
            {"status": "incomplete", "incomplete_details": {"reason": "content_filter"}},
            "content_filter",
        ),
    ],
    ids=["failed", "incomplete", "completed-event-incomplete-status"],
)
async def test_chatgpt_stream_fails_an_unfinished_response_after_reporting_its_usage(
    monkeypatch, event_type, response, code
):
    lines = _sse(_codex_unfinished(event_type, **response), named=True)
    llm, _ = _handler("chatgpt", monkeypatch, _Response(lines=lines))
    observer = Observer()

    chunks, error = await _collect_until_error(
        llm.astreaming(MODELS["chatgpt"], MESSAGES, koder_usage_observer=observer)
    )

    _assert_provider_failure(error, code)
    _assert_failed_before_finishing(chunks)
    # The provider billed the unfinished response: its usage is reported, once.
    assert observer.reports == [("responses", RESPONSES_RAW)]


@pytest.mark.asyncio
@pytest.mark.parametrize("event_type", ["error", "response.error"])
async def test_chatgpt_stream_fails_on_an_error_event(monkeypatch, event_type):
    event = {"type": event_type, "code": "rate_limit_exceeded", "message": PROVIDER_TEXT}
    llm, _ = _handler("chatgpt", monkeypatch, _Response(lines=_sse(_codex_started(event))))
    observer = Observer()

    chunks, error = await _collect_until_error(
        llm.astreaming(MODELS["chatgpt"], MESSAGES, koder_usage_observer=observer)
    )

    _assert_provider_failure(error, f"'{event_type}'", "rate_limit_exceeded")
    _assert_failed_before_finishing(chunks)
    assert observer.reports == []  # Error events report no usage.


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("events", "fragment", "reported"),
    [
        (
            _codex_unfinished("response.incomplete"),
            "'response.incomplete'",
            [("responses", RESPONSES_RAW)],
        ),
        (_codex_unfinished("response.failed"), "'response.failed'", [("responses", RESPONSES_RAW)]),
        (_codex_started({"type": "error", "code": "server_error"}), "'error'", []),
        # A body without any terminal event was cut off, not completed.
        (_codex_started(), "ended before a terminal response event", []),
    ],
    ids=["incomplete", "failed", "error-event", "no-terminal-event"],
)
async def test_chatgpt_completion_fails_an_unfinished_response_after_reporting_its_usage(
    monkeypatch, events, fragment, reported
):
    # The Codex backend answers non-streaming requests with SSE too.
    llm, _ = _handler("chatgpt", monkeypatch, _Response(lines=_sse(events)))
    observer = Observer()

    with pytest.raises(ModelBehaviorError) as caught:
        await llm.acompletion(MODELS["chatgpt"], MESSAGES, koder_usage_observer=observer)

    _assert_provider_failure(caught.value, fragment)
    assert observer.reports == reported


@pytest.mark.asyncio
async def test_claude_error_event_fails_after_reporting_the_started_usage(monkeypatch):
    event = {"type": "error", "error": {"type": "overloaded_error", "message": PROVIDER_TEXT}}
    lines, reported = _started_lines("claude", event)
    llm, _ = _handler("claude", monkeypatch, _Response(lines=lines))
    observer = Observer()

    chunks, error = await _collect_until_error(
        llm.astreaming(MODELS["claude"], MESSAGES, koder_usage_observer=observer)
    )

    _assert_provider_failure(error, "overloaded_error")
    _assert_failed_before_finishing(chunks)
    # message_start's input and cache counts; the output count never arrived.
    assert observer.reports == reported == [("anthropic", ANTHROPIC_STARTED)]


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["google", "antigravity"])
async def test_gemini_error_payload_fails_after_reporting_the_usage_so_far(monkeypatch, provider):
    # Code Assist can answer HTTP 200 and report an error in the stream body.
    payload = {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": PROVIDER_TEXT}}
    lines, reported = _started_lines(provider, payload)
    llm, transport = _handler(provider, monkeypatch, _Response(lines=lines))
    observer = Observer()

    chunks, error = await _collect_until_error(
        llm.astreaming(MODELS[provider], MESSAGES, koder_usage_observer=observer)
    )

    _assert_provider_failure(error, "RESOURCE_EXHAUSTED", "code 429")
    _assert_failed_before_finishing(chunks)
    assert observer.reports == reported == [("gemini", GEMINI_STARTED)]
    # No other endpoint or header style replays the failed response.
    assert len(transport.requests) == 1


@pytest.mark.asyncio
async def test_google_completion_over_a_failing_stream_reports_the_usage_so_far(monkeypatch):
    payload = {"error": {"code": 500, "status": "INTERNAL", "message": PROVIDER_TEXT}}
    lines, reported = _started_lines("google", payload)
    llm, _ = _handler("google", monkeypatch, _Response(lines=lines))
    observer = Observer()

    with pytest.raises(ModelBehaviorError) as caught:
        await llm.acompletion(
            MODELS["google"], MESSAGES, stream=True, koder_usage_observer=observer
        )

    _assert_provider_failure(caught.value, "INTERNAL", "code 500")
    assert observer.reports == reported


def _lost_connection():
    return aiohttp.ClientPayloadError("Response payload is not completed")


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize(
    "interruption",
    [_lost_connection, asyncio.CancelledError],
    ids=["connection-lost", "cancelled"],
)
async def test_interrupted_stream_reports_the_usage_so_far_and_reraises(
    monkeypatch, provider, interruption
):
    raised = interruption()
    lines, reported = _started_lines(provider)
    llm, transport = _handler(provider, monkeypatch, _Response(lines=lines, error=lambda: raised))
    observer = Observer()

    chunks, error = await _collect_until_error(
        llm.astreaming(MODELS[provider], MESSAGES, koder_usage_observer=observer)
    )

    assert error is raised
    _assert_failed_before_finishing(chunks)
    # The usage reduced before the cut makes the record partial instead of missing.
    assert observer.reports == reported
    # Running counts are never reported as the response's final usage.
    assert observer.finals == [False] * len(reported)
    # Nothing replays the response, not even an adapter's endpoint fallback.
    assert len(transport.requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "tail"),
    [("chatgpt", []), ("chatgpt", ["data: [DONE]", ""]), ("claude", [])],
    ids=["chatgpt", "chatgpt-done-marker", "claude"],
)
async def test_stream_ending_before_its_terminal_event_fails_after_reporting_the_usage_so_far(
    monkeypatch, provider, tail
):
    # The body ends cleanly but without response.completed or message_stop: the
    # stream was cut off, so no final chunk may turn its text into an answer.
    lines, reported = _started_lines(provider)
    llm, transport = _handler(provider, monkeypatch, _Response(lines=[*lines, *tail]))
    observer = Observer()

    chunks, error = await _collect_until_error(
        llm.astreaming(MODELS[provider], MESSAGES, koder_usage_observer=observer)
    )

    _assert_provider_failure(error, "stream ended before")
    _assert_failed_before_finishing(chunks)
    assert observer.reports == reported
    assert len(transport.requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize("close_at", ["first-chunk", "final-chunk"])
async def test_closing_a_stream_reports_its_usage_exactly_once(monkeypatch, provider, close_at):
    if close_at == "first-chunk":
        lines, reported = _started_lines(provider)
        response = _Response(lines=lines)
    else:
        response = _stream_response(provider)
        reported = [(PROTOCOLS[provider], RAW_REPORTS[provider])]
    llm, _ = _handler(provider, monkeypatch, response)
    observer = Observer()
    stream = llm.astreaming(MODELS[provider], MESSAGES, koder_usage_observer=observer)

    async for chunk in stream:
        if close_at == "first-chunk" or chunk["is_finished"]:
            break
    await stream.aclose()

    assert observer.reports == reported
    # Only a response that reached its terminal event reports final usage.
    assert observer.finals == [close_at == "final-chunk"] * len(reported)


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["claude", "google", "antigravity"])
async def test_failing_observer_does_not_replace_the_stream_error(monkeypatch, provider):
    class BrokenObserver:
        def report(self, _protocol, _raw_usage, **_kwargs):
            raise RuntimeError("synthetic observer failure")

    raised = _lost_connection()
    lines, _ = _started_lines(provider)
    llm, _ = _handler(provider, monkeypatch, _Response(lines=lines, error=lambda: raised))

    _, error = await _collect_until_error(
        llm.astreaming(MODELS[provider], MESSAGES, koder_usage_observer=BrokenObserver())
    )

    assert error is raised


# ---------------------------------------------------------------------------
# All adapters: missing usage, non-streaming replies, and observer hygiene
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", PROVIDERS)
async def test_stream_without_provider_usage_reports_nothing(monkeypatch, provider):
    llm, _ = _handler(provider, monkeypatch, _stream_response(provider, reported=False))
    observer = Observer()

    chunks = await _collect(
        llm.astreaming(MODELS[provider], MESSAGES, koder_usage_observer=observer)
    )

    assert chunks[-1]["is_finished"]
    assert all(chunk["usage"] is None for chunk in chunks)
    assert observer.reports == []


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", PROVIDERS)
async def test_completion_reports_once_and_normalizes_the_prompt_total(monkeypatch, provider):
    llm, transport = _handler(provider, monkeypatch, _complete_response(provider))
    observer = Observer()

    response = await llm.acompletion(MODELS[provider], MESSAGES, koder_usage_observer=observer)

    assert response.choices[0].message.content == "Hello"
    assert _usage_view(response.usage) == _canonical_view(CANONICAL[provider])
    assert observer.reports == [(PROTOCOLS[provider], RAW_REPORTS[provider])]
    _assert_request_hygiene(transport, observer)


@pytest.mark.asyncio
async def test_google_completion_over_a_stream_reports_the_final_counts_once(monkeypatch):
    llm, transport = _handler("google", monkeypatch, _stream_response("google"))
    observer = Observer()

    response = await llm.acompletion(
        MODELS["google"], MESSAGES, stream=True, koder_usage_observer=observer
    )

    assert response.choices[0].message.content == "Hello"
    assert _usage_view(response.usage) == _canonical_view(GEMINI_CANONICAL)
    assert observer.reports == [("gemini", GEMINI_RAW)]
    _assert_request_hygiene(transport, observer)


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", PROVIDERS)
@pytest.mark.parametrize("delivery", ["kwarg", "optional_params"])
@pytest.mark.parametrize("streaming", [False, True], ids=["completion", "stream"])
async def test_observer_is_popped_from_either_delivery_and_never_sent(
    monkeypatch, provider, delivery, streaming
):
    response = _stream_response(provider) if streaming else _complete_response(provider)
    llm, transport = _handler(provider, monkeypatch, response)
    observer = Observer()
    # LiteLLM hands handler-specific request options over in optional_params.
    options = {"koder_usage_observer": observer, "temperature": 0.2}
    kwargs = options if delivery == "kwarg" else {"optional_params": options}

    if streaming:
        await _collect(llm.astreaming(MODELS[provider], MESSAGES, **kwargs))
    else:
        await llm.acompletion(MODELS[provider], MESSAGES, **kwargs)

    assert observer.reports == [(PROTOCOLS[provider], RAW_REPORTS[provider])]
    _assert_request_hygiene(transport, observer)
    # Only the observer is removed; other request options still reach the provider.
    body = transport.requests[0]["json"]
    if provider in ("google", "antigravity"):
        body = body["request"]["generationConfig"]
    assert body["temperature"] == 0.2


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", PROVIDERS)
async def test_failing_observer_does_not_drop_the_model_result(monkeypatch, provider):
    llm, _ = _handler(provider, monkeypatch, _stream_response(provider))

    class BrokenObserver:
        def report(self, _protocol, _raw_usage, **_kwargs):
            raise RuntimeError("synthetic observer failure")

    chunks = await _collect(
        llm.astreaming(MODELS[provider], MESSAGES, koder_usage_observer=BrokenObserver())
    )

    assert chunks[-1]["usage"] == CANONICAL[provider]


# ---------------------------------------------------------------------------
# X11: GenericStreamingChunk -> LiteLLM stream wrapper -> Agents SDK
# ---------------------------------------------------------------------------


@pytest.fixture
def unexpected_native_calls():
    return []


@pytest_asyncio.fixture
async def sdk_logging(monkeypatch, unexpected_native_calls):
    """Keep the real SDK's stream logging tasks inside this test's loop."""
    module = importlib.import_module("litellm.litellm_core_utils.logging_worker")
    worker = module.LoggingWorker()
    monkeypatch.setattr(module, "GLOBAL_LOGGING_WORKER", worker)
    try:
        yield
    finally:
        try:
            await asyncio.wait_for(worker.flush(), timeout=3)
        finally:
            await worker.stop()
            atexit.unregister(worker._flush_on_exit)
        assert unexpected_native_calls == []


@pytest.fixture
def sdk_state(monkeypatch, sdk_logging, unexpected_native_calls):
    """Private OAuth routes registered on isolated copies of the SDK registries."""
    sdk = providers.litellm
    for name in ("provider_list", "_custom_providers"):
        monkeypatch.setattr(sdk, name, list(getattr(sdk, name) or []))
    monkeypatch.setattr(sdk, "custom_provider_map", [])
    monkeypatch.setattr(sdk, "_koder_oauth_handlers", {}, raising=False)
    monkeypatch.setattr(sdk, "_koder_private_oauth_handlers", {}, raising=False)

    def forbid_native(*_args, **_kwargs):
        unexpected_native_calls.append(
            [(frame.name, frame.lineno) for frame in traceback.extract_stack(limit=9)]
        )
        raise AssertionError("Native provider/auth must not run in OAuth usage tests")

    monkeypatch.setattr(sdk.ChatGPTConfig, "_get_openai_compatible_provider_info", forbid_native)
    monkeypatch.setattr(
        importlib.import_module("litellm.main"), "_complete_custom_openai", forbid_native
    )
    return sdk


def _install(provider, monkeypatch, response):
    llm, transport = _handler(provider, monkeypatch, response)
    monkeypatch.setattr(providers, f"_{provider}_oauth_llm", llm)
    return transport


async def _sdk_events(stream, model):
    response = Response(
        id=FAKE_RESPONSES_ID,
        created_at=time.time(),
        model=model,
        object="response",
        output=[],
        tool_choice="auto",
        tools=[],
        parallel_tool_calls=False,
    )
    return [event async for event in ChatCmplStreamHandler.handle_stream(response, stream)]


def _sdk_usage_view(usage):
    return {
        "prompt_tokens": usage.input_tokens,
        "completion_tokens": usage.output_tokens,
        "total_tokens": usage.total_tokens,
        "cached_tokens": usage.input_tokens_details.cached_tokens,
        "cache_write_tokens": usage.input_tokens_details.cache_write_tokens,
        "reasoning_tokens": usage.output_tokens_details.reasoning_tokens,
    }


def _expected_sdk_view(provider):
    # The SDK stores unreported detail counters as 0.
    return {key: value or 0 for key, value in _canonical_view(CANONICAL[provider]).items()}


async def _model_events(provider):
    """Stream one turn through Koder's OAuth model and the SDK's chat stream handler."""
    model = OAuthAwareLitellmModel(model=MODELS[provider])
    return [
        event
        async for event in model.stream_response(
            "Be brief.",
            "hello",
            ModelSettings(include_usage=True),
            [],
            None,
            [],
            ModelTracing.DISABLED,
        )
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", PROVIDERS)
async def test_x11_reported_usage_reaches_the_sdk_exactly(sdk_state, monkeypatch, provider):
    _install(provider, monkeypatch, _stream_response(provider))

    events = await _model_events(provider)

    assert events[-1].type == "response.completed"
    assert _sdk_usage_view(events[-1].response.usage) == _expected_sdk_view(provider)


@pytest.mark.asyncio
async def test_x11_tool_call_stream_keeps_the_reported_usage(sdk_state, monkeypatch):
    # Tool calls take LiteLLM's general chunk-builder path, not the text-only one.
    lines = _sse(
        [
            {
                "type": "message_start",
                "message": {
                    "id": "msg_fixture",
                    "type": "message",
                    "role": "assistant",
                    "content": [],
                    "usage": ANTHROPIC_START_USAGE,
                },
            },
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "tool_use", "id": "toolu_fixture", "name": "lookup"},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "input_json_delta", "partial_json": '{"key": "value"}'},
            },
            {"type": "content_block_stop", "index": 0},
            {
                "type": "message_delta",
                "delta": {"stop_reason": "tool_use"},
                "usage": {"output_tokens": 40},
            },
            {"type": "message_stop"},
        ],
        named=True,
    )
    _install("claude", monkeypatch, _Response(lines=lines))

    events = await _model_events("claude")

    completed = events[-1].response
    assert [(item.type, item.name) for item in completed.output] == [("function_call", "lookup")]
    assert _sdk_usage_view(completed.usage) == _expected_sdk_view("claude")


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", PROVIDERS)
async def test_x11_routed_observer_gets_one_report_matching_the_sdk_usage(
    sdk_state, monkeypatch, provider
):
    transport = _install(provider, monkeypatch, _stream_response(provider))
    observer = Observer()

    stream = await oauth_routing.acompletion(
        model=MODELS[provider],
        messages=MESSAGES,
        stream=True,
        stream_options={"include_usage": True},
        koder_usage_observer=observer,
    )
    events = await _sdk_events(stream, MODELS[provider])

    assert _sdk_usage_view(events[-1].response.usage) == _expected_sdk_view(provider)
    assert observer.reports == [(PROTOCOLS[provider], RAW_REPORTS[provider])]
    _assert_request_hygiene(transport, observer)


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", PROVIDERS)
async def test_x11_missing_usage_reaches_the_sdk_as_an_unreported_estimate(
    sdk_state, monkeypatch, provider
):
    # LiteLLM fills a stream without usage from its local token counter, so the
    # SDK still sees non-zero usage. Only the absent report marks it an estimate.
    transport = _install(provider, monkeypatch, _stream_response(provider, reported=False))
    observer = Observer()

    stream = await oauth_routing.acompletion(
        model=MODELS[provider],
        messages=MESSAGES,
        stream=True,
        stream_options={"include_usage": True},
        koder_usage_observer=observer,
    )
    events = await _sdk_events(stream, MODELS[provider])

    usage = events[-1].response.usage
    assert usage.input_tokens > 0
    assert usage.input_tokens_details.cached_tokens == 0
    assert observer.reports == []
    _assert_request_hygiene(transport, observer)


# ---------------------------------------------------------------------------
# Full chain: a Koder model wrapper (or llm_completion) observes the call,
# private routing hands its per-request observer to the real adapter, and the
# owner's tracker records the adapter's report, or a missing record when the
# provider reported no usage. The observer never reaches the provider request.
# ---------------------------------------------------------------------------

# (input_total, input_uncached, cache_read, cache_write, output_total) of the
# fixture usage after each protocol's normalization.
RECORDED = {
    "claude": (9312, 12, 9000, 300, 40),
    "chatgpt": (9312, 12, 9000, 300, 40),
    # Gemini bills no per-request cache writes; thoughts count as output.
    "google": (9312, 312, 9000, 0, 10),
    "antigravity": (9312, 312, 9000, 0, 10),
}


def _recorded_view(record):
    return tuple(
        record[name]
        for name in ("input_total", "input_uncached", "cache_read", "cache_write", "output_total")
    )


def _assert_observer_never_sent(transport):
    """Nothing about the usage observer reaches any provider request."""
    assert transport.requests
    for request in transport.requests:
        sent = json.dumps(request["json"]) + json.dumps(request["headers"])
        assert "koder_usage_observer" not in sent
        assert "UsageObserver" not in sent


def _assert_owner_recorded(owner, provider, *, reported, operation_kind):
    (record,) = owner.tracker.recent_requests()
    assert (record["owner_session_id"], record["operation_kind"]) == ("oauth-owner", operation_kind)
    assert (record["transport_kind"], record["public_model"]) == ("oauth", MODELS[provider])
    assert record["status"] == "completed"
    # Subscription routes are never priced, whatever they reported.
    assert record["cost_completeness"] == "unavailable"
    summary = owner.tracker.summary()
    assert summary.model_request_count == 1
    assert (summary.total_cost, summary.cost_unavailable) == (0, True)
    if reported:
        assert record["usage_quality"] == "reported"
        assert _recorded_view(record) == RECORDED[provider]
        assert summary.cache_hit_rate == pytest.approx(9000 / 9312)
    else:
        # LiteLLM's local estimate (or a handler's zero fill) is never billed.
        assert record["usage_quality"] == "missing"
        assert _recorded_view(record) == (None,) * 5
        assert summary.cache_hit_rate is None


def _wrapper_call_args():
    return dict(
        system_instructions="Be brief.",
        input="hello",
        model_settings=ModelSettings(include_usage=True),
        tools=[],
        output_schema=None,
        handoffs=[],
        tracing=ModelTracing.DISABLED,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("reported", [True, False], ids=["reported", "missing"])
@pytest.mark.parametrize("stream", [True, False], ids=["stream", "complete"])
@pytest.mark.parametrize("provider", PROVIDERS)
async def test_model_wrapper_records_the_adapter_report_for_its_owner(
    sdk_state, monkeypatch, provider, stream, reported
):
    response = (
        _stream_response(provider, reported=reported)
        if stream
        else _complete_response(provider, reported=reported)
    )
    transport = _install(provider, monkeypatch, response)
    model = RetryingLitellmModel(model=MODELS[provider], context_window=200_000)
    owner = UsageOwner(tracker=UsageTracker(), session_id="oauth-owner")

    with usage_scope(owner, MAIN):
        if stream:
            events = [event async for event in model.stream_response(**_wrapper_call_args())]
            sdk_usage = events[-1].response.usage
        else:
            sdk_usage = (await model.get_response(**_wrapper_call_args())).usage

    if reported:
        assert _sdk_usage_view(sdk_usage) == _expected_sdk_view(provider)
    elif stream:
        # The SDK still sees LiteLLM's local estimate; only the record says missing.
        assert sdk_usage.input_tokens > 0
    _assert_owner_recorded(owner, provider, reported=reported, operation_kind=MAIN)
    _assert_observer_never_sent(transport)


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", PROVIDERS)
async def test_unobserved_oauth_call_sends_the_same_request_and_records_nothing(
    sdk_state, monkeypatch, provider
):
    observed = _install(provider, monkeypatch, _stream_response(provider))
    owner = UsageOwner(tracker=UsageTracker(), session_id="oauth-owner")
    with usage_scope(owner, MAIN):
        await _consume_wrapper_stream(provider)
    unobserved = _install(provider, monkeypatch, _stream_response(provider))

    events = await _consume_wrapper_stream(provider)

    assert _sdk_usage_view(events[-1].response.usage) == _expected_sdk_view(provider)
    assert len(owner.tracker.recent_requests()) == 1
    # Observation adds nothing to the wire request.
    assert _wire_bodies(unobserved) == _wire_bodies(observed)


def _wire_bodies(transport):
    # Antigravity's envelope carries a fresh requestId outside the prompt (design 7.5).
    return [
        {key: value for key, value in request["json"].items() if key != "requestId"}
        for request in transport.requests
    ]


async def _consume_wrapper_stream(provider):
    model = RetryingLitellmModel(model=MODELS[provider], context_window=200_000)
    return [event async for event in model.stream_response(**_wrapper_call_args())]


def _completion_route(monkeypatch, model):
    """Resolve ``llm_completion`` to the OAuth ``model``; provider I/O stays synthetic."""
    monkeypatch.setattr(
        client, "_resolve_completion_settings", lambda _model: (None, None, "openai", model, False)
    )
    monkeypatch.setattr(client, "_setup_provider_env_vars", lambda *_args: None)
    monkeypatch.setattr(
        client, "_compute_effective_model", lambda *_a, **_k: (model, False, "oauth-managed")
    )
    monkeypatch.setattr(client, "get_configured_context_window", lambda *_a, **_k: 200_000)
    monkeypatch.setattr(client, "_resolve_base_url", lambda *_args: None)
    monkeypatch.setattr(
        client, "estimate_model_request_preflight", lambda **_kwargs: SimpleNamespace(fits=True)
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("reported", [True, False], ids=["reported", "missing"])
@pytest.mark.parametrize("provider", PROVIDERS)
async def test_llm_completion_records_the_adapter_report_for_its_owner(
    sdk_state, monkeypatch, provider, reported
):
    transport = _install(provider, monkeypatch, _complete_response(provider, reported=reported))
    _completion_route(monkeypatch, MODELS[provider])
    owner = UsageOwner(tracker=UsageTracker(), session_id="oauth-owner")

    with usage_scope(owner, TITLE):
        text = await client.llm_completion(MESSAGES, response_reserve=64)

    assert text == "Hello"
    _assert_owner_recorded(owner, provider, reported=reported, operation_kind=TITLE)
    _assert_observer_never_sent(transport)


# ---------------------------------------------------------------------------
# S03 through the wrapper: a failed or cut-off stream is recorded as failed,
# with the usage its adapter reported, and is never turned into a success.
# ---------------------------------------------------------------------------

# A running output count, reported before a stream is cut off short of message_stop.
CLAUDE_RUNNING_DELTA = {
    "type": "message_delta",
    "delta": {"stop_reason": "end_turn"},
    "usage": {"output_tokens": 25},
}
# The record of a stream that failed after its first text, per protocol and way
# of failing: a terminal failure event, a lost connection ("interrupted"), or a
# body that ends before the protocol's terminal event ("ended").
# (usage_quality, (input_total, input_uncached, cache_read, cache_write, output_total)).
FAILED_RECORDS = {
    # A terminal event reports the whole response's usage; a cut stream has none.
    ("chatgpt", "terminal"): ("reported", RECORDED["chatgpt"]),
    ("chatgpt", "interrupted"): ("missing", (None,) * 5),
    ("chatgpt", "ended"): ("missing", (None,) * 5),
    # message_start's input and cache counts; the output count never arrived.
    ("claude", "terminal"): ("partial", (9312, 12, 9000, 300, None)),
    ("claude", "interrupted"): ("partial", (9312, 12, 9000, 300, None)),
    ("claude", "ended"): ("partial", (9312, 12, 9000, 300, None)),
    # Running counts seen before the cut are known, but not the response's last.
    ("claude", "interrupted-after-delta"): ("partial", (9312, 12, 9000, 300, 25)),
    ("google", "terminal"): ("partial", (9312, 312, 9000, 0, 2)),
    ("google", "interrupted"): ("partial", (9312, 312, 9000, 0, 2)),
    ("antigravity", "terminal"): ("partial", (9312, 312, 9000, 0, 2)),
    ("antigravity", "interrupted"): ("partial", (9312, 312, 9000, 0, 2)),
}
# Records whose every count is known, but only as running counts: the adapter
# reports them as not the response's last, so they stay partial.
NON_FINAL_REPORTS = [
    ("claude", "interrupted-after-delta"),
    ("google", "terminal"),
    ("google", "interrupted"),
    ("antigravity", "terminal"),
    ("antigravity", "interrupted"),
]
TERMINAL_FAILURES = {
    "chatgpt": {
        "type": "response.failed",
        "response": {"id": "resp_fixture", "status": "failed", "usage": RESPONSES_RAW},
    },
    "claude": {"type": "error", "error": {"type": "api_error", "message": PROVIDER_TEXT}},
    "google": {"error": {"code": 500, "status": "INTERNAL", "message": PROVIDER_TEXT}},
    "antigravity": {"error": {"code": 500, "status": "INTERNAL", "message": PROVIDER_TEXT}},
}


def _error_chain(error):
    """``error`` and every error it wraps, as LiteLLM and the SDK nest them."""
    chain, pending = [], [error]
    while pending:
        current = pending.pop(0)
        if current is None or any(current is seen for seen in chain):
            continue
        chain.append(current)
        wrapped = getattr(current, "original_exception", None)
        pending += [wrapped, current.__cause__, current.__context__]
    return chain


def _failing_stream(provider, failure):
    """A provider stream that fails as ``failure`` after its first text."""
    if failure == "terminal":
        return _Response(lines=_started_lines(provider, TERMINAL_FAILURES[provider])[0])
    if failure == "ended":
        return _Response(lines=_started_lines(provider)[0])
    tail = [CLAUDE_RUNNING_DELTA] if failure == "interrupted-after-delta" else []
    return _Response(lines=_started_lines(provider, *tail)[0], error=_lost_connection)


async def _stream_failing_turn(monkeypatch, provider, failure):
    """Stream one failing turn through Koder's model wrapper."""
    transport = _install(provider, monkeypatch, _failing_stream(provider, failure))
    model = RetryingLitellmModel(model=MODELS[provider], context_window=200_000)
    owner = UsageOwner(tracker=UsageTracker(), session_id="oauth-owner")
    events = []

    with usage_scope(owner, MAIN), pytest.raises(Exception) as caught:
        async for event in model.stream_response(**_wrapper_call_args()):
            events.append(event.type)

    (record,) = owner.tracker.recent_requests()
    return SimpleNamespace(record=record, events=events, error=caught.value, transport=transport)


@pytest.mark.asyncio
@pytest.mark.parametrize(("provider", "failure"), list(FAILED_RECORDS))
async def test_model_wrapper_records_a_failed_stream_with_its_known_usage(
    sdk_state, monkeypatch, provider, failure
):
    failed = await _stream_failing_turn(monkeypatch, provider, failure)

    # The streamed text reached the consumer, but the response never completed.
    assert "response.output_text.delta" in failed.events
    assert "response.completed" not in failed.events
    quality, recorded = FAILED_RECORDS[provider, failure]
    assert failed.record["status"] == "failed"
    assert _recorded_view(failed.record) == recorded
    assert failed.record["usage_quality"] == quality
    # Text already reached the consumer, so the wrapper did not replay the request.
    assert len(failed.transport.requests) == 1
    chain = _error_chain(failed.error)
    if failure.startswith("interrupted"):
        assert any(isinstance(error, aiohttp.ClientPayloadError) for error in chain)
    else:
        # LiteLLM wraps the adapter's error; its replay veto stays reachable.
        assert any(getattr(error, "unsafe_to_replay", False) for error in chain)


@pytest.mark.asyncio
@pytest.mark.parametrize(("provider", "failure"), NON_FINAL_REPORTS)
async def test_model_wrapper_records_running_counts_of_a_cut_stream_as_partial(
    sdk_state, monkeypatch, provider, failure
):
    failed = await _stream_failing_turn(monkeypatch, provider, failure)

    assert failed.record["usage_quality"] == "partial"


# The usage view recorded for a response that fails before any output.
SILENT_FAILURE_RECORDS = {
    ("chatgpt", "terminal"): RECORDED["chatgpt"],
    ("chatgpt", "ended"): (None,) * 5,
    ("claude", "terminal"): (9312, 12, 9000, 300, None),
    ("claude", "ended"): (9312, 12, 9000, 300, None),
    ("google", "terminal"): (None,) * 5,
    ("antigravity", "terminal"): (None,) * 5,
}


def _response_failing_before_output(provider, failure):
    """A response that fails as ``failure`` before any chunk reaches the SDK."""
    if provider == "claude":
        events, named = _claude_started()[:1], True  # message_start alone
    elif provider == "chatgpt":
        events, named = _codex_started()[:1], True  # response.created alone
    else:
        events, named = [], False
    if failure == "terminal":
        events.append(TERMINAL_FAILURES[provider])
    return _Response(lines=_sse(events, named=named))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "call", "failure"),
    [
        *[(provider, "stream", failure) for provider, failure in SILENT_FAILURE_RECORDS],
        # The Codex backend answers non-streaming requests with SSE too.
        ("chatgpt", "complete", "terminal"),
        ("chatgpt", "complete", "ended"),
        ("chatgpt", "llm_completion", "terminal"),
    ],
)
async def test_model_wrapper_never_replays_a_response_that_failed_before_any_output(
    sdk_state, monkeypatch, provider, call, failure
):
    # LiteLLM turns every adapter error into a retryable one (MidStreamFallbackError,
    # APIConnectionError); only the error's unsafe_to_replay mark can stop the retry.
    monkeypatch.setattr("koder_agent.agentic.agent._retry_wait_seconds", lambda *_args: 0)
    monkeypatch.setattr(client._llm_completion_attempts.retry, "wait", lambda _state: 0)
    transport = _install(provider, monkeypatch, _response_failing_before_output(provider, failure))
    if call == "llm_completion":
        _completion_route(monkeypatch, MODELS[provider])
    model = RetryingLitellmModel(model=MODELS[provider], context_window=200_000)
    owner = UsageOwner(tracker=UsageTracker(), session_id="oauth-owner")

    with usage_scope(owner, MAIN), pytest.raises(Exception):
        if call == "stream":
            async for _event in model.stream_response(**_wrapper_call_args()):
                pass
        elif call == "complete":
            await model.get_response(**_wrapper_call_args())
        else:
            await client.llm_completion(MESSAGES, response_reserve=64)

    (record,) = owner.tracker.recent_requests()
    assert record["status"] == "failed"
    assert _recorded_view(record) == SILENT_FAILURE_RECORDS[provider, failure]
    assert len(transport.requests) == 1

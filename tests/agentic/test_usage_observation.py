"""Model wrappers observe each call once: transport, timing, status and provider usage.

Provider I/O is replaced below the wrappers (the SDK fetch, LiteLLM dispatch,
or a synthetic OAuth handler), so the Koder observation path runs unchanged.
"""

from __future__ import annotations

import asyncio
import atexit
import importlib
from types import SimpleNamespace

import litellm.exceptions
import pytest
import pytest_asyncio
from agents import ModelBehaviorError, ModelSettings
from agents.extensions.models import litellm_model as sdk
from agents.models._retry_runtime import provider_managed_retries_disabled
from agents.models.interface import ModelTracing
from agents.models.openai_responses import OpenAIResponsesModel
from litellm.llms.custom_llm import CustomLLM
from litellm.types.llms.openai import ResponsesAPIResponse
from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionChunk
from openai.types.responses import (
    Response,
    ResponseCompletedEvent,
    ResponseCreatedEvent,
    ResponseIncompleteEvent,
    ResponseOutputMessage,
    ResponseOutputRefusal,
    ResponseOutputText,
    ResponseTextDeltaEvent,
)
from openai.types.responses.response_usage import (
    InputTokensDetails,
    OutputTokensDetails,
    ResponseUsage,
)

from koder_agent.agentic import agent as agent_module
from koder_agent.agentic.agent import PreflightOpenAIResponsesModel, RetryingLitellmModel
from koder_agent.auth import oauth_routing, providers
from koder_agent.core.usage_collector import MAIN, TITLE, UsageOwner, usage_scope
from koder_agent.core.usage_tracker import UsageTracker
from koder_agent.utils import client

ANTHROPIC_RAW = {
    "input_tokens": 500,
    "cache_read_input_tokens": 8_000,
    "cache_creation_input_tokens": 1_500,
    "cache_creation": {"ephemeral_5m_input_tokens": 1_000, "ephemeral_1h_input_tokens": 500},
    "output_tokens": 1_000,
}


def _owner() -> UsageOwner:
    return UsageOwner(tracker=UsageTracker(), session_id="observed-session")


def _only_record(owner: UsageOwner) -> dict:
    (record,) = owner.tracker.recent_requests()
    return record


def _usage(input_tokens, output_tokens, cached, written=None):
    details = {"cached_tokens": cached}
    if written is not None:
        details["cache_write_tokens"] = written
    return ResponseUsage.model_construct(
        input_tokens=input_tokens,
        input_tokens_details=InputTokensDetails.model_construct(**details),
        output_tokens=output_tokens,
        output_tokens_details=OutputTokensDetails.model_construct(reasoning_tokens=0),
        total_tokens=input_tokens + output_tokens,
    )


def _response(status="completed", usage=None, output=()):
    return Response.model_construct(
        id="resp_observed",
        created_at=1,
        model="koder-test/native",
        object="response",
        output=list(output),
        status=status,
        usage=usage,
        error=None,
        incomplete_details=None,
    )


class _ProviderStream:
    def __init__(self, events, block_after=False):
        self.events = iter(events)
        self.block_after = block_after
        self.blocked = asyncio.Event()

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return next(self.events)
        except StopIteration:
            if self.block_after:
                self.blocked.set()
                await asyncio.Event().wait()
            raise StopAsyncIteration from None

    async def close(self):
        return None


def _native_model(monkeypatch, fetched, *, official=False, **client_options):
    base_url = "https://api.openai.com/v1" if official else "https://gateway.invalid/v1"
    model = PreflightOpenAIResponsesModel(
        "koder-test/native",
        AsyncOpenAI(api_key="sk-synthetic", base_url=base_url, **client_options),
        context_window=128_000,
    )

    async def fetch(_self, *_args, **_kwargs):
        return fetched

    # Replace the SDK's fetch, below the wrapper's own hook on it.
    monkeypatch.setattr(OpenAIResponsesModel, "_fetch_response", fetch)
    return model


def _call_args():
    return dict(
        system_instructions="Synthetic instructions.",
        input="synthetic prompt",
        model_settings=ModelSettings(include_usage=True),
        tools=[],
        output_schema=None,
        handoffs=[],
        tracing=ModelTracing.DISABLED,
    )


def _delta(text="partial"):
    return ResponseTextDeltaEvent.model_construct(
        type="response.output_text.delta",
        delta=text,
        item_id="msg_observed",
        output_index=0,
        content_index=0,
        logprobs=[],
        sequence_number=1,
    )


async def _consume(stream):
    return [event async for event in stream]


@pytest.mark.asyncio
@pytest.mark.parametrize(("official", "cache_write"), [(True, 0), (False, None)])
async def test_native_stream_records_terminal_usage_timing_and_status(
    monkeypatch, official, cache_write
):
    completed = ResponseCompletedEvent.model_construct(
        type="response.completed",
        response=_response(usage=_usage(10_000, 1_000, cached=8_000)),
        sequence_number=2,
    )
    created = ResponseCreatedEvent.model_construct(
        type="response.created", response=_response("in_progress"), sequence_number=0
    )
    model = _native_model(
        monkeypatch, _ProviderStream([created, _delta(), completed]), official=official
    )
    owner = _owner()

    with usage_scope(owner, MAIN, agent_run=True) as scope:
        events = await _consume(model.stream_response(**_call_args()))

    assert len(events) == 3
    record = _only_record(owner)
    assert record["transport_kind"] == "native_responses"
    assert (record["status"], record["operation_kind"]) == ("completed", MAIN)
    assert (record["input_total"], record["cache_read"], record["output_total"]) == (
        10_000,
        8_000,
        1_000,
    )
    # Only the official API proves that absent writes were not billed.
    assert record["cache_write"] == cache_write
    assert record["first_content_ms"] is not None and record["elapsed_ms"] is not None
    assert [item.local_request_id for item in scope.run.records] == [record["local_request_id"]]


@pytest.mark.asyncio
async def test_s03_native_terminal_failure_keeps_its_usage_and_failed_status(monkeypatch):
    incomplete = ResponseIncompleteEvent.model_construct(
        type="response.incomplete",
        response=_response("incomplete", usage=_usage(4_000, 300, cached=1_000, written=0)),
        sequence_number=2,
    )
    model = _native_model(monkeypatch, _ProviderStream([_delta(), incomplete]))
    owner = _owner()

    with usage_scope(owner, MAIN), pytest.raises(ModelBehaviorError):
        await _consume(model.stream_response(**_call_args()))

    record = _only_record(owner)
    assert (record["status"], record["input_total"], record["output_total"]) == (
        "failed",
        4_000,
        300,
    )
    assert record["usage_quality"] == "reported"


@pytest.mark.asyncio
async def test_s03_cancelled_native_stream_is_recorded_as_cancelled(monkeypatch):
    provider = _ProviderStream([_delta()], block_after=True)
    model = _native_model(monkeypatch, provider)
    owner = _owner()

    with usage_scope(owner, MAIN):
        consumer = asyncio.create_task(_consume(model.stream_response(**_call_args())))
    await asyncio.wait_for(provider.blocked.wait(), timeout=5)
    consumer.cancel()
    with pytest.raises(asyncio.CancelledError):
        await consumer

    record = _only_record(owner)
    assert (record["status"], record["usage_quality"]) == ("cancelled", "missing")
    assert record["first_content_ms"] is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("official", [True, False])
async def test_native_get_response_uses_the_raw_snapshot_without_leaking_it(monkeypatch, official):
    model = _native_model(
        monkeypatch, _response(usage=_usage(2_000, 50, cached=1_500)), official=official
    )
    owner = _owner()

    with usage_scope(owner, MAIN):
        response = await model.get_response(**_call_args())

    assert response.raw_usage is None  # The caller did not ask for raw usage.
    record = _only_record(owner)
    assert (record["input_total"], record["cache_read"]) == (2_000, 1_500)
    assert record["cache_write"] == (0 if official else None)
    assert record["cache_details_known"] is official
    assert record["first_content_ms"] is None


def _message(content, status="completed"):
    return ResponseOutputMessage.model_construct(
        id="msg_observed", type="message", role="assistant", status=status, content=[content]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "output", "recorded"),
    [
        ("completed", [], "completed"),
        (
            "completed",
            [_message(ResponseOutputRefusal.model_construct(type="refusal", refusal="No."))],
            "completed",
        ),
        (
            "incomplete",
            [
                _message(
                    ResponseOutputText.model_construct(
                        type="output_text", text="partial", annotations=[]
                    ),
                    status="incomplete",
                )
            ],
            "failed",
        ),
        ("failed", [], "failed"),
        ("cancelled", [], "cancelled"),
    ],
    ids=["empty-output", "refusal", "incomplete", "failed", "cancelled"],
)
async def test_s03_native_response_status_is_recorded_independently_of_its_usage(
    monkeypatch, status, output, recorded
):
    usage = _usage(3_000, 40, cached=0, written=0)
    model = _native_model(monkeypatch, _response(status, usage=usage, output=output), official=True)
    owner = _owner()

    with usage_scope(owner, MAIN):
        response = await model.get_response(**_call_args())

    assert response.output == output  # The SDK's result reaches the caller unchanged.
    record = _only_record(owner)
    assert (record["status"], record["usage_quality"]) == (recorded, "reported")
    assert (record["input_total"], record["output_total"]) == (3_000, 40)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("client_options", "runner_owns_retries", "known"),
    [
        ({}, False, False),
        ({"max_retries": 3}, False, False),
        ({"max_retries": 0}, False, True),
        ({"max_retries": 3}, True, True),
    ],
    ids=["client-default", "client-retries", "no-client-retries", "runner-retries"],
)
async def test_native_attempts_are_unknown_while_the_openai_client_retries_on_its_own(
    monkeypatch, client_options, runner_owns_retries, known
):
    model = _native_model(monkeypatch, _response(usage=_usage(100, 5, cached=0)), **client_options)
    owner = _owner()

    with usage_scope(owner, MAIN), provider_managed_retries_disabled(runner_owns_retries):
        await model.get_response(**_call_args())

    assert _only_record(owner)["attempts_known"] is known


def _chat_response(usage):
    return sdk.litellm.ModelResponse(
        id="chat-observed",
        model="provider-model",
        choices=[
            {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}
        ],
        usage=usage,
    )


def _chunk(content=None, usage=None, finish_reason=None):
    delta = {"role": "assistant", "content": content} if content else {}
    return ChatCompletionChunk(
        id="chat-stream",
        created=1,
        model="provider-model",
        object="chat.completion.chunk",
        choices=[]
        if usage is not None
        else [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        usage=usage,
    )


def _litellm_model(model="openai/koder-test"):
    return RetryingLitellmModel(
        model=model,
        base_url="https://gateway.invalid/v1",
        api_key="sk-synthetic",
        context_window=128_000,
    )


@pytest.mark.asyncio
async def test_litellm_chat_response_keeps_raw_ttl_buckets(monkeypatch):
    async def acompletion(**_kwargs):
        return _chat_response(
            {
                "prompt_tokens": 10_000,
                "completion_tokens": 1_000,
                "total_tokens": 11_000,
                "prompt_tokens_details": {
                    "cached_tokens": 8_000,
                    "cache_creation_tokens": 1_500,
                    "cache_creation_token_details": {
                        "ephemeral_5m_input_tokens": 1_000,
                        "ephemeral_1h_input_tokens": 500,
                    },
                },
            }
        )

    monkeypatch.setattr(sdk.litellm, "acompletion", acompletion)
    owner = _owner()

    with usage_scope(owner, MAIN):
        await _litellm_model().get_response(**_call_args())

    record = _only_record(owner)
    assert record["transport_kind"] == "litellm_chat"
    assert (record["input_uncached"], record["cache_read"], record["cache_write"]) == (
        500,
        8_000,
        1_500,
    )
    # The SDK's converted usage drops TTL buckets; the raw LiteLLM usage keeps them.
    assert record["cache_write_by_ttl"] == {"5m": 1_000, "1h": 500}


def _stream_of(chunks, error=None):
    async def stream():
        for chunk in chunks:
            yield chunk
        if error is not None:
            raise error

    return stream()


@pytest.mark.asyncio
async def test_litellm_chat_stream_uses_raw_usage_not_sdk_zero_fill(monkeypatch):
    chunks = [
        _chunk("hello"),
        _chunk(finish_reason="stop"),
        _chunk(
            usage={
                "prompt_tokens": 1_000,
                "completion_tokens": 20,
                "total_tokens": 1_020,
                "prompt_tokens_details": {"cached_tokens": 700},
            }
        ),
    ]

    async def acompletion(**_kwargs):
        return _stream_of(chunks)

    monkeypatch.setattr(sdk.litellm, "acompletion", acompletion)
    owner = _owner()

    with usage_scope(owner, MAIN):
        events = await _consume(_litellm_model().stream_response(**_call_args()))

    completed = next(event for event in events if event.type == "response.completed")
    assert completed.response.usage.input_tokens_details.cache_write_tokens == 0  # SDK fill.
    record = _only_record(owner)
    assert (record["input_total"], record["cache_read"], record["cache_write"]) == (
        1_000,
        700,
        None,
    )
    assert record["cache_details_known"] is False
    assert record["first_content_ms"] is not None


@pytest.mark.asyncio
async def test_s03_failed_litellm_stream_keeps_the_usage_it_reported(monkeypatch):
    usage = {"prompt_tokens": 900, "completion_tokens": 5, "total_tokens": 905}

    async def acompletion(**_kwargs):
        return _stream_of([_chunk("partial"), _chunk(usage=usage)], RuntimeError("stream broke"))

    monkeypatch.setattr(sdk.litellm, "acompletion", acompletion)
    owner = _owner()

    with usage_scope(owner, MAIN), pytest.raises(RuntimeError, match="stream broke"):
        await _consume(_litellm_model().stream_response(**_call_args()))

    record = _only_record(owner)
    assert (record["status"], record["input_total"], record["output_total"]) == ("failed", 900, 5)


@pytest.mark.asyncio
async def test_retries_inside_the_wrapper_are_attempts_of_one_observed_call(monkeypatch):
    attempts = []

    async def acompletion(**_kwargs):
        attempts.append(True)
        if len(attempts) == 1:
            raise litellm.exceptions.InternalServerError(
                message="synthetic retry", model="fixture", llm_provider="fixture"
            )
        return _stream_of(
            [
                _chunk("ok"),
                _chunk(usage={"prompt_tokens": 40, "completion_tokens": 2, "total_tokens": 42}),
            ]
        )

    async def no_sleep(_seconds):
        return None

    monkeypatch.setattr(sdk.litellm, "acompletion", acompletion)
    monkeypatch.setattr("koder_agent.agentic.agent.asyncio.sleep", no_sleep)
    owner = _owner()

    with usage_scope(owner, MAIN):
        await _consume(_litellm_model().stream_response(**_call_args()))

    assert len(attempts) == 2
    record = _only_record(owner)
    assert (record["status"], record["input_total"]) == ("completed", 40)
    # Koder's loop owns every retry: LiteLLM's and the OpenAI SDK's are off.
    assert record["attempts_known"] is True


COPILOT_CODEX = "github_copilot/gpt-5-codex"
# Reported zeros: the SDK usage built from them cannot tell them from absent counters.
COPILOT_USAGE = {
    "input_tokens": 3_000,
    "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
    "output_tokens": 40,
    "total_tokens": 3_040,
}


def _assert_copilot_usage(record, status):
    assert (record["transport_kind"], record["status"]) == ("litellm_responses", status)
    assert (record["input_total"], record["cache_read"], record["cache_write"]) == (3_000, 0, 0)
    assert (record["output_total"], record["usage_quality"]) == (40, "reported")
    assert record["cache_details_known"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "recorded"),
    [("completed", "completed"), ("failed", "failed"), ("incomplete", "failed")],
)
async def test_s03_litellm_responses_keep_the_reported_usage_whatever_the_status(
    monkeypatch, status, recorded
):
    async def aresponses(**_kwargs):
        return ResponsesAPIResponse(
            id="resp_copilot", created_at=1, status=status, output=[], usage=COPILOT_USAGE
        )

    monkeypatch.setattr(agent_module.litellm, "aresponses", aresponses)
    owner = _owner()

    with usage_scope(owner, MAIN):
        if recorded == "completed":
            await _litellm_model(COPILOT_CODEX).get_response(**_call_args())
        else:
            with pytest.raises(ModelBehaviorError, match="terminal status"):
                await _litellm_model(COPILOT_CODEX).get_response(**_call_args())

    _assert_copilot_usage(_only_record(owner), recorded)


@pytest.mark.asyncio
async def test_s03_a_completed_event_whose_response_failed_is_recorded_as_failed(monkeypatch):
    completed = {
        "type": "response.completed",
        "sequence_number": 1,
        "response": {
            "id": "resp_copilot",
            "created_at": 1,
            "object": "response",
            "status": "failed",
            "output": [],
            "usage": COPILOT_USAGE,
        },
    }

    async def aresponses(**_kwargs):
        return _stream_of([completed])

    monkeypatch.setattr(agent_module.litellm, "aresponses", aresponses)
    owner = _owner()

    with usage_scope(owner, MAIN), pytest.raises(ModelBehaviorError, match="terminal status"):
        await _consume(_litellm_model(COPILOT_CODEX).stream_response(**_call_args()))

    _assert_copilot_usage(_only_record(owner), "failed")


def _gemini_usage(**usage_metadata):
    """LiteLLM's own conversion of a Gemini ``usageMetadata``."""
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import (
        VertexGeminiConfig,
    )

    return VertexGeminiConfig._calculate_usage({"usageMetadata": usage_metadata})


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "usage", "expected"),
    [
        # Gemini omits zero counters and bills no per-request cache writes.
        (
            "gemini/gemini-2.5-flash",
            lambda: _gemini_usage(
                promptTokenCount=12_000, candidatesTokenCount=300, totalTokenCount=12_300
            ),
            (12_000, 0, 0, "complete"),
        ),
        (
            "vertex_ai/gemini-2.5-flash",
            lambda: _gemini_usage(
                promptTokenCount=12_000,
                cachedContentTokenCount=8_000,
                candidatesTokenCount=300,
                totalTokenCount=12_300,
            ),
            (4_000, 8_000, 0, "complete"),
        ),
        # DeepSeek reports every cache hit and bills no writes.
        (
            "deepseek/deepseek-chat",
            lambda: {
                "prompt_tokens": 12_000,
                "completion_tokens": 300,
                "total_tokens": 12_300,
                "prompt_cache_hit_tokens": 8_000,
                "prompt_cache_miss_tokens": 4_000,
            },
            (4_000, 8_000, 0, "complete"),
        ),
        # A gateway may bill writes it did not report: the split stays unknown.
        (
            "openrouter/openai/gpt-4.1",
            lambda: {
                "prompt_tokens": 12_000,
                "completion_tokens": 300,
                "total_tokens": 12_300,
                "prompt_tokens_details": {"cached_tokens": 8_000},
            },
            (None, 8_000, None, "partial"),
        ),
    ],
    ids=["gemini", "vertex-gemini", "deepseek", "gateway"],
)
async def test_chat_routes_that_bill_no_cache_writes_keep_complete_cache_details(
    monkeypatch, model, usage, expected
):
    async def acompletion(**_kwargs):
        return _chat_response(usage())

    monkeypatch.setattr(sdk.litellm, "acompletion", acompletion)
    owner = _owner()

    with usage_scope(owner, MAIN):
        await _litellm_model(model).get_response(**_call_args())

    record = _only_record(owner)
    assert (record["transport_kind"], record["input_total"]) == ("litellm_chat", 12_000)
    assert (
        record["input_uncached"],
        record["cache_read"],
        record["cache_write"],
        record["cost_completeness"],
    ) == expected
    assert record["cache_details_known"] is (expected[0] is not None)


@pytest.mark.asyncio
async def test_unobserved_calls_keep_the_sdk_request_unchanged(monkeypatch):
    seen = []

    async def acompletion(**kwargs):
        seen.append(kwargs)
        return _chat_response({"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2})

    monkeypatch.setattr(sdk.litellm, "acompletion", acompletion)

    await _litellm_model().get_response(**_call_args())
    owner = _owner()
    with usage_scope(owner, MAIN):
        await _litellm_model().get_response(**_call_args())

    assert seen[0] == seen[1]
    assert not any("koder" in key for key in seen[1])


# --- OAuth routes, through the real private routing and LiteLLM dispatch ---


@pytest_asyncio.fixture
async def logging_owner(monkeypatch):
    """Keep LiteLLM's async logging tasks inside this test's loop."""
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


@pytest.fixture
def oauth_sdk(monkeypatch, logging_owner):
    sdk_module = providers.litellm
    for name in ("provider_list", "_custom_providers"):
        monkeypatch.setattr(sdk_module, name, list(getattr(sdk_module, name) or []))
    monkeypatch.setattr(sdk_module, "custom_provider_map", [])
    monkeypatch.setattr(sdk_module, "model_cost", dict(sdk_module.model_cost))
    monkeypatch.setattr(sdk_module, "_koder_oauth_handlers", {}, raising=False)
    monkeypatch.setattr(sdk_module, "_koder_private_oauth_handlers", {}, raising=False)
    return sdk_module


class ReportingHandler(CustomLLM):
    """A synthetic Claude OAuth handler that reports raw usage, or nothing."""

    def __init__(self, report: bool):
        super().__init__()
        self.report = report
        self.calls = []

    def _observe(self, kwargs):
        self.calls.append(kwargs)
        observer = kwargs.get("koder_usage_observer")
        if self.report and observer is not None:
            observer.report("anthropic", ANTHROPIC_RAW)

    async def acompletion(self, model, messages, **kwargs):
        self._observe(kwargs)
        # A handler-built (or estimated) usage that must never be billed.
        return providers.litellm.ModelResponse(
            model=model,
            choices=[{"index": 0, "message": {"role": "assistant", "content": "oauth"}}],
            usage={"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3},
        )

    async def astreaming(self, model, messages, **kwargs):
        yield {
            "text": "oauth",
            "is_finished": False,
            "finish_reason": "",
            "usage": None,
            "index": 0,
            "tool_use": None,
        }
        self._observe(kwargs)
        # Without adapter usage LiteLLM estimates tokens locally at stream end.
        yield {
            "text": "",
            "is_finished": True,
            "finish_reason": "stop",
            "usage": None,
            "index": 0,
            "tool_use": None,
        }


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("report", [True, False])
async def test_oauth_usage_is_reported_by_the_handler_or_missing(
    oauth_sdk, monkeypatch, stream, report
):
    handler = ReportingHandler(report)
    monkeypatch.setattr(providers, "_claude_oauth_llm", handler)
    model = RetryingLitellmModel(model="claude/claude-sonnet-4", context_window=100_000)
    owner = _owner()

    with usage_scope(owner, MAIN):
        if stream:
            events = await _consume(model.stream_response(**_call_args()))
            completed = next(event for event in events if event.type == "response.completed")
            assert completed.response.usage.input_tokens > 0  # The SDK got a number anyway.
        else:
            response = await model.get_response(**_call_args())
            assert response.usage.input_tokens > 0

    (kwargs,) = handler.calls
    assert kwargs["koder_usage_observer"] is not None
    assert "koder_usage_observer" not in (kwargs.get("optional_params") or {})
    assert "koder_usage_observer" not in (kwargs.get("litellm_params") or {})
    record = _only_record(owner)
    assert record["transport_kind"] == "oauth"
    assert record["cost_completeness"] == "unavailable"  # Subscriptions are never priced.
    assert record["attempts_known"] is False  # Adapters may retry inside their handlers.
    if report:
        assert (record["usage_quality"], record["input_total"], record["cache_write_by_ttl"]) == (
            "reported",
            10_000,
            {"5m": 1_000, "1h": 500},
        )
    else:
        assert (record["usage_quality"], record["input_total"]) == ("missing", None)


@pytest.mark.asyncio
async def test_routing_never_forwards_the_observer_to_native_requests(monkeypatch):
    seen = []

    async def acompletion(**kwargs):
        seen.append(kwargs)
        return "native"

    monkeypatch.setattr(oauth_routing.get_litellm(), "acompletion", acompletion)

    result = await oauth_routing.acompletion(
        model="openai/gpt-synthetic", messages=[], koder_usage_observer=object()
    )

    assert result == "native"
    assert seen == [{"model": "openai/gpt-synthetic", "messages": []}]


# --- llm_completion: auxiliary calls through the real observation and routing ---


def _auxiliary_route(monkeypatch, model):
    """Resolve ``llm_completion`` to ``model``; provider I/O stays below routing."""
    monkeypatch.setattr(
        client, "_resolve_completion_settings", lambda _model: (None, None, "openai", model, False)
    )
    monkeypatch.setattr(client, "_setup_provider_env_vars", lambda *_args: None)
    monkeypatch.setattr(
        client, "_compute_effective_model", lambda *_a, **_k: (model, False, "sk-synthetic")
    )
    monkeypatch.setattr(client, "get_configured_context_window", lambda *_a, **_k: 100_000)
    monkeypatch.setattr(client, "_resolve_base_url", lambda *_args: None)
    monkeypatch.setattr(
        client, "estimate_model_request_preflight", lambda **_kwargs: SimpleNamespace(fits=True)
    )


AUXILIARY_MESSAGES = [{"role": "user", "content": "Name this session."}]
AUXILIARY_USAGE = {
    "prompt_tokens": 40,
    "completion_tokens": 8,
    "total_tokens": 48,
    "prompt_tokens_details": {"cached_tokens": 0},
}


@pytest.mark.asyncio
async def test_llm_completion_records_one_request_for_the_owner_bound_at_its_start(monkeypatch):
    _auxiliary_route(monkeypatch, "openai/koder-test-small")

    async def acompletion(**kwargs):
        assert "koder_usage_observer" not in kwargs  # Only OAuth handlers receive it.
        return _chat_response(AUXILIARY_USAGE)

    monkeypatch.setattr(oauth_routing, "acompletion", acompletion)
    owner = _owner()
    explicit = UsageOwner(tracker=UsageTracker(), session_id="explicit-session")

    # Without an owner nothing is recorded, and the call still succeeds.
    assert await client.llm_completion(AUXILIARY_MESSAGES, response_reserve=16) == "ok"
    with usage_scope(owner, TITLE):
        assert await client.llm_completion(AUXILIARY_MESSAGES, response_reserve=16) == "ok"
        await client.llm_completion(
            AUXILIARY_MESSAGES,
            response_reserve=16,
            operation_kind="classifier",
            usage_owner=explicit,
        )

    record = _only_record(owner)
    assert (record["operation_kind"], record["owner_session_id"]) == (TITLE, "observed-session")
    assert (record["transport_kind"], record["public_model"]) == (
        "litellm_chat",
        "openai/koder-test-small",
    )
    assert (record["status"], record["input_total"], record["output_total"]) == (
        "completed",
        40,
        8,
    )
    assert record["attempts_known"] is False  # LiteLLM keeps its own retries here.
    pinned = _only_record(explicit)
    assert (pinned["operation_kind"], pinned["owner_session_id"]) == (
        "classifier",
        "explicit-session",
    )


@pytest.mark.asyncio
async def test_llm_completion_retries_are_attempts_of_one_recorded_call(monkeypatch):
    _auxiliary_route(monkeypatch, "openai/koder-test-small")
    attempts = []

    async def acompletion(**_kwargs):
        attempts.append(True)
        if len(attempts) == 1:
            raise litellm.exceptions.InternalServerError(
                message="synthetic retry", model="fixture", llm_provider="fixture"
            )
        return _chat_response(AUXILIARY_USAGE)

    async def no_sleep(_seconds):
        return None

    monkeypatch.setattr(oauth_routing, "acompletion", acompletion)
    monkeypatch.setattr(asyncio, "sleep", no_sleep)
    owner = _owner()

    with usage_scope(owner, TITLE):
        await client.llm_completion(AUXILIARY_MESSAGES, response_reserve=16)

    assert len(attempts) == 2
    record = _only_record(owner)
    assert (record["status"], record["input_total"]) == ("completed", 40)


@pytest.mark.asyncio
@pytest.mark.parametrize("report", [True, False])
async def test_llm_completion_oauth_usage_is_the_handler_report_or_missing(
    oauth_sdk, monkeypatch, report
):
    handler = ReportingHandler(report)
    monkeypatch.setattr(providers, "_claude_oauth_llm", handler)
    _auxiliary_route(monkeypatch, "claude/claude-sonnet-4")
    owner = _owner()

    with usage_scope(owner, TITLE):
        assert await client.llm_completion(AUXILIARY_MESSAGES, response_reserve=16) == "oauth"

    (kwargs,) = handler.calls
    assert kwargs["koder_usage_observer"] is not None
    assert "koder_usage_observer" not in (kwargs.get("optional_params") or {})
    assert "koder_usage_observer" not in (kwargs.get("litellm_params") or {})
    record = _only_record(owner)
    assert (record["transport_kind"], record["operation_kind"]) == ("oauth", TITLE)
    if report:
        assert (record["usage_quality"], record["input_total"], record["cache_write_by_ttl"]) == (
            "reported",
            10_000,
            {"5m": 1_000, "1h": 500},
        )
    else:
        # The handler's own usage is not a provider report and is never billed.
        assert (record["usage_quality"], record["input_total"]) == ("missing", None)

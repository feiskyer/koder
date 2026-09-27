"""Native terminal failures must unwind SDK model-run ownership in its task."""

import asyncio
import gc
from types import SimpleNamespace

import httpx
import pytest
from agents import ModelBehaviorError, ModelSettings
from agents.models._run_context import get_model_run_owner, model_run_context_stream
from agents.models.interface import ModelTracing
from agents.models.openai_responses import (
    response_error_event_failure_error,
    response_terminal_failure_error,
)
from agents.retry import ModelRetrySettings
from agents.run_internal.model_retry import stream_response_with_retry
from openai import APIStatusError, RateLimitError
from openai.types.responses import (
    Response,
    ResponseCompletedEvent,
    ResponseCreatedEvent,
    ResponseFailedEvent,
    ResponseIncompleteEvent,
    ResponseTextDeltaEvent,
)
from openai.types.responses.response_error import ResponseError

from koder_agent.agentic.agent import PreflightOpenAIResponsesModel
from koder_agent.agentic.responses_compat import native_terminal_response_error


def response(status):
    return Response.model_construct(
        id="resp_owned_lifetime",
        created_at=1,
        model="gpt-4.1",
        object="response",
        output=[],
        status=status,
        usage=None,
        error=(
            ResponseError(code="server_error", message="controlled native failure")
            if status == "failed"
            else None
        ),
        incomplete_details=(
            SimpleNamespace(reason="max_output_tokens") if status == "incomplete" else None
        ),
    )


def terminal(kind):
    if kind == "response.failed":
        return ResponseFailedEvent.model_construct(
            type=kind, response=response("failed"), sequence_number=1
        )
    if kind == "response.incomplete":
        return ResponseIncompleteEvent.model_construct(
            type=kind, response=response("incomplete"), sequence_number=1
        )
    if kind == "response.completed":
        return ResponseCompletedEvent.model_construct(
            type=kind, response=response("completed"), sequence_number=1
        )
    return SimpleNamespace(type=kind, code="server_error", message="controlled native failure")


class ProviderStream:
    def __init__(self, events):
        self.events = iter(events)
        self.closed = 0

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return next(self.events)
        except StopIteration:
            raise StopAsyncIteration from None

    async def close(self):
        self.closed += 1


def model_stream(model):
    return model.stream_response(
        system_instructions="Use the synthetic stream only.",
        input="controlled prompt",
        model_settings=ModelSettings(),
        tools=[],
        output_schema=None,
        handoffs=[],
        tracing=ModelTracing.DISABLED,
    )


def runner_terminal_error(event):
    """The actual installed run_loop raises these errors inside its async-for body."""
    if event.type in {"response.failed", "response.incomplete"}:
        return response_terminal_failure_error(event.type, event.response)
    if event.type in {"error", "response.error"}:
        return response_error_event_failure_error(event.type, event)
    return None


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix", [False, True])
@pytest.mark.parametrize(
    "kind",
    ["response.failed", "response.incomplete", "error", "response.error", "response.completed"],
)
async def test_terminal_event_does_not_strand_native_model_run_context(monkeypatch, kind, prefix):
    event = terminal(kind)
    prior = (
        [
            ResponseCreatedEvent.model_construct(
                type="response.created", response=response("in_progress"), sequence_number=0
            ),
            ResponseTextDeltaEvent.model_construct(
                type="response.output_text.delta",
                delta="retained partial 中文",
                item_id="msg_partial",
                output_index=0,
                content_index=0,
                logprobs=[],
                sequence_number=1,
            ),
        ]
        if prefix
        else []
    )
    provider = ProviderStream([*prior, event])
    model = PreflightOpenAIResponsesModel("gpt-4.1", SimpleNamespace(), context_window=128_000)

    async def fetch(*_args, **_kwargs):
        return provider

    monkeypatch.setattr(model, "_fetch_response", fetch)
    loop = asyncio.get_running_loop()
    original_handler = loop.get_exception_handler()
    unhandled = []
    loop.set_exception_handler(lambda _loop, context: unhandled.append(context))

    async def consume_like_sdk():
        previous = get_model_run_owner()
        seen, failure = [], None
        try:
            # This is the installed SDK's owner wrapper and terminal branch,
            # including the async-for early error that previously stranded it.
            async for chunk in model_run_context_stream(model_stream(model), object()):
                seen.append(chunk)
                if error := runner_terminal_error(chunk):
                    raise error
        except ModelBehaviorError as error:
            failure = str(error)
        return previous, get_model_run_owner(), seen, failure

    try:
        before, after, seen, failure = await asyncio.create_task(consume_like_sdk())
        for _ in range(3):
            gc.collect()
            await asyncio.sleep(0)
        assert after is before, "native terminal failure leaked model_run_owner"
        assert not unhandled, [
            (context.get("message"), repr(context.get("exception"))) for context in unhandled
        ]
        assert provider.closed == 1
        if kind == "response.completed":
            assert len(seen) == len(prior) + 1
            assert all(actual is expected for actual, expected in zip(seen, [*prior, event]))
            assert failure is None
        else:
            # Ordinary events retain object identity; terminal failures become
            # the same SDK error inside its producer rather than a data yield.
            assert len(seen) == len(prior)
            assert all(actual is expected for actual, expected in zip(seen, prior))
            assert failure == str(runner_terminal_error(event))
    finally:
        for _ in range(2):
            gc.collect()
            await asyncio.sleep(0)
        loop.set_exception_handler(original_handler)


@pytest.mark.parametrize(
    "kind,factory",
    [
        ("response.failed", "response_terminal_failure_error"),
        ("response.incomplete", "response_terminal_failure_error"),
        ("error", "response_error_event_failure_error"),
        ("response.error", "response_error_event_failure_error"),
    ],
)
def test_missing_newer_sdk_error_factory_keeps_explicit_failure(monkeypatch, kind, factory):
    from koder_agent.agentic import responses_compat

    monkeypatch.delattr(responses_compat.native_responses, factory)
    error = native_terminal_response_error(terminal(kind))
    assert isinstance(error, ModelBehaviorError)
    assert "Responses API returned terminal" in str(error)
    assert "controlled native failure" not in str(error)


@pytest.mark.asyncio
async def test_native_stream_cancellation_still_closes_once_and_restores_owner(monkeypatch):
    waiting, closed = asyncio.Event(), asyncio.Event()

    class WaitingProvider(ProviderStream):
        async def __anext__(self):
            waiting.set()
            await asyncio.Event().wait()

        async def close(self):
            await super().close()
            closed.set()

    provider = WaitingProvider([])
    model = PreflightOpenAIResponsesModel("gpt-4.1", SimpleNamespace(), context_window=128_000)

    async def fetch(*_args, **_kwargs):
        return provider

    monkeypatch.setattr(model, "_fetch_response", fetch)

    async def consume():
        previous = get_model_run_owner()
        try:
            async for _event in model_run_context_stream(model_stream(model), object()):
                pytest.fail("the blocked provider has no event")
        except asyncio.CancelledError:
            return "cancelled", previous, get_model_run_owner()
        pytest.fail("cancellation was swallowed")

    task = asyncio.create_task(consume())
    await asyncio.wait_for(waiting.wait(), 1)
    task.cancel()
    state, previous, current = await asyncio.wait_for(task, 1)
    await asyncio.wait_for(closed.wait(), 1)
    assert state == "cancelled"
    assert current is previous
    assert provider.closed == 1


def retry_prefix(kind):
    if kind == "none":
        return []
    created = ResponseCreatedEvent.model_construct(
        type="response.created", response=response("in_progress"), sequence_number=0
    )
    if kind == "metadata":
        return [created]
    return [
        created,
        ResponseTextDeltaEvent.model_construct(
            type="response.output_text.delta",
            delta="must not replay this partial 中文",
            item_id="msg_retry_partial",
            output_index=0,
            content_index=0,
            logprobs=[],
            sequence_number=1,
        ),
    ]


def sdk_retry_stream(model, policy, rewind, failures):
    return stream_response_with_retry(
        get_stream=lambda: model_stream(model),
        rewind=rewind,
        retry_settings=ModelRetrySettings(
            max_retries=2,
            policy=policy,
            backoff={"initial_delay": 0, "max_delay": 0, "multiplier": 1, "jitter": False},
        ),
        get_retry_advice=model.get_retry_advice,
        previous_response_id=None,
        conversation_id=None,
        failed_retry_attempts_out=failures,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("prefix", ["none", "metadata", "partial"])
@pytest.mark.parametrize(
    "kind", ["response.failed", "response.incomplete", "error", "response.error"]
)
async def test_runner_retry_cannot_replay_native_terminal_failure(monkeypatch, prefix, kind):
    model = PreflightOpenAIResponsesModel("gpt-4.1", SimpleNamespace(), context_window=128_000)
    providers, policies, rewinds, failures = [], [], [], []

    async def fetch(*_args, **_kwargs):
        provider = ProviderStream([*retry_prefix(prefix), terminal(kind)])
        providers.append(provider)
        return provider

    def retry_everything(context):
        policies.append(context)
        return True

    async def rewind():
        rewinds.append(True)

    monkeypatch.setattr(model, "_fetch_response", fetch)
    previous = get_model_run_owner()
    with pytest.raises(ModelBehaviorError) as raised:
        async for event in model_run_context_stream(
            sdk_retry_stream(model, retry_everything, rewind, failures), object()
        ):
            if error := runner_terminal_error(event):
                raise error
    assert str(raised.value) == str(runner_terminal_error(terminal(kind)))
    assert len(providers) == 1, "moving the error into the retry wrapper must not enable replay"
    assert providers[0].closed == 1
    assert not policies, "terminal streamed failure must veto even an opt-in permissive policy"
    assert not rewinds
    assert get_model_run_owner() is previous


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [429, 503])
async def test_runner_retry_keeps_pre_yield_http_recovery(monkeypatch, status):
    model = PreflightOpenAIResponsesModel("gpt-4.1", SimpleNamespace(), context_window=128_000)
    provider = ProviderStream([terminal("response.completed")])
    calls, policies, rewinds, failures = [], [], [], []
    http_response = httpx.Response(
        status,
        request=httpx.Request("POST", "http://127.0.0.1/v1/responses"),
    )
    error_class = RateLimitError if status == 429 else APIStatusError
    error = error_class("controlled pre-yield HTTP failure", response=http_response, body=None)

    async def fetch(*_args, **_kwargs):
        calls.append(True)
        if len(calls) == 1:
            raise error
        return provider

    def retry_everything(context):
        policies.append(context)
        return True

    async def rewind():
        rewinds.append(True)

    monkeypatch.setattr(model, "_fetch_response", fetch)
    previous = get_model_run_owner()
    seen = [
        event.type
        async for event in model_run_context_stream(
            sdk_retry_stream(model, retry_everything, rewind, failures), object()
        )
    ]
    assert seen == ["response.completed"]
    assert len(calls) == 2 and len(policies) == len(rewinds) == 1
    assert policies[0].error is error
    assert failures == [1]
    assert provider.closed == 1
    assert get_model_run_owner() is previous

"""AgentScheduler run usage: one record per model request, context sizing, cost ceiling."""

import asyncio
from dataclasses import replace
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from agents import Agent, ModelSettings, RunConfig, RunHooks, Runner, function_tool
from agents.items import ModelResponse
from agents.models.interface import Model
from agents.usage import RequestUsage, Usage
from openai import AsyncOpenAI
from openai.types.responses import (
    Response,
    ResponseCompletedEvent,
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputText,
)
from openai.types.responses.response_usage import (
    InputTokensDetails,
    OutputTokensDetails,
    ResponseUsage,
)

from koder_agent.agentic.agent import PreflightOpenAIResponsesModel
from koder_agent.auth import oauth_routing
from koder_agent.core.usage_accounting import (
    RequestUsageRecord,
    normalize_anthropic_usage,
    normalize_chat_usage,
    normalize_responses_usage,
)
from koder_agent.core.usage_collector import (
    COMPACTION,
    MAIN,
    MEMORY_EXTRACTION,
    MEMORY_RETRIEVAL,
    SUBAGENT,
    TITLE,
    observe_request,
    usage_operation,
)
from koder_agent.core.usage_tracker import UsageTracker
from koder_agent.litellm_cost_map import get_litellm
from koder_agent.utils import client

MODEL = "koder-test/tiered"
TIERED_PRICES = {
    "input_cost_per_token": 2e-06,
    "cache_read_input_token_cost": 2e-07,
    "cache_creation_input_token_cost": 2.5e-06,
    "output_cost_per_token": 8e-06,
    "input_cost_per_token_above_200k_tokens": 4e-06,
    "cache_read_input_token_cost_above_200k_tokens": 4e-07,
    "cache_creation_input_token_cost_above_200k_tokens": 5e-06,
    "output_cost_per_token_above_200k_tokens": 1.2e-05,
}


@pytest.fixture(autouse=True)
def priced_models(monkeypatch):
    model_cost = get_litellm().model_cost
    monkeypatch.setitem(model_cost, MODEL, TIERED_PRICES)
    monkeypatch.setitem(
        model_cost, "koder-test/flat", {"input_cost_per_token": 1e-06, "output_cost_per_token": 0}
    )


@pytest.fixture
def scheduler():
    """A scheduler with a real tracker and a synthetic session."""
    with (
        patch("koder_agent.core.scheduler.EnhancedSQLiteSession"),
        patch("koder_agent.core.scheduler.get_all_tools", return_value=[]),
        patch("koder_agent.core.scheduler.get_display_hooks"),
        patch("koder_agent.core.scheduler.ApprovalHooks"),
        patch("koder_agent.core.scheduler.get_model_name", return_value=MODEL),
    ):
        from koder_agent.core.scheduler import AgentScheduler

        scheduler = AgentScheduler(session_id="capture-usage")
        scheduler.session = MagicMock()
        scheduler.session.session_id = "capture-usage"
        scheduler.session.encoder = MagicMock()
        scheduler.session.encoder.encode = MagicMock(return_value=[1, 2, 3, 4, 5])
        scheduler.session._estimate_tokens = MagicMock(return_value=1000)
        scheduler.session.get_items = AsyncMock(return_value=[{"role": "user", "content": "Hi"}])
        scheduler.usage_tracker = UsageTracker()
        scheduler.usage_path = None
        yield scheduler


def _request(input_tokens, output_tokens, *, cached=0, written=0):
    return RequestUsage(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=input_tokens + output_tokens,
        input_tokens_details=InputTokensDetails(cached_tokens=cached, cache_write_tokens=written),
        output_tokens_details=OutputTokensDetails(reasoning_tokens=0),
    )


def _sdk_usage(*requests: RequestUsage, without_usage: int = 0) -> Usage:
    """A real SDK run aggregate, built the way the Runner adds each response."""
    usage = Usage()
    for request in requests:
        usage.add(
            Usage(
                requests=1,
                input_tokens=request.input_tokens,
                output_tokens=request.output_tokens,
                total_tokens=request.total_tokens,
                input_tokens_details=request.input_tokens_details,
                output_tokens_details=request.output_tokens_details,
            )
        )
    for _ in range(without_usage):
        usage.add(Usage(requests=1))
    return usage


def _result(usage, final_output="done"):
    return SimpleNamespace(context_wrapper=SimpleNamespace(usage=usage), final_output=final_output)


@pytest.mark.asyncio
async def test_u01_installed_sdk_usage_keeps_nested_cache_reads_and_writes(scheduler):
    usage = _sdk_usage(_request(50_000, 5_000, cached=2_000, written=1_000))

    await scheduler._capture_usage(_result(usage))

    summary = scheduler.usage_tracker.summary()
    assert (summary.cache_read_tokens, summary.cache_write_tokens) == (2_000, 1_000)
    assert (summary.input_total, summary.input_uncached, summary.output_tokens) == (
        50_000,
        47_000,
        5_000,
    )
    assert (summary.model_request_count, summary.request_count) == (1, 1)
    # Context is the request's own input plus output, never input + read + write.
    assert summary.context_tokens == 55_000


@pytest.mark.asyncio
async def test_unobserved_run_prices_each_sdk_entry_on_its_own(scheduler):
    usage = _sdk_usage(
        _request(120_000, 1_000, cached=100_000, written=500),
        _request(121_000, 500, cached=118_000, written=1_000),
        without_usage=1,
    )

    await scheduler._capture_usage(_result(usage))

    tracker = scheduler.usage_tracker
    summary = tracker.summary()
    assert summary.model_request_count == 3
    assert summary.input_total == 241_000
    # Each request stays below the 200k tier; their 241k sum would not.
    thresholds = [item["pricing_snapshot"]["tier_threshold"] for item in tracker.recent_requests()]
    assert thresholds == [None, None, None]
    # SDK entries cannot tell which TTL bucket priced the writes, so those stay
    # unpriced: 19.5k uncached + 100k read + 1k output, then 2k + 118k + 500.
    assert summary.known_cost == Decimal("0.067") + Decimal("0.0316")
    assert summary.cost_completeness == "partial"
    assert tracker.get_per_operation_usage()[MAIN].usage_quality == {"reported": 2, "missing": 1}


@pytest.mark.asyncio
async def test_aggregate_without_request_entries_is_partial_and_never_tiered(scheduler):
    usage = SimpleNamespace(
        requests=2,
        input_tokens=240_000,
        output_tokens=1_000,
        input_tokens_details=SimpleNamespace(cached_tokens=0, cache_write_tokens=0),
        output_tokens_details=SimpleNamespace(reasoning_tokens=0),
        request_usage_entries=[],
    )

    await scheduler._capture_usage(_result(usage))

    summary = scheduler.usage_tracker.summary()
    assert (summary.model_request_count, summary.input_total) == (2, 240_000)
    assert summary.operations[MAIN].usage_quality == {"partial": 1, "missing": 1}
    # A 240k aggregate of two requests must not select the above-200k tier.
    assert (summary.known_cost, summary.cost_completeness) == (Decimal(0), "unknown")


@pytest.mark.asyncio
async def test_missing_usage_is_counted_but_never_billed_from_estimates(scheduler):
    await scheduler._capture_usage(_result(Usage(requests=1), final_output="Response text"))

    summary = scheduler.usage_tracker.summary()
    assert (summary.model_request_count, summary.request_count) == (1, 1)
    assert (summary.input_tokens, summary.output_tokens, summary.input_total) == (0, 0, None)
    assert summary.cost_completeness == "unknown"
    # The context estimate still covers the session and the encoded answer.
    assert summary.context_tokens == 1000 + 5


@pytest.mark.asyncio
async def test_context_uses_the_last_request_not_the_run_aggregate(scheduler):
    usage = _sdk_usage(_request(10_000, 100), _request(30_000, 200))

    await scheduler._capture_usage(_result(usage))

    assert scheduler.usage_tracker.summary().context_tokens == 30_200


@pytest.mark.asyncio
async def test_context_keeps_the_static_and_session_floor_for_small_api_usage(scheduler):
    scheduler.session._estimate_tokens.return_value = 1500
    scheduler._estimate_static_context_tokens = MagicMock(return_value=9000)

    await scheduler._capture_usage(_result(_sdk_usage(_request(800, 97))))

    assert scheduler.usage_tracker.summary().context_tokens == 10_500


@pytest.mark.asyncio
async def test_capture_survives_session_errors_and_results_without_usage(scheduler):
    scheduler.session.get_items = AsyncMock(side_effect=Exception("DB error"))

    await scheduler._capture_usage(_result(_sdk_usage(_request(100, 10))))
    await scheduler._capture_usage(MagicMock(spec=[]))

    summary = scheduler.usage_tracker.summary()
    assert (summary.model_request_count, summary.input_total, summary.request_count) == (
        1,
        100,
        2,
    )


@function_tool
def lookup() -> str:
    """Return a synthetic fact."""
    return "fact"


def _native_response(output, input_tokens, output_tokens, cached, written):
    return Response(
        id=f"resp_{input_tokens}",
        created_at=1,
        model=MODEL,
        object="response",
        output=output,
        tool_choice="auto",
        tools=[],
        parallel_tool_calls=False,
        usage=ResponseUsage(
            input_tokens=input_tokens,
            input_tokens_details=InputTokensDetails(
                cached_tokens=cached, cache_write_tokens=written
            ),
            output_tokens=output_tokens,
            output_tokens_details=OutputTokensDetails(reasoning_tokens=0),
            total_tokens=input_tokens + output_tokens,
        ),
    )


def _scripted_responses():
    call = ResponseFunctionToolCall(
        type="function_call", call_id="call_1", name="lookup", arguments="{}", id="fc_1"
    )
    answer = ResponseOutputMessage(
        id="msg_1",
        type="message",
        role="assistant",
        status="completed",
        content=[ResponseOutputText(type="output_text", text="done", annotations=[])],
    )
    return [
        _native_response([call], 120_000, 1_000, cached=100_000, written=0),
        _native_response([answer], 121_000, 500, cached=118_000, written=1_000),
    ]


@pytest.mark.asyncio
async def test_u04_observed_run_prices_requests_individually_without_the_sdk_aggregate(
    scheduler, monkeypatch
):
    responses = _scripted_responses()
    model = PreflightOpenAIResponsesModel(
        MODEL,
        AsyncOpenAI(api_key="sk-synthetic", base_url="https://api.openai.com/v1"),
        context_window=1_000_000,
    )

    async def fetch(*_args, **_kwargs):
        return responses.pop(0)

    monkeypatch.setattr(model, "_fetch_response", fetch)
    agent = Agent(name="usage", model=model, tools=[lookup], model_settings=ModelSettings())

    with scheduler.usage_scope(MAIN, agent_run=True) as run_usage:
        result = await Runner.run(agent, "go", run_config=RunConfig(tracing_disabled=True))
        assert result.context_wrapper.usage.requests == 2  # The SDK saw both requests too.
        await scheduler._capture_usage(result)

    summary = scheduler.usage_tracker.summary()
    assert len(run_usage.run.records) == 2
    assert (summary.model_request_count, summary.request_count) == (2, 1)
    assert summary.input_total == 241_000  # Not doubled by the SDK aggregate.
    # 20k uncached + 100k read + 1k output; then 2k uncached + 118k read + 1k write + 500 out.
    assert summary.known_cost == Decimal("0.068") + Decimal("0.0341")
    assert summary.cost_completeness == "complete"
    assert summary.context_tokens == 121_500


class _SdkOnlyModel(Model):
    """A plain SDK model without Koder's wrappers, as test doubles are."""

    def __init__(self, usages):
        self.usages = list(usages)

    async def get_response(self, *_args, **_kwargs):
        message = ResponseOutputMessage(
            id="msg_plain",
            type="message",
            role="assistant",
            status="completed",
            content=[ResponseOutputText(type="output_text", text="plain", annotations=[])],
        )
        return ModelResponse(output=[message], usage=self.usages.pop(0), response_id=None)

    def stream_response(self, *_args, **_kwargs):
        raise NotImplementedError


@pytest.mark.asyncio
async def test_unobserved_run_inside_a_run_scope_uses_sdk_entries_once(scheduler):
    single = _sdk_usage(_request(3_000, 30, cached=1_000))
    agent = Agent(name="plain", model=_SdkOnlyModel([single]))

    with scheduler.usage_scope(MAIN, agent_run=True) as run_usage:
        result = await Runner.run(agent, "go", run_config=RunConfig(tracing_disabled=True))
        await scheduler._capture_usage(result)

    assert run_usage.run.records == []
    summary = scheduler.usage_tracker.summary()
    assert (summary.model_request_count, summary.input_total, summary.cache_read_tokens) == (
        1,
        3_000,
        1_000,
    )


def _record(input_total, output_total, *, model=MODEL, transport_kind="native_responses"):
    usage = {
        "input_tokens": input_total,
        "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
        "output_tokens": output_total,
    }
    return replace(
        normalize_responses_usage(usage),
        public_model=model,
        transport_kind=transport_kind,
        operation_kind=MAIN,
    )


def test_cost_ceiling_compares_the_known_request_cost(scheduler, monkeypatch, capsys):
    monkeypatch.setenv("KODER_MAX_SESSION_COST", "0.05")
    scheduler.usage_tracker.record_request(_record(10_000, 1_000))  # $0.028
    assert scheduler._check_session_cost_limit() is None

    scheduler.usage_tracker.record_request(_record(10_000, 1_000))  # $0.056 total
    message = scheduler._check_session_cost_limit()

    assert message.startswith("Session cost limit reached ($0.0560 >= $0.05).")
    assert capsys.readouterr() == ("", "")


def test_partial_cost_uses_the_known_minimum_and_says_so(scheduler, monkeypatch, capsys):
    monkeypatch.setenv("KODER_MAX_SESSION_COST", "0.05")
    scheduler.usage_tracker.record_request(_record(10_000, 1_000))
    scheduler.usage_tracker.record_request(RequestUsageRecord(public_model=MODEL, status="failed"))

    assert scheduler._check_session_cost_limit() is None
    assert scheduler._check_session_cost_limit() is None
    out, err = capsys.readouterr()
    assert out == ""
    assert err.count("known minimum ($0.0280)") == 1  # At most once per session.

    scheduler.usage_tracker.record_request(_record(10_000, 1_000))
    message = scheduler._check_session_cost_limit()
    assert message.startswith(
        "Session cost limit reached (at least $0.0560 >= $0.05; some request costs are unavailable)."
    )


def test_unreported_cache_writes_still_count_toward_the_ceiling(scheduler, monkeypatch, capsys):
    """A chat route without write counters is checked at no less than uncached input."""
    monkeypatch.setenv("KODER_MAX_SESSION_COST", "0.05")
    usage = normalize_chat_usage(
        {
            "prompt_tokens": 10_000,
            "prompt_tokens_details": {"cached_tokens": 2_000},
            "completion_tokens": 100,
        }
    )
    chat = replace(usage, public_model=MODEL, transport_kind="litellm_chat", operation_kind=MAIN)
    for _ in range(2):
        scheduler.usage_tracker.record_request(chat)
    assert scheduler._check_session_cost_limit() is None

    scheduler.usage_tracker.record_request(chat)
    message = scheduler._check_session_cost_limit()

    # Each request prices 2,000 reads and 100 output ($0.0012) and at least 8,000
    # input tokens at the input rate: $0.0172, so three cross $0.05.
    summary = scheduler.usage_tracker.summary()
    assert (summary.known_cost, summary.cost_floor) == (Decimal("0.0036"), Decimal("0.0516"))
    assert message.startswith("Session cost limit reached (at least $0.0516 >= $0.05;")
    assert capsys.readouterr().out == ""


def test_unknown_cost_never_triggers_or_counts_as_zero(scheduler, monkeypatch, capsys):
    monkeypatch.setenv("KODER_MAX_SESSION_COST", "0.000001")
    oauth = replace(
        normalize_anthropic_usage(
            {
                "input_tokens": 50_000,
                "cache_read_input_tokens": 0,
                "cache_creation_input_tokens": 0,
                "output_tokens": 9_000,
            }
        ),
        public_model="claude/claude-sonnet-4",
        transport_kind="oauth",
    )
    scheduler.usage_tracker.record_request(oauth)

    assert scheduler._check_session_cost_limit() is None
    assert scheduler._check_session_cost_limit() is None
    out, err = capsys.readouterr()
    assert out == ""
    assert err.count("KODER_MAX_SESSION_COST cannot be enforced") == 1
    assert scheduler.usage_tracker.summary().cost_completeness == "unknown"


def test_goal_budget_counts_input_total_plus_output_despite_cache_discounts(scheduler):
    cached = normalize_responses_usage(
        {
            "input_tokens": 10_000,
            "input_tokens_details": {"cached_tokens": 8_000, "cache_write_tokens": 500},
            "output_tokens": 1_000,
        }
    )
    scheduler.usage_tracker.record_request(replace(cached, public_model=MODEL))

    assert scheduler._goal_cumulative_tokens() == 11_000


# --- Scheduler entry points: real Runner, native wrapper, flush and bindings ---


class _EventStream:
    def __init__(self, events):
        self._events = iter(events)

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return next(self._events)
        except StopIteration:
            raise StopAsyncIteration from None

    async def close(self):
        return None


def _scripted_agent(monkeypatch):
    """The real native wrapper answering a tool call, then the final message."""
    responses = _scripted_responses()
    model = PreflightOpenAIResponsesModel(
        MODEL,
        AsyncOpenAI(api_key="sk-synthetic", base_url="https://api.openai.com/v1"),
        context_window=1_000_000,
    )

    async def fetch(*_args, stream=False, **_kwargs):
        response = responses.pop(0)
        if not stream:
            return response
        completed = ResponseCompletedEvent(
            type="response.completed", response=response, sequence_number=1
        )
        return _EventStream([completed])

    monkeypatch.setattr(model, "_fetch_response", fetch)
    return Agent(name="usage", model=model, tools=[lookup], model_settings=ModelSettings())


@pytest_asyncio.fixture
async def run_scheduler(tmp_path, monkeypatch):
    """A scheduler whose turns run the real Runner, model wrappers and usage flush."""
    from koder_agent.core.session import EnhancedSQLiteSession

    # Scheduler runs use a default RunConfig; keep tracing off the network.
    monkeypatch.setattr(
        "koder_agent.core.scheduler.RunConfig", lambda: RunConfig(tracing_disabled=True)
    )
    session = EnhancedSQLiteSession("usage-runs", db_path=str(tmp_path / "sessions.db"))
    with (
        patch("koder_agent.core.scheduler.EnhancedSQLiteSession", return_value=session),
        patch("koder_agent.core.scheduler.get_all_tools", return_value=[]),
        patch("koder_agent.core.scheduler.get_display_hooks"),
    ):
        from koder_agent.core.scheduler import AgentScheduler

        scheduler = AgentScheduler(session_id="usage-runs", streaming=True)
    scheduler.hooks = RunHooks()
    scheduler.usage_tracker = UsageTracker()
    scheduler.usage_path = None
    scheduler._agent_initialized = scheduler._migration_done = True
    for name in (
        "_preflight_main_model_call",
        "_repair_unreplayable_session_items",
        "_reconnect_unhealthy_mcp_servers",
        "_refresh_magic_docs_after_turn",
    ):
        setattr(scheduler, name, AsyncMock())
    scheduler._estimate_main_call_preflight = AsyncMock(return_value=SimpleNamespace(fits=True))
    scheduler._estimate_session_tokens = AsyncMock(return_value=0)
    scheduler._estimate_static_context_tokens = MagicMock(return_value=0)
    try:
        yield scheduler
    finally:
        await scheduler.cleanup()  # Also closes the session and goal store.


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["streamed", "stream_json", "nonstream"])
async def test_u04_scheduler_turns_record_each_provider_request_once(
    run_scheduler, monkeypatch, entry
):
    scheduler = run_scheduler
    scheduler.dev_agent = _scripted_agent(monkeypatch)
    # First-turn side jobs are covered below; keep this run to its model requests.
    scheduler._generate_title_background = AsyncMock()
    scheduler._load_memory_context = AsyncMock(return_value="")

    if entry == "stream_json":
        response = await scheduler.handle_stream_json("go", on_event=lambda _event: None)
    else:
        scheduler.streaming = entry == "streamed"
        response = await scheduler.handle("go", render_output=False)

    assert response == "done"
    summary = scheduler.usage_tracker.summary()
    # One run, two provider requests: each recorded once by the wrapper, never
    # again from the SDK aggregate the run's flush also sees.
    assert (summary.model_request_count, summary.request_count) == (2, 1)
    assert summary.input_total == 241_000
    assert summary.known_cost == Decimal("0.068") + Decimal("0.0341")
    assert {
        (item["transport_kind"], item["operation_kind"])
        for item in scheduler.usage_tracker.recent_requests()
    } == {("native_responses", MAIN)}
    assert summary.context_tokens == 121_500


@pytest.fixture
def completion_provider(monkeypatch):
    """A synthetic chat provider below Koder's routing for ``llm_completion``."""
    model = "openai/koder-test-small"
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
    provider = SimpleNamespace(entered=asyncio.Event(), release=None)

    async def acompletion(**_kwargs):
        provider.entered.set()
        if provider.release is not None:
            await provider.release.wait()
        return get_litellm().ModelResponse(
            model=model,
            choices=[{"index": 0, "message": {"role": "assistant", "content": "Parser fix"}}],
            usage={"prompt_tokens": 40, "completion_tokens": 8, "total_tokens": 48},
        )

    monkeypatch.setattr(oauth_routing, "acompletion", acompletion)
    return provider


def _operations(tracker) -> dict[str, int]:
    return {
        kind: totals.model_request_count
        for kind, totals in tracker.get_per_operation_usage().items()
    }


@pytest.mark.asyncio
async def test_u08_a_late_title_records_into_its_own_session_after_a_switch(
    run_scheduler, scheduler, completion_provider
):
    session_a, session_b = run_scheduler, scheduler
    completion_provider.release = asyncio.Event()

    title = asyncio.create_task(session_a._generate_title_background("Fix the parser"))
    await asyncio.wait_for(completion_provider.entered.wait(), timeout=5)
    # The user switches to session B while A's title request is still in flight.
    with session_b.usage_scope(MAIN, agent_run=True):
        completion_provider.release.set()
        await title

    assert _operations(session_a.usage_tracker) == {TITLE: 1}
    (record,) = session_a.usage_tracker.recent_requests()
    assert (record["owner_session_id"], record["input_total"]) == ("usage-runs", 40)
    assert session_b.usage_tracker.summary().model_request_count == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", [MEMORY_RETRIEVAL, COMPACTION, MEMORY_EXTRACTION])
async def test_side_jobs_record_their_operation_into_the_session(
    run_scheduler, completion_provider, monkeypatch, tmp_path, operation
):
    scheduler = run_scheduler
    await scheduler.session.add_items(
        [
            {"role": "user", "content": "Summarize the parser."},
            {"role": "assistant", "content": "It tokenizes input first."},
        ]
    )

    async def side_job(*_args, **_kwargs):
        await client.llm_completion([{"role": "user", "content": "side job"}], response_reserve=16)
        if operation == COMPACTION:
            raise RuntimeError("synthetic compaction stop")  # History stays untouched.
        return SimpleNamespace(memories=[])

    if operation == MEMORY_RETRIEVAL:
        monkeypatch.setenv("HOME", str(tmp_path))
        (tmp_path / ".koder" / "memory").mkdir(parents=True)
        monkeypatch.setattr(
            "koder_agent.harness.memory.retrieval.llm_retrieve_relevant_memories", side_job
        )
        await scheduler._load_memory_context("parser")
    elif operation == COMPACTION:
        monkeypatch.setattr("koder_agent.core.scheduler.llm_compact_messages", side_job)
        scheduler.refresh_context_usage_from_session = AsyncMock(return_value=100)
        await scheduler._run_auto_compact()
    else:
        monkeypatch.setattr("koder_agent.core.scheduler.llm_extract_memories", side_job)
        await scheduler._run_session_memory_extraction(1_000, 1)

    assert _operations(scheduler.usage_tracker) == {operation: 1}


def _session_scheduler(session_id):
    """The scheduler a session switch builds for a saved session."""
    with (
        patch(
            "koder_agent.core.scheduler.EnhancedSQLiteSession",
            side_effect=lambda session_id: MagicMock(session_id=session_id),
        ),
        patch("koder_agent.core.scheduler.get_all_tools", return_value=[]),
        patch("koder_agent.core.scheduler.get_display_hooks"),
        patch("koder_agent.core.scheduler.ApprovalHooks"),
    ):
        from koder_agent.core.scheduler import AgentScheduler

        return AgentScheduler(session_id=session_id)


def _observed_request(input_tokens):
    """One native wrapper call completing in the current usage scope."""
    observation = observe_request(model=MODEL, transport_kind="native_responses")
    observation.note_event(
        {
            "type": "response.completed",
            "response": {
                "usage": {
                    "input_tokens": input_tokens,
                    "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                    "output_tokens": 10,
                }
            },
        }
    )
    observation.close()


@pytest.mark.asyncio
async def test_u08_a_resumed_session_shares_the_tracker_its_background_agents_record_into(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("HOME", str(tmp_path))
    release = asyncio.Event()

    async def background_agent():
        await release.wait()
        _observed_request(300)

    session_a = _session_scheduler("session-a")
    with session_a.usage_scope(MAIN, agent_run=True):
        _observed_request(1_000)
        with usage_operation(SUBAGENT, agent_run=True):
            background = asyncio.create_task(background_agent())
    session_b = _session_scheduler("session-b")  # The user switches away...
    resumed = _session_scheduler("session-a")  # ...and back while the agent still runs.
    with resumed.usage_scope(MAIN, agent_run=True):
        _observed_request(2_000)
    release.set()
    await background
    resumed.usage_tracker.load(resumed.usage_path)  # Slash commands reload it first.

    assert resumed.usage_tracker is session_a.usage_tracker
    on_disk = UsageTracker()
    on_disk.load(resumed.usage_path)
    for tracker in (resumed.usage_tracker, on_disk):
        summary = tracker.summary()
        assert (summary.model_request_count, summary.input_total) == (3, 3_300)
        assert _operations(tracker) == {MAIN: 2, SUBAGENT: 1}
    assert session_b.usage_tracker.summary().model_request_count == 0

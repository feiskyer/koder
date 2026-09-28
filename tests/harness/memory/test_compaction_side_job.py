"""X04: a same-model compaction summary is a side job of the main session (design 7.2.1).

The real AgentScheduler runs against the loopback capture server, so every
request is checked as it left the process. The summary request must continue
the main session's last request: its instructions, tools, wire settings and
cache key, the history the Runner would send, and one appended instruction,
with only the output cap changed. The fallbacks keep the flat request, and a
failed compaction leaves the history untouched.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
from agents.extensions.models import litellm_model as sdk

from koder_agent.agentic.request_context import owner_prefix_counts
from koder_agent.core import scheduler as scheduler_module
from koder_agent.core.turn_cancellation import (
    TurnCancellationScope,
    reset_turn_cancellation_scope,
    set_turn_cancellation_scope,
)
from koder_agent.core.usage_collector import COMPACTION
from koder_agent.harness.memory import compact
from koder_agent.harness.memory.budget import ContextPreflightError, ContextPreflightEstimate
from koder_agent.harness.memory.compact import (
    SIDE_JOB_SUMMARY_OPENING,
    SUMMARY_MAX_TOKENS,
    CompactionResult,
    InvalidSummaryError,
    SideJobReply,
    SideJobUnavailableError,
    llm_compact_messages,
)
from tests.fixtures.prefix_capture import (
    ROUTES,
    CaptureServer,
    Reply,
    SchedulerDriver,
    ScriptedModel,
    first_divergence,
    last_turn,
    prepare_environment,
    request_view,
)

pytestmark = pytest.mark.filterwarnings(
    "ignore:Accessing the 'model_(computed_)?fields' attribute on the instance"
    ":DeprecationWarning:litellm"
)

ROUTE_PARAMS = [pytest.param(route, id=name) for name, route in ROUTES.items()]
SAME_PREFIX_SUMMARY = "Synthetic same-prefix summary."
FLAT_SUMMARY = "Synthetic flat summary."
FLAT_OPENING = "You are summarizing a conversation"
# The side job is not streamed and caps its output itself.
UNCOMPARED_SETTINGS = ("stream", "stream_options", "max_tokens", "max_output_tokens")
MAX_TOKENS_FIELD = {
    "responses": "max_output_tokens",
    "chat": "max_tokens",
    "anthropic": "max_tokens",
}


def _is_side_job(request) -> bool:
    kind, text = last_turn(request.wire, request.body)
    return request.has_tools and kind == "user" and text.startswith(SIDE_JOB_SUMMARY_OPENING)


def _is_flat(request) -> bool:
    kind, text = last_turn(request.wire, request.body)
    return not request.has_tools and kind == "user" and text.startswith(FLAT_OPENING)


class _Summarizer:
    """The scripted model, which also answers both kinds of summary request."""

    def __init__(self, same_prefix: str | None = None, flat: str | None = None) -> None:
        self.model = ScriptedModel()
        self.same_prefix = (
            f"<summary>{SAME_PREFIX_SUMMARY}</summary>" if same_prefix is None else same_prefix
        )
        self.flat = f"<summary>{FLAT_SUMMARY}</summary>" if flat is None else flat

    def __call__(self, request) -> Reply:
        if _is_side_job(request):
            return Reply(text=self.same_prefix)
        if _is_flat(request):
            return Reply(text=self.flat)
        return self.model(request)


def _server(script=None) -> CaptureServer:
    try:
        return CaptureServer(script=script or _Summarizer())
    except OSError as exc:
        pytest.skip(f"cannot bind a loopback port: {exc}")


async def _two_turns(driver: SchedulerDriver) -> None:
    await driver.turn("Read the alpha notes. [[read:alpha.txt]]")
    await driver.turn("Compare beta with gamma. [[read:beta.txt]] [[read:gamma.txt]]")


def _split(server: CaptureServer, before: int) -> tuple[list, list]:
    """(main requests before the compaction, summary requests the compaction sent).

    Background auxiliary calls of the turns, such as titles, may still arrive.
    """
    assert server.errors == []
    main = [request for request in server.requests[:before] if request.has_tools]
    summaries = [
        request
        for request in server.requests[before:]
        if _is_side_job(request) or _is_flat(request)
    ]
    return main, summaries


def _summary_of(items: list) -> str:
    summaries = [
        item["content"]
        for item in items
        if isinstance(item.get("content"), str)
        and item["content"].startswith("[Conversation compacted]")
    ]
    assert len(summaries) == 1, items
    return summaries[0].removeprefix("[Conversation compacted]\n\n")


def _markers(body: dict) -> list:
    """Every Anthropic cache marker: where it sits in the request body."""
    found = []
    system = body.get("system")
    if isinstance(system, list):
        found += [
            ("system", index) for index, block in enumerate(system) if "cache_control" in block
        ]
    found += [
        ("tool", index)
        for index, tool in enumerate(body.get("tools") or [])
        if "cache_control" in tool
    ]
    for index, message in enumerate(body.get("messages") or []):
        content = message.get("content")
        if isinstance(content, list):
            found += [
                ("message", index, part)
                for part, block in enumerate(content)
                if isinstance(block, dict) and "cache_control" in block
            ]
    return found


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ROUTE_PARAMS)
async def test_x04_summary_request_continues_the_last_main_request(tmp_path, monkeypatch, route):
    with _server() as server:
        workspace = prepare_environment(monkeypatch, tmp_path, route, server)
        # A window whose output cap is above the summary's, where the route allows it.
        monkeypatch.setenv("KODER_CONTEXT_WINDOW", "400000")
        session_id = f"x04-{route.name}"
        driver = SchedulerDriver(server, workspace, session_id)
        try:
            await _two_turns(driver)
            main_counts = driver._state.scheduler.prefix_counts()
            before = len(server.requests)
            assert (await driver.command("/compact")).startswith("compacted")
            items = await driver._state.scheduler.session.get_items()
            side_jobs = owner_prefix_counts(session_id, "side_job")
            after_counts = driver._state.scheduler.prefix_counts()
        finally:
            await driver.close()
    driver.skip_if_date_changed()

    main, compaction = _split(server, before)
    [side_job] = compaction
    assert _is_side_job(side_job)
    previous, current = (
        request_view(route.wire, main[-1].body),
        request_view(route.wire, side_job.body),
    )
    # Instructions, tools and their order, and every wire setting (tool_choice
    # and the cache key among them) are the main request's; only the output
    # cap differs. The input is the history the Runner would send next: the
    # last request's, its final answer, then the one appended instruction.
    assert first_divergence(previous, current, ignore_settings=UNCOMPARED_SETTINGS) is None
    appended = len(current.input) - len(previous.input)
    assert appended == (3 if route.wire == "responses" else 2)  # Responses replays reasoning.
    instruction = last_turn(route.wire, side_job.body)[1]
    assert instruction.startswith(SIDE_JOB_SUMMARY_OPENING)
    assert "project Context block" in instruction
    field = MAX_TOKENS_FIELD[route.wire]
    main_cap = main[-1].body[field]
    assert side_job.body[field] == min(SUMMARY_MAX_TOKENS, main_cap)
    if route.wire != "responses":  # gpt-4.1 caps its own output below the summary cap.
        assert side_job.body[field] < main_cap
    assert _summary_of(items) == SAME_PREFIX_SUMMARY
    # Its prefix diagnostic counts in the session's side-job lane, compared with
    # the snapshot it continues, and leaves the main lane's counts alone.
    assert (side_jobs.requests, side_jobs.compared, side_jobs.unexpected) == (1, 1, 0)
    assert after_counts == main_counts


@pytest.mark.parametrize("after_tools", [False, True], ids=["answer-only", "after-tools"])
@pytest.mark.asyncio
async def test_x04_tool_choice_stays_the_main_requests(tmp_path, monkeypatch, after_tools):
    route = ROUTES["chat"]
    with _server() as server:
        workspace = prepare_environment(monkeypatch, tmp_path, route, server)
        driver = SchedulerDriver(server, workspace, "x04-tool-choice")
        try:
            await driver.turn("Read the alpha notes. [[read:alpha.txt]]")
            agent = driver._state.scheduler.dev_agent
            agent.model_settings = replace(agent.model_settings, tool_choice="auto")
            # After a tool call the Runner resets tool_choice for the rest of the run.
            await driver.turn("Read beta. [[read:beta.txt]]" if after_tools else "Anything else?")
            before = len(server.requests)
            assert (await driver.command("/compact")).startswith("compacted")
        finally:
            await driver.close()

    main, [side_job] = _split(server, before)
    assert main[-1].body.get("tool_choice") == side_job.body.get("tool_choice")
    assert side_job.body.get("tool_choice") == (None if after_tools else "auto")


@pytest.mark.asyncio
async def test_x04_anthropic_reads_only_at_the_previous_tail(tmp_path, monkeypatch):
    route = ROUTES["anthropic"]
    with _server() as server:
        workspace = prepare_environment(monkeypatch, tmp_path, route, server)
        driver = SchedulerDriver(server, workspace, "x04-anthropic-tail")
        try:
            await _two_turns(driver)
            before = len(server.requests)
            assert (await driver.command("/compact")).startswith("compacted")
        finally:
            await driver.close()

    main, [side_job] = _split(server, before)
    last = main[-1].body
    tail = len(last["messages"]) - 1
    # The main request wrote its tail on its last message's final block.
    assert ("message", tail, len(last["messages"][tail]["content"]) - 1) in _markers(last)
    # The side job reads there once and writes nothing: no marker on the
    # system, the tools, the Context block, its answer or its instruction.
    assert _markers(side_job.body) == [
        ("message", tail, len(side_job.body["messages"][tail]["content"]) - 1)
    ]


COLD_ROUTE_PARAMS = [
    pytest.param(ROUTES["anthropic"], id="anthropic"),
    pytest.param(ROUTES["responses"], id="responses"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("route", COLD_ROUTE_PARAMS)
async def test_x04_a_cold_cache_keeps_the_flat_path(tmp_path, monkeypatch, route):
    # Every main request is older than a negative lifetime. Without a cache
    # read the same-prefix request costs more than the flat one (design 7.2.1).
    monkeypatch.setattr(scheduler_module, "SIDE_JOB_CACHE_TTL_SECONDS", -1.0)
    with _server() as server:
        workspace = prepare_environment(monkeypatch, tmp_path, route, server)
        driver = SchedulerDriver(server, workspace, f"x04-cold-{route.name}")
        try:
            await _two_turns(driver)
            before = len(server.requests)
            assert (await driver.command("/compact")).startswith("compacted")
            items = await driver._state.scheduler.session.get_items()
        finally:
            await driver.close()

    _main, [flat] = _split(server, before)
    assert _is_flat(flat)
    assert _summary_of(items) == FLAT_SUMMARY


@pytest.mark.asyncio
@pytest.mark.parametrize("route", COLD_ROUTE_PARAMS)
async def test_x04_a_cold_cache_gets_no_history_breakpoint(tmp_path, monkeypatch, route):
    monkeypatch.setattr(scheduler_module, "SIDE_JOB_CACHE_TTL_SECONDS", -1.0)
    with _server() as server:
        workspace = prepare_environment(monkeypatch, tmp_path, route, server)
        # The flat request cannot fit the small model, so the cold one-shot
        # same-prefix request is the only summary left.
        monkeypatch.setenv("KODER_SMALL_MODEL", "openai/koder-small-fixture")
        monkeypatch.setenv("KODER_SMALL_MODEL_CONTEXT_WINDOW", "1000")
        driver = SchedulerDriver(server, workspace, f"x04-cold-small-{route.name}")
        try:
            await _two_turns(driver)
            before = len(server.requests)
            assert (await driver.command("/compact")).startswith("compacted")
            items = await driver._state.scheduler.session.get_items()
        finally:
            await driver.close()

    main, [side_job] = _split(server, before)
    assert _is_side_job(side_job)
    assert _summary_of(items) == SAME_PREFIX_SUMMARY
    body = side_job.body
    assert "cache_control" not in json.dumps(body)
    assert "prompt_cache_breakpoint" not in json.dumps(body)
    if route.wire == "responses":
        # The one-shot form of the breakpoint protocol: explicit mode, no key.
        assert body["prompt_cache_options"] == {"mode": "explicit"}
        assert "prompt_cache_key" not in body and "prompt_cache_key" in main[-1].body


@pytest.mark.asyncio
async def test_x04_a_cancelled_turn_ends_the_side_job(tmp_path, monkeypatch):
    route = ROUTES["chat"]
    with _server() as server:
        workspace = prepare_environment(monkeypatch, tmp_path, route, server)
        driver = SchedulerDriver(server, workspace, "x04-cancelled")
        try:
            await _two_turns(driver)
            scheduler = driver._state.scheduler
            history = await scheduler.session.get_items()
            started = asyncio.Event()

            async def unanswered(*_args, **_kwargs):
                started.set()
                await asyncio.Event().wait()

            monkeypatch.setattr(scheduler.dev_agent.model, "get_response", unanswered)
            # Auto-compaction inside a turn, as its preflight runs it.
            scope = TurnCancellationScope()
            token = set_turn_cancellation_scope(scope)
            try:
                compaction = asyncio.create_task(scheduler._run_auto_compact())
            finally:
                reset_turn_cancellation_scope(token)
            await asyncio.wait_for(started.wait(), 10)
            before = len(server.requests)
            scope.cancel()
            # Like the flat summary, the side job ends with the turn.
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(compaction, 10)
            assert await scheduler.session.get_items() == history
        finally:
            await driver.close()

    # No flat retry after the cancellation.
    assert not [request for request in server.requests[before:] if _is_flat(request)]


@pytest.mark.asyncio
async def test_x04_history_caching_not_effective_keeps_the_flat_path(tmp_path, monkeypatch):
    route = ROUTES["chat"]
    with _server() as server:
        # Undeclared, the loopback endpoint is unknown: history is not cached.
        workspace = prepare_environment(
            monkeypatch, tmp_path, route, server, declare_endpoint=False
        )
        driver = SchedulerDriver(server, workspace, "x04-not-effective")
        try:
            await _two_turns(driver)
            before = len(server.requests)
            assert (await driver.command("/compact")).startswith("compacted")
            items = await driver._state.scheduler.session.get_items()
        finally:
            await driver.close()

    _main, [flat] = _split(server, before)
    assert _is_flat(flat)
    assert _summary_of(items) == FLAT_SUMMARY


@pytest.mark.asyncio
async def test_x04_a_different_small_model_keeps_the_flat_path(tmp_path, monkeypatch):
    route = ROUTES["chat"]
    with _server() as server:
        workspace = prepare_environment(monkeypatch, tmp_path, route, server)
        monkeypatch.setenv("KODER_SMALL_MODEL", "openai/koder-small-fixture")
        driver = SchedulerDriver(server, workspace, "x04-small-model")
        try:
            await _two_turns(driver)
            before = len(server.requests)
            assert (await driver.command("/compact")).startswith("compacted")
        finally:
            await driver.close()

    _main, [flat] = _split(server, before)
    assert _is_flat(flat) and flat.body["model"] == "koder-small-fixture"


@pytest.mark.asyncio
async def test_x04_a_small_model_too_small_for_the_history_uses_the_main_prefix(
    tmp_path, monkeypatch
):
    route = ROUTES["chat"]
    with _server() as server:
        workspace = prepare_environment(monkeypatch, tmp_path, route, server)
        monkeypatch.setenv("KODER_SMALL_MODEL", "openai/koder-small-fixture")
        monkeypatch.setenv("KODER_SMALL_MODEL_CONTEXT_WINDOW", "1000")
        driver = SchedulerDriver(server, workspace, "x04-small-window")
        try:
            await _two_turns(driver)
            before = len(server.requests)
            assert (await driver.command("/compact")).startswith("compacted")
            items = await driver._state.scheduler.session.get_items()
        finally:
            await driver.close()

    main, [side_job] = _split(server, before)
    # The small model's preflight refused the flat history before any I/O.
    assert _is_side_job(side_job) and side_job.body["model"] == main[-1].body["model"]
    assert _summary_of(items) == SAME_PREFIX_SUMMARY


@pytest.mark.asyncio
async def test_x04_a_history_beyond_the_main_window_keeps_the_flat_path(tmp_path, monkeypatch):
    route = ROUTES["chat"]
    with _server() as server:
        workspace = prepare_environment(monkeypatch, tmp_path, route, server)
        driver = SchedulerDriver(server, workspace, "x04-main-window")
        try:
            await _two_turns(driver)
            # History, instruction and output no longer fit the main model.
            driver._state.scheduler.dev_agent.model.context_window = 2_000
            before = len(server.requests)
            assert (await driver.command("/compact")).startswith("compacted")
        finally:
            await driver.close()

    _main, [flat] = _split(server, before)
    assert _is_flat(flat)


@pytest.mark.asyncio
async def test_x04_a_side_job_that_cannot_be_prepared_keeps_the_flat_path(tmp_path, monkeypatch):
    from agents.run_internal import session_persistence

    route = ROUTES["chat"]
    with _server() as server:
        workspace = prepare_environment(monkeypatch, tmp_path, route, server)
        driver = SchedulerDriver(server, workspace, "x04-unprepared")
        try:
            await _two_turns(driver)

            async def broken(*_args, **_kwargs):
                raise TypeError("changed SDK signature")

            # Only the side job reads the SDK helper through its module.
            monkeypatch.setattr(session_persistence, "prepare_input_with_session", broken)
            before = len(server.requests)
            assert (await driver.command("/compact")).startswith("compacted")
            items = await driver._state.scheduler.session.get_items()
        finally:
            await driver.close()

    _main, [flat] = _split(server, before)
    assert _is_flat(flat) and _summary_of(items) == FLAT_SUMMARY


@pytest.mark.asyncio
async def test_x04_a_provider_context_length_error_falls_back_to_flat(tmp_path, monkeypatch):
    route = ROUTES["chat"]
    real_acompletion = sdk.litellm.acompletion
    refused = []

    async def acompletion(**kwargs):
        text = kwargs["messages"][-1].get("content")
        if kwargs.get("tools") and str(text).startswith(SIDE_JOB_SUMMARY_OPENING):
            refused.append(kwargs)
            raise sdk.litellm.ContextWindowExceededError(
                message="This model's maximum context length is 8192 tokens",
                model=kwargs["model"],
                llm_provider="openai",
            )
        return await real_acompletion(**kwargs)

    with _server() as server:
        workspace = prepare_environment(monkeypatch, tmp_path, route, server)
        monkeypatch.setattr(sdk.litellm, "acompletion", acompletion)
        driver = SchedulerDriver(server, workspace, "x04-provider-overflow")
        try:
            await _two_turns(driver)
            before = len(server.requests)
            assert (await driver.command("/compact")).startswith("compacted")
            items = await driver._state.scheduler.session.get_items()
            per_operation = driver._state.scheduler.usage_tracker.get_per_operation_usage()
        finally:
            await driver.close()

    _main, [flat] = _split(server, before)
    assert len(refused) == 1 and _is_flat(flat)
    assert _summary_of(items) == FLAT_SUMMARY
    # Both requests are the compaction's.
    assert per_operation[COMPACTION].model_request_count == 2


@pytest.mark.asyncio
async def test_x04_compaction_after_a_provider_overflow_keeps_the_flat_path(tmp_path, monkeypatch):
    route = ROUTES["chat"]
    real_acompletion = sdk.litellm.acompletion
    refused = []

    async def acompletion(**kwargs):
        text = str(kwargs["messages"][-1].get("content"))
        if kwargs.get("tools") and "Check delta" in text and not refused:
            refused.append(kwargs)
            raise sdk.litellm.ContextWindowExceededError(
                message="This model's maximum context length is 8192 tokens",
                model=kwargs["model"],
                llm_provider="openai",
            )
        return await real_acompletion(**kwargs)

    with _server() as server:
        workspace = prepare_environment(monkeypatch, tmp_path, route, server)
        driver = SchedulerDriver(server, workspace, "x04-turn-overflow")
        try:
            await _two_turns(driver)
            monkeypatch.setattr(sdk.litellm, "acompletion", acompletion)
            before = len(server.requests)
            # The provider refused the turn's history as too long for the main
            # model, so the compaction before the retry sends no same-prefix
            # request that would be refused as well.
            await driver.turn("Check delta too. [[read:delta.txt]]")
        finally:
            await driver.close()

    _main, [flat] = _split(server, before)
    assert len(refused) == 1 and _is_flat(flat)


@pytest.mark.parametrize(
    "answer",
    [
        pytest.param("Untagged summary text.", id="untagged"),
        pytest.param("<summary>Unfinished summary", id="unfinished"),
    ],
)
@pytest.mark.asyncio
async def test_x04_an_invalid_summary_gets_exactly_one_flat_retry(tmp_path, monkeypatch, answer):
    route = ROUTES["anthropic"]
    with _server(_Summarizer(same_prefix=answer)) as server:
        workspace = prepare_environment(monkeypatch, tmp_path, route, server)
        driver = SchedulerDriver(server, workspace, "x04-invalid")
        try:
            await _two_turns(driver)
            scheduler = driver._state.scheduler
            before = len(server.requests)
            await scheduler._run_auto_compact()
            items = await scheduler.session.get_items()
            failures = scheduler._auto_compact._consecutive_failures
            per_operation = scheduler.usage_tracker.get_per_operation_usage()
        finally:
            await driver.close()

    _main, [side_job, flat] = _split(server, before)
    assert _is_side_job(side_job) and _is_flat(flat)
    # A successful flat retry is a successful compaction.
    assert _summary_of(items) == FLAT_SUMMARY and failures == 0
    assert per_operation[COMPACTION].model_request_count == 2


@pytest.mark.asyncio
async def test_x04_output_stopped_at_its_cap_is_an_invalid_summary(tmp_path, monkeypatch):
    route = ROUTES["chat"]
    # The capture server reports 8 output tokens for every reply.
    monkeypatch.setattr(compact, "SUMMARY_MAX_TOKENS", 8)
    with _server() as server:
        workspace = prepare_environment(monkeypatch, tmp_path, route, server)
        driver = SchedulerDriver(server, workspace, "x04-cut-short")
        try:
            await _two_turns(driver)
            before = len(server.requests)
            assert (await driver.command("/compact")).startswith("compacted")
            items = await driver._state.scheduler.session.get_items()
        finally:
            await driver.close()

    _main, [side_job, flat] = _split(server, before)
    assert side_job.body["max_tokens"] == 8 and _is_flat(flat)
    assert _summary_of(items) == FLAT_SUMMARY


@pytest.mark.parametrize("path", ["auto", "manual"])
@pytest.mark.asyncio
async def test_x04_when_both_summaries_fail_the_history_is_kept(tmp_path, monkeypatch, path):
    route = ROUTES["responses"]
    with _server(_Summarizer(same_prefix="Not a summary.", flat="")) as server:
        workspace = prepare_environment(monkeypatch, tmp_path, route, server)
        driver = SchedulerDriver(server, workspace, f"x04-both-fail-{path}")
        try:
            await _two_turns(driver)
            scheduler = driver._state.scheduler
            history = await scheduler.session.get_items()
            layout = await scheduler.session.get_prompt_layout()
            before = len(server.requests)
            if path == "auto":
                await scheduler._run_auto_compact()
                assert scheduler._auto_compact._consecutive_failures == 1
            else:
                assert (await driver.command("/compact")).startswith("compact failed")
            assert await scheduler.session.get_items() == history
            assert await scheduler.session.get_prompt_layout() == layout
        finally:
            await driver.close()

    _main, [side_job, flat] = _split(server, before)
    assert _is_side_job(side_job) and _is_flat(flat)


@pytest.mark.asyncio
async def test_x04_compaction_pins_the_context_and_the_next_request_declares_it(
    tmp_path, monkeypatch
):
    route = ROUTES["anthropic"]
    with _server() as server:
        workspace = prepare_environment(monkeypatch, tmp_path, route, server)
        driver = SchedulerDriver(server, workspace, "x04-declared")
        try:
            await _two_turns(driver)
            scheduler = driver._state.scheduler
            first = (await scheduler.session.get_items())[0]
            assert (await driver.command("/compact")).startswith("compacted")
            items = await scheduler.session.get_items()
            layout = await scheduler.session.get_prompt_layout()
            await driver.turn("Check delta too. [[read:delta.txt]]")
            counts = scheduler.prefix_counts()
        finally:
            await driver.close()

    # The Context block, verbatim and still a user message, opens the history,
    # and the confirmed layout was replaced with the history.
    assert items[0] == {**first, "content": first["content"][:1]}
    assert layout is not None and layout.describes(items[0])
    assert [block.kind for block in layout.blocks] == ["project_context"]
    # The summary request never became a main-lane baseline; the next main
    # request diverges only as the declared compaction.
    assert (counts.unexpected, counts.declared_event) == (0, 1)


# -- the summary contract with a scripted executor ------------------------------


class _SideJob:
    """A same-prefix executor that answers from a script and records instructions."""

    def __init__(self, *replies, serves: bool = True) -> None:
        self.replies = list(replies)
        self.serves_compaction_model = serves
        self.instructions: list[str] = []
        self.caps: list[int] = []
        self.allow_cold: list[bool] = []

    async def run(
        self, instruction: str, *, max_tokens: int, allow_cold: bool = False
    ) -> SideJobReply:
        self.instructions.append(instruction)
        self.caps.append(max_tokens)
        self.allow_cold.append(allow_cold)
        reply = self.replies.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return reply


HISTORY = [
    {"role": "user", "content": "first intent"},
    {"role": "assistant", "content": "first answer"},
    {"role": "user", "content": "second intent"},
    {"role": "assistant", "content": "second answer"},
]


def _flat(monkeypatch, *answers):
    calls = []

    async def completion(messages, **kwargs):
        calls.append((messages, kwargs))
        answer = answers[len(calls) - 1]
        if isinstance(answer, BaseException):
            raise answer
        return answer

    monkeypatch.setattr(compact, "llm_completion", completion)
    return calls


@pytest.mark.asyncio
async def test_x04_strict_summary_tags_and_the_kept_parts_are_named(monkeypatch):
    calls = _flat(monkeypatch)
    side_job = _SideJob(SideJobReply("<summary>Same prefix.</summary>"))

    result = await llm_compact_messages(HISTORY, keep_recent=2, side_job=side_job)

    assert result.summary == "Same prefix." and calls == []
    [instruction] = side_job.instructions
    assert side_job.caps == [SUMMARY_MAX_TOKENS]
    assert side_job.allow_cold == [False]  # A cold cache takes the flat path.
    assert instruction.startswith(SIDE_JOB_SUMMARY_OPENING)
    assert (
        'the last 2 user and assistant messages, from the one that begins "second intent"'
        in instruction
    )
    with pytest.raises(InvalidSummaryError):
        compact._extract_compaction_summary("Untagged.", strict=True)
    assert compact._extract_compaction_summary("Untagged.") == "Untagged."


@pytest.mark.parametrize(
    "reply",
    [
        pytest.param(SideJobReply("<summary>Ok.</summary>", tool_calls=1), id="tool-call"),
        pytest.param(SideJobReply("<summary>Ok.</summary>", complete=False), id="incomplete"),
        pytest.param(SideJobReply("Ok."), id="untagged"),
    ],
)
@pytest.mark.asyncio
async def test_x04_invalid_replies_retry_flat_once_and_a_second_failure_propagates(
    monkeypatch, reply
):
    calls = _flat(monkeypatch, "<summary>Flat.</summary>")
    result = await llm_compact_messages(HISTORY, keep_recent=2, side_job=_SideJob(reply))
    assert result.summary == "Flat." and len(calls) == 1

    calls = _flat(monkeypatch, "")
    with pytest.raises(ValueError, match="summary"):
        await llm_compact_messages(HISTORY, keep_recent=2, side_job=_SideJob(reply))
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_x04_an_unavailable_side_job_is_the_flat_path_without_retry(monkeypatch):
    calls = _flat(monkeypatch, RuntimeError("provider down"))
    side_job = _SideJob(SideJobUnavailableError("no main request snapshot"))
    with pytest.raises(RuntimeError, match="provider down"):
        await llm_compact_messages(HISTORY, keep_recent=2, side_job=side_job)
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_x04_a_small_model_that_cannot_fit_keeps_its_error_without_a_main_fit(monkeypatch):
    estimate = ContextPreflightEstimate(context_window=10, response_reserve=4_096)
    refused = ContextPreflightError(estimate, subject="Auxiliary request")
    _flat(monkeypatch, refused)
    side_job = _SideJob(SideJobUnavailableError("does not fit"), serves=False)
    with pytest.raises(ContextPreflightError):
        await llm_compact_messages(HISTORY, keep_recent=2, side_job=side_job)

    calls = _flat(monkeypatch, refused)
    side_job = _SideJob(SideJobReply("<summary>Main model.</summary>"), serves=False)
    result = await llm_compact_messages(HISTORY, keep_recent=2, side_job=side_job)
    assert result.summary == "Main model." and len(calls) == 1
    # The flat request cannot fit: a cold main-session cache is no reason to refuse.
    assert side_job.allow_cold == [True]


def test_x04_reply_reading_counts_tool_calls_and_stops():
    message = SimpleNamespace(
        type="message",
        status="completed",
        content=[SimpleNamespace(type="output_text", text="<summary>A</summary>")],
    )
    call = {"type": "function_call", "status": "completed"}
    usage = SimpleNamespace(output_tokens=10)

    reply = scheduler_module._side_job_reply(
        SimpleNamespace(output=[message, call], usage=usage), 100
    )
    assert (reply.text, reply.complete, reply.tool_calls) == ("<summary>A</summary>", True, 1)
    incomplete = SimpleNamespace(**{**vars(message), "status": "incomplete"})
    assert not scheduler_module._side_job_reply(
        SimpleNamespace(output=[incomplete], usage=usage), 100
    ).complete
    assert not scheduler_module._side_job_reply(
        SimpleNamespace(output=[message], usage=usage), 10
    ).complete


def test_compaction_result_keeps_its_contract():
    result = CompactionResult(summary="s", kept_messages=[], token_count=1, original_count=2)
    assert result.pinned_context is None
    assert compact.compacted_prompt_layout(result) is None
    assert compact.compacted_head_count(result) == 1

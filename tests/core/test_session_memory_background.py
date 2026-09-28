"""Session memory extraction as a scheduler-owned background task (design 7.4, X07).

A turn never waits for the extraction, and the next input runs while it is in
flight. It does not inherit the turn's cancellation scope. One runs per session
at a time; a trigger while it runs is skipped, not queued. Retiring the session
(exit, /clear or a switch, and the end of print and stream-json runs) waits a
bounded time, then cancels it, commits the usage it observed and writes nothing
to stdout. A configured small model does the extraction while first-turn memory
retrieval and AutoDream keep the main model. Only a legacy session, one without
a confirmed layout, drops messages that start with the old recalled-memory
marker (M2).
"""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from agents import ItemHelpers, RunHooks
from agents.usage import Usage
from openai.types.responses.response_usage import InputTokensDetails, OutputTokensDetails

from koder_agent.auth import oauth_routing
from koder_agent.core import scheduler as scheduler_module
from koder_agent.core.session import EnhancedSQLiteSession
from koder_agent.core.turn_cancellation import (
    TurnCancellationScope,
    current_turn_cancellation_scope,
    reset_turn_cancellation_scope,
    set_turn_cancellation_scope,
)
from koder_agent.core.usage_collector import MEMORY_EXTRACTION
from koder_agent.core.usage_tracker import UsageTracker
from koder_agent.harness import session_flow
from koder_agent.harness.memory.auto_dream import (
    AutoDreamManager,
    DreamConfig,
    run_auto_dream_from_messages,
)
from koder_agent.harness.memory.candidates import CandidateStore
from koder_agent.harness.memory.retrieval import llm_retrieve_relevant_memories
from koder_agent.harness.prompt_context import (
    MEMORY_CONTEXT_MARKER,
    assemble_user_turn,
    prepare_user_turn,
)
from koder_agent.litellm_cost_map import get_litellm
from koder_agent.utils import client

MAIN_MODEL = "koder-test-main"
SMALL_MODEL = "koder-test-small"
EXTRACTED = {
    "type": "project",
    "content": "The parser tokenizes first.",
    "description": "Architecture",
}
NOTE_LINE = "- [project] The parser tokenizes first."
# Far beyond any wait below; only a regression that blocks on the provider reaches it.
PROVIDER_HOLD_LIMIT_SECONDS = 10
HISTORY = [
    {"role": "user", "content": "How does the parser work?"},
    {"role": "assistant", "content": "It tokenizes first."},
]


@pytest.fixture
def provider(monkeypatch):
    """A synthetic chat provider below Koder's routing for every ``llm_completion``.

    ``models`` lists the model each provider request named; a request waits
    on ``release`` when a test sets one. No small model is configured unless
    a test sets ``KODER_SMALL_MODEL``.
    """
    state = SimpleNamespace(
        models=[],
        entered=asyncio.Event(),
        release=None,
        reply=json.dumps({"memories": [EXTRACTED], "skill_candidates": []}),
    )
    monkeypatch.delenv("KODER_SMALL_MODEL", raising=False)
    monkeypatch.setattr(
        client, "get_config", lambda: SimpleNamespace(model=SimpleNamespace(small_model=None))
    )
    monkeypatch.setattr(
        client,
        "_resolve_completion_settings",
        lambda model: (None, None, "openai", model or MAIN_MODEL, False),
    )
    monkeypatch.setattr(
        client,
        "_compute_effective_model",
        lambda _config, _provider, raw_model, *_a, **_k: (f"openai/{raw_model}", False, "sk-x"),
    )
    monkeypatch.setattr(client, "_setup_provider_env_vars", lambda *_args: None)
    monkeypatch.setattr(client, "get_configured_context_window", lambda *_a, **_k: 100_000)
    monkeypatch.setattr(client, "_resolve_base_url", lambda *_args: None)
    monkeypatch.setattr(
        client, "estimate_model_request_preflight", lambda **_kwargs: SimpleNamespace(fits=True)
    )

    async def acompletion(**kwargs):
        state.models.append(kwargs["model"])
        state.entered.set()
        if state.release is not None:
            try:
                await asyncio.wait_for(state.release.wait(), PROVIDER_HOLD_LIMIT_SECONDS)
            except TimeoutError:
                # A flush that owns the extraction would otherwise hang the test.
                raise RuntimeError("synthetic provider held past its limit") from None
        return get_litellm().ModelResponse(
            model=kwargs["model"],
            choices=[{"index": 0, "message": {"role": "assistant", "content": state.reply}}],
            usage={"prompt_tokens": 40, "completion_tokens": 8, "total_tokens": 48},
        )

    monkeypatch.setattr(oauth_routing, "acompletion", acompletion)
    return state


@pytest_asyncio.fixture
async def make_scheduler(tmp_path, monkeypatch):
    """Build real schedulers on real sessions, ready to run turns; all retire at teardown.

    Each session's usage snapshot is saved under ``tmp_path``. Three tool calls
    are already counted, so a run reporting 10k tokens of context makes the
    first extraction due (the unchanged trigger).
    """
    monkeypatch.setattr(scheduler_module, "get_model_name", lambda: f"openai/{MAIN_MODEL}")
    built = []

    def make(session_id: str = "background-memory"):
        session = EnhancedSQLiteSession(session_id, db_path=str(tmp_path / "koder.db"))
        with (
            patch.object(scheduler_module, "get_all_tools", return_value=[]),
            patch.object(scheduler_module, "get_display_hooks"),
            patch.object(scheduler_module, "ApprovalHooks"),
            patch.object(scheduler_module, "EnhancedSQLiteSession", return_value=session),
        ):
            scheduler = scheduler_module.AgentScheduler(
                session_id=session_id, project_root=tmp_path / session_id
            )
        scheduler.hooks = RunHooks()
        scheduler.usage_tracker = UsageTracker()
        scheduler.usage_path = tmp_path / "usage" / f"{session_id}.json"
        scheduler.dev_agent = object()
        scheduler.streaming = False
        scheduler._agent_initialized = scheduler._migration_done = True
        for name in (
            "_preflight_main_model_call",
            "_repair_unreplayable_session_items",
            "_reconnect_unhealthy_mcp_servers",
            "_refresh_magic_docs_after_turn",
            "_generate_title_background",
        ):
            setattr(scheduler, name, AsyncMock())
        scheduler._estimate_main_call_preflight = AsyncMock(return_value=SimpleNamespace(fits=True))
        scheduler._load_memory_context = AsyncMock(return_value="")
        scheduler._estimate_session_tokens = AsyncMock(return_value=0)
        scheduler._estimate_static_context_tokens = MagicMock(return_value=0)
        scheduler._tool_call_count = 3
        built.append(scheduler)
        return scheduler

    try:
        yield make
    finally:
        for scheduler in built:
            await scheduler.cleanup()


def _run_usage(context_tokens: int) -> Usage:
    """A real SDK aggregate of one request that reports ``context_tokens`` of input."""
    usage = Usage()
    usage.add(
        Usage(
            requests=1,
            input_tokens=context_tokens,
            output_tokens=50,
            total_tokens=context_tokens + 50,
            input_tokens_details=InputTokensDetails(cached_tokens=0, cache_write_tokens=0),
            output_tokens_details=OutputTokensDetails(reasoning_tokens=0),
        )
    )
    return usage


def _result(context_tokens: int = 12_000):
    return SimpleNamespace(
        final_output="ok", context_wrapper=SimpleNamespace(usage=_run_usage(context_tokens))
    )


def _runner(on_run=None):
    """Patch ``Runner.run`` to persist each turn like the SDK and report a 12k context."""

    async def run(_agent, run_input, *, session, **_kwargs):
        if on_run is not None:
            on_run()
        await session.add_items(ItemHelpers.input_to_new_input_list(run_input))
        await session.add_items([{"role": "assistant", "content": "ok"}])
        return _result()

    return patch.object(scheduler_module.Runner, "run", side_effect=run)


class _StreamedRun:
    """A streamed run that ends at once, reporting a 12k context."""

    final_output = "ok"

    def __init__(self):
        self.context_wrapper = _result().context_wrapper

    async def stream_events(self):
        for event in ():
            yield event

    def cancel(self, mode: str = "immediate") -> None:
        pass


async def _until(predicate, timeout: float = 5.0) -> None:
    async def poll():
        while not predicate():
            await asyncio.sleep(0.01)

    await asyncio.wait_for(poll(), timeout)


def _extractions(tracker: UsageTracker) -> list[dict]:
    return [
        request
        for request in tracker.recent_requests()
        if request["operation_kind"] == MEMORY_EXTRACTION
    ]


def _saved_extractions(scheduler) -> list[dict]:
    """The extraction requests in the session's saved usage snapshot."""
    saved = UsageTracker()
    saved.load(scheduler.usage_path)
    return _extractions(saved)


@pytest.mark.asyncio
async def test_turns_complete_and_the_next_input_runs_while_extraction_is_in_flight(
    make_scheduler, provider
):
    scheduler = make_scheduler()
    provider.release = asyncio.Event()
    with _runner():
        reply = await asyncio.wait_for(scheduler.handle("Fix the parser", render_output=False), 5)
        assert reply == "ok"
        await asyncio.wait_for(provider.entered.wait(), 5)
        extraction = scheduler._session_memory_task
        assert extraction is not None and not extraction.done()

        # The next input finishes too; its due trigger is skipped, not queued.
        scheduler._tool_call_count = 9
        reply = await asyncio.wait_for(scheduler.handle("And the lexer", render_output=False), 5)
        assert reply == "ok"
        assert scheduler._session_memory_task is extraction and not extraction.done()

    provider.release.set()
    await asyncio.wait_for(extraction, 5)
    await asyncio.sleep(0.05)
    assert provider.models == [f"openai/{MAIN_MODEL}"]
    assert NOTE_LINE in scheduler._session_memory.notes_path.read_text(encoding="utf-8")
    [record] = _extractions(scheduler.usage_tracker)
    assert (record["status"], record["input_total"]) == ("completed", 40)


@pytest.mark.asyncio
async def test_cancelling_the_turn_does_not_interrupt_an_extraction_in_flight(
    make_scheduler, provider
):
    scheduler = make_scheduler()
    provider.release = asyncio.Event()
    turn_scopes = []
    with _runner(on_run=lambda: turn_scopes.append(current_turn_cancellation_scope())):
        await asyncio.wait_for(scheduler.handle("Fix the parser", render_output=False), 5)
    await asyncio.wait_for(provider.entered.wait(), 5)

    # ESC reaches the turn's scope while the extraction it started is running.
    [turn_scope] = turn_scopes
    turn_scope.cancel()
    await asyncio.sleep(0.05)
    provider.release.set()
    await asyncio.wait_for(scheduler._session_memory_task, 5)

    assert NOTE_LINE in scheduler._session_memory.notes_path.read_text(encoding="utf-8")
    [record] = _extractions(scheduler.usage_tracker)
    assert record["status"] == "completed"


@pytest.mark.asyncio
async def test_a_turn_cancelled_before_the_flush_still_extracts(make_scheduler, provider):
    # A cancelled stream flushes its usage inside the already-cancelled scope.
    scheduler = make_scheduler()
    await scheduler.session.add_items(list(HISTORY))
    scope = TurnCancellationScope()
    scope.cancel()
    token = set_turn_cancellation_scope(scope)
    try:
        await asyncio.wait_for(scheduler._capture_usage(_result()), 5)
    finally:
        reset_turn_cancellation_scope(token)

    await asyncio.wait_for(scheduler._session_memory_task, 5)
    assert NOTE_LINE in scheduler._session_memory.notes_path.read_text(encoding="utf-8")
    [record] = _extractions(scheduler.usage_tracker)
    assert record["status"] == "completed"


@pytest.mark.asyncio
async def test_one_extraction_runs_per_session_and_a_skipped_trigger_is_not_queued(
    make_scheduler, provider
):
    first, second = make_scheduler("memory-a"), make_scheduler("memory-b")
    provider.release = asyncio.Event()
    for scheduler in (first, second):
        await scheduler.session.add_items(list(HISTORY))
        await asyncio.wait_for(scheduler._capture_usage(_result()), 5)
    # Sessions are separate owners: both extractions are in flight at once.
    await _until(lambda: len(provider.models) == 2)
    running = first._session_memory_task

    first._tool_call_count = 9
    await asyncio.wait_for(first._capture_usage(_result(30_000)), 5)
    assert first._session_memory_task is running

    provider.release.set()
    await asyncio.wait_for(asyncio.gather(running, second._session_memory_task), 5)
    await asyncio.sleep(0.05)
    assert len(provider.models) == 2

    # The next due trigger, after the running one finished, starts a new one.
    first._tool_call_count = 12
    await asyncio.wait_for(first._capture_usage(_result(30_000)), 5)
    assert first._session_memory_task is not running
    await asyncio.wait_for(first._session_memory_task, 5)
    assert len(provider.models) == 3
    assert [len(_extractions(s.usage_tracker)) for s in (first, second)] == [2, 1]


@pytest.mark.asyncio
async def test_retirement_waits_for_an_extraction_that_finishes_within_the_grace(
    make_scheduler, provider
):
    scheduler = make_scheduler()
    provider.release = asyncio.Event()
    await scheduler.session.add_items(list(HISTORY))
    await asyncio.wait_for(scheduler._capture_usage(_result()), 5)
    await asyncio.wait_for(provider.entered.wait(), 5)
    extraction = scheduler._session_memory_task

    retirement = asyncio.create_task(scheduler.cleanup())
    await asyncio.sleep(0.1)
    assert not retirement.done()  # Waiting for the extraction, not cancelling it.
    provider.release.set()
    await asyncio.wait_for(retirement, 5)

    assert extraction.done() and not extraction.cancelled()
    assert NOTE_LINE in scheduler._session_memory.notes_path.read_text(encoding="utf-8")
    assert [record["status"] for record in _saved_extractions(scheduler)] == ["completed"]


@pytest.mark.asyncio
@pytest.mark.parametrize("retirement", ["exit", "switch"])
async def test_retirement_cancels_a_slow_extraction_and_commits_its_usage(
    make_scheduler, provider, monkeypatch, retirement
):
    monkeypatch.setattr(scheduler_module, "SESSION_MEMORY_SHUTDOWN_GRACE_SECONDS", 0.05)
    retiring = make_scheduler("retiring")
    provider.release = asyncio.Event()  # Never set: the provider outlives the grace.
    await retiring.session.add_items(list(HISTORY))
    await asyncio.wait_for(retiring._capture_usage(_result()), 5)
    await asyncio.wait_for(provider.entered.wait(), 5)
    extraction = retiring._session_memory_task

    state = session_flow._SchedulerState(SimpleNamespace(build=make_scheduler), retiring)
    if retirement == "switch":
        # /clear is a switch to a new session: the old scheduler retires.
        replacement = await asyncio.wait_for(state.switch("replacement"), 5)
        [(_old, cleanup)] = state._cleanup_tasks.values()
        await asyncio.wait_for(cleanup, 5)
        assert _extractions(replacement.usage_tracker) == []
    else:
        await asyncio.wait_for(state.cleanup(), 5)

    assert extraction.cancelled()
    assert not retiring._session_memory.notes_path.exists()
    # The request is committed to its own session, cancelled, and saved.
    assert [record["status"] for record in _extractions(retiring.usage_tracker)] == ["cancelled"]
    assert [record["status"] for record in _saved_extractions(retiring)] == ["cancelled"]


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["print", "stream-json"])
async def test_headless_runs_return_at_once_and_exit_within_the_grace_without_stdout(
    make_scheduler, provider, monkeypatch, capsys, entry
):
    monkeypatch.setattr(scheduler_module, "SESSION_MEMORY_SHUTDOWN_GRACE_SECONDS", 0.05)
    scheduler = make_scheduler("headless")
    provider.release = asyncio.Event()  # Never set: the process exits first.
    await scheduler.session.add_items(list(HISTORY))
    state = session_flow._SchedulerState(SimpleNamespace(load_project_context=False), scheduler)
    events = []
    if entry == "print":
        with _runner():
            reply = await asyncio.wait_for(state.dispatch_handle("go", render_output=False), 5)
    else:
        with patch.object(scheduler_module.Runner, "run_streamed", return_value=_StreamedRun()):
            reply = await asyncio.wait_for(
                state.dispatch_stream_json("go", on_event=events.append), 5
            )
    assert reply == "ok"
    await asyncio.wait_for(provider.entered.wait(), 5)
    extraction = scheduler._session_memory_task

    await asyncio.wait_for(state.cleanup(), 5)

    assert extraction.cancelled()
    assert [record["status"] for record in _saved_extractions(scheduler)] == ["cancelled"]
    assert events == []
    assert capsys.readouterr().out == ""


@pytest.mark.asyncio
@pytest.mark.parametrize("small_model", [None, SMALL_MODEL], ids=["no-small-model", "small"])
async def test_only_session_memory_extraction_uses_a_configured_small_model(
    provider, make_scheduler, monkeypatch, tmp_path, small_model
):
    if small_model is not None:
        monkeypatch.setenv("KODER_SMALL_MODEL", small_model)
    scheduler = make_scheduler("small-model")
    await scheduler.session.add_items(list(HISTORY))

    await scheduler._run_session_memory_extraction(1, 1)
    memory_dir = tmp_path / "memory"
    memory_dir.mkdir()
    (memory_dir / "parser.md").write_text("The parser tokenizes first.\n", encoding="utf-8")
    provider.reply = "parser.md"
    retrieved = await llm_retrieve_relevant_memories(
        query="parser", memory_dirs=[memory_dir], max_tokens=500
    )
    provider.reply = json.dumps({"memories": [EXTRACTED], "skill_candidates": []})
    manager = AutoDreamManager(
        config=DreamConfig(cooldown_minutes=0, min_sessions=1),
        state_path=tmp_path / "dream_state.json",
    )
    manager.record_session()
    (tmp_path / "origin").mkdir()
    dreamed = await run_auto_dream_from_messages(
        list(HISTORY),
        manager=manager,
        origin_project_root=tmp_path / "origin",
        origin_session_id="dream-session",
        memory_candidate_store=CandidateStore(tmp_path / "candidates", kind="memory"),
    )

    assert [memory.path.name for memory in retrieved.memories] == ["parser.md"]
    assert dreamed.memory_candidates_staged == 1
    # Extraction, then first-turn retrieval and AutoDream, which keep the main model.
    assert provider.models == [
        f"openai/{small_model or MAIN_MODEL}",
        f"openai/{MAIN_MODEL}",
        f"openai/{MAIN_MODEL}",
    ]


GENUINE_TASK = f"{MEMORY_CONTEXT_MARKER} is what this log line says. Why?"


@pytest.mark.asyncio
@pytest.mark.parametrize("structured", [True, False], ids=["v2", "legacy"])
async def test_only_a_legacy_session_drops_messages_that_start_with_the_memory_marker(
    make_scheduler, structured
):
    scheduler = make_scheduler("marker-filter")
    session = scheduler.session
    if structured:
        turn = prepare_user_turn("Fix the parser").with_recalled_memory("RECALLED_NOTE")
        first, layout = assemble_user_turn(turn)
        await session.stage_prompt_layout(layout)
    else:
        first = {
            "role": "user",
            "content": f"{MEMORY_CONTEXT_MARKER}\n\nRECALLED_NOTE\n\n---\n\nFix the parser",
        }
    later = [
        {"role": "assistant", "content": "Fixed."},
        {"role": "user", "content": GENUINE_TASK},
        {"role": "assistant", "content": "It is quoted text."},
    ]
    await session.add_items([first, *later])

    extract = AsyncMock(return_value=SimpleNamespace(memories=[]))
    with patch.object(scheduler_module, "llm_extract_memories", extract):
        await scheduler._run_session_memory_extraction(1, 1)

    [messages] = extract.call_args.args
    if structured:
        # The recalled memories were a layout block; every user message stays.
        assert messages == [{"role": "user", "content": "Fix the parser"}, *later]
    else:
        # Legacy history cannot tell an injected block from a user's own text.
        assert messages == [later[0], later[2]]

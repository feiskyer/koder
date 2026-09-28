"""Request-scoped usage ownership: owners, operation kinds, and one commit per call."""

import asyncio

import pytest
from agents.usage import Usage

from koder_agent.core.usage_collector import (
    AUXILIARY,
    MAIN,
    SUBAGENT,
    TITLE,
    UsageOwner,
    current_usage_scope,
    observe_completion,
    observe_request,
    usage_operation,
    usage_scope,
)
from koder_agent.core.usage_tracker import UsageTracker, cost_completeness_reasons
from koder_agent.harness.memory.budget import ContextPreflightError

ANTHROPIC_RAW = {
    "input_tokens": 500,
    "cache_read_input_tokens": 8_000,
    "cache_creation_input_tokens": 1_500,
    "cache_creation": {"ephemeral_5m_input_tokens": 1_000, "ephemeral_1h_input_tokens": 500},
    "output_tokens": 1_000,
}


def _owner(session_id: str) -> UsageOwner:
    return UsageOwner(tracker=UsageTracker(), session_id=session_id)


def _operations(owner: UsageOwner) -> dict[str, int]:
    return {
        kind: totals.model_request_count
        for kind, totals in owner.tracker.get_per_operation_usage().items()
    }


def _completed_event(input_tokens: int, output_tokens: int = 10) -> dict:
    return {
        "type": "response.completed",
        "response": {
            "usage": {
                "input_tokens": input_tokens,
                "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                "output_tokens": output_tokens,
            }
        },
    }


def _wrapper_request(model: str, input_tokens: int):
    """One observed wrapper call that completes, as a model wrapper runs it."""
    observation = observe_request(model=model, transport_kind="native_responses")
    observation.note_event({"type": "response.output_text.delta", "delta": "hi"})
    observation.note_event(_completed_event(input_tokens))
    return observation.close()


def test_scope_binds_owner_only_inside_and_nothing_records_without_one():
    owner = _owner("session-a")

    assert current_usage_scope() is None
    assert _wrapper_request("koder-test/model", 100) is None  # No owner: no failure.
    with usage_scope(owner, MAIN, agent_run=True) as scope:
        assert current_usage_scope() is scope
        record = _wrapper_request("koder-test/model", 100)
    assert current_usage_scope() is None

    assert record.owner_session_id == "session-a"
    assert (record.operation_kind, record.status, record.input_total) == (MAIN, "completed", 100)
    assert record.first_content_ms is not None and record.elapsed_ms is not None
    assert scope.run.records == [record]
    assert owner.tracker.summary().model_request_count == 1
    with usage_scope(None, TITLE) as missing:
        assert missing is None and current_usage_scope() is None


def test_each_call_commits_once_and_preflight_rejections_record_nothing():
    owner = _owner("session-a")
    with usage_scope(owner, MAIN):
        observation = observe_request(model="koder-test/model", transport_kind="litellm_chat")
        first = observation.close()
        assert observation.close() is None and observation.finish("failed") is None

        rejected = observe_request(model="koder-test/model", transport_kind="litellm_chat")
        assert rejected.close(ContextPreflightError.__new__(ContextPreflightError)) is None

        unsent = observe_completion(operation_kind=TITLE)
        assert unsent.close() is None  # No provider attempt started.

    assert first.status == "completed" and first.usage_quality == "missing"
    assert owner.tracker.summary().model_request_count == 1


@pytest.mark.parametrize(
    ("error", "terminal", "status"),
    [
        (None, None, "completed"),
        (RuntimeError("provider failed"), None, "failed"),
        (asyncio.CancelledError(), None, "cancelled"),
        (GeneratorExit(), None, "cancelled"),
        # A consumer may close the stream right after its terminal event.
        (GeneratorExit(), "response.completed", "completed"),
        (None, "response.incomplete", "failed"),
    ],
)
def test_terminal_status_follows_the_call_outcome(error, terminal, status):
    owner = _owner("session-a")
    with usage_scope(owner, MAIN):
        observation = observe_request(model="koder-test/model", transport_kind="native_responses")
    if terminal is not None:
        observation.note_event({"type": terminal, "response": {"usage": None}})

    assert observation.close(error).status == status


@pytest.mark.parametrize(
    ("status", "recorded"),
    [
        (None, "completed"),
        ("completed", "completed"),
        ("incomplete", "failed"),
        ("failed", "failed"),
        ("cancelled", "cancelled"),
    ],
)
def test_s03_a_response_that_did_not_complete_is_never_recorded_as_completed(status, recorded):
    owner = _owner("session-a")
    response = {"status": status, **_completed_event(100)["response"]}
    with usage_scope(owner, MAIN):
        streamed = observe_request(model="koder-test/model", transport_kind="litellm_responses")
        returned = observe_request(model="koder-test/model", transport_kind="litellm_responses")

    # A terminal stream event, and a non-stream result the SDK returns as is.
    streamed.note_event({"type": "response.completed", "response": response})
    returned.observe_responses_usage(response["usage"])
    returned.note_response_status(response)

    for observation in (streamed, returned):
        record = observation.close()
        assert (record.status, record.usage_quality, record.input_total) == (
            recorded,
            "reported",
            100,
        )


def test_records_and_their_diagnostics_say_whether_the_wrapper_saw_every_attempt():
    owner = _owner("session-a")
    with usage_scope(owner, MAIN):
        owned = observe_request(
            model="koder-test/model", transport_kind="litellm_chat", attempts_known=True
        )
        unknown = observe_request(model="koder-test/model", transport_kind="native_responses")
        completion = observe_completion()
    completion.set_request(model="koder-test/small", transport_kind="litellm_chat")
    completion.begin_attempt()

    records = [observation.close() for observation in (owned, unknown, completion)]

    assert [record.attempts_known for record in records] == [True, False, False]
    assert [item["attempts_known"] for item in owner.tracker.recent_requests()] == [
        True,
        False,
        False,
    ]


def test_records_and_their_diagnostics_carry_the_requests_prompt_cache_decision():
    owner = _owner("session-a")
    prefix = {
        "lane": "main",
        "compared": True,
        "event": None,
        "classification": "unexpected",
        "divergence": {"reason": "system_changed", "index": None, "settings": []},
        "input_count": 3,
    }
    with usage_scope(owner, MAIN):
        rendered = observe_request(model="koder-test/model", transport_kind="litellm_chat")
        plain = observe_request(model="koder-test/model", transport_kind="litellm_chat")
    rendered.note_prompt_cache(
        decision="applied",
        reason="declared_by_user",
        requested_mode="prefix_only",
        effective_mode="prefix_only",
        prefix=prefix,
    )
    prefix["input_count"] = 99  # The record keeps what the request reported.

    records = [observation.close() for observation in (rendered, plain)]

    assert [(r.cache_decision, r.cache_decision_reason) for r in records] == [
        ("applied", "declared_by_user"),
        (None, None),
    ]
    assert records[0].prefix == {**prefix, "input_count": 3}
    assert records[1].prefix is None
    # The diagnostics ring (design 8) carries the same content-free fields.
    first, second = owner.tracker.recent_requests()
    assert (first["cache_decision"], first["prefix"]["classification"]) == (
        "applied",
        "unexpected",
    )
    assert (second["cache_decision"], second["prefix"]) == (None, None)
    # So do the policy's requested and effective modes.
    assert (records[0].cache_requested_mode, records[0].cache_effective_mode) == (
        "prefix_only",
        "prefix_only",
    )
    assert (first["cache_requested_mode"], first["cache_effective_mode"]) == (
        "prefix_only",
        "prefix_only",
    )
    assert (second["cache_requested_mode"], second["cache_effective_mode"]) == (None, None)


def test_first_content_ignores_lifecycle_reasoning_and_usage_only_events():
    owner = _owner("session-a")
    with usage_scope(owner, MAIN):
        observation = observe_request(model="koder-test/model", transport_kind="litellm_chat")
    for event in (
        {"type": "response.created"},
        {"type": "response.reasoning_summary_text.delta", "delta": "thinking"},
        {"type": "response.output_text.delta", "delta": ""},
        {"type": "response.in_progress"},
    ):
        observation.note_event(event)
    assert observation.close().first_content_ms is None

    with usage_scope(owner, MAIN):
        tool_call = observe_request(model="koder-test/model", transport_kind="litellm_chat")
    tool_call.note_event({"type": "response.output_item.added", "item": {"type": "function_call"}})
    assert tool_call.close().first_content_ms is not None


def test_oauth_routes_use_only_the_observer_report():
    owner = _owner("session-a")
    with usage_scope(owner, MAIN):
        reported = observe_request(model="claude/claude-sonnet-4", transport_kind="oauth")
        estimate_only = observe_request(model="claude/claude-sonnet-4", transport_kind="oauth")

    reported.oauth_observer().report("anthropic", ANTHROPIC_RAW)
    # LiteLLM's local estimate reaches the SDK's terminal event; it is never billed.
    reported.note_event(_completed_event(123))
    estimate_only.note_event(_completed_event(123))
    estimate_only.observe_model_response(object())

    record = reported.close()
    assert (record.input_total, record.input_uncached, record.usage_quality) == (
        10_000,
        500,
        "reported",
    )
    assert record.cache_write_by_ttl == {"5m": 1_000, "1h": 500}
    assert (record.cost_estimate, record.cost_completeness) == (None, "unavailable")
    missing = estimate_only.close()
    assert (missing.input_total, missing.usage_quality) == (None, "missing")


def test_observer_reports_from_superseded_attempts_or_unknown_protocols_are_ignored():
    owner = _owner("session-a")
    with usage_scope(owner, MAIN):
        observation = observe_request(model="chatgpt/gpt-5", transport_kind="oauth")
    stale = observation.oauth_observer()
    current = observation.oauth_observer()
    stale.report("anthropic", ANTHROPIC_RAW)
    current.report("unknown-protocol", ANTHROPIC_RAW)
    assert observation.close().usage_quality == "missing"

    with usage_scope(owner, MAIN):
        observation = observe_request(model="chatgpt/gpt-5", transport_kind="oauth")
    observation.oauth_observer().report(
        "responses",
        {
            "input_tokens": 1_000,
            "input_tokens_details": {"cached_tokens": 600},
            "output_tokens": 50,
            "output_tokens_details": {"reasoning_tokens": 20},
        },
    )
    record = observation.close()
    late = observation.oauth_observer()
    late.report("anthropic", ANTHROPIC_RAW)  # After commit: ignored.
    assert (record.cache_read, record.cache_write, record.reasoning_output) == (600, 0, 20)
    assert record.cache_details_known is True
    assert owner.tracker.summary().model_request_count == 2


def test_sdk_zero_filled_usage_keeps_unreported_counters_unknown():
    owner = _owner("session-a")
    with usage_scope(owner, MAIN):
        chat = observe_request(model="koder-test/model", transport_kind="litellm_chat")
        native = observe_request(model="koder-test/model", transport_kind="native_responses")

    # The SDK converted a Chat stream and filled cache counters with 0.
    chat.note_event(_completed_event(1_000))
    native.observe_model_response(
        type(
            "Response",
            (),
            {"raw_usage": None, "usage": Usage(requests=1, input_tokens=1_000, total_tokens=1_000)},
        )()
    )

    for record in (chat.close(), native.close()):
        assert record.input_total == 1_000
        assert (record.cache_read, record.cache_details_known) == (None, False)


@pytest.mark.asyncio
async def test_u08_concurrent_owners_record_once_to_the_owner_bound_at_call_start():
    """Main, auxiliary, child and a late title keep their owner across a session switch."""
    session_a, session_b = _owner("session-a"), _owner("session-b")
    title_may_finish = asyncio.Event()

    async def title_task():
        with usage_scope(session_a, TITLE):
            observation = observe_completion()
            observation.set_request(model="koder-test/small", transport_kind="litellm_chat")
            observation.begin_attempt()
            await title_may_finish.wait()
            observation.observe_chat_usage({"prompt_tokens": 40, "completion_tokens": 8})
            observation.close()

    async def child_run():
        with usage_operation(SUBAGENT, agent_run=True) as child:
            await asyncio.sleep(0)
            _wrapper_request("koder-test/model", 300)
        return child

    async def auxiliary_call():
        observation = observe_completion()
        observation.set_request(model="koder-test/small", transport_kind="litellm_chat")
        observation.begin_attempt()
        await asyncio.sleep(0)
        observation.observe_chat_usage({"prompt_tokens": 20, "completion_tokens": 2})
        observation.close()

    late_title = asyncio.create_task(title_task())
    with usage_scope(session_a, MAIN, agent_run=True) as run_a:
        child_task = asyncio.create_task(child_run())
        aux_task = asyncio.create_task(auxiliary_call())
        _wrapper_request("koder-test/model", 1_000)
        child, _ = await asyncio.gather(child_task, aux_task)

    # The user switches sessions while session A's title is still in flight.
    with usage_scope(session_b, MAIN, agent_run=True) as run_b:
        _wrapper_request("koder-test/model", 2_000)
        title_may_finish.set()
        await late_title

    assert _operations(session_a) == {MAIN: 1, SUBAGENT: 1, AUXILIARY: 1, TITLE: 1}
    assert _operations(session_b) == {MAIN: 1}
    summary_a, summary_b = session_a.tracker.summary(), session_b.tracker.summary()
    assert (summary_a.model_request_count, summary_a.input_total) == (4, 1_000 + 300 + 20 + 40)
    assert (summary_b.model_request_count, summary_b.input_total) == (1, 2_000)
    # Only the run's own main request belongs to its run; the child has its own.
    assert [record.input_total for record in run_a.run.records] == [1_000]
    assert [record.input_total for record in child.run.records] == [300]
    assert [record.input_total for record in run_b.run.records] == [2_000]
    assert {record.owner_session_id for record in run_a.run.records + child.run.records} == {
        "session-a"
    }


def test_completion_kind_defaults_to_auxiliary_inside_runs_and_to_the_scope_kind_elsewhere():
    owner, explicit = _owner("session-a"), _owner("session-b")
    with usage_scope(owner, MAIN, agent_run=True):
        assert observe_completion().operation_kind == AUXILIARY
        assert observe_completion(operation_kind="classifier").operation_kind == "classifier"
        pinned = observe_completion(owner=explicit)
    with usage_scope(owner, TITLE):
        assert observe_completion().operation_kind == TITLE

    pinned.set_request(model="koder-test/small", transport_kind="litellm_chat")
    pinned.begin_attempt()
    assert pinned.close().owner_session_id == "session-b"
    assert _operations(explicit) == {AUXILIARY: 1}
    assert _operations(owner) == {}


def test_commit_saves_the_owner_snapshot_and_survives_tracker_failures(tmp_path):
    path = tmp_path / "usage" / "session-a.json"
    owner = UsageOwner(tracker=UsageTracker(), session_id="session-a", snapshot_path=path)
    with usage_scope(owner, MAIN):
        _wrapper_request("koder-test/model", 100)
    loaded = UsageTracker()
    loaded.load(path)
    assert loaded.summary().model_request_count == 1

    class BrokenTracker:
        def record_request(self, record):
            raise RuntimeError("accounting failed")

    broken = UsageOwner(tracker=BrokenTracker(), session_id="session-a")
    with usage_scope(broken, MAIN):
        record = _wrapper_request("koder-test/model", 100)
    assert record.input_total == 100  # The model result is never lost.


def test_a_request_the_tracker_fails_to_account_still_counts_and_makes_the_cost_partial(
    tmp_path, monkeypatch
):
    path = tmp_path / "usage" / "session-a.json"
    tracker = UsageTracker()
    owner = UsageOwner(tracker=tracker, session_id="session-a", snapshot_path=path)
    with usage_scope(owner, MAIN):
        _wrapper_request("gpt-4.1", 1_000)
    assert tracker.summary().cost_completeness == "complete"

    record_request = tracker.record_request
    failures = []

    def fail_once(record, **kwargs):
        if not failures:
            failures.append(record)
            raise RuntimeError("accounting failed")
        return record_request(record, **kwargs)

    monkeypatch.setattr(tracker, "record_request", fail_once)
    with usage_scope(owner, MAIN):
        record = _wrapper_request("gpt-4.1", 2_000)

    assert record.input_total == 2_000  # The model result keeps its usage.
    summary = tracker.summary()
    assert (summary.model_request_count, summary.input_total) == (2, 1_000)
    assert summary.cost_completeness == "partial"
    unaccounted = tracker.recent_requests()[-1]
    assert (unaccounted["local_request_id"], unaccounted["status"]) == (
        record.local_request_id,
        "completed",
    )
    assert (unaccounted["usage_quality"], unaccounted["input_total"]) == ("invalid", None)
    assert summary.accounting_failures == 1
    assert "1 request could not be accounted" in cost_completeness_reasons(summary)
    saved = UsageTracker()
    saved.load(path)
    assert saved.summary().model_request_count == 2
    assert saved.summary().accounting_failures == 1


def test_a_failure_after_the_tracker_counted_the_request_does_not_count_it_twice(
    tmp_path, monkeypatch
):
    from koder_agent.core import usage_tracker as tracker_module

    path = tmp_path / "usage" / "session-a.json"
    tracker = UsageTracker()
    owner = UsageOwner(tracker=tracker, session_id="session-a", snapshot_path=path)
    to_dict = tracker_module.request_record_to_dict
    failures = []

    def fail_once(record):
        # Fails on the last accounting step, after the request joined the totals.
        if not failures:
            failures.append(record)
            raise RuntimeError("diagnostics failed")
        return to_dict(record)

    monkeypatch.setattr(tracker_module, "request_record_to_dict", fail_once)
    with usage_scope(owner, MAIN):
        _wrapper_request("gpt-4.1", 2_000)

    summary = tracker.summary()
    assert (summary.model_request_count, summary.accounting_failures) == (1, 1)
    assert summary.cost_completeness == "partial"
    assert cost_completeness_reasons(summary)[0] == "1 request could not be accounted"


def test_recording_waits_for_a_snapshot_in_progress_on_another_thread(tmp_path, monkeypatch):
    """A hook agent commits on a worker thread; a save never sees totals change mid-snapshot."""
    import threading

    from koder_agent.core import usage_tracker as tracker_module

    tracker = UsageTracker()
    owner = UsageOwner(tracker=tracker, session_id="session-a")
    with usage_scope(owner, MAIN):
        _wrapper_request("koder-test/model-a", 100)
    recorded = threading.Event()

    def record_another_model() -> None:
        # A new thread has an empty context, like a hook's worker thread.
        with usage_scope(owner, MAIN):
            _wrapper_request("koder-test/model-b", 100)
        recorded.set()

    to_dict = tracker_module.UsageAggregate.to_dict
    recorded_mid_snapshot = []

    def to_dict_while_another_thread_records(totals):
        if not recorded_mid_snapshot:
            threading.Thread(target=record_another_model).start()
            # The snapshot is iterating the per-model totals: give the other
            # thread every chance to add a model now.
            recorded_mid_snapshot.append(recorded.wait(timeout=0.3))
        return to_dict(totals)

    monkeypatch.setattr(
        tracker_module.UsageAggregate, "to_dict", to_dict_while_another_thread_records
    )

    tracker.save(tmp_path / "session-a.json")

    assert recorded_mid_snapshot == [False]  # The other thread waited for the save.
    assert recorded.wait(timeout=5)
    assert tracker.summary().model_request_count == 2
    assert set(tracker.get_per_model_usage()) == {"koder-test/model-a", "koder-test/model-b"}


def test_a_reload_never_lands_between_recording_and_saving_a_request(tmp_path, monkeypatch):
    """A slash command reloads the snapshot while a hook's worker thread commits."""
    import threading

    path = tmp_path / "usage" / "session-a.json"
    tracker = UsageTracker()
    owner = UsageOwner(tracker=tracker, session_id="session-a", snapshot_path=path)
    with usage_scope(owner, MAIN):
        _wrapper_request("koder-test/model", 100)  # One request saved.
    reloaded = threading.Event()

    def reload() -> None:
        tracker.load(path)
        reloaded.set()

    record_request = tracker.record_request
    reloaded_mid_commit = []

    def record_then_race_a_reload(record, **kwargs):
        accounted = record_request(record, **kwargs)
        if not reloaded_mid_commit:
            # Recorded but not saved yet: give a reload every chance to run now.
            threading.Thread(target=reload).start()
            reloaded_mid_commit.append(reloaded.wait(timeout=0.3))
        return accounted

    monkeypatch.setattr(tracker, "record_request", record_then_race_a_reload)

    with usage_scope(owner, MAIN):
        _wrapper_request("koder-test/model", 100)

    assert reloaded_mid_commit == [False]  # The reload waited for the save.
    assert reloaded.wait(timeout=5)
    assert tracker.summary().model_request_count == 2
    saved = UsageTracker()
    saved.load(path)
    assert saved.summary().model_request_count == 2


def _child_response(text: str):
    from openai.types.responses import Response, ResponseOutputMessage, ResponseOutputText
    from openai.types.responses.response_usage import (
        InputTokensDetails,
        OutputTokensDetails,
        ResponseUsage,
    )

    message = ResponseOutputMessage(
        id="msg-child",
        type="message",
        role="assistant",
        status="completed",
        content=[ResponseOutputText(type="output_text", text=text, annotations=[])],
    )
    return Response.model_construct(
        id="resp-child",
        created_at=1,
        model="gpt-4.1",
        object="response",
        output=[message],
        status="completed",
        usage=ResponseUsage(
            input_tokens=700,
            input_tokens_details=InputTokensDetails(cached_tokens=200, cache_write_tokens=0),
            output_tokens=20,
            output_tokens_details=OutputTokensDetails(reasoning_tokens=0),
            total_tokens=720,
        ),
    )


def _observed_child_model(monkeypatch, model):
    async def fetch(*_args, **_kwargs):
        return _child_response("child done")

    monkeypatch.setattr(model, "_fetch_response", fetch)
    return model


def test_task_delegate_children_record_into_the_parent_owner_as_subagents(monkeypatch, tmp_path):
    from koder_agent.agentic import agent as agent_module
    from koder_agent.tools.task import TaskModel, _task_delegate_impl

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("KODER_SIMPLE", "1")
    monkeypatch.delenv("KODER_SUBAGENT_MODEL", raising=False)
    monkeypatch.setattr(
        agent_module,
        "get_model_client_snapshot",
        lambda _override: {
            "model_name": "gpt-4.1",
            "api_key": "sk-synthetic",
            "base_url": None,
            "native_openai": True,
            "context_window": 128_000,
            "max_output_tokens": 4_096,
            "litellm_kwargs": {},
        },
    )

    async def create_observed_agent(*args, **kwargs):
        agent = await agent_module.create_dev_agent(*args, **kwargs)
        _observed_child_model(monkeypatch, agent.model)  # The real native wrapper.
        return agent

    monkeypatch.setattr("koder_agent.agentic.create_dev_agent", create_observed_agent)
    parent = _owner("parent-session")
    tasks = [
        TaskModel(description="Audit parser", prompt="Read parser.py."),
        TaskModel(description="Audit renderer", prompt="Read renderer.py."),
    ]

    async def run():
        with usage_scope(parent, MAIN, agent_run=True) as parent_run:
            return parent_run, await _task_delegate_impl(tasks)

    parent_run, output = asyncio.run(run())

    assert output.count("child done") == 2
    assert _operations(parent) == {SUBAGENT: 2}
    assert parent.tracker.summary().input_total == 1_400
    # Child requests never join the parent's run, so its flush cannot add them again.
    assert parent_run.run.records == []
    assert {item["owner_session_id"] for item in parent.tracker.recent_requests()} == {
        "parent-session"
    }


def test_managed_agent_runs_record_into_the_spawning_owner(monkeypatch, tmp_path):
    from agents import Agent
    from openai import AsyncOpenAI

    from koder_agent.agentic.agent import PreflightOpenAIResponsesModel
    from koder_agent.harness.agents.definitions import AgentDefinition
    from koder_agent.harness.agents.service import _execute_agent_run

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    model = _observed_child_model(
        monkeypatch,
        PreflightOpenAIResponsesModel(
            "gpt-4.1", AsyncOpenAI(api_key="sk-synthetic"), context_window=128_000
        ),
    )

    async def create_child_agent(*_args, **_kwargs):
        agent = Agent(name="general-purpose", model=model)
        agent._koder_mcp_servers = []
        return agent

    monkeypatch.setattr("koder_agent.harness.agents.service.create_dev_agent", create_child_agent)
    monkeypatch.setattr("koder_agent.harness.agents.service.get_all_tools", lambda: [])
    definition = AgentDefinition(
        agent_type="general-purpose",
        when_to_use="General work",
        system_prompt="You are a general-purpose agent.",
        source="built-in",
    )
    parent = _owner("parent-session")

    async def run():
        with usage_scope(parent, MAIN, agent_run=True) as parent_run:
            output = await _execute_agent_run(
                agent_definition=definition,
                prompt="Summarize the fixture.",
                session_id="subagent-usage-fixture",
                seed_items=None,
                cwd=str(tmp_path),
            )
        return parent_run, output

    parent_run, output = asyncio.run(run())

    assert output == "child done"
    assert _operations(parent) == {SUBAGENT: 1}
    assert parent_run.run.records == []

"""Model requests the session flow starts outside a turn record into the live session.

Design 5.5: an ``@agent-`` mention runs its agent for the session that started
it, in the foreground or the background, and prompt or agent hooks dispatched
around turns (SessionStart, FileChanged, UserPromptSubmit, the first turn's
InstructionsLoaded, StopFailure and SessionEnd) record as ``hook`` usage of
that session instead of nowhere.
Providers are synthetic.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from agents import Agent
from openai import AsyncOpenAI
from openai.types.responses import Response, ResponseOutputMessage, ResponseOutputText
from openai.types.responses.response_usage import (
    InputTokensDetails,
    OutputTokensDetails,
    ResponseUsage,
)

from koder_agent.agentic.agent import PreflightOpenAIResponsesModel

# Imported before any test swaps the Session class: a first import under the
# swap would bind the probe into the scheduler module for later tests.
from koder_agent.core import scheduler as scheduler_module
from koder_agent.core.usage_collector import (
    HOOK,
    SUBAGENT,
    UsageOwner,
    current_usage_scope,
    observe_request,
    usage_operation,
    usage_scope,
)
from koder_agent.core.usage_tracker import UsageTracker
from koder_agent.harness import session_flow
from koder_agent.harness.agents.service import AgentService
from koder_agent.harness.prompt_context import InitialContext
from koder_agent.tools.todo import TodoRuntimeIdentity, TodoStore

SESSION_ID = "usage-session"
# The real first-turn loader, which the ``flow`` fixture stubs out.
_load_initial_context = session_flow.load_initial_context


class _Session:
    def __init__(self, session_id: str):
        self.session_id = session_id

    async def get_items(self, limit=None):
        return []

    async def set_title(self, _title: str) -> None:
        return None

    async def get_display_name(self) -> str:
        return self.session_id


class _Scheduler:
    """A scheduler whose session owns a real tracker, bound like AgentScheduler.usage_scope."""

    instances: list[_Scheduler] = []
    failing_prompts: frozenset[str] = frozenset()

    def __init__(self, session_id: str, todo_store=None, **_kwargs):
        self.session = _Session(session_id)
        self.usage_tracker = UsageTracker()
        self.todo_store = todo_store or TodoStore(
            TodoRuntimeIdentity(session_id=session_id, agent_id="main", run_id="usage-scopes")
        )
        self.queued_input = None
        self._title_generation_task = None
        self._mcp_servers = []
        self.turns: list[str] = []
        type(self).instances.append(self)

    def usage_scope(self, operation_kind: str, *, agent_run: bool = False):
        owner = UsageOwner(tracker=self.usage_tracker, session_id=self.session.session_id)
        return usage_scope(owner, operation_kind, agent_run=agent_run)

    async def handle(self, prompt: str, **_kwargs) -> str:
        if prompt in self.failing_prompts:
            raise RuntimeError("synthetic turn failure")
        self.turns.append(prompt)
        return "done"

    async def cleanup(self) -> None:
        return None

    async def _ensure_agent_initialized(self) -> None:
        return None


class _ProbeSession:
    """The startup probe of a new session: nothing recorded yet."""

    def __init__(self, session_id: str, *_args, **_kwargs):
        self.session_id = session_id

    async def get_cwd(self):
        return None

    async def get_agent(self):
        return None

    def close(self) -> None:
        return None

    @staticmethod
    async def record_session_cwd(_session_id: str, _cwd: str) -> None:
        return None

    @staticmethod
    async def record_session_agent(_session_id: str, _agent_name: str) -> None:
        return None


class _CommandHandler:
    config_service = None

    def __init__(self, *, agent_service=None, **_kwargs):
        self.agent_service = agent_service

    def get_command_list(self):
        return []

    def is_slash_command(self, _prompt: str) -> bool:
        return False


class _Host:
    history_loaded = True
    closed = False
    exit_requested = False
    input_port = None

    class elicitation_handler:  # noqa: N801 - bound like the host's handler
        @staticmethod
        def _check_active() -> None:
            return None

    def __init__(self):
        self.state = SimpleNamespace(owner=SimpleNamespace(session_id=SESSION_ID))

    def add_output(self, _renderable) -> None:
        return None

    def set_exit_owner(self, _owner) -> None:
        return None

    async def begin_shutdown(self) -> None:
        return None

    async def run_operation(self, operation):
        return await operation

    @asynccontextmanager
    async def capture_stream(self, _queue):
        yield SimpleNamespace()


class _Prompt:
    """The composer, typing ``inputs`` in order; print runs never read it."""

    status_line = None
    at_completer = None
    inputs: list[str] = []

    def __init__(self, *_args, **_kwargs):
        self._typed = iter(self.inputs)
        self._terminal_host = _Host()

    async def start_terminal(self, _queue=None) -> _Host:
        return self._terminal_host

    async def get_input(self) -> str:
        try:
            return next(self._typed)
        except StopIteration:
            raise EOFError from None

    async def show_result(self, _text, *, kind: str) -> None:
        return None

    async def refresh_prompt_suggestion(self, *_args, **_kwargs) -> None:
        return None

    def mark_response_start(self) -> None:
        return None

    def mark_response_complete(self) -> None:
        return None

    def update_session(self, _session_id: str) -> None:
        return None


class _Stdin:
    def isatty(self) -> bool:
        return True


class _Poller:
    def start(self) -> None:
        return None

    def stop(self) -> None:
        return None

    def touch(self) -> None:
        return None


class _CronRunner:
    def __init__(self, _dispatch):
        pass

    def start(self) -> None:
        return None

    async def stop(self) -> None:
        return None


def _async_value(value):
    async def _inner(*_args, **_kwargs):
        return value

    return _inner


def _owner_of(scope):
    """``(operation kind, owning tracker, owning session)`` of a usage scope."""
    if scope is None:
        return None
    return scope.operation_kind, scope.owner.tracker, scope.owner.session_id


def _run(argv: list[str]) -> int:
    return asyncio.run(session_flow.run_harness_session_flow(first_arg=None, argv=argv))


@pytest.fixture
def flow(tmp_path, monkeypatch):
    """The CLI session flow around ``_Scheduler`` in a synthetic project and home."""
    home, project = tmp_path / "home", tmp_path / "project"
    home.mkdir()
    (project / ".koder" / "agents").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.chdir(project)
    config = SimpleNamespace(cli=SimpleNamespace(stream=False, session=None))
    manager = SimpleNamespace(get_effective_value=lambda _value, _default: None)
    monkeypatch.setattr(session_flow, "get_config", lambda: config)
    monkeypatch.setattr(session_flow, "get_config_manager", lambda: manager)
    monkeypatch.setattr(session_flow, "load_initial_context", _async_value(InitialContext("")))
    monkeypatch.setattr(session_flow, "HarnessInteractiveCommandHandler", _CommandHandler)
    monkeypatch.setattr(session_flow, "_read_piped_stdin", lambda: None)
    monkeypatch.setattr(session_flow, "_check_startup_update", _async_value(None))
    monkeypatch.setattr("koder_agent.utils.setup_openai_client", lambda: None)
    monkeypatch.setattr("koder_agent.utils.default_session_local_ms", lambda: SESSION_ID)
    monkeypatch.setattr("koder_agent.core.session.EnhancedSQLiteSession", _ProbeSession)
    monkeypatch.setattr(scheduler_module, "AgentScheduler", _Scheduler)
    monkeypatch.setattr("koder_agent.core.interactive.InteractivePrompt", _Prompt)
    monkeypatch.setattr("koder_agent.harness.pr_status.PrStatusPoller", _Poller)
    monkeypatch.setattr("koder_agent.harness.cron.runtime.CronPromptRunner", _CronRunner)
    monkeypatch.setattr(
        "koder_agent.harness.onboarding.check_onboarding_state",
        lambda *_args, **_kwargs: SimpleNamespace(completed=True),
    )
    monkeypatch.setattr(
        "koder_agent.harness.memory.auto_dream.AutoDreamManager.should_dream",
        lambda _self: False,
    )
    monkeypatch.setattr(_Scheduler, "instances", [])
    monkeypatch.setattr(_Scheduler, "failing_prompts", frozenset())
    monkeypatch.setattr(_Prompt, "inputs", [])
    return SimpleNamespace(home=home, project=project)


@pytest.fixture
def interactive(flow, monkeypatch):
    """A capable terminal, so the flow mounts the composer loop."""
    monkeypatch.setattr(session_flow.sys, "stdin", _Stdin())
    monkeypatch.setattr(session_flow.sys.stdout, "isatty", lambda: True)
    return flow


@pytest.fixture
def hook_scopes(monkeypatch):
    """Each hook dispatch of the flow with the usage scope it ran in."""
    seen = []

    def dispatch(*, event_name, **_kwargs):
        seen.append((event_name, current_usage_scope()))
        return SimpleNamespace(blocked=False, block_reason=None, watch_paths=[])

    async def dispatch_async(*, event_name, **_kwargs):
        return dispatch(event_name=event_name, **_kwargs)

    def poll(_cwd):
        seen.append(("FileChanged", current_usage_scope()))
        return 0

    async def poll_async(cwd):
        return poll(cwd)

    monkeypatch.setattr(session_flow, "dispatch_command_hooks", dispatch)
    monkeypatch.setattr(session_flow, "dispatch_command_hooks_async", dispatch_async)
    monkeypatch.setattr(session_flow, "poll_file_change_hooks", poll)
    monkeypatch.setattr(session_flow, "poll_file_change_hooks_async", poll_async)
    return seen


@pytest.fixture
def child_runs(monkeypatch):
    """Runs of mentioned agents: the scope each started in, and one model request each."""
    seen = []

    async def execute(**kwargs):
        seen.append((kwargs["prompt"], current_usage_scope()))
        # The child run's model request, observed as its model wrapper would.
        with usage_operation(SUBAGENT, agent_run=True):
            request = observe_request(model="openai/koder-fixture", transport_kind="litellm_chat")
            request.observe_chat_usage({"prompt_tokens": 120, "completion_tokens": 7})
            request.finish("completed")
        return "synthetic child result"

    monkeypatch.setattr("koder_agent.harness.agents.service._execute_agent_run", execute)
    monkeypatch.setattr(
        "koder_agent.harness.agents.service._redacted_model_config_snapshot", lambda _agent: {}
    )
    close = AgentService.aclose

    async def aclose(self):
        # Let a launched background run finish before shutdown cancels it.
        for record in self.list_records():
            await self.wait(record.id)
        await close(self)

    monkeypatch.setattr(AgentService, "aclose", aclose)
    return seen


def _write_reviewer(project, *, background: bool) -> None:
    (project / ".koder" / "agents" / "reviewer.md").write_text(
        "---\nname: reviewer\ndescription: Reviews code\n"
        f"background: {str(background).lower()}\n---\nYou review code.\n"
    )


@pytest.mark.parametrize("fails", [False, True], ids=["turn", "failed-turn"])
def test_hooks_around_a_print_turn_record_into_the_live_session(
    flow, hook_scopes, monkeypatch, fails
):
    if fails:
        monkeypatch.setattr(_Scheduler, "failing_prompts", frozenset({"hello"}))
        with pytest.raises(RuntimeError, match="synthetic turn failure"):
            _run(["--print", "hello"])
    else:
        assert _run(["--print", "hello"]) == 0

    (scheduler,) = _Scheduler.instances
    live = (HOOK, scheduler.usage_tracker, SESSION_ID)
    events = ["SessionStart", "FileChanged", "UserPromptSubmit"]
    events += ["StopFailure", "SessionEnd"] if fails else ["SessionEnd"]
    assert [(event, _owner_of(scope)) for event, scope in hook_scopes] == [
        (event, live) for event in events
    ]


@pytest.mark.parametrize("background", [False, True], ids=["foreground", "background"])
def test_a_mentioned_agent_records_into_the_session_that_started_it(flow, child_runs, background):
    _write_reviewer(flow.project, background=background)

    assert _run(["--print", "@agent-reviewer check the diff"]) == 0

    (scheduler,) = _Scheduler.instances
    [(prompt, scope)] = child_runs
    assert prompt == "check the diff" and scheduler.turns == []
    assert _owner_of(scope) == (SUBAGENT, scheduler.usage_tracker, SESSION_ID)
    # The child's model request is billed to the session instead of dropped.
    [record] = scheduler.usage_tracker.recent_requests()
    assert (record["operation_kind"], record["owner_session_id"]) == (SUBAGENT, SESSION_ID)
    assert (record["input_total"], record["output_total"]) == (120, 7)


def test_composer_turns_hooks_and_mentions_record_into_the_live_session(
    interactive, hook_scopes, child_runs, monkeypatch
):
    _write_reviewer(interactive.project, background=False)
    typed = ["hello", "@agent-reviewer check the diff", "boom", "exit"]
    monkeypatch.setattr(_Prompt, "inputs", typed)
    monkeypatch.setattr(_Scheduler, "failing_prompts", frozenset({"boom"}))

    assert _run([]) == 0

    (scheduler,) = _Scheduler.instances
    assert scheduler.turns == ["hello"]
    live = (HOOK, scheduler.usage_tracker, SESSION_ID)
    events = [
        "SessionStart",
        *("FileChanged", "UserPromptSubmit"),  # hello
        "FileChanged",  # the mention
        *("FileChanged", "UserPromptSubmit", "StopFailure"),  # boom
        "FileChanged",  # exit
        "SessionEnd",
    ]
    assert [(event, _owner_of(scope)) for event, scope in hook_scopes] == [
        (event, live) for event in events
    ]
    [(prompt, scope)] = child_runs
    assert prompt == "check the diff"
    assert _owner_of(scope) == (SUBAGENT, scheduler.usage_tracker, SESSION_ID)


def _hook_response():
    return Response.model_construct(
        id="resp_hook",
        created_at=1,
        model="koder-test/hook",
        object="response",
        output=[
            ResponseOutputMessage.model_construct(
                id="msg_hook",
                type="message",
                role="assistant",
                status="completed",
                content=[
                    ResponseOutputText.model_construct(
                        type="output_text", text='{"ok": true}', annotations=[]
                    )
                ],
            )
        ],
        status="completed",
        usage=ResponseUsage.model_construct(
            input_tokens=300,
            input_tokens_details=InputTokensDetails.model_construct(cached_tokens=200),
            output_tokens=12,
            output_tokens_details=OutputTokensDetails.model_construct(reasoning_tokens=0),
            total_tokens=312,
        ),
        error=None,
        incomplete_details=None,
    )


@pytest.mark.parametrize("event", ["UserPromptSubmit", "InstructionsLoaded"])
def test_a_prompt_hook_before_the_turn_is_billed_to_the_session(flow, monkeypatch, event):
    fetches = []

    async def create_agent(tools, *, name, model_override=None, **_kwargs):
        model = PreflightOpenAIResponsesModel(
            "koder-test/hook",
            AsyncOpenAI(api_key="sk-synthetic", base_url="https://gateway.invalid/v1"),
            context_window=128_000,
        )

        async def fetch(*_args, **_kwargs):
            fetches.append(name)
            return _hook_response()

        model._fetch_response = fetch
        return Agent(name=name, instructions="Answer with JSON.", model=model, tools=tools)

    monkeypatch.setattr("koder_agent.agentic.agent.create_dev_agent", create_agent)
    # The first turn reads the project guide for real, firing InstructionsLoaded once.
    monkeypatch.setattr(session_flow, "load_initial_context", _load_initial_context)
    (flow.project / "AGENTS.md").write_text("Project guide.\n")
    settings = flow.home / ".koder" / "settings.json"
    settings.parent.mkdir(parents=True)
    hook = {"type": "prompt", "prompt": "Is the request safe?"}
    settings.write_text(json.dumps({"hooks": {event: [{"hooks": [hook]}]}}))

    assert _run(["--print", "hello"]) == 0

    (scheduler,) = _Scheduler.instances
    assert fetches == ["HookPrompt"] and scheduler.turns == ["hello"]
    [record] = scheduler.usage_tracker.recent_requests()
    assert (record["operation_kind"], record["owner_session_id"]) == (HOOK, SESSION_ID)
    assert (record["input_total"], record["cache_read"], record["output_total"]) == (300, 200, 12)

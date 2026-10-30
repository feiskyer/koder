"""X05: a fork shares its parent's request prefix (prompt cache design 7.3.1).

The real AgentScheduler runs against the loopback capture server. A fork of the
built-in general-purpose profile in the parent's directory sends, as its first
request, the parent's latest request (tools, instructions, wire settings and
input, compared after stripping cache markers) followed by one fork directive,
and later requests continue its own prefix. The fork binds its own tools, so
the parent's steering messages never reach it; its spawning tools stay in the
schema and are denied when called. Other definitions, overrides, missing MCP
tools and parents without a request snapshot keep the existing construction.
"""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
import subprocess
import threading
from contextlib import contextmanager
from dataclasses import replace

import pytest

from koder_agent.harness.agents.definitions import BUILTIN_AGENT_DEFINITIONS, AgentDefinition
from koder_agent.harness.memory.micro_compact import micro_compact_messages
from koder_agent.tools.fork_agent import (
    FORK_DENIED_TOOLS,
    FORK_DIRECTIVE,
    FORK_PROFILE_DIFFERS,
    FORK_SPAWN_DENIAL,
    FORK_TOOLS_UNAVAILABLE,
    SPAWNING_TOOLS,
    plan_fork_prefix,
)
from tests.fixtures.prefix_capture import (
    LARGE_FILE,
    ROUTES,
    CaptureServer,
    Reply,
    SchedulerDriver,
    ToolCall,
    assert_prefix_chain,
    first_divergence,
    lanes,
    last_turn,
    prepare_environment,
    request_view,
    tool_results,
)

ROUTE_PARAMS = [pytest.param(route, id=name) for name, route in ROUTES.items()]

# LiteLLM's stream chunk check reads Pydantic's deprecated instance attributes
# (litellm_core_utils/model_response_utils.py; third-party, can't fix).
pytestmark = pytest.mark.filterwarnings(
    "ignore:Accessing the 'model_(computed_)?fields' attribute on the instance"
    ":DeprecationWarning:litellm"
)

FORK_LOGGER = "koder_agent.tools.fork_agent"
CHILD_TASK = "Forked check: confirm the beta notes are unchanged."
# Stream framing is transport, not prompt: a fork runs unstreamed under a
# streaming parent.
TRANSPORT_SETTINGS = ("stream", "stream_options")
GENERAL_PURPOSE = next(d for d in BUILTIN_AGENT_DEFINITIONS if d.agent_type == "general-purpose")


def _spawn(**overrides) -> ToolCall:
    """An agent_tool call with every field, as a strict-schema model sends it."""
    arguments = {
        "description": "Forked check",
        "prompt": CHILD_TASK,
        "subagent_type": None,
        "model": None,
        "run_in_background": None,
        "name": None,
        "team_name": None,
        "mode": None,
        "isolation": None,
        "context": "fork",
        "resume": None,
    }
    return ToolCall("agent_tool", {**arguments, **overrides})


def _read(path: str) -> ToolCall:
    return ToolCall("read_file", {"path": path, "offset": None, "limit": None})


def _user_texts(request) -> list[str]:
    entries = request.body.get("input" if request.wire == "responses" else "messages")
    texts = []
    for entry in entries if isinstance(entries, list) else ():
        if not isinstance(entry, dict) or entry.get("role") != "user":
            continue
        content = entry.get("content")
        if isinstance(content, str):
            texts.append(content)
        elif isinstance(content, list):
            texts += [part["text"] for part in content if isinstance(part.get("text"), str)]
    return texts


def _side(request) -> str:
    """``child`` for the fork's requests (its task is a user message), ``main`` or ``auxiliary``."""
    if not request.has_tools:
        return "auxiliary"
    return "child" if any(CHILD_TASK in text for text in _user_texts(request)) else "main"


class ForkScript:
    """Replies planned per side: a batch of tool calls, or ``None`` for a final answer.

    Requests without tools are auxiliary calls. ``on_child`` runs when a fork
    request arrives, on the server's thread.
    """

    def __init__(self, parent=(), child=(), on_child=None):
        self._lock = threading.Lock()
        self.plans = {"main": list(parent), "child": list(child)}
        self.on_child = on_child
        self._finals = 0

    def __call__(self, request) -> Reply:
        side = _side(request)
        if side == "auxiliary":
            return Reply(text="Synthetic auxiliary answer")
        if side == "child" and self.on_child is not None:
            self.on_child()
        with self._lock:
            plan = self.plans[side]
            calls = plan.pop(0) if plan else None
            if calls:
                return Reply(tool_calls=tuple(calls))
            self._finals += 1
            return Reply(text=f"{side.title()} final {self._finals}.")


@contextmanager
def _capture(script):
    try:
        server = CaptureServer(script)
    except OSError as exc:
        pytest.skip(f"cannot bind a loopback port: {exc}")
    with server:
        yield server


def _groups(server) -> dict[str, list]:
    assert server.errors == []
    return lanes(server.requests, key=_side)


def _view(request):
    return request_view(request.wire, request.body)


def _tool_names(view) -> set[str]:
    return {tool.get("name") or tool["function"]["name"] for tool in view.tools}


def _output_text(output) -> str:
    if isinstance(output, list):
        return "".join(part.get("text", "") for part in output if isinstance(part, dict))
    return str(output)


def _marked_texts(body) -> list[str]:
    """Texts of the Anthropic message blocks that carry a cache marker."""
    return [
        block.get("text", "")
        for message in body.get("messages") or ()
        if isinstance(message.get("content"), list)
        for block in message["content"]
        if isinstance(block, dict) and "cache_control" in block
    ]


def _assert_directive(request) -> None:
    kind, text = last_turn(request.wire, request.body)
    assert kind == "user" and FORK_DIRECTIVE.format(task=CHILD_TASK) in text


def _assert_existing_construction(parent, child) -> None:
    """The fork kept its definition's prompt and a schema without the spawning tools."""
    assert child.system != parent.system
    names = _tool_names(child)
    assert not names & SPAWNING_TOOLS
    assert names <= _tool_names(parent) - SPAWNING_TOOLS


async def _drive(driver: SchedulerDriver, *prompts: str) -> None:
    try:
        for prompt in prompts:
            await driver.turn(prompt)
    finally:
        await driver.close()
    driver.skip_if_date_changed()


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [True, False], ids=["stream", "no-stream"])
@pytest.mark.parametrize("route", ROUTE_PARAMS)
async def test_fork_first_request_shares_the_parent_prefix_and_continues_its_own(
    tmp_path, monkeypatch, route, streaming
):
    script = ForkScript(
        parent=[[_read("alpha.txt")], None, [_spawn()], None],
        child=[[_read("beta.txt")], None],
    )
    with _capture(script) as server:
        workspace = prepare_environment(monkeypatch, tmp_path, route, server)
        driver = SchedulerDriver(server, workspace, f"fork-share-{route.name}", streaming=streaming)
        await _drive(driver, "Read the alpha notes.", "Fork a check.")

    grouped = _groups(server)
    main, child = grouped["main"], grouped["child"]
    assert [len(request.call_ids) for request in main] == [1, 0, 1, 0]
    assert [len(request.call_ids) for request in child] == [1, 0]
    spawner, first, second = main[2], child[0], child[1]
    assert spawner.seq < first.seq < second.seq < main[3].seq
    parent_view, first_view = _view(spawner), _view(first)
    # The same tools (the spawning ones included), instructions, settings and
    # input, then the fork directive; the child's next request continues it.
    assert_prefix_chain(
        [parent_view, first_view, _view(second)],
        labels=["parent request", "fork's first request", "fork's second request"],
        ignore_settings=TRANSPORT_SETTINGS,
    )
    assert SPAWNING_TOOLS <= _tool_names(first_view)
    appended = len(first_view.input) - len(parent_view.input)
    # Anthropic merges the directive into the parent's trailing user message.
    assert appended == (0 if route.wire == "anthropic" else 1)
    _assert_directive(first)
    if route.wire != "anthropic":
        # The inherited session key, written for the fork, not one of its own.
        assert first.body["prompt_cache_key"] == spawner.body["prompt_cache_key"]
    else:
        # Normal breakpoints: a read where the parent's request wrote its tail,
        # and a write at the fork's own tail, the directive.
        marked = _marked_texts(first.body)
        assert "Fork a check." in marked
        assert any(text.startswith("You are a fork") for text in marked)


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ROUTE_PARAMS)
async def test_legacy_truncated_and_large_current_outputs_reach_the_fork_as_sent(
    tmp_path, monkeypatch, route
):
    from koder_agent.core.session import EnhancedSQLiteSession

    # A tool output stored truncated by an earlier Koder: 30k characters kept
    # as 20,095 with the marker. The fork's seed must not cut it again.
    legacy_call = {"type": "function_call", "call_id": "legacy_read", "name": "read_file"}
    legacy_call["arguments"] = json.dumps({"path": LARGE_FILE, "offset": None, "limit": None})
    legacy_output = {
        "type": "function_call_output",
        "call_id": "legacy_read",
        "output": "L" * 30_000,
    }
    [legacy_output] = micro_compact_messages([legacy_output])
    legacy = legacy_output["output"]
    assert len(legacy) == 20_095
    history = [
        {"role": "user", "content": "Read the large file."},
        legacy_call,
        legacy_output,
        {"role": "assistant", "content": "Read it."},
    ]
    script = ForkScript(parent=[[_read(LARGE_FILE)], [_spawn()], None], child=[None])
    with _capture(script) as server:
        workspace = prepare_environment(monkeypatch, tmp_path, route, server)
        session_id = f"fork-large-{route.name}"
        session = EnhancedSQLiteSession(session_id)
        try:
            await session.add_items(history)
        finally:
            session.close()
        driver = SchedulerDriver(server, workspace, session_id)
        await _drive(driver, "Read the large file again, then fork a check.")

    grouped = _groups(server)
    main, (first,) = grouped["main"], grouped["child"]
    assert [len(request.call_ids) for request in main] == [1, 1, 0]
    assert_prefix_chain(
        [_view(main[1]), _view(first)],
        labels=["parent request", "fork's first request"],
        ignore_settings=TRANSPORT_SETTINGS,
    )
    outputs = [_output_text(output) for _, output in tool_results(first.wire, first.body)]
    assert legacy in outputs
    # This turn's read, above the 20k storage limit, as the parent sent it.
    [current] = [output for output in outputs if output != legacy]
    assert 20_000 < len(current) < 30_000 and "truncated" not in current


TARGET_MODELS = {
    "responses": "openai/gpt-4.1-mini",
    "chat": "openai/koder-prefix-fixture-mini",
    "anthropic": "anthropic/claude-haiku-4-5",
}


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ROUTE_PARAMS)
async def test_background_fork_keeps_the_snapshot_across_the_parents_model_switch(
    tmp_path, monkeypatch, route
):
    from koder_agent.harness.agents import service as service_module

    # The fork builds its agent only after the parent switched models.
    gate = asyncio.Event()
    build = service_module.create_dev_agent

    async def gated_build(tools, **kwargs):
        if kwargs.get("name") == "general-purpose":
            await gate.wait()
        return await build(tools, **kwargs)

    monkeypatch.setattr(service_module, "create_dev_agent", gated_build)
    script = ForkScript(parent=[[_spawn(run_in_background=True)], None, None], child=[None])
    with _capture(script) as server:
        workspace = prepare_environment(monkeypatch, tmp_path, route, server)
        driver = SchedulerDriver(server, workspace, f"fork-model-{route.name}")
        try:
            await driver.turn("Fork a check in the background.")
            reply = await driver.command(f"/model {TARGET_MODELS[route.name]}")
            assert "agent_reloaded: True" in reply
            gate.set()
            service = driver._state.scheduler.get_agent_service()
            [record] = service.list_records()
            assert (await service.wait(record.id)).state == "completed"
            await driver.turn("Anything else?")
        finally:
            gate.set()
            await driver.close()
        driver.skip_if_date_changed()

    grouped = _groups(server)
    main, (first,) = grouped["main"], grouped["child"]
    assert len(main) == 3 and main[1].seq < first.seq < main[2].seq
    # The parent moved to the new model; the fork kept the snapshot's.
    assert main[2].body["model"] != main[0].body["model"]
    assert_prefix_chain(
        [_view(main[0]), _view(first)],
        labels=["parent request", "fork's first request"],
        ignore_settings=TRANSPORT_SETTINGS,
    )
    assert first.body["model"] == main[0].body["model"]


STEER = "Steering note for the parent only."


@pytest.mark.asyncio
async def test_fork_never_receives_the_parents_steering_messages(tmp_path, monkeypatch):
    route = ROUTES["responses"]
    driver = None
    steered = threading.Event()

    def steer():
        # The user types while the fork runs; the parent's tools deliver it.
        if not steered.is_set():
            steered.set()
            driver._state.scheduler.queued_input.enqueue(STEER)

    script = ForkScript(
        parent=[[_spawn()], None], child=[[_read("beta.txt")], None], on_child=steer
    )
    with _capture(script) as server:
        workspace = prepare_environment(monkeypatch, tmp_path, route, server)
        driver = SchedulerDriver(server, workspace, "fork-steer")
        await _drive(driver, "Fork a check.")

    grouped = _groups(server)
    main, child = grouped["main"], grouped["child"]
    assert [len(request.call_ids) for request in child] == [1, 0]
    # A sharing fork: the parent's tool schemas, served by the fork's own tools.
    assert_prefix_chain(
        [_view(main[0]), _view(child[0])],
        labels=["parent request", "fork's first request"],
        ignore_settings=TRANSPORT_SETTINGS,
    )
    assert all(STEER not in json.dumps(request.body) for request in child)
    # The parent's own agent_tool result carries it into the parent's next request.
    results = dict(tool_results(main[1].wire, main[1].body))
    assert STEER in _output_text(results[main[0].call_ids[0]])


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ROUTE_PARAMS)
async def test_spawning_tools_are_denied_inside_the_fork(tmp_path, monkeypatch, route):
    delegate = ToolCall(
        "task_delegate", {"tasks": [{"description": "Nested", "prompt": "Nested work"}]}
    )
    script = ForkScript(
        parent=[[_spawn()], None],
        child=[[_spawn(prompt="Nested fork"), delegate], None],
    )
    with _capture(script) as server:
        workspace = prepare_environment(monkeypatch, tmp_path, route, server)
        driver = SchedulerDriver(server, workspace, f"fork-deny-{route.name}")
        await _drive(driver, "Fork a check.")

    grouped = _groups(server)
    # No grandchild ever reached the provider: the parent's two and the fork's two.
    main, child = grouped["main"], grouped["child"]
    assert len(main) == 2 and [len(request.call_ids) for request in child] == [2, 0]
    assert not any("Nested work" in text for request in main for text in _user_texts(request))
    assert SPAWNING_TOOLS <= _tool_names(_view(child[0]))
    results = [_output_text(output) for _, output in tool_results(child[1].wire, child[1].body)]
    denials = [f"Permission denied for {name}: {FORK_SPAWN_DENIAL}" for name in SPAWNING_TOOLS]
    assert sorted(result for result in results if result in denials) == sorted(denials)


def _write_project_agent(workspace, name: str, body: str) -> None:
    agents = workspace / ".koder" / "agents"
    agents.mkdir(parents=True, exist_ok=True)
    (agents / f"{name}.md").write_text(
        f"---\nname: {name}\ndescription: Synthetic {name} agent\n---\n{body}\n", encoding="utf-8"
    )


def _init_repository(workspace) -> None:
    if shutil.which("git") is None:
        pytest.skip("git is not available")
    for arguments in (
        ["init", "-b", "main"],
        ["config", "user.name", "Test User"],
        ["config", "user.email", "test@example.com"],
        ["add", "-A"],
        ["commit", "-m", "initial"],
    ):
        subprocess.run(["git", *arguments], cwd=workspace, check=True, capture_output=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("setup", "overrides"),
    [
        pytest.param(None, {"subagent_type": "verification"}, id="verification"),
        pytest.param(None, {"subagent_type": "Explore"}, id="explore"),
        pytest.param("custom", {"subagent_type": "custom-worker"}, id="custom"),
        pytest.param("overridden", {}, id="overridden-general-purpose"),
        pytest.param(None, {"model": "openai/gpt-4.1-mini"}, id="model-override"),
        pytest.param("repository", {"isolation": "worktree"}, id="worktree"),
        # An unknown endpoint does not cache history: sharing would only cost.
        pytest.param("undeclared", {}, id="history-not-cached"),
    ],
)
async def test_other_profiles_keep_their_construction_and_schema(
    tmp_path, monkeypatch, caplog, setup, overrides
):
    route = ROUTES["responses"]
    script = ForkScript(parent=[[_spawn(**overrides)], None], child=[None])
    with _capture(script) as server:
        workspace = prepare_environment(
            monkeypatch, tmp_path, route, server, declare_endpoint=setup != "undeclared"
        )
        if setup == "custom":
            _write_project_agent(workspace, "custom-worker", "You are a synthetic worker.")
        elif setup == "overridden":
            _write_project_agent(workspace, "general-purpose", "You are a project override.")
        elif setup == "repository":
            _init_repository(workspace)
        driver = SchedulerDriver(server, workspace, "fork-profile")
        with caplog.at_level(logging.DEBUG, logger=FORK_LOGGER):
            await _drive(driver, "Fork a check.")

    grouped = _groups(server)
    main, (first,) = grouped["main"], grouped["child"]
    _assert_existing_construction(_view(main[0]), _view(first))
    assert FORK_PROFILE_DIFFERS in caplog.text


class _FixtureMCPServer:
    """An MCP server double (``tests/agentic/test_mcp_tool_naming.py``); ``fail`` refuses its list."""

    def __init__(self, *, fail: bool):
        self.name = "fixture"
        self.fail = fail
        self.use_structured_content = False
        self.tool_input_guardrails = None
        self.tool_output_guardrails = None

    async def list_tools(self, *args, **kwargs):
        from mcp.types import Tool as MCPTool

        if self.fail:
            raise ConnectionError("synthetic MCP server is down")
        return [MCPTool(name="echo", description="Echo", inputSchema={"type": "object"})]

    def _get_failure_error_function(self, failure_error_function):
        return failure_error_function

    def _get_needs_approval_for_tool(self, tool, agent):
        return False

    async def cleanup(self):
        return None


@pytest.mark.asyncio
async def test_fork_without_its_parents_mcp_tools_keeps_the_existing_construction(
    tmp_path, monkeypatch, caplog
):
    import koder_agent.agentic.agent as agent_module

    loads = []

    async def load_mcp_servers(extra_configs=None):
        # The parent connects; the fork's own connection fails.
        loads.append(extra_configs)
        return [_FixtureMCPServer(fail=len(loads) > 1)]

    monkeypatch.setattr(agent_module, "load_mcp_servers", load_mcp_servers)
    route = ROUTES["responses"]
    script = ForkScript(parent=[[_spawn()], None], child=[None])
    with _capture(script) as server:
        workspace = prepare_environment(monkeypatch, tmp_path, route, server)
        driver = SchedulerDriver(server, workspace, "fork-mcp")
        with caplog.at_level(logging.DEBUG, logger=FORK_LOGGER):
            await _drive(driver, "Fork a check.")

    grouped = _groups(server)
    main, (first,) = grouped["main"], grouped["child"]
    parent_view, first_view = _view(main[0]), _view(first)
    assert "mcp__fixture__echo" in _tool_names(parent_view)
    assert "mcp__fixture__echo" not in _tool_names(first_view)
    _assert_existing_construction(parent_view, first_view)
    assert FORK_TOOLS_UNAVAILABLE in caplog.text


def _fork_skill():
    from koder_agent.tools.skill import Skill

    return Skill(
        name="fork-check",
        description="Check in a fork",
        content=CHILD_TASK,
        execution_context="fork",
    )


async def _run_fork_skill(driver: SchedulerDriver) -> str:
    from koder_agent.harness.commands.interactive import HarnessInteractiveCommandHandler

    scheduler = driver._state.scheduler
    handler = HarnessInteractiveCommandHandler(
        emit_console=False, agent_service=scheduler.get_agent_service()
    )
    return await handler._execute_dynamic_skill(_fork_skill(), scheduler, [])


@pytest.mark.asyncio
async def test_fork_skill_before_the_agent_sent_a_request_keeps_the_existing_construction(
    tmp_path, monkeypatch, caplog
):
    route = ROUTES["responses"]
    script = ForkScript(parent=[None], child=[None])
    with _capture(script) as server:
        workspace = prepare_environment(monkeypatch, tmp_path, route, server)
        driver = SchedulerDriver(server, workspace, "fork-skill-cold")
        try:
            driver._open()
            with caplog.at_level(logging.DEBUG, logger=FORK_LOGGER):
                assert (await _run_fork_skill(driver)).startswith("Child final")
            await driver.turn("Anything else?")
        finally:
            await driver.close()
        driver.skip_if_date_changed()

    grouped = _groups(server)
    (first,), (parent,) = grouped["child"], grouped["main"]
    assert first.seq < parent.seq
    _assert_existing_construction(_view(parent), _view(first))
    assert FORK_PROFILE_DIFFERS in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ROUTE_PARAMS)
async def test_fork_skill_between_turns_shares_the_last_request_and_sees_its_reply(
    tmp_path, monkeypatch, route
):
    script = ForkScript(parent=[[_read("alpha.txt")], None], child=[None])
    with _capture(script) as server:
        workspace = prepare_environment(monkeypatch, tmp_path, route, server)
        driver = SchedulerDriver(server, workspace, f"fork-skill-{route.name}")
        try:
            await driver.turn("Read the alpha notes.")
            assert (await _run_fork_skill(driver)).startswith("Child final")
        finally:
            await driver.close()
        driver.skip_if_date_changed()

    grouped = _groups(server)
    main, (first,) = grouped["main"], grouped["child"]
    last, first_view = _view(main[1]), _view(first)
    assert_prefix_chain(
        [last, first_view],
        labels=["parent's last request", "fork's first request"],
        ignore_settings=TRANSPORT_SETTINGS,
    )
    # After that request's input: its reply, which the parent stored, then the directive.
    reply = first_view.input[len(last.input) : -1]
    assert reply and "Main final 1." in json.dumps(reply)
    _assert_directive(first)


@pytest.mark.asyncio
async def test_resumed_fork_keeps_the_existing_construction(tmp_path, monkeypatch):
    route = ROUTES["responses"]
    script = ForkScript(parent=[[_spawn(run_in_background=True)], None], child=[None, None])
    with _capture(script) as server:
        workspace = prepare_environment(monkeypatch, tmp_path, route, server)
        driver = SchedulerDriver(server, workspace, "fork-resume")
        try:
            await driver.turn("Fork a check in the background.")
            service = driver._state.scheduler.get_agent_service()
            [record] = service.list_records()
            assert (await service.wait(record.id)).state == "completed"
            resume = _spawn(context=None, prompt="Check it once more.", resume=record.id)
            script.plans["main"] += [[resume], None]
            await driver.turn("Resume the fork.")
            assert (await service.wait(record.id)).state == "completed"
        finally:
            await driver.close()
        driver.skip_if_date_changed()

    grouped = _groups(server)
    main, (first, resumed) = grouped["main"], grouped["child"]
    first_view, resumed_view = _view(first), _view(resumed)
    assert_prefix_chain(
        [_view(main[0]), first_view],
        labels=["parent request", "fork's first request"],
        ignore_settings=TRANSPORT_SETTINGS,
    )
    # Its shared prefix was never persisted: the resumed run rebuilds the
    # general-purpose agent (a declared prefix change) over the fork's history.
    _assert_existing_construction(_view(main[0]), resumed_view)
    rest = first_divergence(
        replace(first_view, tools=resumed_view.tools, system=resumed_view.system),
        resumed_view,
        ignore_settings=(*TRANSPORT_SETTINGS, "prompt_cache_key"),
    )
    assert rest is None, rest.describe()


@pytest.mark.parametrize(
    ("definition", "overridden", "subagent_model"),
    [
        pytest.param(
            next(d for d in BUILTIN_AGENT_DEFINITIONS if d.agent_type == "verification"),
            False,
            None,
            id="verification",
        ),
        pytest.param(
            next(d for d in BUILTIN_AGENT_DEFINITIONS if d.agent_type == "Explore"),
            False,
            None,
            id="explore",
        ),
        pytest.param(replace(GENERAL_PURPOSE, source="userSettings"), False, None, id="overridden"),
        pytest.param(replace(GENERAL_PURPOSE, model="haiku"), False, None, id="model"),
        pytest.param(replace(GENERAL_PURPOSE, isolation="worktree"), False, None, id="worktree"),
        pytest.param(GENERAL_PURPOSE, True, None, id="call-override"),
        pytest.param(GENERAL_PURPOSE, False, "haiku", id="subagent-model"),
        pytest.param(
            AgentDefinition("worker", "w", "p", source="projectSettings", tools=["*"]),
            False,
            None,
            id="custom",
        ),
    ],
)
def test_forks_out_of_scope_record_that_their_profile_differs(
    monkeypatch, caplog, definition, overridden, subagent_model
):
    if subagent_model is None:
        monkeypatch.delenv("KODER_SUBAGENT_MODEL", raising=False)
    else:
        monkeypatch.setenv("KODER_SUBAGENT_MODEL", subagent_model)
    with caplog.at_level(logging.DEBUG, logger=FORK_LOGGER):
        prefix = plan_fork_prefix(
            definition,
            parent_session=None,
            parent_agent=None,
            parent_items=[],
            overridden=overridden,
        )
    assert prefix is None
    assert FORK_PROFILE_DIFFERS in caplog.text


@pytest.mark.asyncio
async def test_spawning_tools_are_denied_only_inside_a_forks_permission_scope():
    from koder_agent.tools.permission_context import (
        enforce_tool_permission,
        reset_tool_permission_context,
        subagent_permission_scope,
    )

    async def deny(*_args):
        return "deny"

    assert await enforce_tool_permission("agent_tool", "{}") is None
    token = subagent_permission_scope(None, deny_approver=deny, denied_tools=FORK_DENIED_TOOLS)
    try:
        for name in SPAWNING_TOOLS:
            denial = await enforce_tool_permission(name, "{}")
            assert denial == f"Permission denied for {name}: {FORK_SPAWN_DENIAL}"
        # Every other tool keeps its usual path: no service, so no decision.
        assert await enforce_tool_permission("read_file", '{"path": "x"}') is None
    finally:
        reset_tool_permission_context(token)
    assert await enforce_tool_permission("task_delegate", "{}") is None


class _DecidingService:
    """A permission service whose name-level decision is fixed: deny or ask."""

    def __init__(self, decision: str):
        self.decision = decision

    def evaluate_tool_call(self, tool_name, arguments):
        from koder_agent.harness.permissions import PermissionMode
        from koder_agent.harness.permissions.results import PermissionEvaluationResult

        build = (
            PermissionEvaluationResult.deny
            if self.decision == "deny"
            else PermissionEvaluationResult.approval_required
        )
        return build(
            tool_name=tool_name, reason=f"{self.decision} rule", mode=PermissionMode.DEFAULT
        )


def _plan_mode_service(tmp_path):
    from koder_agent.harness.permissions import PermissionMode
    from koder_agent.harness.permissions.service import PermissionService

    return PermissionService(mode=PermissionMode.PLAN, workspace_root=tmp_path)


@pytest.mark.asyncio
@pytest.mark.parametrize("decision", ["plan", "deny", "ask"])
async def test_a_denied_spawn_is_answered_to_the_fork_not_raised_or_asked(
    tmp_path, monkeypatch, decision
):
    """A name-level deny or ask for a spawning tool neither ends the fork nor asks the user."""
    from types import SimpleNamespace

    from koder_agent.harness.agents.hooks import SubagentLifecycleHooks
    from koder_agent.tools.permission_context import (
        enforce_tool_permission,
        reset_tool_permission_context,
        subagent_permission_scope,
    )

    asked: list[str] = []

    async def approve_by_name(tool_name, _result):
        asked.append(tool_name)
        return True

    async def deny(*_args):
        return "deny"

    monkeypatch.setattr(SubagentLifecycleHooks, "_approve_by_name", staticmethod(approve_by_name))
    service = _plan_mode_service(tmp_path) if decision == "plan" else _DecidingService(decision)
    hooks = SubagentLifecycleHooks(
        agent_definition=GENERAL_PURPOSE, cwd=tmp_path, permission_service=service
    )
    token = subagent_permission_scope(service, deny_approver=deny, denied_tools=FORK_DENIED_TOOLS)
    try:
        for name in sorted(SPAWNING_TOOLS):
            await hooks.on_tool_start(None, SimpleNamespace(), SimpleNamespace(name=name))
            denial = await enforce_tool_permission(name, "{}")
            assert denial == f"Permission denied for {name}: {FORK_SPAWN_DENIAL}"
        assert asked == []
        # Tools outside the fork's denied set keep the name-level decision.
        other = SimpleNamespace(name="todo_write")
        if decision == "ask":
            await hooks.on_tool_start(None, SimpleNamespace(), other)
            assert asked == ["todo_write"]
        else:
            with pytest.raises(PermissionError):
                await hooks.on_tool_start(None, SimpleNamespace(), other)
    finally:
        reset_tool_permission_context(token)

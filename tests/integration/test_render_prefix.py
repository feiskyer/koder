"""Prompt-cache rendering on the wire, driven by the real scheduler (design 4.2-4.5, 7.1, 8).

The loopback provider records each body after SDK and LiteLLM conversion. Each
route declares ``endpoint_protocol`` for the loopback base URL, which makes it
cache-effective like the official APIs: C01 breakpoints and session keys on
the native Responses and OpenAI-compatible bodies, C03 Anthropic markers
anchored across a parallel batch, C05 caller-managed fields left alone, X10
an undeclared endpoint left untouched and a refused declaration named without
a resend, and X01 prefix diagnostics that count no unexpected divergence in a
normal session while flagging a rewrite nobody declared. Every scheduler entry
(streamed, unstreamed and stream-json turns) binds the session's context.
Markers never reach the stored history.
"""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from koder_agent.agentic.prefix_diagnostics import DECLARED_EVENT, INPUT_CHANGED, UNEXPECTED
from koder_agent.agentic.prompt_cache import PromptCacheConfigError, session_prompt_cache_key
from koder_agent.agentic.request_context import owner_prefix_counts, prompt_cache_state
from tests.fixtures.prefix_capture import (
    LARGE_FILE,
    ROUTES,
    CaptureServer,
    SchedulerDriver,
    lanes,
    prepare_environment,
)

ROUTE_PARAMS = [pytest.param(route, id=name) for name, route in ROUTES.items()]
MARKERS = ("cache_control", "prompt_cache_breakpoint")
BREAKPOINT = {"mode": "explicit"}

# LiteLLM's stream chunk check reads Pydantic's deprecated instance attributes
# (litellm_core_utils/model_response_utils.py; third-party, can't fix).
pytestmark = pytest.mark.filterwarnings(
    "ignore:Accessing the 'model_(computed_)?fields' attribute on the instance"
    ":DeprecationWarning:litellm"
)


@pytest.fixture
def capture_server():
    try:
        server = CaptureServer()
    except OSError as exc:
        pytest.skip(f"cannot bind a loopback port: {exc}")
    with server:
        yield server


def _main_lane(server: CaptureServer) -> list:
    assert server.errors == []
    return lanes(server.requests).get("main", [])


def _scheduler(driver: SchedulerDriver):
    return driver._state.scheduler


def _marker_count(value) -> int:
    if isinstance(value, dict):
        return sum(key in MARKERS for key in value) + sum(map(_marker_count, value.values()))
    if isinstance(value, list):
        return sum(map(_marker_count, value))
    return 0


def _blocks(message: dict) -> list:
    content = message.get("content")
    return content if isinstance(content, list) else []


async def _stored_items(driver: SchedulerDriver) -> list:
    return await _scheduler(driver).session.get_items()


async def _stream_json_turn(driver: SchedulerDriver, prompt: str) -> str:
    """One headless stream-json turn, dispatched the way ``--output-format stream-json`` is."""
    if driver._state is None:
        driver._open()
    events: list[dict] = []
    reply = await driver._state.handle_stream_json(prompt, on_event=events.append)
    assert [event for event in events if event.get("type") == "error"] == []
    return reply


# -- C01 ----------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "options", "marked"),
    [("auto", None, True), ("prefix_only", BREAKPOINT, True), ("passthrough", None, False)],
)
async def test_c01_native_bodies_carry_the_session_key_and_the_context_breakpoint(
    capture_server, tmp_path, monkeypatch, mode, options, marked
):
    route = ROUTES["responses"]
    workspace = prepare_environment(monkeypatch, tmp_path, route, capture_server)
    monkeypatch.setenv("KODER_PROMPT_CACHE_MODE", mode)
    session_id = f"render-c01-{mode}"
    driver = SchedulerDriver(capture_server, workspace, session_id)
    try:
        await driver.turn("Read the alpha notes. [[read:alpha.txt]]")
        stored = await _stored_items(driver)
    finally:
        await driver.close()

    main = _main_lane(capture_server)
    assert [len(request.call_ids) for request in main] == [1, 0]
    for request in main:
        body = request.body
        assert body.get("prompt_cache_key") == (
            session_prompt_cache_key(session_id) if marked else None
        )
        assert body.get("prompt_cache_options") == options
        context, task = body["input"][0]["content"]
        assert context.get("prompt_cache_breakpoint") == (BREAKPOINT if marked else None)
        assert "prompt_cache_breakpoint" not in task
        # Only the Context block: never the instructions, never another input item.
        assert isinstance(body["instructions"], str)
        assert _marker_count(body) == int(marked)
    assert _marker_count(stored) == 0


@pytest.mark.asyncio
async def test_c01_chat_breakpoints_reach_the_openai_compatible_body(
    capture_server, tmp_path, monkeypatch
):
    route = replace(ROUTES["chat"], endpoint_protocol="openai_breakpoints")
    workspace = prepare_environment(monkeypatch, tmp_path, route, capture_server)
    driver = SchedulerDriver(capture_server, workspace, "render-c01-chat")
    try:
        await driver.turn("Read the alpha notes. [[read:alpha.txt]]")
    finally:
        await driver.close()

    main = _main_lane(capture_server)
    assert len(main) == 2
    for request in main:
        messages = request.body["messages"]
        assert messages[0]["role"] == "system" and isinstance(messages[0]["content"], str)
        context, task = messages[1]["content"]
        assert context["prompt_cache_breakpoint"] == BREAKPOINT
        assert "prompt_cache_breakpoint" not in task
        assert request.body["prompt_cache_key"] == session_prompt_cache_key("render-c01-chat")
        assert _marker_count(request.body) == 1


# -- C03 ----------------------------------------------------------------------


def _anthropic_markers(body: dict) -> dict:
    """Where the markers of an Anthropic body sit."""
    found = {"system": [], "blocks": []}
    for index, block in enumerate(body.get("system") or []):
        if "cache_control" in block:
            found["system"].append(index)
    for position, message in enumerate(body["messages"]):
        for index, block in enumerate(_blocks(message)):
            if "cache_control" in block:
                found["blocks"].append((position, index, block))
    return found


@pytest.mark.asyncio
async def test_c03_anthropic_markers_are_anchored_across_a_parallel_batch(
    capture_server, tmp_path, monkeypatch
):
    route = ROUTES["anthropic"]
    workspace = prepare_environment(monkeypatch, tmp_path, route, capture_server)
    driver = SchedulerDriver(capture_server, workspace, "render-c03")
    try:
        await driver.turn("Read the alpha notes. [[read:alpha.txt]]")
        await driver.turn("Compare beta with gamma. [[read:beta.txt]] [[read:gamma.txt]]")
        stored = await _stored_items(driver)
    finally:
        await driver.close()

    main = _main_lane(capture_server)
    assert [len(request.call_ids) for request in main] == [1, 0, 2, 0]
    assert all(_marker_count(request.body) <= 4 for request in main)
    assert "cache_control" not in json.dumps([request.body.get("tools") for request in main])

    beta, gamma = main[2].call_ids
    last = _anthropic_markers(main[3].body)
    system = main[3].body["system"]
    assert last["system"] == [len(system) - 1]  # B_system: the end of the system text.
    blocks = last["blocks"]
    assert len(blocks) == 3 and len(last["system"]) + len(blocks) == 4
    context, previous, tail = blocks
    # B_context: the first user message's Context block.
    assert context[:2] == (0, 0) and context[2]["text"].startswith("Context:")
    # B_previous: where the previous request wrote B_tail, the turn's own text,
    # not the first result of the batch the SDK split into pairs.
    assert "Compare beta with gamma." in previous[2]["text"]
    assert (tail[2]["type"], tail[2]["tool_use_id"]) == ("tool_result", gamma)
    marked_results = [
        block["tool_use_id"] for *_, block in blocks if block["type"] == "tool_result"
    ]
    assert beta not in marked_results
    assert _marker_count(stored) == 0


# -- every scheduler entry ------------------------------------------------------

# Markers per request of a one-tool turn, and whether the session key goes out:
# Anthropic marks B_system, B_context and B_tail, then B_previous too (C03); the
# OpenAI-compatible key-only endpoint gets the key alone; native Responses gets
# the key and the Context breakpoint (C01).
ENTRY_EXPECTATIONS = {
    "anthropic": ([3, 4], False),
    "chat": ([0, 0], True),
    "responses": ([1, 1], True),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["stream", "no-stream", "stream-json"])
@pytest.mark.parametrize("route", ROUTE_PARAMS)
async def test_every_scheduler_entry_renders_and_diagnoses_the_sessions_requests(
    capture_server, tmp_path, monkeypatch, route, entry
):
    workspace = prepare_environment(monkeypatch, tmp_path, route, capture_server)
    session_id = f"render-entry-{route.name}-{entry}"
    driver = SchedulerDriver(capture_server, workspace, session_id, streaming=entry != "no-stream")
    prompt = "Read the alpha notes. [[read:alpha.txt]]"
    try:
        if entry == "stream-json":
            await _stream_json_turn(driver, prompt)
        else:
            await driver.turn(prompt)
        counts = _scheduler(driver).prefix_counts()
        records = [
            record
            for record in _scheduler(driver).usage_tracker.recent_requests()
            if record["operation_kind"] == "main"
        ]
        stored = await _stored_items(driver)
    finally:
        await driver.close()

    main = _main_lane(capture_server)
    assert [(len(request.call_ids), request.stream) for request in main] == [
        (1, entry != "no-stream"),
        (0, entry != "no-stream"),
    ]
    markers, keyed = ENTRY_EXPECTATIONS[route.name]
    assert [_marker_count(request.body) for request in main] == markers
    key = session_prompt_cache_key(session_id) if keyed else None
    assert [request.body.get("prompt_cache_key") for request in main] == [key, key]
    # Both requests were snapshotted and compared: the tool loop kept its prefix.
    assert (counts.requests, counts.compared, counts.unexpected) == (2, 1, 0)
    # Each request's usage record carries its cache decision and prefix diagnostic.
    assert [record["cache_decision"] for record in records] == ["applied", "applied"]
    assert {
        (record["cache_requested_mode"], record["cache_effective_mode"]) for record in records
    } == {("auto", "auto")}
    assert [
        (record["prefix"]["lane"], record["prefix"]["compared"], record["prefix"]["divergence"])
        for record in records
    ] == [("main", False, None), ("main", True, None)]
    assert _marker_count(stored) == 0


# -- X10 ----------------------------------------------------------------------


def _cache_fields(body: dict) -> dict:
    return {
        name: body[name] for name in ("prompt_cache_key", "prompt_cache_options") if name in body
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("declared", [True, False], ids=["declared", "undeclared"])
@pytest.mark.parametrize("route", ROUTE_PARAMS)
async def test_x10_only_a_declared_endpoint_gets_cache_fields(
    capture_server, tmp_path, monkeypatch, route, declared
):
    workspace = prepare_environment(
        monkeypatch, tmp_path, route, capture_server, declare_endpoint=declared
    )
    session_id = f"render-x10-{route.name}-{declared}"
    driver = SchedulerDriver(capture_server, workspace, session_id)
    try:
        await driver.turn("Read the alpha notes. [[read:alpha.txt]]")
    finally:
        await driver.close()

    main = _main_lane(capture_server)
    assert len(main) == 2
    key = {"prompt_cache_key": session_prompt_cache_key(session_id)}
    for request in main:
        if not declared:
            assert _cache_fields(request.body) == {} and _marker_count(request.body) == 0
        elif route.name == "anthropic":
            assert _cache_fields(request.body) == {} and 1 <= _marker_count(request.body) <= 4
        elif route.name == "chat":  # openai_key_only: the key, never a breakpoint.
            assert _cache_fields(request.body) == key and _marker_count(request.body) == 0
        else:
            assert _cache_fields(request.body) == key and _marker_count(request.body) == 1


# What such an endpoint answers; neither message names a known failure class.
_REFUSALS = {
    "responses": {
        "error": {
            "message": "Unknown parameter: 'prompt_cache_key'.",
            "type": "invalid_request_error",
            "param": "prompt_cache_key",
            "code": "unknown_parameter",
        }
    },
    "anthropic": {
        "type": "error",
        "error": {
            "type": "invalid_request_error",
            "message": "system.0.cache_control: Extra inputs are not permitted",
        },
    },
}
_REFUSALS["chat"] = _REFUSALS["responses"]


# Words a context-overflow classifier would match in any 400 answer.
_OVERFLOW_WORDING = " Token caching is not supported in this context."


def _refuse_main_requests(
    monkeypatch, server: CaptureServer, wire: str, *, overflow_wording: bool = False
) -> None:
    """The endpoint records every request but refuses the tool-bearing ones as malformed."""
    handle = server._handle
    refusal = json.loads(json.dumps(_REFUSALS[wire]))
    if overflow_wording:
        refusal["error"]["message"] += _OVERFLOW_WORDING

    def refuse(handler, raw: bytes):
        answer = handle(handler, raw)
        if json.loads(raw or b"{}").get("tools"):
            return 400, "application/json", json.dumps(refusal).encode()
        return answer

    monkeypatch.setattr(server, "_handle", refuse)


@pytest.mark.asyncio
@pytest.mark.parametrize("overflow_wording", [False, True], ids=["plain", "overflow-wording"])
@pytest.mark.parametrize("route", ROUTE_PARAMS)
async def test_x10_a_refused_declaration_fails_the_turn_with_a_hint_and_no_resend(
    capture_server, tmp_path, monkeypatch, route, overflow_wording
):
    # A refusal that mentions tokens or context is still no overflow: nothing
    # compacts the history and resends the same fields.
    workspace = prepare_environment(monkeypatch, tmp_path, route, capture_server)
    _refuse_main_requests(
        monkeypatch, capture_server, route.wire, overflow_wording=overflow_wording
    )
    driver = SchedulerDriver(capture_server, workspace, f"render-x10-refused-{route.name}")
    try:
        driver._open()
        reply = await driver._state.handle(
            "Read the alpha notes. [[read:alpha.txt]]", render_output=False
        )
        errored = _scheduler(driver)._last_turn_errored
    finally:
        await driver.close()

    [request] = _main_lane(capture_server)  # Refused once, and nobody sent it again.
    assert _cache_fields(request.body) or _marker_count(request.body)
    assert errored and reply.startswith("Execution error:")
    assert f"endpoint_protocol {route.endpoint_protocol};" in reply
    assert "KODER_PROMPT_CACHE_ENDPOINT_PROTOCOL back to unknown" in reply


# -- C04 ----------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("entry", ["handle", "stream_json"])
async def test_c04_unsupported_prefix_only_fails_the_turn_before_any_request(
    capture_server, tmp_path, monkeypatch, entry
):
    route = ROUTES["chat"]  # openai_key_only: no explicit breakpoint can honor prefix_only.
    workspace = prepare_environment(monkeypatch, tmp_path, route, capture_server)
    monkeypatch.setenv("KODER_PROMPT_CACHE_MODE", "prefix_only")
    driver = SchedulerDriver(capture_server, workspace, f"render-c04-{entry}")
    try:
        driver._open()
        if entry == "handle":
            reply = await driver._state.handle("Read the alpha notes.", render_output=False)
            assert reply.startswith("Execution error:") and "prefix_only" in reply
        else:
            with pytest.raises(PromptCacheConfigError, match="prefix_only"):
                await driver._state.handle_stream_json("Read the alpha notes.", on_event=[].append)
        title_task = _scheduler(driver)._title_generation_task
    finally:
        await driver.close()

    # Neither the memory recall nor the title request of the first turn went out.
    assert title_task is None
    assert capture_server.requests == []


# -- C05 ----------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route_name", "caller"),
    [
        ("responses", {"extra_args": {"prompt_cache_key": "caller-key"}}),
        ("chat", {"extra_args": {"prompt_cache_key": "caller-key"}}),
        ("anthropic", {"extra_body": {"cache_control": {"type": "ephemeral"}}}),
    ],
)
async def test_c05_caller_cache_fields_are_left_alone(
    capture_server, tmp_path, monkeypatch, route_name, caller
):
    route = ROUTES[route_name]
    workspace = prepare_environment(monkeypatch, tmp_path, route, capture_server)
    driver = SchedulerDriver(capture_server, workspace, f"render-c05-{route_name}")
    try:
        await driver.turn("Read the alpha notes. [[read:alpha.txt]]")
        agent = _scheduler(driver).dev_agent
        agent.model_settings = replace(agent.model_settings, **caller)
        await driver.turn("Anything else?")
    finally:
        await driver.close()

    main = _main_lane(capture_server)
    assert len(main) == 3
    managed = main[2].body
    if route_name == "anthropic":
        # The caller's field goes out as LiteLLM forwards it; Koder adds no marker.
        assert managed["extra_body"] == {"cache_control": {"type": "ephemeral"}}
        assert _marker_count([managed.get("system"), managed["messages"]]) == 0
    else:
        assert managed["prompt_cache_key"] == "caller-key"
        assert _marker_count(managed) == 0 and "prompt_cache_options" not in managed


# -- X01 diagnostics ----------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ROUTE_PARAMS)
async def test_x01_normal_turns_diverge_only_at_declared_events(
    capture_server, tmp_path, monkeypatch, route
):
    workspace = prepare_environment(monkeypatch, tmp_path, route, capture_server)
    session_id = f"render-x01-{route.name}"
    driver = SchedulerDriver(capture_server, workspace, session_id)
    try:
        await driver.turn("Read the alpha notes. [[read:alpha.txt]]")
        await _scheduler(driver).reset_agent()  # Like /output-style: a declared rebuild.
        await driver.turn("Compare beta with gamma. [[read:beta.txt]] [[read:gamma.txt]]")
        assert (await driver.command("/compact")).startswith("compacted")
        await driver.turn("Check delta too. [[read:delta.txt]]")
        scheduler = _scheduler(driver)
        clean = scheduler.prefix_counts()
        side_jobs = owner_prefix_counts(session_id, "side_job")
        snapshot = prompt_cache_state().snapshots.latest(session_id)

        # A history rewrite nobody declared.
        items = await scheduler.session.get_items()
        rewritten = [dict(item) for item in items]
        index = next(i for i, item in enumerate(rewritten) if item.get("role") == "user")
        rewritten[index]["content"] = "A rewritten request."
        await scheduler.session.replace_items(rewritten)
        await driver.turn("One more question.")
        flagged = scheduler.prefix_counts()
    finally:
        await driver.close()
    driver.skip_if_date_changed()

    tool_bearing = _main_lane(capture_server)
    # The /compact summary also carries the tools: a same-prefix side job
    # (design 7.2.1), counted in its own lane against the snapshot it continues.
    [side_job] = [request for request in tool_bearing if driver.phase(request) == "/compact"]
    main = [request for request in tool_bearing if request is not side_job]
    assert len(main) == 7
    assert (side_jobs.requests, side_jobs.compared, side_jobs.unexpected) == (1, 1, 0)
    # The rebuild kept the prefix; the compaction is the one declared break.
    assert (clean.requests, clean.compared) == (6, 5)
    assert (clean.unexpected, clean.declared_event) == (0, 1)
    assert (flagged.requests, flagged.unexpected, flagged.declared_event) == (7, 1, 1)
    key = None if route.name == "anthropic" else session_prompt_cache_key(session_id)
    assert snapshot.lane == "main" and snapshot.cache_key == key
    # Retiring the session ends its snapshots and baselines.
    assert prompt_cache_state().snapshots.latest(session_id) is None
    assert scheduler.prefix_counts().requests == 0
    assert owner_prefix_counts(session_id, "side_job").requests == 0


@pytest.mark.asyncio
async def test_x01_a_save_time_truncation_is_a_declared_divergence(
    capture_server, tmp_path, monkeypatch
):
    # Undeclared, the chat route caches no history, so its large output is truncated
    # as it is saved (D1): the next turn sends the shorter output this turn did not.
    route = ROUTES["chat"]
    workspace = prepare_environment(
        monkeypatch, tmp_path, route, capture_server, declare_endpoint=False
    )
    session_id = "render-x01-truncation"
    driver = SchedulerDriver(capture_server, workspace, session_id)
    state = prompt_cache_state()
    try:
        await driver.turn(f"Inspect the large file. [[read:{LARGE_FILE}]]")
        await driver.turn("Summarize it without reading again.")
        counts = _scheduler(driver).prefix_counts()
        records = [record for record in state.prefixes.recent if record.owner == session_id]
    finally:
        await driver.close()
    driver.skip_if_date_changed()

    assert (counts.requests, counts.unexpected, counts.declared_event) == (3, 0, 1)
    truncated = records[-1]
    assert (truncated.event, truncated.classification) == ("storage_truncation", DECLARED_EVENT)
    assert truncated.divergence.reason == INPUT_CHANGED


@pytest.mark.asyncio
async def test_x01_diagnostics_name_the_declared_event_and_the_unexpected_break(
    capture_server, tmp_path, monkeypatch
):
    route = ROUTES["chat"]
    workspace = prepare_environment(monkeypatch, tmp_path, route, capture_server)
    session_id = "render-x01-records"
    driver = SchedulerDriver(capture_server, workspace, session_id)
    state = prompt_cache_state()
    try:
        await driver.turn("Read the alpha notes. [[read:alpha.txt]]")
        await _scheduler(driver).reset_agent()
        await driver.turn("Anything else?")
        assert (await driver.command("/compact")).startswith("compacted")
        await driver.turn("Check delta too.")
        scheduler = _scheduler(driver)
        # Rewrite the turn's own request, which the last request sent; editing
        # its answer would not break the prefix, since no request carried it yet.
        items = await scheduler.session.get_items()
        edited = {"role": "user", "content": "Check delta, edited."}
        await scheduler.session.replace_items([*items[:-2], edited, items[-1]])
        await driver.turn("Last one.")
        records = [
            record
            for record in state.prefixes.recent
            if record.owner == session_id and record.lane == "main"
        ]
    finally:
        await driver.close()
    driver.skip_if_date_changed()

    assert [record.compared for record in records] == [False, True, True, True, True]
    rebuilt, compacted, rewritten = records[2], records[3], records[4]
    # A declared rebuild that kept the prefix is recorded without a divergence.
    assert (rebuilt.event, rebuilt.divergence) == ("agent_rebuild", None)
    assert (compacted.event, compacted.classification) == ("compaction", DECLARED_EVENT)
    assert compacted.divergence.reason == INPUT_CHANGED
    assert (rewritten.event, rewritten.classification) == (None, UNEXPECTED)
    assert rewritten.divergence.reason == INPUT_CHANGED

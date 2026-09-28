"""X01: adjacent model requests keep a byte-stable prefix (prompt cache design §8).

The real AgentScheduler runs in-process against a loopback provider that
records each request body after SDK and LiteLLM conversion. After stripping
cache markers, every request of the main lane must carry the same tools,
system/instructions and wire settings as its predecessor, and its input must
extend the predecessor's input: inside a tool loop (including a parallel
batch), across turns, across a resume of the same session and across a plan
mode switch. A declared event such as compaction is the only place the chain
may break; a fork child's first request must continue its parent's (7.3.1).
Where history caching is effective, a large tool output also reaches later
turns as first sent (7.2.2); elsewhere storage still truncates it.
"""

from __future__ import annotations

import pytest

from koder_agent.harness.memory.compact import SIDE_JOB_SUMMARY_OPENING
from tests.fixtures.prefix_capture import (
    COPILOT_ROUTE,
    FORK_PROMPT,
    INPUT_CHANGED,
    LARGE_FILE,
    ROUTES,
    SETTINGS_CHANGED,
    SYSTEM_CHANGED,
    TOOLS_CHANGED,
    WIRE_CHANGED,
    CaptureServer,
    PrefixInvarianceError,
    Reply,
    RequestView,
    SchedulerDriver,
    ScriptedModel,
    assert_prefix_chain,
    default_lane,
    first_divergence,
    lanes,
    last_turn,
    prepare_environment,
    request_view,
    tool_result_ids,
    tool_results,
)

ROUTE_PARAMS = [pytest.param(route, id=name) for name, route in ROUTES.items()]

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


def _views(requests: list) -> list:
    return [request_view(request.wire, request.body) for request in requests]


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [True, False], ids=["stream", "no-stream"])
@pytest.mark.parametrize("route", ROUTE_PARAMS)
async def test_tool_loop_turns_and_resume_extend_the_previous_request(
    capture_server, tmp_path, monkeypatch, route, streaming
):
    workspace = prepare_environment(monkeypatch, tmp_path, route, capture_server)
    driver = SchedulerDriver(capture_server, workspace, f"prefix-{route.name}", streaming=streaming)
    try:
        await driver.turn("Read the alpha notes. [[read:alpha.txt]]")
        await driver.turn("Compare beta with gamma. [[read:beta.txt]] [[read:gamma.txt]]")
        await driver.resume()
        await driver.turn("Check delta too. [[read:delta.txt]]", label="resumed turn 3")
    finally:
        await driver.close()
    driver.skip_if_date_changed()

    main = _main_lane(capture_server)
    # The scripted conversation really happened: one call, a parallel pair, one call.
    assert [(request.wire, request.stream) for request in main] == [(route.wire, streaming)] * 6
    assert [len(request.call_ids) for request in main] == [1, 0, 2, 0, 1, 0]
    issued = [call_id for request in main for call_id in request.call_ids]
    assert tool_result_ids(route.wire, main[-1].body) == issued
    if route.wire == "responses" and main[0].body.get("reasoning"):
        # Every earlier reply's reasoning item is replayed, in order.
        replayed = [
            item["id"] for item in main[-1].body["input"] if item.get("type") == "reasoning"
        ]
        assert replayed == [f"rs_prefix_{request.seq}" for request in main[:-1]]
    views = _views(main)
    assert all(view.tools and view.system for view in views)
    assert_prefix_chain(views, labels=driver.labels(main))


def _carries_tool_result(wire: str, entry) -> bool:
    return bool(tool_result_ids(wire, {"input" if wire == "responses" else "messages": [entry]}))


def _output_text(output) -> str:
    if isinstance(output, list):
        return "".join(part.get("text", "") for part in output if isinstance(part, dict))
    return str(output)


async def _read_large_file_then_continue(driver: SchedulerDriver) -> tuple[list, str]:
    """Read LARGE_FILE (about 25k characters) in one turn, answer from memory in the next.

    Returns the main lane and the tool result the next turn replays.
    """
    try:
        await driver.turn(f"Inspect the large file. [[read:{LARGE_FILE}]]")
        await driver.turn("Summarize it without reading again.")
    finally:
        await driver.close()
    driver.skip_if_date_changed()

    main = _main_lane(driver.server)
    assert [len(request.call_ids) for request in main] == [1, 0, 0]
    [(call_id, output)] = tool_results(main[2].wire, main[2].body)
    assert call_id == main[0].call_ids[0]
    return main, _output_text(output)


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ROUTE_PARAMS)
async def test_large_tool_output_reaches_the_next_turn_unchanged(
    capture_server, tmp_path, monkeypatch, route
):
    # Every route declares its loopback endpoint, so history caching is effective
    # and storage keeps the output exactly as the turn sent it (design 7.2.2, X02).
    workspace = prepare_environment(monkeypatch, tmp_path, route, capture_server)
    driver = SchedulerDriver(capture_server, workspace, f"prefix-large-{route.name}")
    main, replayed = await _read_large_file_then_continue(driver)

    assert_prefix_chain(_views(main), labels=driver.labels(main))
    # All of it, above the 20k storage limit and below the 30k tool-output cap.
    assert 20_000 < len(replayed) < 30_000 and "truncated" not in replayed


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ROUTE_PARAMS)
async def test_large_tool_output_is_truncated_on_save_where_history_is_not_cached(
    capture_server, tmp_path, monkeypatch, route
):
    # Undeclared, the loopback endpoint is unknown and history caching is not
    # effective: storage keeps truncating, and the next turn replays a shortened
    # copy of the large tool result the model saw in full.
    workspace = prepare_environment(
        monkeypatch, tmp_path, route, capture_server, declare_endpoint=False
    )
    driver = SchedulerDriver(capture_server, workspace, f"prefix-large-plain-{route.name}")
    main, replayed = await _read_large_file_then_continue(driver)

    with pytest.raises(PrefixInvarianceError) as caught:
        assert_prefix_chain(_views(main), labels=driver.labels(main))
    error, divergence = caught.value, caught.value.divergence
    assert error.position == 2 and divergence.reason == INPUT_CHANGED, error
    assert _carries_tool_result(route.wire, divergence.previous), error
    sizes = (len(str(divergence.current)), len(str(divergence.previous)))
    assert 20_000 < sizes[0] < 25_000 < sizes[1], (sizes, error)
    assert "output truncated" in replayed


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ROUTE_PARAMS)
async def test_explicit_micro_compact_limit_shapes_the_output_once_at_creation(
    capture_server, tmp_path, monkeypatch, route
):
    # Where history caching is effective, a smaller explicit storage limit cuts
    # the output when the tool creates it, so the turn and storage agree (7.2.2).
    workspace = prepare_environment(monkeypatch, tmp_path, route, capture_server)
    monkeypatch.setenv("KODER_MICRO_COMPACT_MAX_CHARS", "10000")
    driver = SchedulerDriver(capture_server, workspace, f"prefix-large-limit-{route.name}")
    main, replayed = await _read_large_file_then_continue(driver)

    assert_prefix_chain(_views(main), labels=driver.labels(main))
    assert len(replayed) == 10_000 and "\n...[truncated " in replayed


@pytest.mark.asyncio
async def test_copilot_tool_schemas_are_byte_stable_across_requests(
    capture_server, tmp_path, monkeypatch
):
    """Depends on the concurrent Copilot schema-cleaning fix (design 7.3, X03)."""
    workspace = prepare_environment(monkeypatch, tmp_path, COPILOT_ROUTE, capture_server)
    driver = SchedulerDriver(capture_server, workspace, "prefix-copilot")
    try:
        await driver.turn("Read the alpha notes. [[read:alpha.txt]]")
        await driver.turn("Anything else?")
    finally:
        await driver.close()
    driver.skip_if_date_changed()

    main = _main_lane(capture_server)
    assert [request.path for request in main] == ["/chat/completions"] * 3
    assert [len(request.call_ids) for request in main] == [1, 0, 0]
    assert_prefix_chain(_views(main), labels=driver.labels(main))


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ROUTE_PARAMS)
async def test_plan_mode_switch_keeps_tools_instructions_and_prefix(
    capture_server, tmp_path, monkeypatch, route
):
    from koder_agent.harness.permissions.modes import PermissionMode
    from koder_agent.harness.permissions.service import PermissionService

    workspace = prepare_environment(monkeypatch, tmp_path, route, capture_server)
    permissions = PermissionService.default()
    driver = SchedulerDriver(
        capture_server, workspace, f"prefix-plan-{route.name}", permission_service=permissions
    )
    try:
        await driver.turn("Read the alpha notes. [[read:alpha.txt]]")
        assert (await driver.command("/plan")).startswith("Entered plan mode")
        assert permissions.mode is PermissionMode.PLAN
        await driver.turn("Plan a notes file. [[read:beta.txt]] [[write:notes.txt]]")
        assert (await driver.command("/plan")).startswith("Exited plan mode")
        await driver.turn("Check delta too. [[read:delta.txt]]")
    finally:
        await driver.close()
    driver.skip_if_date_changed()

    main = _main_lane(capture_server)
    assert [len(request.call_ids) for request in main] == [1, 0, 2, 0, 1, 0]
    # Plan mode denies the write when the call runs; it never reshapes the prompt.
    results = dict(tool_results(route.wire, main[3].body))
    assert "plan mode" in str(results[main[2].call_ids[1]])
    assert_prefix_chain(_views(main), labels=driver.labels(main))


# The same-prefix summary is sent unstreamed with its own output cap (design 7.2.1).
SUMMARY_SETTINGS = ("stream", "stream_options", "max_tokens", "max_output_tokens")


class _SummarizingModel(ScriptedModel):
    """The scripted model, answering the same-prefix summary request with a summary."""

    def __call__(self, request) -> Reply:
        kind, text = last_turn(request.wire, request.body)
        if request.has_tools and kind == "user" and text.startswith(SIDE_JOB_SUMMARY_OPENING):
            return Reply(text="<summary>Read alpha, then compared beta with gamma.</summary>")
        return super().__call__(request)


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ROUTE_PARAMS)
async def test_compaction_is_the_first_and_only_break(tmp_path, monkeypatch, route):
    try:
        capture_server = CaptureServer(script=_SummarizingModel())
    except OSError as exc:
        pytest.skip(f"cannot bind a loopback port: {exc}")
    with capture_server:
        workspace = prepare_environment(monkeypatch, tmp_path, route, capture_server)
        driver = SchedulerDriver(capture_server, workspace, f"prefix-compact-{route.name}")
        try:
            await driver.turn("Read the alpha notes. [[read:alpha.txt]]")
            await driver.turn("Compare beta with gamma. [[read:beta.txt]] [[read:gamma.txt]]")
            assert (await driver.command("/compact")).startswith("compacted")
            await driver.turn("Check delta too. [[read:delta.txt]]")
        finally:
            await driver.close()
    driver.skip_if_date_changed()

    assert capture_server.errors == []
    grouped = lanes(
        capture_server.requests,
        key=lambda request: (
            "compaction" if driver.phase(request) == "/compact" else default_lane(request)
        ),
    )
    main = grouped["main"]
    assert [len(request.call_ids) for request in main] == [1, 0, 2, 0, 1, 0]
    boundary = [driver.phase(request) for request in main].index("turn 3")
    views, labels = _views(main), driver.labels(main)
    # The summary is a same-prefix side job of the main lane: it continues the
    # last request before the compaction, with only its output cap and stream
    # framing changed (design 7.2.1).
    [summary] = [request for request in grouped["compaction"] if request.has_tools]
    assert_prefix_chain(
        [views[boundary - 1], request_view(summary.wire, summary.body)],
        labels=[labels[boundary - 1], "/compact summary"],
        ignore_settings=SUMMARY_SETTINGS,
    )
    with pytest.raises(PrefixInvarianceError) as caught:
        assert_prefix_chain(views, labels=labels)
    # The chain first breaks at the first request after the compaction, which
    # rewrote only the input, from its first item on: the pinned Context block
    # alone now opens the first user entry (design 7.2).
    assert caught.value.position == boundary, caught.value
    assert caught.value.divergence.reason == INPUT_CHANGED, caught.value
    assert caught.value.divergence.index == 0, caught.value
    before, after = views[0].input[0], views[boundary].input[0]
    assert after["role"] == before["role"] == "user"
    assert after["content"][0] == before["content"][0]
    # The compacted history is the new prefix.
    assert_prefix_chain(views[boundary:], labels=labels[boundary:])


SPAWNING_TOOLS = {"agent_tool", "task_delegate"}
# Stream framing is transport, not prompt: a synchronous fork child runs
# unstreamed under a streaming parent.
TRANSPORT_SETTINGS = ("stream", "stream_options")


def _tool_name(tool: dict) -> str:
    return tool.get("name") or tool["function"]["name"]


def _fork_lane(request) -> str:
    kind, text = last_turn(request.wire, request.body)
    if request.has_tools and kind == "user" and FORK_PROMPT in text:
        return "fork"
    return default_lane(request)


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ROUTE_PARAMS)
async def test_fork_child_first_request_continues_the_parent_request(
    capture_server, tmp_path, monkeypatch, route
):
    workspace = prepare_environment(monkeypatch, tmp_path, route, capture_server)
    driver = SchedulerDriver(capture_server, workspace, f"prefix-fork-{route.name}")
    try:
        await driver.turn("Read the alpha notes. [[read:alpha.txt]]")
        await driver.turn("Fork a check. [[fork]]")
    finally:
        await driver.close()
    driver.skip_if_date_changed()

    assert capture_server.errors == []
    grouped = lanes(capture_server.requests, key=_fork_lane)
    main, (child,) = grouped["main"], grouped["fork"]
    assert [len(request.call_ids) for request in main] == [1, 0, 1, 0]
    spawner = main[2]
    assert [call.name for call in spawner.reply.tool_calls] == ["agent_tool"]
    assert spawner.seq < child.seq < main[3].seq
    views, labels = _views(main), driver.labels(main)
    for label, before, after in zip(labels[1:], views[:-1], views[1:], strict=True):
        divergence = first_divergence(before, after)
        assert divergence is None, f"{label}: {divergence.describe()}"

    parent, first = views[2], request_view(child.wire, child.body)
    # The fork sends its parent's tools, spawning tools included (a call to one
    # is denied), and its instructions, settings and input.
    assert SPAWNING_TOOLS <= {_tool_name(tool) for tool in first.tools}
    assert_prefix_chain(
        [parent, first],
        labels=["parent request", "fork child's first request"],
        ignore_settings=TRANSPORT_SETTINGS,
    )


# -- the comparison helper itself ---------------------------------------------

USER = {"role": "user", "content": "Read the notes."}
CALL = {"type": "function_call", "call_id": "c1", "name": "read_file", "arguments": "{}"}
RESULT = {"type": "function_call_output", "call_id": "c1", "output": "notes"}


def _schema(*properties: str) -> dict:
    fields = {field: {"type": "string"} for field in properties or ("path", "offset")}
    return {"type": "object", "properties": fields}


def _tool(name: str, *properties: str) -> dict:
    return {"type": "function", "name": name, "parameters": _schema(*properties)}


def _responses(*items, tools=None, instructions="You are Koder.", **settings) -> dict:
    return {
        "model": "gpt-4.1",
        "stream": True,
        "max_output_tokens": 2,
        **settings,
        "instructions": instructions,
        "tools": [_tool("read_file")] if tools is None else tools,
        "input": list(items),
    }


@pytest.mark.parametrize(
    ("current", "expected"),
    [
        pytest.param(_responses(USER, CALL, RESULT), None, id="extension"),
        pytest.param(
            _responses(USER, tools=[_tool("read_file", "path")]), (TOOLS_CHANGED, 0), id="schema"
        ),
        pytest.param(
            _responses(USER, tools=[_tool("read_file", "offset", "path")]),
            (TOOLS_CHANGED, 0),
            id="property-order",
        ),
        pytest.param(
            _responses(USER, tools=[_tool("read_file"), _tool("grep")]),
            (TOOLS_CHANGED, 1),
            id="tool-added",
        ),
        pytest.param(
            _responses(USER, instructions="You are Koder!"), (SYSTEM_CHANGED, 0), id="system"
        ),
        pytest.param(
            _responses(USER, max_output_tokens=3), (SETTINGS_CHANGED, None), id="settings"
        ),
        pytest.param(_responses({**USER, "content": "Read."}), (INPUT_CHANGED, 0), id="input"),
        pytest.param(_responses(), (INPUT_CHANGED, 0), id="input-dropped"),
    ],
)
def test_first_divergence_names_the_first_break(current, expected):
    divergence = first_divergence(
        request_view("responses", _responses(USER)), request_view("responses", current)
    )
    found = None if divergence is None else (divergence.reason, divergence.index)
    assert found == expected


def _anthropic_tool_use(*arguments: str) -> dict:
    block = {"type": "tool_use", "id": "c1", "name": "read_file", "input": dict.fromkeys(arguments)}
    return {
        "model": "claude-sonnet-4-5",
        "system": "You are Koder.",
        "messages": [USER, {"role": "assistant", "content": [block]}],
    }


def _text_format(*properties: str) -> dict:
    output = {"type": "json_schema", "name": "answer", "schema": _schema(*properties)}
    return _responses(USER, text={"format": output})


def _response_format(*properties: str) -> dict:
    output = {"name": "answer", "schema": _schema(*properties)}
    return {
        "model": "fixture",
        "messages": [USER],
        "response_format": {"type": "json_schema", "json_schema": output},
    }


@pytest.mark.parametrize(
    ("wire", "body", "expected"),
    [
        # Anthropic lists unstable tool_use key order as a cache breaker.
        pytest.param("anthropic", _anthropic_tool_use, (INPUT_CHANGED, 1), id="tool-use-input"),
        # Structured-output schemas are rendered, and answered, in property order.
        pytest.param("responses", _text_format, (SETTINGS_CHANGED, None), id="text-format"),
        pytest.param("chat", _response_format, (SETTINGS_CHANGED, None), id="response-format"),
    ],
)
def test_key_order_counts_where_providers_render_objects_as_sent(wire, body, expected):
    divergence = first_divergence(
        request_view(wire, body("path", "offset")), request_view(wire, body("offset", "path"))
    )
    found = None if divergence is None else (divergence.reason, divergence.index)
    assert found == expected


def test_first_divergence_reports_the_item_and_ignores_declared_settings():
    previous = request_view("responses", _responses(USER, CALL, RESULT))
    rewritten = request_view(
        "responses", _responses(USER, CALL, {**RESULT, "output": "short"}, max_output_tokens=9)
    )
    divergence = first_divergence(previous, rewritten, ignore_settings={"max_output_tokens"})
    assert (divergence.reason, divergence.index) == (INPUT_CHANGED, 2)
    assert (divergence.previous["output"], divergence.current["output"]) == ("notes", "short")
    assert "first difference at character" in divergence.describe()
    shrunk = first_divergence(previous, request_view("responses", _responses(USER)))
    assert (shrunk.reason, shrunk.index, shrunk.current) == (INPUT_CHANGED, 1, None)
    other_wire = first_divergence(previous, request_view("chat", {"messages": [USER]}))
    assert other_wire.reason == WIRE_CHANGED


def test_cache_markers_and_their_block_form_are_not_divergences():
    marker = {"type": "ephemeral"}
    plain = {
        "model": "claude-sonnet-4-5",
        "system": "You are Koder.",
        "tools": [{"name": "read_file", "input_schema": {"type": "object"}}],
        "messages": [{"role": "user", "content": "Read the notes."}],
    }
    marked = {
        **plain,
        "system": [{"type": "text", "text": "You are Koder.", "cache_control": marker}],
        "tools": [{**plain["tools"][0], "cache_control": marker}],
        "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": "Read the notes.", "cache_control": marker}],
            },
            {"role": "assistant", "content": "Done."},
        ],
    }
    assert (
        first_divergence(request_view("anthropic", plain), request_view("anthropic", marked))
        is None
    )

    # openai types dump parts text first; LiteLLM builds the blocks above type first.
    breakpoint_part = {"text": USER["content"], "type": "input_text", "prompt_cache_breakpoint": {}}
    with_breakpoints = _responses(
        {**USER, "content": [breakpoint_part]}, {"type": "prompt_cache_breakpoint"}, CALL
    )
    assert (
        first_divergence(
            request_view("responses", _responses(USER)),
            request_view("responses", with_breakpoints),
        )
        is None
    )


TEXT_PART = {"responses": "input_text", "chat": "text", "anthropic": "text"}
MARKERS = {
    "responses": {"prompt_cache_breakpoint": {"mode": "explicit"}},
    "chat": {"prompt_cache_breakpoint": {"mode": "explicit"}},
    "anthropic": {"cache_control": {"type": "ephemeral"}},
}


def _user_turn(wire: str, content) -> dict:
    key = "input" if wire == "responses" else "messages"
    return {"model": "fixture", key: [{"role": "user", "content": content}]}


def _anthropic_system(_wire: str, content) -> dict:
    return {"model": "fixture", "system": content, "messages": [USER]}


@pytest.mark.parametrize("marked", [False, True], ids=["unmarked", "marked"])
@pytest.mark.parametrize(
    ("wire", "body", "reason"),
    [
        pytest.param("responses", _user_turn, INPUT_CHANGED, id="responses"),
        pytest.param("chat", _user_turn, INPUT_CHANGED, id="chat"),
        pytest.param("anthropic", _user_turn, INPUT_CHANGED, id="anthropic"),
        pytest.param("anthropic", _anthropic_system, SYSTEM_CHANGED, id="anthropic-system"),
    ],
)
def test_string_content_equals_a_text_part_only_when_a_marker_made_it_one(
    wire, body, reason, marked
):
    text = USER["content"]
    part = {"type": TEXT_PART[wire], "text": text, **(MARKERS[wire] if marked else {})}
    as_string = request_view(wire, body(wire, text))
    as_part = request_view(wire, body(wire, [part]))
    for previous, current in ((as_string, as_part), (as_part, as_string)):
        divergence = first_divergence(previous, current)
        found = None if divergence is None else (divergence.reason, divergence.index)
        assert found == (None if marked else (reason, 0))


def test_a_marked_part_equals_itself_unmarked_and_unmarked_parts_compare_as_sent():
    def view(*parts) -> RequestView:
        return request_view("anthropic", _user_turn("anthropic", list(parts)))

    marker = MARKERS["anthropic"]
    text = {"type": "text", "text": USER["content"]}
    reordered = {"text": USER["content"], "type": "text"}
    image = {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": "AA=="},
    }
    # The marker moves on between requests while LiteLLM keeps the list form.
    assert first_divergence(view({**text, **marker}), view(text)) is None
    assert first_divergence(view(text), view({**reordered, **marker})) is None
    assert first_divergence(view(text, {**image, **marker}), view(text, image)) is None
    divergence = first_divergence(view(text), view(reordered))
    assert (divergence.reason, divergence.index) == (INPUT_CHANGED, 0)


def test_only_anthropic_last_message_may_gain_trailing_blocks():
    marker = MARKERS["anthropic"]

    def user(*texts: str, marked: bool = False) -> dict:
        blocks = [{"type": "text", "text": text} for text in texts]
        if marked:
            blocks[-1] = {**blocks[-1], **marker}
        return {"role": "user", "content": blocks}

    def view(*messages, wire: str = "anthropic") -> RequestView:
        return request_view(wire, {"model": "fixture", "messages": list(messages)})

    answer = {"role": "assistant", "content": [{"type": "text", "text": "Done."}]}
    previous = view(user("Read."), answer, user("Fork a check.", marked=True))
    # LiteLLM merges a user message appended after a trailing user message.
    merged = view(user("Read."), answer, user("Fork a check.", "Forked task.", marked=True))
    assert first_divergence(previous, merged) is None
    for current, index in (
        (view(user("Read.", "Extra."), answer, user("Fork a check.")), 0),
        (view(user("Read."), answer, user("Forked task.", "Fork a check.")), 2),
    ):
        divergence = first_divergence(previous, current)
        assert (divergence.reason, divergence.index) == (INPUT_CHANGED, index)
    # Other wires keep an appended message separate, so growth is a rewrite.
    chat = first_divergence(
        view(user("Read."), wire="chat"), view(user("Read.", "More."), wire="chat")
    )
    assert (chat.reason, chat.index) == (INPUT_CHANGED, 0)


def test_string_input_equals_the_sdk_list_form():
    as_string = request_view("responses", {**_responses(), "input": USER["content"]})
    sdk_list = _responses({"content": USER["content"], "role": "user"}, CALL)
    assert first_divergence(as_string, request_view("responses", sdk_list)) is None


def test_chat_system_is_the_leading_system_run_and_the_chain_names_the_pair():
    def chat(*messages) -> dict:
        return {"model": "fixture", "messages": list(messages)}

    system = {"role": "system", "content": "You are Koder."}
    restored = {"role": "system", "content": "Restored file."}
    views = [
        request_view("chat", chat(system, USER)),
        request_view("chat", chat(system, USER, restored)),
        request_view("chat", chat({**system, "content": "Changed."}, USER, restored)),
    ]
    assert views[1].system == views[0].system and len(views[1].input) == 2
    with pytest.raises(PrefixInvarianceError) as caught:
        assert_prefix_chain(views, labels=["first", "second", "third"])
    assert caught.value.position == 2
    assert (caught.value.divergence.reason, caught.value.divergence.index) == (SYSTEM_CHANGED, 0)
    assert str(caught.value).startswith("third does not continue second: system_changed")

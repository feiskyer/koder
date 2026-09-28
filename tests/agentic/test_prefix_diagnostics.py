"""Prefix diagnostics (design 8): fingerprints, first divergence, classification, ring."""

import dataclasses
import json
import re
from types import SimpleNamespace

import pytest
from agents import ModelSettings, function_tool
from agents.items import ItemHelpers
from agents.models.chatcmpl_converter import Converter as ChatCompletionsConverter
from agents.models.openai_responses import OpenAIResponsesModel
from openai import NOT_GIVEN, omit
from openai.types.shared import Reasoning

from koder_agent.agentic.prefix_diagnostics import (
    CACHE_SETTINGS,
    DECLARED_EVENT,
    INPUT_CHANGED,
    MAX_BASELINES,
    MAX_DIAGNOSTICS,
    PREFIX_EVENTS,
    SETTINGS_CHANGED,
    SYSTEM_CHANGED,
    TOOLS_CHANGED,
    UNEXPECTED,
    Divergence,
    PrefixCounts,
    PrefixDiagnostic,
    PrefixTracker,
    fingerprint_request,
    first_divergence,
)
from koder_agent.agentic.prompt_cache import resolve_cache_capabilities, session_prompt_cache_key
from koder_agent.agentic.prompt_render import (
    PROJECT_CONTEXT,
    PromptLayout,
    render_responses_kwargs,
    responses_request_snapshot,
)

EPHEMERAL = {"type": "ephemeral"}


def _tool(name: str, description: str, argument: str) -> dict:
    return {
        "type": "function",
        "name": name,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": {argument: {"type": "string"}},
            "required": [argument],
            "additionalProperties": False,
        },
        "strict": True,
    }


TOOLS = [
    _tool("read_file", "Read a file.", "path"),
    _tool("grep_search", "Search file contents.", "pattern"),
    _tool("run_shell", "Run a shell command.", "command"),
]
INSTRUCTIONS = "You are Koder, a coding assistant.\nWorking directory: /work"
SETTINGS = {
    "model": "gpt-5.6",
    "tool_choice": "auto",
    "parallel_tool_calls": True,
    "max_output_tokens": 32_000,
}


def user(text):
    return {"role": "user", "content": text}


def call(call_id, path):
    return {
        "type": "function_call",
        "call_id": call_id,
        "name": "read_file",
        "arguments": json.dumps({"path": path}),
    }


def result(call_id, output):
    return {"type": "function_call_output", "call_id": call_id, "output": output}


def reply(text):
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


# One turn with a tool loop, including a response with two parallel calls,
# followed by the next user turn.
HISTORY = [
    user("Fix the failing test"),
    call("c1", "tests/test_a.py"),
    result("c1", "def test_a(): assert f() == 2"),
    call("c2", "a.py"),
    call("c3", "b.py"),
    result("c2", "def f(): return 1"),
    result("c3", "print(2)"),
    reply("Fixed f() in a.py."),
    user("Thanks, now run the tests"),
]
# Inputs of the successive requests of that conversation.
REQUESTS = [HISTORY[:1], HISTORY[:3], HISTORY[:7], HISTORY]


def fingerprint(input_items=HISTORY, *, tools=TOOLS, instructions=INSTRUCTIONS, settings=SETTINGS):
    return fingerprint_request(
        tools=tools, instructions=instructions, settings=settings, input_items=input_items
    )


def diverge(baseline, current):
    return first_divergence(fingerprint(**baseline), fingerprint(**current))


def test_append_only_requests_report_no_divergence():
    tracker = PrefixTracker()

    records = [tracker.record(fingerprint(items), owner="s1", lane="main") for items in REQUESTS]

    assert [record.compared for record in records] == [False, True, True, True]
    assert [record.input_count for record in records] == [1, 3, 7, 9]
    assert all(record.divergence is None for record in records)
    assert all(record.classification is None for record in records)
    assert tracker.counts == PrefixCounts(requests=4, compared=3)


def test_input_digests_chain_over_the_items():
    whole = fingerprint(HISTORY)
    part = fingerprint(HISTORY[:4])
    changed = fingerprint([HISTORY[0], user("Something else"), *HISTORY[2:]])

    assert whole.input_chain[:4] == part.input_chain
    assert whole.input_digest == whole.input_chain[-1]
    assert part.input_digest == part.input_chain[-1]
    # Every chain digest from the changed item on covers the change.
    assert changed.input_chain[0] == whole.input_chain[0]
    assert all(a != b for a, b in zip(changed.input_chain[1:], whole.input_chain[1:], strict=True))
    assert fingerprint([]).input_digest == fingerprint(None).input_digest


@pytest.mark.parametrize(
    ("tools", "index"),
    [
        pytest.param(
            [TOOLS[0], {**TOOLS[1], "description": "Search with ripgrep."}, TOOLS[2]],
            1,
            id="description",
        ),
        pytest.param([*TOOLS, _tool("glob_search", "Find files.", "pattern")], 3, id="appended"),
        pytest.param(TOOLS[:2], 2, id="removed"),
        pytest.param([TOOLS[1], TOOLS[0], TOOLS[2]], 0, id="reordered"),
        pytest.param(
            [*TOOLS[:2], {key: TOOLS[2][key] for key in reversed(TOOLS[2])}],
            2,
            id="schema-key-order",
        ),
    ],
)
def test_a_tools_change_is_located_at_the_first_changed_tool(tools, index):
    divergence = diverge({}, {"tools": tools})

    assert divergence == Divergence(TOOLS_CHANGED, index)


@pytest.mark.parametrize(
    ("before", "after", "index"),
    [
        pytest.param(INSTRUCTIONS, INSTRUCTIONS + "\nDate: tomorrow", 0, id="text"),
        pytest.param(
            [{"role": "system", "content": INSTRUCTIONS}],
            [
                {"role": "system", "content": INSTRUCTIONS},
                {"role": "system", "content": "Re-read file after compaction: a.py"},
            ],
            1,
            id="block-appended",
        ),
        pytest.param(
            ["Base prompt.", "Output style: brief."],
            ["Base prompt.", "Output style: detailed."],
            1,
            id="later-block",
        ),
        pytest.param(INSTRUCTIONS, None, 0, id="removed"),
    ],
)
def test_a_system_change_is_located_at_the_first_changed_block(before, after, index):
    divergence = diverge({"instructions": before}, {"instructions": after})

    assert divergence == Divergence(SYSTEM_CHANGED, index)


def _with(items, index, item):
    return [*items[:index], item, *items[index + 1 :]]


@pytest.mark.parametrize(
    ("current", "index"),
    [
        # Store-time truncation of an output sent in full (design 7.2.2).
        pytest.param(
            [*_with(HISTORY, 2, result("c1", "def test_a(): ...[truncated]")), user("Again")],
            2,
            id="truncated-tool-output",
        ),
        pytest.param([user("Fix the test"), *HISTORY[1:], user("Again")], 0, id="first-item"),
        pytest.param(
            [*_with(HISTORY, 4, call("c3", "c.py")), user("Again")], 4, id="parallel-call"
        ),
        pytest.param([*HISTORY[:5], user("Stop")], 5, id="rewound"),
        pytest.param(HISTORY[:6], 6, id="dropped-tail"),
    ],
)
def test_a_mid_history_change_is_located_at_the_changed_item(current, index):
    divergence = diverge({"input_items": HISTORY}, {"input_items": current})

    assert divergence == Divergence(INPUT_CHANGED, index)


def _marked(message):
    """A chat message with its content as parts and a marker on the last part."""
    content = message["content"]
    parts = [{"type": "text", "text": content}] if isinstance(content, str) else list(content)
    return {**message, "content": [*parts[:-1], {**parts[-1], "cache_control": EPHEMERAL}]}


def _marked_at(messages, positions):
    return [_marked(m) if index in positions else m for index, m in enumerate(messages)]


def test_moving_anthropic_markers_are_not_divergences():
    # Chat messages as the SDK converts the canonical items for LiteLLM routes.
    messages = ChatCompletionsConverter.items_to_messages(HISTORY)
    assert [message["role"] for message in messages] == [
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "tool",
        "assistant",
        "user",
    ]
    marked = {
        "tools": [*TOOLS[:-1], {**TOOLS[-1], "cache_control": EPHEMERAL}],
        "instructions": [{"type": "text", "text": INSTRUCTIONS, "cache_control": EPHEMERAL}],
    }

    # After the parallel batch: B_previous ends the previous request, B_tail this one.
    tool_loop = fingerprint(_marked_at(messages[:6], {2, 5}), **marked)
    # Next turn: the old B_tail becomes B_previous and a new B_tail follows.
    next_turn = fingerprint(_marked_at(messages, {5, 7}), **marked)
    # A same-prefix side job reads only the previous B_tail (design 7.2.1).
    side_job = fingerprint(
        [*_marked_at(messages, {7}), user("Summarize the conversation.")],
        settings={**SETTINGS, "max_output_tokens": 4_096},
    )

    assert first_divergence(tool_loop, next_turn) is None
    assert first_divergence(next_turn, side_job) is None
    assert next_turn == fingerprint(messages)


def test_moving_openai_breakpoints_are_not_divergences():
    breakpoint_ = {"type": "prompt_cache_breakpoint"}
    first = fingerprint(
        [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_text",
                        "text": "Fix the failing test",
                        "prompt_cache_breakpoint": {},
                    }
                ],
            },
            *HISTORY[1:2],
            {**result("c1", "def test_a(): assert f() == 2"), "prompt_cache_breakpoint": {}},
        ]
    )
    second = fingerprint(
        [
            *HISTORY[:2],
            {
                **HISTORY[2],
                "output": [
                    {"type": "input_text", "text": "def test_a(): assert f() == 2"},
                    breakpoint_,
                ],
            },
            breakpoint_,
            *HISTORY[3:],
        ]
    )

    assert first_divergence(first, second) is None
    assert second == fingerprint(HISTORY)


def test_marker_stripping_keeps_changes_inside_marked_parts():
    first = fingerprint([_marked(user("Fix the failing test"))])
    second = fingerprint([_marked(user("Fix the failing tests")), user("Again")])

    assert first_divergence(first, second) == Divergence(INPUT_CHANGED, 0)


def test_string_input_matches_its_sdk_list_form():
    text = "Fix the failing test"

    assert fingerprint(text) == fingerprint(ItemHelpers.input_to_new_input_list(text))


@pytest.mark.parametrize(
    ("change", "names"),
    [
        ({"tool_choice": "required"}, ("tool_choice",)),
        ({"parallel_tool_calls": False}, ("parallel_tool_calls",)),
        ({"model": "gpt-5.6-mini", "tool_choice": "none"}, ("model", "tool_choice")),
        ({"reasoning": {"effort": "high"}}, ("reasoning_effort",)),
        ({"text": {"verbosity": "low"}}, ("verbosity",)),
        ({"response_format": {"type": "json_object"}}, ("text_format",)),
    ],
)
def test_a_settings_change_names_the_changed_settings(change, names):
    divergence = diverge({}, {"settings": {**SETTINGS, **change}})

    assert divergence == Divergence(SETTINGS_CHANGED, None, names)


def test_settings_outside_the_cache_settings_are_ignored():
    current = {
        **SETTINGS,
        "max_output_tokens": 1_024,
        "temperature": 0.2,
        "stream": True,
        "api_key": "sk-test-other",
        "extra_headers": {"Authorization": "Bearer other"},
        "prompt_cache_key": "agents-sdk:session:other",
    }

    assert fingerprint(settings=current) == fingerprint(settings=SETTINGS)
    assert [name for name, _ in fingerprint().settings] == list(CACHE_SETTINGS)
    assert CACHE_SETTINGS == (
        "model",
        "reasoning_effort",
        "parallel_tool_calls",
        "text_format",
        "verbosity",
        "tool_choice",
    )


def test_wire_names_of_one_setting_share_its_digest():
    schema = {"type": "json_schema", "name": "final_output", "schema": {"type": "object"}}
    responses = {
        "reasoning": Reasoning(effort="low"),
        "text": {"format": schema, "verbosity": "high"},
    }
    chat = {"reasoning_effort": "low", "response_format": schema, "verbosity": "high"}
    canonical = {"reasoning_effort": "low", "text_format": schema, "verbosity": "high"}

    assert (
        fingerprint(settings=responses)
        == fingerprint(settings=chat)
        == fingerprint(settings=canonical)
    )


def test_omitted_request_fields_count_as_absent():
    omitted = {"model": omit, "tool_choice": NOT_GIVEN, "text": omit, "reasoning": omit}

    assert fingerprint_request(
        tools=omit, instructions=omit, settings=omitted, input_items=NOT_GIVEN
    ) == fingerprint_request(instructions="")
    # An omitted alias does not hide the setting under another wire name.
    assert fingerprint(
        settings={"reasoning_effort": NOT_GIVEN, "reasoning": Reasoning(effort="high")}
    ) == fingerprint(settings={"reasoning_effort": "high"})


@function_tool
def read_file(path: str) -> str:
    """Read a file."""
    return path


def _responses_create_kwargs(model_settings, input_items=HISTORY):
    """The kwargs the SDK passes to ``client.responses.create``."""
    model = OpenAIResponsesModel("gpt-5.6", SimpleNamespace())
    return model._build_response_create_kwargs(
        INSTRUCTIONS, input_items, model_settings, [read_file], None, []
    )


def _fingerprint_create_kwargs(kwargs):
    return fingerprint_request(
        tools=kwargs["tools"],
        instructions=kwargs["instructions"],
        settings=kwargs,
        input_items=kwargs["input"],
    )


def test_sdk_responses_create_kwargs_fingerprint_their_cache_settings():
    base = ModelSettings(reasoning=Reasoning(effort="medium"), max_tokens=32_000)
    main = _fingerprint_create_kwargs(_responses_create_kwargs(base))
    later = _fingerprint_create_kwargs(
        _responses_create_kwargs(base, [*HISTORY, user("Once more")])
    )
    lower_budget = _fingerprint_create_kwargs(
        _responses_create_kwargs(base.resolve(ModelSettings(max_tokens=2_048)))
    )
    more_effort = _fingerprint_create_kwargs(
        _responses_create_kwargs(base.resolve(ModelSettings(reasoning=Reasoning(effort="high"))))
    )
    no_reasoning = _fingerprint_create_kwargs(_responses_create_kwargs(ModelSettings()))

    assert first_divergence(main, later) is None
    assert first_divergence(main, lower_budget) is None
    assert first_divergence(main, more_effort) == Divergence(
        SETTINGS_CHANGED, None, ("reasoning_effort",)
    )
    # Omitted settings count as absent, not as distinct sentinel objects.
    assert no_reasoning == _fingerprint_create_kwargs(_responses_create_kwargs(ModelSettings()))
    assert first_divergence(main, no_reasoning) == Divergence(
        SETTINGS_CHANGED, None, ("reasoning_effort",)
    )


def _snapshot_fingerprint(snapshot):
    return fingerprint_request(
        tools=snapshot.tools(),
        instructions=snapshot.instructions,
        settings=snapshot.settings(),
        input_items=snapshot.input_items(),
    )


@pytest.mark.parametrize("lane", ["main", "side_job", "auxiliary"])
def test_a_request_snapshot_is_the_comparison_object_of_its_lane(lane):
    # Design 4.5 and 8: snapshots and diagnostics share owners and lanes.
    caps = resolve_cache_capabilities(
        transport="native_responses", model="gpt-5.6", provider="openai"
    )
    rendered = render_responses_kwargs(
        _responses_create_kwargs(ModelSettings()),
        caps,
        PromptLayout((PROJECT_CONTEXT,)),
        None,
        lane=lane,
        one_shot=lane == "auxiliary",
        side_job_cold=False,
        cache_key=session_prompt_cache_key("s1"),
    )
    snapshot = responses_request_snapshot(rendered, lane=lane, sent_at=1.0)
    sent = _fingerprint_create_kwargs(rendered.create_kwargs)
    tracker = PrefixTracker()
    tracker.record(sent, owner="s1", lane=lane)

    record = tracker.record(_snapshot_fingerprint(snapshot), owner="s1", lane=snapshot.lane)

    # The snapshot keeps the rendered request's prefix without its markers.
    assert _snapshot_fingerprint(snapshot) == sent
    assert record.compared and record.divergence is None


@pytest.mark.parametrize("event", PREFIX_EVENTS)
def test_divergences_after_declared_events_are_classified_as_declared(event):
    tracker = PrefixTracker()
    tracker.record(fingerprint(), owner="s1", lane="main")

    compacted = [user("<summary>Fixed f() in a.py.</summary>"), user("Thanks, now run the tests")]
    record = tracker.record(fingerprint(compacted), owner="s1", lane="main", event=event)

    assert record.event == event
    assert record.divergence == Divergence(INPUT_CHANGED, 0)
    assert record.classification == DECLARED_EVENT
    assert tracker.counts == PrefixCounts(requests=2, compared=1, declared_event=1)


def test_divergences_without_a_declared_event_are_unexpected():
    tracker = PrefixTracker()
    tracker.record(fingerprint(), owner="s1", lane="main")

    record = tracker.record(fingerprint(tools=TOOLS[:2]), owner="s1", lane="main")

    assert record.event is None
    assert record.divergence == Divergence(TOOLS_CHANGED, 2)
    assert record.classification == UNEXPECTED
    assert tracker.counts == PrefixCounts(requests=2, compared=1, unexpected=1)


def test_a_declared_event_without_a_divergence_is_not_classified():
    tracker = PrefixTracker()
    tracker.record(fingerprint(), owner="s1", lane="main")

    # For example, /effort rebuilding an agent whose requests stay the same (X08).
    record = tracker.record(fingerprint(), owner="s1", lane="main", event="agent_rebuild")

    assert record.event == "agent_rebuild"
    assert record.divergence is None
    assert record.classification is None
    assert tracker.counts == PrefixCounts(requests=2, compared=1)


def test_owners_and_lanes_are_compared_separately():
    tracker = PrefixTracker()
    explore = [user("Explore the repo")]
    tracker.record(fingerprint(HISTORY[:1]), owner="s1", lane="main")
    tracker.record(
        fingerprint([user("Title this session")], tools=[]), owner="s1", lane="auxiliary"
    )
    tracker.record(fingerprint(explore), owner="child", lane="main")

    main = tracker.record(fingerprint(HISTORY[:3]), owner="s1", lane="main")
    child = tracker.record(fingerprint([*explore, reply("Found it")]), owner="child", lane="main")
    first_side_job = tracker.record(fingerprint(), owner="s1", lane="side_job")

    assert main.compared and main.divergence is None
    assert child.compared and child.divergence is None
    assert not first_side_job.compared
    assert [(record.owner, record.lane) for record in tracker.recent] == [
        ("s1", "main"),
        ("s1", "auxiliary"),
        ("child", "main"),
        ("s1", "main"),
        ("child", "main"),
        ("s1", "side_job"),
    ]


def test_a_side_job_is_compared_with_the_snapshot_it_was_built_on():
    tracker = PrefixTracker()
    snapshot = fingerprint()
    tracker.record(snapshot, owner="s1", lane="main")
    summary_request = [*HISTORY, user("Summarize the conversation in <summary> tags.")]

    same_prefix = tracker.record(
        fingerprint(summary_request, settings={**SETTINGS, "max_output_tokens": 8_192}),
        owner="s1",
        lane="side_job",
        baseline=snapshot,
    )
    # Design 7.2.1 point 4: keep the snapshot's tool_choice.
    changed_tool_choice = tracker.record(
        fingerprint(summary_request, settings={**SETTINGS, "tool_choice": "none"}),
        owner="s1",
        lane="side_job",
        baseline=snapshot,
    )
    next_main = tracker.record(fingerprint([*HISTORY, user("More")]), owner="s1", lane="main")

    assert same_prefix.compared and same_prefix.divergence is None
    assert changed_tool_choice.divergence == Divergence(SETTINGS_CHANGED, None, ("tool_choice",))
    assert changed_tool_choice.classification == UNEXPECTED
    # Side jobs never become the main lane's baseline.
    assert next_main.divergence is None


def test_the_ring_is_bounded_and_counts_survive_eviction():
    tracker = PrefixTracker()
    total = MAX_DIAGNOSTICS + 40

    for count in range(1, total + 1):
        # A new first item each time, so every compared request diverges.
        items = [user(f"request {count}"), *[user("more")] * (count - 1)]
        tracker.record(fingerprint(items), owner="s1", lane="main")

    recent = tracker.recent
    assert MAX_DIAGNOSTICS == 128
    assert [record.input_count for record in recent] == list(
        range(total - MAX_DIAGNOSTICS + 1, total + 1)
    )
    assert all(record.classification == UNEXPECTED for record in recent)
    assert tracker.counts == PrefixCounts(requests=total, compared=total - 1, unexpected=total - 1)


def test_baselines_are_bounded_and_can_be_forgotten():
    tracker = PrefixTracker()
    for owner in range(MAX_BASELINES + 1):
        tracker.record(fingerprint(HISTORY[:1]), owner=f"s{owner}", lane="main")

    evicted = tracker.record(fingerprint(HISTORY[:3]), owner="s0", lane="main")
    kept = tracker.record(fingerprint(HISTORY[:3]), owner=f"s{MAX_BASELINES}", lane="main")
    tracker.forget(f"s{MAX_BASELINES}")
    forgotten = tracker.record(fingerprint(HISTORY), owner=f"s{MAX_BASELINES}", lane="main")

    assert not evicted.compared
    assert kept.compared and kept.divergence is None
    assert not forgotten.compared


SECRETS = (
    "SECRET-tool-description",
    "SECRET-system-text",
    "SECRET-user-message",
    "SECRET-tool-output",
    "SECRET-model",
    "sk-SECRET-key",
)
_HEX_DIGEST = re.compile(r"[0-9a-f]{32}")


def test_records_and_fingerprints_store_no_request_content():
    tracker = PrefixTracker()
    tools = [_tool("read_file", "SECRET-tool-description", "path")]
    settings = {
        "model": "SECRET-model",
        "tool_choice": "auto",
        "api_key": "sk-SECRET-key",
        "extra_headers": {"Authorization": "Bearer sk-SECRET-key"},
    }
    first = fingerprint(
        [user("SECRET-user-message")],
        tools=tools,
        instructions="SECRET-system-text",
        settings=settings,
    )
    second = fingerprint(
        [user("SECRET-user-message"), call("c1", "a.py"), result("c1", "SECRET-tool-output")],
        tools=[],
        instructions="SECRET-system-text",
        settings=settings,
    )
    tracker.record(first, owner="s1", lane="main")
    tracker.record(second, owner="s1", lane="main", event="agent_rebuild")

    stored = repr(tracker.recent) + json.dumps(
        [dataclasses.asdict(record) for record in tracker.recent]
    )
    stored += repr(first) + repr(second)
    assert not [secret for secret in SECRETS if secret in stored]
    assert {field.name for field in dataclasses.fields(PrefixDiagnostic)} == {
        "owner",
        "lane",
        "tools_digest",
        "system_digest",
        "settings_digest",
        "input_digest",
        "input_count",
        "compared",
        "event",
        "divergence",
        "classification",
    }
    for record in tracker.recent:
        for field in ("tools_digest", "system_digest", "settings_digest", "input_digest"):
            assert _HEX_DIGEST.fullmatch(getattr(record, field))
    assert tracker.recent[-1].divergence == Divergence(TOOLS_CHANGED, 0)


@pytest.mark.parametrize(
    "kwargs",
    [{"lane": "subagent"}, {"lane": "main", "event": "resume"}],
)
def test_unknown_lanes_and_events_are_rejected(kwargs):
    tracker = PrefixTracker()

    with pytest.raises(ValueError, match="Unknown prefix"):
        tracker.record(fingerprint(), owner="s1", **kwargs)
    assert tracker.recent == ()


def test_values_that_are_not_json_data_are_rejected():
    with pytest.raises(TypeError, match="object"):
        fingerprint([{"role": "user", "content": object()}])

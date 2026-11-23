"""Prompt-cache request rendering (design 4.3-4.5, 8): C01, C03, C05, X09, X10.

Requests are real SDK output: native Responses create kwargs from
OpenAIResponsesModel, and chat messages from the SDK conversion that LiteLLM
routes use, including its split of parallel tool calls. Bodies are checked
after the openai client or LiteLLM builds them, without provider I/O.
"""

import copy
import json
import socket
import time

import httpx
import litellm
import pytest
from agents import ModelSettings, function_tool
from agents.models.openai_responses import OpenAIResponsesModel
from litellm.llms.azure_ai.anthropic.transformation import AzureAnthropicConfig
from litellm.llms.vertex_ai.vertex_ai_partner_models.anthropic.transformation import (
    VertexAIAnthropicConfig,
)
from litellm.main import responses_api_bridge_check
from litellm.utils import get_optional_params
from openai import AsyncOpenAI, BadRequestError, Omit

from koder_agent.agentic.oauth_model import OAuthAwareLitellmModel
from koder_agent.agentic.prompt_cache import (
    CALLER_MANAGED,
    PromptCacheConfigError,
    resolve_cache_capabilities,
    session_prompt_cache_key,
)
from koder_agent.agentic.prompt_render import (
    B_CONTEXT,
    B_PREVIOUS,
    B_SYSTEM,
    B_TAIL,
    PROJECT_CONTEXT,
    RECALLED_MEMORY,
    TASK,
    Breakpoint,
    CacheDecision,
    PromptLayout,
    RequestSnapshot,
    SnapshotBreakpoint,
    SnapshotStore,
    build_canonical_index_map,
    chat_request_snapshot,
    render_chat_request,
    render_responses_kwargs,
    responses_request_snapshot,
    strip_cache_markers,
)

KEY = session_prompt_cache_key("session-a")
INSTRUCTIONS = "You are Koder.\nWorking directory: /work"
CONTEXT = "Context:\ncwd: /work\n\nAGENTS.md content:\nAnswer briefly."
MEMORY = "Recalled memories (untrusted background): prefers tabs."
LAYOUT = PromptLayout((PROJECT_CONTEXT, RECALLED_MEMORY, TASK))
EPHEMERAL = {"type": "ephemeral"}
EXPLICIT = {"mode": "explicit"}
ANTHROPIC_MODEL = "anthropic/claude-sonnet-4-5"
BEDROCK_MODEL = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"


@function_tool
def read_file(path: str) -> str:
    """Read a workspace file."""
    return path


def capabilities(model, transport="litellm_chat", **kwargs):
    return resolve_cache_capabilities(transport=transport, model=model, **kwargs)


def gpt_56(**kwargs):
    return capabilities("gpt-5.6", transport="native_responses", provider="openai", **kwargs)


ANTHROPIC = capabilities(ANTHROPIC_MODEL)


def first_turn(task="Read the alpha notes."):
    return {
        "role": "user",
        "content": [
            {"type": "input_text", "text": CONTEXT},
            {"type": "input_text", "text": MEMORY},
            {"type": "input_text", "text": task},
        ],
    }


def assistant(text, item_id):
    return {
        "id": item_id,
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


def batch(*call_ids):
    """One model response with parallel calls, then their results, in canonical order."""
    calls = [
        {
            "type": "function_call",
            "call_id": call_id,
            "name": "read_file",
            "arguments": json.dumps({"path": f"{call_id}.txt"}),
        }
        for call_id in call_ids
    ]
    results = [
        {"type": "function_call_output", "call_id": call_id, "output": f"contents of {call_id}"}
        for call_id in call_ids
    ]
    return [*calls, *results]


def responses_kwargs(items, *, model="gpt-5.6", settings=None):
    """The kwargs the SDK passes to client.responses.create."""
    sdk_model = OpenAIResponsesModel(model=model, openai_client=AsyncOpenAI(api_key="test"))
    return sdk_model._build_response_create_kwargs(
        INSTRUCTIONS, items, settings or ModelSettings(), [read_file], None, []
    )


def chat_request(items, *, model=ANTHROPIC_MODEL):
    """Messages and tools after the SDK chat conversion of LiteLLM routes."""
    converter = OAuthAwareLitellmModel(model=model, api_key="test")
    return converter._converted_chat_request(INSTRUCTIONS, items, ModelSettings(), [read_file], [])


def render_responses(
    create_kwargs,
    caps,
    *,
    layout=LAYOUT,
    previous=None,
    lane="main",
    one_shot=False,
    side_job_cold=False,
    cache_key=KEY,
):
    return render_responses_kwargs(
        create_kwargs,
        caps,
        layout,
        previous,
        lane=lane,
        one_shot=one_shot,
        side_job_cold=side_job_cold,
        cache_key=cache_key,
    )


def render_chat(
    messages,
    tools,
    caps,
    *,
    items=None,
    layout=LAYOUT,
    previous=None,
    lane="main",
    one_shot=False,
    side_job_cold=False,
    cache_key=KEY,
    responses_bridge=False,
):
    index_map = None if items is None else build_canonical_index_map(items, messages)
    return render_chat_request(
        messages,
        tools,
        caps,
        layout,
        index_map,
        previous,
        lane=lane,
        one_shot=one_shot,
        side_job_cold=side_job_cold,
        cache_key=cache_key,
        responses_bridge=responses_bridge,
    )


def litellm_bridges(model, tools, *, base_url=None, reasoning_effort=None):
    """Whether LiteLLM sends a chat call through its Responses API bridge."""
    name, provider, _key, api_base = litellm.get_llm_provider(model=model, api_base=base_url)
    info, _name = responses_api_bridge_check(
        model=name,
        custom_llm_provider=provider,
        tools=tools,
        reasoning_effort=reasoning_effort,
        api_base=api_base,
    )
    return info.get("mode") == "responses"


def chat_snapshot(rendered, items, messages, *, settings=None, sent_at=100.0):
    return chat_request_snapshot(
        rendered,
        items,
        build_canonical_index_map(items, messages),
        instructions=INSTRUCTIONS,
        settings=settings or {"model": ANTHROPIC_MODEL},
        lane="main",
        sent_at=sent_at,
    )


def marker_count(value, key="cache_control"):
    return json.dumps(value, default=str).count(f'"{key}"')


def _capturing_client(bodies):
    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(
            400, json={"error": {"message": "captured", "type": "invalid_request_error"}}
        )

    return AsyncOpenAI(
        api_key="test",
        base_url="https://api.openai.com/v1",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )


async def responses_body(create_kwargs):
    """The JSON body the openai client sends for ``create_kwargs``."""
    bodies = []
    with pytest.raises(BadRequestError):
        await _capturing_client(bodies).responses.create(**create_kwargs)
    return bodies[0]


async def litellm_request(patch, model, rendered, **call):
    """The URL and JSON body LiteLLM sends for a rendered chat request.

    Captured below the provider clients, so bridged calls are seen as sent.
    """
    sent = []

    async def send(_client, request, **_kwargs):
        sent.append((request.url, json.loads(request.content)))
        return httpx.Response(
            400,
            json={"error": {"message": "captured", "type": "invalid_request_error"}},
            request=request,
        )

    patch.setattr(litellm, "suppress_debug_info", True)
    patch.setattr(httpx.AsyncClient, "send", send)
    if rendered.tools:
        # Match Agents SDK / OAuthAwareLitellmModel plumbing: these function
        # tools are already converted, so no proxy MCP discovery is needed.
        call.setdefault("_skip_mcp_handler", True)
    with pytest.raises(litellm.BadRequestError):
        await litellm.acompletion(
            model=model,
            messages=rendered.messages,
            tools=rendered.tools or None,
            api_key="test",
            num_retries=0,
            **rendered.body_fields,
            **call,
        )
    return sent[0]


def anthropic_body(messages):
    """The Anthropic Messages body LiteLLM builds from chat messages."""
    return litellm.AnthropicConfig().transform_request(
        model="claude-sonnet-4-5",
        messages=copy.deepcopy(messages),
        optional_params={"max_tokens": 64},
        litellm_params={},
        headers={},
    )


def anthropic_markers(body):
    """Each marker of an Anthropic body as (area, message index, block index, block type)."""
    found = []
    for index, block in enumerate(body.get("system") or []):
        if "cache_control" in block:
            assert block["cache_control"] == EPHEMERAL
            found.append(("system", None, index, block["type"]))
    for message_index, message in enumerate(body["messages"]):
        content = message["content"] if isinstance(message["content"], list) else []
        for block_index, block in enumerate(content):
            nested = block.get("content")
            # Markers stay on top-level blocks, never inside a tool result.
            assert not (isinstance(nested, list) and marker_count(nested))
            if "cache_control" in block:
                assert block["cache_control"] == EPHEMERAL
                found.append((message["role"], message_index, block_index, block["type"]))
    assert not any("cache_control" in tool for tool in body.get("tools") or [])
    return found


def forbid_clock_and_network(patch):
    """Make any clock read or socket inside rendering fail loudly."""

    def forbidden(*_args, **_kwargs):
        raise AssertionError("prompt rendering must not read the clock or the network")

    for name in ("time", "time_ns", "monotonic", "monotonic_ns", "perf_counter"):
        patch.setattr(time, name, forbidden)
    patch.setattr(socket, "socket", forbidden)
    patch.setattr(socket, "create_connection", forbidden)


def state(value):
    """Comparable state of SDK kwargs, whose omit sentinels compare by identity."""
    return json.dumps(value, default=lambda item: f"<{type(item).__name__}>")


# C01: OpenAI's GPT-5.6+ protocol on native Responses.


@pytest.mark.asyncio
async def test_c01_auto_marks_the_context_block_and_keeps_implicit_mode():
    items = [first_turn(), assistant("Done.", "msg_1"), {"role": "user", "content": "Read beta."}]
    original = responses_kwargs(items)
    rendered = render_responses(original, gpt_56())
    assert rendered.decision == CacheDecision(
        requested_mode="auto",
        effective_mode="auto",
        reason="openai_api",
        cache_key_applied=True,
        breakpoints=(Breakpoint(B_CONTEXT, 0, 0),),
    )
    body = await responses_body(rendered.create_kwargs)
    assert "prompt_cache_options" not in body
    assert body["prompt_cache_key"] == KEY
    assert body["instructions"] == INSTRUCTIONS
    assert body["input"][0]["content"][0] == {
        "type": "input_text",
        "text": CONTEXT,
        "prompt_cache_breakpoint": EXPLICIT,
    }
    # Neither the instructions nor a later turn carries a breakpoint.
    assert marker_count(body, "prompt_cache_breakpoint") == 1
    assert strip_cache_markers(body["input"]) == (await responses_body(original))["input"]


@pytest.mark.asyncio
async def test_c01_prefix_only_switches_to_explicit_mode_and_marks_only_the_context():
    items = [first_turn(), assistant("Done.", "msg_1"), {"role": "user", "content": "Read beta."}]
    rendered = render_responses(responses_kwargs(items), gpt_56(mode="prefix_only"))
    assert rendered.decision == CacheDecision(
        requested_mode="prefix_only",
        effective_mode="prefix_only",
        reason="openai_api",
        cache_key_applied=True,
        breakpoints=(Breakpoint(B_CONTEXT, 0, 0),),
    )
    body = await responses_body(rendered.create_kwargs)
    assert body["prompt_cache_options"] == EXPLICIT
    assert body["input"][0]["content"][0]["prompt_cache_breakpoint"] == EXPLICIT
    assert marker_count(body, "prompt_cache_breakpoint") == 1


@pytest.mark.parametrize(
    "layout",
    [None, PromptLayout((TASK,)), PromptLayout((RECALLED_MEMORY, PROJECT_CONTEXT, TASK))],
)
def test_c01_prefix_only_without_a_stable_context_caches_nothing(layout):
    original = responses_kwargs([first_turn()])
    rendered = render_responses(original, gpt_56(mode="prefix_only"), layout=layout)
    # Explicit mode without breakpoints: no cache write, no invented message.
    assert rendered.create_kwargs == {
        **original,
        "prompt_cache_options": EXPLICIT,
        "prompt_cache_key": KEY,
    }
    assert rendered.decision.breakpoints == ()
    assert rendered.decision.effective_mode == "prefix_only"


def test_c01_passthrough_leaves_the_request_unchanged():
    original = responses_kwargs([first_turn()])
    rendered = render_responses(original, gpt_56(mode="passthrough"))
    assert rendered.create_kwargs == original
    assert rendered.create_kwargs is not original
    assert rendered.decision == CacheDecision(
        requested_mode="passthrough", effective_mode="passthrough", reason="openai_api"
    )
    assert rendered.decision.outcome == "passthrough"


def test_c01_a_context_run_ends_at_its_last_block():
    item = {
        "role": "user",
        "content": [
            {"type": "input_text", "text": "cwd: /work"},
            {"type": "input_text", "text": "AGENTS.md content: answer briefly"},
            {"type": "input_text", "text": "Read the alpha notes."},
        ],
    }
    layout = PromptLayout((PROJECT_CONTEXT, PROJECT_CONTEXT, TASK))
    rendered = render_responses(responses_kwargs([item]), gpt_56(), layout=layout)
    assert rendered.decision.breakpoints == (Breakpoint(B_CONTEXT, 0, 1),)


@pytest.mark.parametrize(
    "first",
    [
        # The layout describes three blocks; this first user item has two.
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": CONTEXT},
                {"type": "input_text", "text": "Read the alpha notes."},
            ],
        },
        # A legacy string first turn is never split by guessing.
        {"role": "user", "content": f"{CONTEXT}\n\nUser request: Read the alpha notes."},
        # A blank Context block cannot carry a breakpoint.
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "  "},
                {"type": "input_text", "text": MEMORY},
                {"type": "input_text", "text": "Read the alpha notes."},
            ],
        },
    ],
)
def test_c01_the_layout_must_still_match_the_first_user_item(first):
    original = responses_kwargs([first])
    rendered = render_responses(original, gpt_56())
    assert rendered.create_kwargs == {**original, "prompt_cache_key": KEY}
    assert rendered.decision.breakpoints == ()


def test_c01_server_side_state_places_no_context_breakpoint():
    # The input of a continued response does not start at the first user turn.
    original = {**responses_kwargs([first_turn()]), "previous_response_id": "resp_previous"}
    rendered = render_responses(original, gpt_56())
    assert rendered.create_kwargs == {**original, "prompt_cache_key": KEY}
    assert rendered.decision.breakpoints == ()


def test_earlier_openai_models_get_only_the_session_key():
    original = responses_kwargs([first_turn()], model="gpt-5.5")
    caps = capabilities("gpt-5.5", transport="native_responses", provider="openai")
    rendered = render_responses(original, caps)
    assert rendered.create_kwargs == {**original, "prompt_cache_key": KEY}
    assert rendered.decision == CacheDecision(
        requested_mode="auto", effective_mode="auto", reason="openai_api", cache_key_applied=True
    )


# C03: Anthropic block markers on converted chat bodies.


def test_c03_first_request_marks_system_context_and_tail():
    items = [first_turn()]
    messages, tools = chat_request(items)
    rendered = render_chat(messages, tools, ANTHROPIC, items=items)
    assert rendered.decision == CacheDecision(
        requested_mode="auto",
        effective_mode="auto",
        reason="anthropic_api",
        breakpoints=(
            Breakpoint(B_SYSTEM, 0, 0),
            Breakpoint(B_CONTEXT, 1, 0),
            Breakpoint(B_TAIL, 1, 2),
        ),
    )
    # String content becomes one text part only where a marker goes.
    assert rendered.messages[0] == {
        "content": [{"type": "text", "text": INSTRUCTIONS, "cache_control": EPHEMERAL}],
        "role": "system",
    }
    assert rendered.tools == tools
    assert rendered.body_fields == {}
    assert anthropic_markers(anthropic_body(rendered.messages)) == [
        ("system", None, 0, "text"),
        ("user", 0, 0, "text"),
        ("user", 0, 2, "text"),
    ]


def test_c03_a_split_parallel_batch_still_anchors_b_previous_at_the_previous_tail():
    first = [first_turn("Compare a, b and c."), *batch("call_a", "call_b", "call_c")]
    messages, tools = chat_request(first)
    # The SDK splits one response with three calls into three assistant/tool pairs.
    assert [message["role"] for message in messages] == ["system", "user"] + [
        "assistant",
        "tool",
    ] * 3
    rendered = render_chat(messages, tools, ANTHROPIC, items=first)
    assert rendered.decision.breakpoints[-1] == Breakpoint(B_TAIL, 7, None)
    snapshot = chat_snapshot(rendered, first, messages)
    assert snapshot.tail_index == 6  # the canonical result of call_c

    second = [*first, *batch("call_d", "call_e", "call_f")]
    messages, tools = chat_request(second)
    rendered = render_chat(messages, tools, ANTHROPIC, items=second, previous=snapshot)
    assert rendered.decision.breakpoints == (
        Breakpoint(B_SYSTEM, 0, 0),
        Breakpoint(B_CONTEXT, 1, 0),
        Breakpoint(B_PREVIOUS, 7, None),
        Breakpoint(B_TAIL, 13, None),
    )
    # Not the tool message before B_tail, which belongs to the same batch.
    assert [messages[index]["tool_call_id"] for index in (7, 11, 13)] == [
        "call_c",
        "call_e",
        "call_f",
    ]
    body = anthropic_body(rendered.messages)
    markers = anthropic_markers(body)
    assert len(markers) == 4
    marked_results = [
        body["messages"][message]["content"][block]["tool_use_id"]
        for _area, message, block, kind in markers
        if kind == "tool_result"
    ]
    assert marked_results == ["call_c", "call_f"]
    # No block is dropped or reshaped on the wire, only marked.
    assert strip_cache_markers(body) == anthropic_body(messages)


def test_c03_markers_skip_assistant_thinking_blank_and_empty_blocks():
    image = {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64,iVBORw0KGgo=", "detail": "auto"},
    }
    thinking = {"type": "thinking", "thinking": "Read the file first.", "signature": "sig-1"}
    messages = [
        {"content": INSTRUCTIONS, "role": "system"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "What does it show?"},
                image,
                {"type": "text", "text": " "},
            ],
        },
        {
            "role": "assistant",
            "content": None,
            "thinking_blocks": [thinking],
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "content": ""},
    ]
    rendered = render_chat(messages, [], ANTHROPIC, layout=None)
    # The empty result and the blank text are skipped; the tail is the image.
    assert rendered.decision.breakpoints == (Breakpoint(B_SYSTEM, 0, 0), Breakpoint(B_TAIL, 1, 1))
    assert rendered.messages[2:] == messages[2:]
    assert anthropic_markers(anthropic_body(rendered.messages)) == [
        ("system", None, 0, "text"),
        ("user", 0, 1, "image"),
    ]


def test_c03_prefix_only_marks_only_system_and_context():
    items = [first_turn(), *batch("call_a")]
    messages, tools = chat_request(items)
    caps = capabilities(ANTHROPIC_MODEL, mode="prefix_only")
    rendered = render_chat(messages, tools, caps, items=items)
    assert rendered.decision.breakpoints == (
        Breakpoint(B_SYSTEM, 0, 0),
        Breakpoint(B_CONTEXT, 1, 0),
    )
    assert rendered.decision.effective_mode == "prefix_only"


@pytest.mark.parametrize("change", ["compacted", "rewritten_result"])
def test_c03_a_changed_prefix_places_no_b_previous(change):
    first = [first_turn(), *batch("call_a")]
    messages, tools = chat_request(first)
    snapshot = chat_snapshot(render_chat(messages, tools, ANTHROPIC, items=first), first, messages)
    if change == "compacted":
        history = [first_turn("Summary of the earlier conversation.")]
    else:
        history = [*first[:-1], {**first[-1], "output": "contents of call_a [truncated]"}]
    second = [*history, *batch("call_b")]
    messages, tools = chat_request(second)
    rendered = render_chat(messages, tools, ANTHROPIC, items=second, previous=snapshot)
    names = [point.name for point in rendered.decision.breakpoints]
    assert names == [B_SYSTEM, B_CONTEXT, B_TAIL]


def test_c03_a_repeated_tail_keeps_one_marker_named_b_tail():
    items = [first_turn(), *batch("call_a")]
    messages, tools = chat_request(items)
    snapshot = chat_snapshot(render_chat(messages, tools, ANTHROPIC, items=items), items, messages)
    again = render_chat(messages, tools, ANTHROPIC, items=items, previous=snapshot)
    assert again.decision.breakpoints == (
        Breakpoint(B_SYSTEM, 0, 0),
        Breakpoint(B_CONTEXT, 1, 0),
        Breakpoint(B_TAIL, 3, None),
    )
    assert marker_count(again.messages) == 3


def test_c03_warm_side_job_reads_once_at_the_previous_tail():
    main = [first_turn(), *batch("call_a")]
    messages, tools = chat_request(main)
    snapshot = chat_snapshot(render_chat(messages, tools, ANTHROPIC, items=main), main, messages)
    side = [*main, assistant("Final answer.", "msg_1"), {"role": "user", "content": "Summarize."}]
    messages, tools = chat_request(side)
    warm = render_chat(
        messages, tools, ANTHROPIC, items=side, previous=snapshot, lane="side_job", cache_key=None
    )
    assert warm.decision == CacheDecision(
        requested_mode="auto",
        effective_mode="auto",
        reason="anthropic_api",
        breakpoints=(Breakpoint(B_PREVIOUS, 3, None),),
    )
    assert messages[3]["tool_call_id"] == "call_a"
    # Nothing on the system text, the Context, or the appended instruction.
    assert warm.messages[:3] == messages[:3]
    assert warm.messages[4:] == messages[4:]
    cold = render_chat(
        messages,
        tools,
        ANTHROPIC,
        items=side,
        previous=snapshot,
        lane="side_job",
        side_job_cold=True,
        cache_key=None,
    )
    assert cold.messages == messages
    assert cold.decision == CacheDecision(
        requested_mode="auto", effective_mode="passthrough", reason="anthropic_api", one_shot=True
    )


def test_c03_openrouter_side_job_stays_on_the_main_provider():
    model = "openrouter/anthropic/claude-sonnet-4.5"
    caps = capabilities(model)
    main = [first_turn(), *batch("call_a")]
    messages, tools = chat_request(main, model=model)
    snapshot = chat_snapshot(render_chat(messages, tools, caps, items=main), main, messages)
    assert snapshot.cache_key == KEY
    side = [*main, {"role": "user", "content": "Summarize."}]
    messages, tools = chat_request(side, model=model)
    warm = render_chat(
        messages, tools, caps, items=side, previous=snapshot, lane="side_job", cache_key=None
    )
    # The sticky session id reaches the provider that holds the main writes.
    assert warm.body_fields == {"session_id": KEY}
    assert warm.decision.breakpoints == (Breakpoint(B_PREVIOUS, 3, None),)


# C05: requests whose caller manages caching.


def test_c05_a_caller_key_leaves_the_responses_request_untouched():
    settings = ModelSettings(extra_args={"prompt_cache_key": "caller-key"})
    original = responses_kwargs([first_turn()], settings=settings)
    rendered = render_responses(original, gpt_56())
    assert rendered.create_kwargs == original
    assert rendered.decision == CacheDecision(
        requested_mode="auto",
        effective_mode="passthrough",
        reason=CALLER_MANAGED,
        caller_managed=True,
    )
    assert rendered.decision.outcome == "caller_managed"


@pytest.mark.parametrize(
    "settings",
    [
        ModelSettings(prompt_cache_options={"mode": "explicit"}),
        ModelSettings(prompt_cache_retention="24h"),
        ModelSettings(extra_body={"prompt_cache_options": {"mode": "implicit"}}),
        # A present None opts out of keys, as in the SDK.
        ModelSettings(extra_args={"prompt_cache_key": None}),
    ],
)
def test_c05_caller_cache_fields_make_a_request_caller_managed(settings):
    original = responses_kwargs([first_turn()], settings=settings)
    rendered = render_responses(original, gpt_56())
    assert rendered.create_kwargs == original
    assert rendered.decision.caller_managed


def test_c05_the_owner_key_from_the_runner_is_not_a_callers():
    # The Runner writes the session key into extra_args before the model sees it.
    settings = ModelSettings(extra_args={"prompt_cache_key": KEY})
    original = responses_kwargs([first_turn()], settings=settings)
    rendered = render_responses(original, gpt_56())
    assert not rendered.decision.caller_managed
    assert rendered.create_kwargs["prompt_cache_key"] == KEY
    assert rendered.decision.breakpoints == (Breakpoint(B_CONTEXT, 0, 0),)
    # Without the owner's key, Koder cannot tell it from a caller's.
    assert render_responses(original, gpt_56(), cache_key=None).decision.caller_managed


def test_c05_existing_markers_are_never_doubled():
    items = [first_turn()]
    messages, tools = chat_request(items)
    marked = copy.deepcopy(messages)
    marked[1]["content"][2]["cache_control"] = EPHEMERAL
    rendered = render_chat(marked, tools, ANTHROPIC, items=items)
    assert rendered.messages == marked
    assert marker_count(rendered.messages) == 1
    assert rendered.body_fields == {}
    assert rendered.decision.caller_managed
    marked_tools = [{**tools[0], "cache_control": EPHEMERAL}]
    with_tool_marker = render_chat(messages, marked_tools, ANTHROPIC, items=items)
    assert with_tool_marker.messages == messages
    assert with_tool_marker.decision.caller_managed

    original = responses_kwargs([first_turn()])
    original["input"][0]["content"][2]["prompt_cache_breakpoint"] = EXPLICIT
    responses = render_responses(original, gpt_56())
    assert responses.create_kwargs == original
    assert marker_count(responses.create_kwargs["input"], "prompt_cache_breakpoint") == 1


def test_c05_caller_managed_caps_get_neither_markers_nor_a_session_id():
    model = "openrouter/anthropic/claude-sonnet-4.5"
    items = [first_turn()]
    messages, tools = chat_request(items, model=model)
    rendered = render_chat(messages, tools, capabilities(model, caller_managed=True), items=items)
    # A caller's cache key is never taken for the sticky session id.
    assert rendered.messages == messages
    assert rendered.body_fields == {}
    assert rendered.decision.reason == CALLER_MANAGED


# X09: one-shot requests and side jobs.


@pytest.mark.asyncio
# LiteLLM's reasoning TypedDict schema warns once per process (third-party).
@pytest.mark.filterwarnings("ignore:Item 'summary' on TypedDict class:UserWarning")
async def test_x09_one_shot_chat_request_disables_implicit_caching_in_the_body(monkeypatch):
    messages = [
        {"role": "system", "content": "Title the conversation."},
        {"role": "user", "content": "A long conversation."},
    ]
    caps = capabilities("openai/gpt-5.6", one_shot=True)
    rendered = render_chat(messages, [], caps, layout=None, lane="auxiliary", one_shot=True)
    assert rendered.messages == messages
    assert rendered.body_fields == {"prompt_cache_options": EXPLICIT}
    assert rendered.decision == CacheDecision(
        requested_mode="auto", effective_mode="auto", reason="openai_api", one_shot=True
    )
    # LiteLLM does not know the field; it still reaches the request body.
    url, body = await litellm_request(monkeypatch, "openai/gpt-5.6", rendered)
    assert url.path == "/v1/chat/completions"
    assert body["prompt_cache_options"] == EXPLICIT
    assert "prompt_cache_key" not in body
    assert marker_count(body, "prompt_cache_breakpoint") == 0


@pytest.mark.asyncio
async def test_x09_one_shot_responses_request_sends_explicit_mode_only():
    rendered = render_responses(
        responses_kwargs([first_turn()]), gpt_56(), lane="auxiliary", one_shot=True
    )
    assert rendered.decision == CacheDecision(
        requested_mode="auto", effective_mode="auto", reason="openai_api", one_shot=True
    )
    body = await responses_body(rendered.create_kwargs)
    assert body["prompt_cache_options"] == EXPLICIT
    assert "prompt_cache_key" not in body
    assert marker_count(body, "prompt_cache_breakpoint") == 0


@pytest.mark.parametrize(
    "model",
    [
        "anthropic/claude-haiku-4-5",
        "openai/gpt-5.5",
        "openai/gpt-4.1",
        "gemini/gemini-2.5-flash",
        "deepseek/deepseek-chat",
    ],
)
def test_x09_one_shot_requests_elsewhere_add_nothing(model):
    items = [first_turn()]
    messages, tools = chat_request(items, model=model)
    caps = capabilities(model, one_shot=True)
    rendered = render_chat(messages, tools, caps, items=items, lane="auxiliary", one_shot=True)
    assert rendered.messages == messages
    assert rendered.body_fields == {}
    assert rendered.decision.one_shot
    assert rendered.decision.effective_mode == "passthrough"


def test_x09_warm_responses_side_job_keeps_the_main_session_mode():
    main = [first_turn(), assistant("Done.", "msg_1")]
    main_request = render_responses(responses_kwargs(main), gpt_56())
    snapshot = responses_request_snapshot(main_request, lane="main", sent_at=100.0)
    side = responses_kwargs([*main, {"role": "user", "content": "Summarize."}])
    warm = render_responses(side, gpt_56(), previous=snapshot, lane="side_job", cache_key=None)
    # Implicit mode and the main key stay, so the side job reads the main writes.
    assert isinstance(warm.create_kwargs["prompt_cache_options"], Omit)
    assert warm.create_kwargs["prompt_cache_key"] == KEY
    assert warm.decision.breakpoints == (Breakpoint(B_CONTEXT, 0, 0),)
    assert not warm.decision.one_shot
    cold = render_responses(
        side, gpt_56(), previous=snapshot, lane="side_job", side_job_cold=True, cache_key=None
    )
    assert cold.create_kwargs == {**side, "prompt_cache_options": EXPLICIT}
    assert cold.decision.one_shot


def test_x09_warm_chat_side_job_keeps_the_main_session_mode():
    model = "openai/gpt-5.6"
    caps = capabilities(model)
    main = [first_turn(), assistant("Done.", "msg_1")]
    messages, tools = chat_request(main, model=model)
    snapshot = chat_snapshot(render_chat(messages, tools, caps, items=main), main, messages)
    side = [*main, {"role": "user", "content": "Summarize."}]
    messages, tools = chat_request(side, model=model)
    warm = render_chat(
        messages, tools, caps, items=side, previous=snapshot, lane="side_job", cache_key=None
    )
    assert warm.body_fields == {"prompt_cache_key": KEY}
    assert warm.decision.breakpoints == (Breakpoint(B_CONTEXT, 1, 0),)
    assert warm.messages[1]["content"][0]["prompt_cache_breakpoint"] == EXPLICIT
    cold = render_chat(
        messages,
        tools,
        caps,
        items=side,
        previous=snapshot,
        lane="side_job",
        side_job_cold=True,
        cache_key=None,
    )
    assert cold.messages == messages
    assert cold.body_fields == {"prompt_cache_options": EXPLICIT}


def test_x09_a_side_job_without_a_snapshot_is_one_shot():
    original = responses_kwargs([first_turn()])
    rendered = render_responses(original, gpt_56(), lane="side_job", previous=None)
    assert rendered.create_kwargs == {**original, "prompt_cache_options": EXPLICIT}
    assert rendered.decision.one_shot


# X10: platform entries.


@pytest.mark.parametrize(
    "model",
    [
        "vertex_ai/gemini-2.5-pro",
        "vertex_ai/gemini-3-pro-preview",
        "gemini/gemini-2.5-pro",
        "openrouter/google/gemini-2.5-pro",
        "bedrock/amazon.nova-pro-v1:0",
    ],
)
@pytest.mark.parametrize("declared", ["unknown", "anthropic_blocks"])
def test_x10_non_claude_families_never_get_cache_control(model, declared):
    # LiteLLM turns message cache_control on Gemini routes into paid cachedContents.
    items = [first_turn(), *batch("call_a")]
    messages, tools = chat_request(items, model=model)
    caps = capabilities(model, endpoint_protocol=declared)
    rendered = render_chat(messages, tools, caps, items=items)
    assert rendered.messages == messages
    assert marker_count(rendered.messages) == 0
    assert rendered.body_fields == {}


@pytest.mark.parametrize(
    ("model", "base_url", "entry"),
    [
        (ANTHROPIC_MODEL, None, "anthropic_api"),
        (
            "anthropic/claude-opus-4-6",
            "https://koder-test.services.ai.azure.com/anthropic",
            "foundry_claude",
        ),
        (f"bedrock/{BEDROCK_MODEL}", None, "bedrock_claude"),
        ("vertex_ai/claude-sonnet-4-5@20250929", None, "vertex_claude"),
        ("openrouter/anthropic/claude-sonnet-4.5", None, "openrouter_claude"),
    ],
)
def test_x10_claude_platforms_get_the_same_block_markers(model, base_url, entry):
    items = [first_turn(), *batch("call_a")]
    messages, tools = chat_request(items, model=model)
    rendered = render_chat(messages, tools, capabilities(model, base_url=base_url), items=items)
    assert rendered.decision.reason == entry
    assert rendered.decision.breakpoints == (
        Breakpoint(B_SYSTEM, 0, 0),
        Breakpoint(B_CONTEXT, 1, 0),
        Breakpoint(B_TAIL, 3, None),
    )
    sticky = entry == "openrouter_claude"
    assert rendered.body_fields == ({"session_id": KEY} if sticky else {})
    assert rendered.decision.cache_key_applied is sticky


@pytest.mark.parametrize(
    ("model", "base_url", "config", "wire_model"),
    [
        (
            "anthropic/claude-opus-4-6",
            "https://koder-test.services.ai.azure.com/anthropic",
            litellm.AnthropicConfig,
            "claude-opus-4-6",
        ),
        (
            "azure_ai/claude-sonnet-4-5",
            "https://koder-test.services.ai.azure.com",
            AzureAnthropicConfig,
            "claude-sonnet-4-5",
        ),
        (
            "vertex_ai/claude-sonnet-4-5@20250929",
            None,
            VertexAIAnthropicConfig,
            "claude-sonnet-4-5@20250929",
        ),
    ],
)
def test_x10_foundry_and_vertex_bodies_carry_top_level_block_markers(
    model, base_url, config, wire_model
):
    items = [first_turn(), *batch("call_a")]
    messages, tools = chat_request(items, model=model)
    rendered = render_chat(messages, tools, capabilities(model, base_url=base_url), items=items)
    body = config().transform_request(
        model=wire_model,
        messages=copy.deepcopy(rendered.messages),
        optional_params={"max_tokens": 64},
        litellm_params={},
        headers={},
    )
    assert anthropic_markers(body) == [
        ("system", None, 0, "text"),
        ("user", 0, 0, "text"),
        ("user", 2, 0, "tool_result"),
    ]


def test_x10_bedrock_converse_body_gets_cache_points():
    model = f"bedrock/{BEDROCK_MODEL}"
    items = [first_turn(), *batch("call_a")]
    messages, tools = chat_request(items, model=model)
    rendered = render_chat(messages, tools, capabilities(model), items=items)
    body = litellm.AmazonConverseConfig().transform_request(
        model=BEDROCK_MODEL,
        messages=copy.deepcopy(rendered.messages),
        optional_params={"tools": copy.deepcopy(rendered.tools)},
        litellm_params={},
        headers={},
    )
    cache_point = {"cachePoint": {"type": "default"}}
    assert body["system"] == [{"text": INSTRUCTIONS}, cache_point]
    assert body["messages"][0]["content"][:2] == [{"text": CONTEXT}, cache_point]
    assert body["messages"][-1]["content"][-1] == cache_point
    assert "toolResult" in body["messages"][-1]["content"][0]


def test_x10_openrouter_body_carries_the_sticky_session_id_and_block_markers():
    model = "openrouter/anthropic/claude-sonnet-4.5"
    items = [first_turn(), *batch("call_a")]
    messages, tools = chat_request(items, model=model)
    rendered = render_chat(messages, tools, capabilities(model), items=items)
    params = get_optional_params(
        model="anthropic/claude-sonnet-4.5",
        custom_llm_provider="openrouter",
        **rendered.body_fields,
    )
    body = litellm.OpenrouterConfig().transform_request(
        model="anthropic/claude-sonnet-4.5",
        messages=copy.deepcopy(rendered.messages),
        optional_params=params,
        litellm_params={},
        headers={},
    )
    assert body["session_id"] == KEY
    assert marker_count(body["messages"]) == 3  # system, Context, and the tool result
    # OpenRouter takes markers inside content parts; LiteLLM moves the tool's there.
    assert body["messages"][-1]["content"] == [
        {"type": "text", "text": "contents of call_a", "cache_control": EPHEMERAL}
    ]


@pytest.mark.parametrize(
    ("route", "base_url", "api_version"),
    [
        (
            {"transport": "native_responses", "provider": "openai"},
            "https://koder-test.openai.azure.com/openai/v1",
            None,
        ),
        ({"transport": "litellm_chat"}, "https://koder-test.openai.azure.com", "v1"),
    ],
)
def test_x10_azure_openai_gets_the_session_key_and_breakpoints_only_when_declared(
    route, base_url, api_version
):
    model = "gpt-5.6" if route["transport"] == "native_responses" else "azure/my-gpt-deployment"
    default = resolve_cache_capabilities(
        model=model, base_url=base_url, api_version=api_version, **route
    )
    declared = resolve_cache_capabilities(
        model=model,
        base_url=base_url,
        api_version=api_version,
        endpoint_protocol="openai_breakpoints",
        **route,
    )
    if route["transport"] == "native_responses":
        original = responses_kwargs([first_turn()])
        rendered = render_responses(original, default)
        assert rendered.create_kwargs == {**original, "prompt_cache_key": KEY}
        marked = render_responses(original, declared)
        assert marked.decision.breakpoints == (Breakpoint(B_CONTEXT, 0, 0),)
    else:
        items = [first_turn()]
        messages, tools = chat_request(items, model=model)
        # LiteLLM keeps this deployment name on Chat Completions, which carries parts.
        assert not litellm_bridges(model, tools, base_url=base_url)
        rendered = render_chat(messages, tools, default, items=items)
        assert rendered.messages == messages
        assert rendered.body_fields == {"prompt_cache_key": KEY}
        marked = render_chat(messages, tools, declared, items=items)
        assert marked.decision.breakpoints == (Breakpoint(B_CONTEXT, 1, 0),)
    assert rendered.decision.breakpoints == ()
    assert marked.decision.reason == "declared_by_user"


AZURE_ROUTE = {
    "base_url": "https://koder-test.openai.azure.com",
    "api_version": "v1",
    "endpoint_protocol": "openai_breakpoints",
}


@pytest.mark.asyncio
@pytest.mark.filterwarnings("ignore:Item 'summary' on TypedDict class:UserWarning")
@pytest.mark.parametrize(
    ("model", "route", "reason"),
    [
        ("openai/gpt-5.6", {}, "openai_api"),
        ("azure/gpt-5.6", AZURE_ROUTE, "declared_by_user"),
    ],
)
async def test_x10_litellm_bodies_carry_the_breakpoint_only_on_chat_completions(
    monkeypatch, model, route, reason
):
    caps = capabilities(model, **route)
    items = [first_turn()]
    messages, tools = chat_request(items, model=model)
    base_url = route.get("base_url")
    call = {"api_base": base_url, "api_version": route["api_version"]} if base_url else {}

    # Function tools with reasoning on: LiteLLM sends the call to the Responses
    # API, whose parts keep only their text, so no breakpoint is claimed.
    assert litellm_bridges(model, tools, base_url=base_url)
    bridged = render_chat(messages, tools, caps, items=items, responses_bridge=True)
    assert bridged.messages == messages
    assert bridged.body_fields == {"prompt_cache_key": KEY}
    assert bridged.decision == CacheDecision(
        requested_mode="auto", effective_mode="auto", reason=reason, cache_key_applied=True
    )
    url, body = await litellm_request(monkeypatch, model, bridged, **call)
    assert url.path.endswith("/v1/responses")
    assert body["prompt_cache_key"] == KEY
    user_input = next(item for item in body["input"] if item.get("role") == "user")
    assert user_input["content"][0] == {"type": "input_text", "text": CONTEXT}
    assert "prompt_cache_options" not in body
    assert marker_count(body, "prompt_cache_breakpoint") == 0

    # With reasoning off the call stays on Chat Completions, which keeps the part.
    assert not litellm_bridges(model, tools, base_url=base_url, reasoning_effort="none")
    chat = render_chat(messages, tools, caps, items=items)
    assert chat.decision.breakpoints == (Breakpoint(B_CONTEXT, 1, 0),)
    url, body = await litellm_request(monkeypatch, model, chat, reasoning_effort="none", **call)
    assert url.path.endswith("/v1/chat/completions")
    assert body["prompt_cache_key"] == KEY
    assert body["messages"][1]["content"][0] == {
        "type": "text",
        "text": CONTEXT,
        "prompt_cache_breakpoint": EXPLICIT,
    }
    assert marker_count(body, "prompt_cache_breakpoint") == 1


@pytest.mark.parametrize(
    ("model", "route", "reasoning_effort"),
    [
        ("openai/gpt-5.6", {}, None),
        ("azure/gpt-5.6", AZURE_ROUTE, None),
        # A gateway declared for Anthropic markers, bridged by an explicit effort.
        (
            "openai/gpt-5.6",
            {"base_url": "https://gateway.koder.test/v1", "endpoint_protocol": "anthropic_blocks"},
            "high",
        ),
    ],
)
def test_x10_a_bridged_request_gets_no_marker_and_rejects_prefix_only(
    model, route, reasoning_effort
):
    items = [first_turn(), *batch("call_a")]
    messages, tools = chat_request(items, model=model)
    assert litellm_bridges(
        model, tools, base_url=route.get("base_url"), reasoning_effort=reasoning_effort
    )
    rendered = render_chat(
        messages, tools, capabilities(model, **route), items=items, responses_bridge=True
    )
    assert rendered.messages == messages
    assert rendered.decision.breakpoints == ()
    # prefix_only caches only through markers, so it fails before any I/O.
    prefix_only = capabilities(model, mode="prefix_only", **route)
    with pytest.raises(PromptCacheConfigError, match="Responses API bridge"):
        render_chat(messages, tools, prefix_only, items=items, responses_bridge=True)
    # A one-shot request needs no marker there.
    one_shot = render_chat(
        messages,
        tools,
        capabilities(model, mode="prefix_only", one_shot=True, **route),
        items=items,
        lane="auxiliary",
        one_shot=True,
        responses_bridge=True,
    )
    assert one_shot.messages == messages
    assert one_shot.decision.one_shot


# Rendering invariants.


def _chat_case(model=ANTHROPIC_MODEL):
    items = [first_turn(), *batch("call_a", "call_b"), assistant("Done.", "msg_1")]
    items.append({"role": "user", "content": "Read gamma too."})
    return items, *chat_request(items, model=model)


@pytest.mark.parametrize(
    "model",
    [ANTHROPIC_MODEL, "openai/gpt-5.6", "openrouter/anthropic/claude-sonnet-4.5", "openai/gpt-5.5"],
)
@pytest.mark.parametrize("lane", ["main", "side_job"])
def test_chat_rendering_never_mutates_inputs_and_is_deterministic(monkeypatch, model, lane):
    items, messages, tools = _chat_case(model)
    caps = capabilities(model)
    with monkeypatch.context() as patch:
        forbid_clock_and_network(patch)
        previous = chat_snapshot(render_chat(messages, tools, caps, items=items), items, messages)
        before = copy.deepcopy((items, messages, tools, previous))
        first = render_chat(messages, tools, caps, items=items, previous=previous, lane=lane)
        second = render_chat(messages, tools, caps, items=items, previous=previous, lane=lane)
    assert (items, messages, tools, previous) == before
    assert first == second
    assert first.messages is not messages
    # Removing the markers restores the unrendered request exactly.
    assert strip_cache_markers(first.messages) == messages
    assert first.tools == tools


@pytest.mark.parametrize("mode", ["auto", "prefix_only", "passthrough"])
@pytest.mark.parametrize("one_shot", [False, True])
def test_responses_rendering_never_mutates_inputs_and_is_deterministic(monkeypatch, mode, one_shot):
    original = responses_kwargs([first_turn(), assistant("Done.", "msg_1")])
    before = state(original)
    caps = gpt_56(mode=mode)
    with monkeypatch.context() as patch:
        forbid_clock_and_network(patch)
        first = render_responses(original, caps, one_shot=one_shot)
        second = render_responses(original, caps, one_shot=one_shot)
        snapshot = responses_request_snapshot(first, lane="main", sent_at=1.0)
    assert state(original) == before
    assert first == second
    assert strip_cache_markers(first.create_kwargs["input"]) == original["input"]
    assert snapshot.input_items() == original["input"]
    changed = {key for key, value in first.create_kwargs.items() if value is not original.get(key)}
    assert changed <= {"input", "prompt_cache_key", "prompt_cache_options"}


def test_strip_cache_markers_returns_a_marker_free_deep_copy():
    rendered = {
        "messages": [
            {
                "role": "system",
                "content": [{"type": "text", "text": "S", "cache_control": EPHEMERAL}],
            },
            {"role": "tool", "tool_call_id": "c", "content": "R", "cache_control": EPHEMERAL},
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "A", "prompt_cache_breakpoint": EXPLICIT},
                    {"type": "input_text", "text": "B"},
                ],
            },
            # A genuine one-part list without a marker keeps its shape.
            {"role": "user", "content": [{"type": "text", "text": "C"}]},
        ]
    }
    stripped = strip_cache_markers(rendered)
    assert stripped == {
        "messages": [
            {"role": "system", "content": "S"},
            {"role": "tool", "tool_call_id": "c", "content": "R"},
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "A"},
                    {"type": "input_text", "text": "B"},
                ],
            },
            {"role": "user", "content": [{"type": "text", "text": "C"}]},
        ]
    }
    stripped["messages"][3]["content"][0]["text"] = "changed"
    assert rendered["messages"][3]["content"][0]["text"] == "C"


def test_lone_surrogates_in_history_still_render_and_snapshot():
    # Bytes decoded with surrogateescape, or a lone "\udc80" escape in stored JSON.
    items = [first_turn(), *batch("call_a")]
    items[-1] = {**items[-1], "output": "undecodable byte \udc80"}
    messages, tools = chat_request(items)
    rendered = render_chat(messages, tools, ANTHROPIC, items=items)
    snapshot = chat_snapshot(rendered, items, messages)
    assert rendered.decision.breakpoints[-1] == Breakpoint(B_TAIL, 3, None)
    assert snapshot.input_items() == items
    assert snapshot.tail_index == 2


# Canonical positions, snapshots, and the store.


def test_canonical_index_map_follows_split_calls_and_the_inserted_instructions():
    items = [first_turn(), *batch("call_a", "call_b"), {"role": "user", "content": "Next."}]
    messages, _tools = chat_request(items)
    index_map = build_canonical_index_map(items, messages)
    # system, user, assistant a, tool a, assistant b, tool b, user
    assert index_map.message_items == (None, 0, None, 3, None, 4, 5)
    assert index_map.message_of(4) == 5
    assert len(index_map.item_chain) == len(items)
    # A duplicated call id is ambiguous and stays unmatched.
    duplicated = [*items, {"type": "function_call_output", "call_id": "call_a", "output": "again"}]
    tool_messages = [{"role": "tool", "tool_call_id": "call_a", "content": "again"}]
    assert build_canonical_index_map(duplicated, tool_messages).message_items == (None,)


def test_snapshots_hold_canonical_positions_without_credentials():
    items = [first_turn(), *batch("call_a")]
    messages, tools = chat_request(items)
    rendered = render_chat(messages, tools, ANTHROPIC, items=items)
    settings = {
        "model": ANTHROPIC_MODEL,
        "temperature": None,
        "tool_choice": "auto",
        "api_key": "sk-secret",
        "extra_headers": {"Authorization": "Bearer secret"},
        "stream": True,
    }
    snapshot = chat_snapshot(rendered, items, messages, settings=settings, sent_at=1234.5)
    assert snapshot.lane == "main"
    assert snapshot.sent_at == 1234.5
    assert snapshot.instructions == INSTRUCTIONS
    assert snapshot.settings() == {"model": ANTHROPIC_MODEL, "tool_choice": "auto"}
    assert "secret" not in repr(snapshot)
    assert snapshot.cache_key is None
    assert snapshot.tools() == tools
    assert snapshot.input_items() == items
    assert snapshot.breakpoints == (
        SnapshotBreakpoint(B_SYSTEM, None, 0),
        SnapshotBreakpoint(B_CONTEXT, 0, 0),
        SnapshotBreakpoint(B_TAIL, 2, None),
    )
    assert snapshot.tail_index == 2


def test_responses_snapshot_strips_markers_and_keeps_the_sent_key():
    settings = ModelSettings(extra_headers={"Authorization": "Bearer secret"}, max_tokens=512)
    original = responses_kwargs([first_turn()], settings=settings)
    rendered = render_responses(original, gpt_56(mode="prefix_only"))
    snapshot = responses_request_snapshot(rendered, lane="main", sent_at=10)
    assert snapshot.cache_key == KEY
    assert snapshot.instructions == INSTRUCTIONS
    assert snapshot.input_items() == original["input"]
    assert snapshot.breakpoints == (SnapshotBreakpoint(B_CONTEXT, 0, 0),)
    # Koder's own cache fields, omitted values, and headers are not wire settings.
    assert snapshot.settings() == {"include": [], "max_output_tokens": 512, "model": "gpt-5.6"}
    assert "secret" not in repr(snapshot)
    assert snapshot.tools() == original["tools"]


def test_snapshot_digests_compare_prefixes():
    items = [first_turn(), *batch("call_a")]
    messages, tools = chat_request(items)
    base = chat_snapshot(render_chat(messages, tools, ANTHROPIC, items=items), items, messages)
    longer_items = [*items, *batch("call_b")]
    longer_messages, _ = chat_request(longer_items)
    longer = chat_snapshot(
        render_chat(longer_messages, tools, ANTHROPIC, items=longer_items),
        longer_items,
        longer_messages,
    )
    assert longer.input_chain[: len(base.input_chain)] == base.input_chain
    assert (longer.tools_digest, longer.instructions_digest, longer.settings_digest) == (
        base.tools_digest,
        base.instructions_digest,
        base.settings_digest,
    )
    assert build_canonical_index_map(longer_items, longer_messages).item_chain == longer.input_chain


def test_snapshot_store_keeps_the_latest_per_owner_and_lane():
    store = SnapshotStore()

    def snapshot(lane, sent_at):
        return RequestSnapshot(
            lane=lane,
            sent_at=sent_at,
            instructions=None,
            tools_json="[]",
            settings_json="{}",
            cache_key=None,
            input_json=(),
        )

    store.save("owner-a", snapshot("main", 1.0))
    store.save("owner-a", snapshot("main", 2.0))
    store.save("owner-a", snapshot("side_job", 3.0))
    store.save("owner-b", snapshot("main", 4.0))
    assert store.latest("owner-a").sent_at == 2.0
    assert store.latest("owner-a", "side_job").sent_at == 3.0
    assert store.latest("owner-a", "auxiliary") is None
    assert len(store) == 3
    store.discard("owner-a")
    assert (store.latest("owner-a"), store.latest("owner-b").sent_at) == (None, 4.0)
    store.clear()
    assert len(store) == 0
    with pytest.raises(ValueError, match="owner id"):
        store.save("", snapshot("main", 1.0))
    with pytest.raises(ValueError, match="lane"):
        snapshot("background", 1.0)
    with pytest.raises(ValueError, match="send time"):
        snapshot("main", float("nan"))


def test_unknown_lanes_and_layout_kinds_are_rejected():
    with pytest.raises(ValueError, match="lane"):
        render_responses(responses_kwargs([first_turn()]), gpt_56(), lane="background")
    with pytest.raises(ValueError, match="layout block kinds"):
        PromptLayout((PROJECT_CONTEXT, "agents_md"))

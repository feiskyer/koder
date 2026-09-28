"""The prompt-cache renderer on Koder's real request paths (design 4.1-4.5, 7.1, 8).

Requests go through the real model wrappers: native Responses bodies are
serialized by the openai client into an in-process transport, and LiteLLM
chat, OAuth and Responses dispatch are replaced where the wrapper hands its
final arguments over. Each owner's context is bound the way the scheduler and
task_delegate bind it. C01, C03, C05 and X10 on the wire; snapshots, prefix
diagnostics and declared events after each send; a refused declaration named
on the error, without a resend.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from agents import ModelSettings, function_tool
from agents.extensions.models import litellm_model as sdk
from agents.models.interface import ModelTracing
from agents.tracing.span_data import GenerationSpanData
from litellm.types.llms.openai import ResponsesAPIResponse
from openai import AsyncOpenAI, BadRequestError, UnprocessableEntityError
from openai.types.chat import ChatCompletionChunk

from koder_agent.agentic import agent as agent_module
from koder_agent.agentic.agent import PreflightOpenAIResponsesModel, RetryingLitellmModel
from koder_agent.agentic.oauth_model import OAuthAwareLitellmModel
from koder_agent.agentic.prefix_diagnostics import DECLARED_EVENT, INPUT_CHANGED, UNEXPECTED
from koder_agent.agentic.prompt_cache import (
    PromptCacheConfigError,
    PromptCacheSettings,
    session_prompt_cache_key,
    task_delegate_prompt_cache_key,
)
from koder_agent.agentic.prompt_render import B_CONTEXT, B_PREVIOUS, B_SYSTEM, B_TAIL
from koder_agent.agentic.request_context import (
    PromptCacheState,
    RequestBinding,
    build_request_context,
    prompt_cache_error_hint,
    request_binding_scope,
    request_context_scope,
)
from koder_agent.auth import oauth_routing
from koder_agent.core.scheduler import (
    _execution_error_copy,
    _format_execution_error,
    _is_context_overflow_error,
)
from koder_agent.core.usage_collector import MAIN, UsageOwner, usage_scope
from koder_agent.core.usage_tracker import UsageTracker
from koder_agent.harness.prompt_context import (
    InitialContext,
    assemble_user_turn,
    prepare_user_turn,
)

OWNER = "wiring-session"
KEY = session_prompt_cache_key(OWNER)
INSTRUCTIONS = "You are Koder.\nWorking directory: /work"
FIRST, LAYOUT = assemble_user_turn(
    prepare_user_turn(
        "Read the notes.",
        initial_context=InitialContext("Working directory: /work\n\nAGENTS.md:\nBe brief."),
    )
)
OFFICIAL_OPENAI = "https://api.openai.com/v1"
GATEWAY = "https://gateway.invalid/v1"


@function_tool
def read_file(path: str) -> str:
    """Read a file."""
    return path


def _settings(mode="auto", endpoint_protocol="unknown") -> PromptCacheSettings:
    return PromptCacheSettings(mode=mode, endpoint_protocol=endpoint_protocol)


def _context(model, state, *, settings=None, layout=LAYOUT, owner=OWNER, model_settings=None):
    return build_request_context(
        owner_id=owner,
        model=model,
        cache_key=session_prompt_cache_key(owner),
        layout=layout,
        model_settings=model_settings,
        settings=settings or _settings(),
        declared_base_url=lambda: GATEWAY,
        state=state,
    )


def _args(items, model_settings=None, tools=(read_file,)):
    return dict(
        system_instructions=INSTRUCTIONS,
        input=items,
        model_settings=model_settings or ModelSettings(),
        tools=list(tools),
        output_schema=None,
        handoffs=[],
        tracing=ModelTracing.DISABLED,
    )


def _call(call_id: str, path: str) -> dict:
    return {
        "type": "function_call",
        "id": f"fc_{call_id}",
        "call_id": call_id,
        "name": "read_file",
        "arguments": json.dumps({"path": path}),
    }


def _output(call_id: str) -> dict:
    return {"type": "function_call_output", "call_id": call_id, "output": f"{call_id} contents"}


class _Observation:
    """A request observation that takes the usage collector's prompt-cache notes."""

    active = False

    def __init__(self):
        self.notes: list[dict] = []

    def note_prompt_cache(self, **fields):
        self.notes.append(fields)

    def observe_model_response(self, _response):
        return None

    def begin_attempt(self):
        return None

    def note_event(self, _event):
        return None

    def close(self, _error=None):
        return None


@pytest.fixture
def observation(monkeypatch):
    observed = _Observation()
    monkeypatch.setattr(agent_module, "observe_request", lambda **_kwargs: observed)
    return observed


def _marked_parts(content) -> list[int]:
    if not isinstance(content, list):
        return []
    return [index for index, part in enumerate(content) if "cache_control" in part]


def _markers(messages) -> list[tuple[int, int | None]]:
    """Every Anthropic marker: (message index, part index or None for the message itself)."""
    found = []
    for index, message in enumerate(messages):
        if "cache_control" in message:
            found.append((index, None))
        found += [(index, part) for part in _marked_parts(message.get("content"))]
    return found


# -- native Responses ----------------------------------------------------------

_RESPONSE = {
    "id": "resp_wiring",
    "object": "response",
    "created_at": 1,
    "model": "gpt-5.6",
    "status": "completed",
    "error": None,
    "incomplete_details": None,
    "instructions": None,
    "metadata": {},
    "parallel_tool_calls": True,
    "temperature": None,
    "tool_choice": "auto",
    "tools": [],
    "top_p": None,
    "output": [
        {
            "id": "msg_wiring",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "done", "annotations": []}],
        }
    ],
    "usage": {
        "input_tokens": 10,
        "input_tokens_details": {"cached_tokens": 0},
        "output_tokens": 2,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": 12,
    },
}


class _Wire:
    """An in-process Responses endpoint: records each body the openai client sends."""

    def __init__(self, status: int = 200, message: str = "synthetic rejection"):
        self.status = status
        self.message = message
        self.bodies: list[dict] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.bodies.append(body)
        if self.status != 200:
            return httpx.Response(
                self.status,
                json={"error": {"message": self.message, "type": "invalid_request"}},
            )
        if not body.get("stream"):
            return httpx.Response(200, json=_RESPONSE)
        pending = {**_RESPONSE, "status": "in_progress", "output": [], "usage": None}
        events = [
            {"type": "response.created", "sequence_number": 0, "response": pending},
            {"type": "response.completed", "sequence_number": 1, "response": _RESPONSE},
        ]
        stream = "".join(
            f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events
        )
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=stream.encode()
        )


def _native(wire: _Wire, *, model="gpt-5.6", base_url=OFFICIAL_OPENAI):
    client = AsyncOpenAI(
        api_key="sk-synthetic",
        base_url=base_url,
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(wire)),
    )
    return PreflightOpenAIResponsesModel(model, client, context_window=128_000)


async def _native_request(model, context, items, model_settings=None):
    with request_context_scope(context):
        return await model.get_response(**_args(items, model_settings))


@pytest.mark.asyncio
async def test_c01_native_auto_marks_the_context_block_and_sends_the_session_key():
    wire, state = _Wire(), PromptCacheState()
    model = _native(wire)
    items = [FIRST]

    await _native_request(model, _context(model, state), items)

    [body] = wire.bodies
    assert body["prompt_cache_key"] == KEY
    assert "prompt_cache_options" not in body  # auto keeps the implicit mode
    context, task = body["input"][0]["content"]
    assert context["prompt_cache_breakpoint"] == {"mode": "explicit"}
    assert "prompt_cache_breakpoint" not in task
    # Never the top-level instructions, never a new message.
    assert body["instructions"] == INSTRUCTIONS and len(body["input"]) == 1
    assert items == [FIRST] and "prompt_cache_breakpoint" not in json.dumps(FIRST)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "options", "breakpoint", "key"),
    [
        ("prefix_only", {"mode": "explicit"}, True, True),
        ("passthrough", None, False, False),
    ],
)
async def test_c01_native_prefix_only_and_passthrough(mode, options, breakpoint, key):
    wire, state = _Wire(), PromptCacheState()
    model = _native(wire)

    await _native_request(model, _context(model, state, settings=_settings(mode)), [FIRST])

    [body] = wire.bodies
    assert body.get("prompt_cache_options") == options
    assert ("prompt_cache_breakpoint" in body["input"][0]["content"][0]) is breakpoint
    assert ("prompt_cache_key" in body) is key


@pytest.mark.asyncio
async def test_c05_native_runner_key_is_the_owners_and_a_callers_key_stays_managed(observation):
    wire, state = _Wire(), PromptCacheState()
    model = _native(wire)
    # The Agents SDK Runner adds this key on official clients: it is the owner's own.
    runner = ModelSettings(extra_args={"prompt_cache_key": KEY})
    caller = ModelSettings(extra_args={"prompt_cache_key": "caller-key"})
    context = _context(model, state)

    await _native_request(model, context, [FIRST], runner)
    await _native_request(model, context, [FIRST], caller)

    owned, managed = wire.bodies
    assert owned["prompt_cache_key"] == KEY
    assert "prompt_cache_breakpoint" in owned["input"][0]["content"][0]
    assert managed["prompt_cache_key"] == "caller-key"
    assert "prompt_cache_breakpoint" not in json.dumps(managed)
    assert [(note["decision"], note["reason"]) for note in observation.notes] == [
        ("applied", "openai_api"),
        ("caller_managed", "caller_managed"),
    ]


@pytest.mark.asyncio
async def test_native_budget_gate_checks_the_rendered_kwargs(monkeypatch):
    wire, state = _Wire(), PromptCacheState()
    model = _native(wire)
    checked = []
    original = agent_module.check_responses_request_budget

    def check(create_kwargs, **kwargs):
        checked.append(json.loads(json.dumps(create_kwargs["input"])))
        return original(create_kwargs, **kwargs)

    monkeypatch.setattr(agent_module, "check_responses_request_budget", check)

    await _native_request(model, _context(model, state), [FIRST])

    assert checked == [wire.bodies[0]["input"]]
    assert "prompt_cache_breakpoint" in checked[0][0]["content"][0]


@pytest.mark.asyncio
async def test_native_stream_renders_through_a_request_copy():
    wire, state = _Wire(), PromptCacheState()
    model = _native(wire)
    before = dict(vars(model))

    with request_context_scope(_context(model, state)):
        events = [event async for event in model.stream_response(**_args([FIRST]))]

    assert events[-1].type == "response.completed"
    [body] = wire.bodies
    assert body["stream"] is True and body["prompt_cache_key"] == KEY
    assert "prompt_cache_breakpoint" in body["input"][0]["content"][0]
    assert vars(model) == before  # The binding lived on the per-request copy.
    assert state.snapshots.latest(OWNER).cache_key == KEY


@pytest.mark.asyncio
async def test_native_send_records_the_snapshot_and_prefix_diagnostics():
    wire, state = _Wire(), PromptCacheState()
    model = _native(wire)
    context = _context(model, state)
    call, output = _call("c1", "notes.txt"), _output("c1")

    await _native_request(model, context, [FIRST])
    await _native_request(model, context, [FIRST, call, output])

    snapshot = state.snapshots.latest(OWNER)
    assert snapshot.cache_key == KEY and len(snapshot.input_json) == 3
    assert [point.name for point in snapshot.breakpoints] == [B_CONTEXT]
    assert "prompt_cache_breakpoint" not in "".join(snapshot.input_json)
    counts = state.counts(OWNER)
    assert (counts.requests, counts.compared, counts.unexpected) == (2, 1, 0)

    # A rewritten tool result nobody declared is unexpected; a declared one is not.
    await _native_request(model, context, [FIRST, call, {**output, "output": "rewritten"}])
    state.declare(OWNER, "compaction")
    await _native_request(model, context, [FIRST, {"role": "user", "content": "Summary."}])

    *_, unexpected, declared = state.prefixes.recent
    assert (unexpected.classification, unexpected.divergence.reason) == (UNEXPECTED, INPUT_CHANGED)
    assert unexpected.divergence.index == 2
    assert (declared.classification, declared.event) == (DECLARED_EVENT, "compaction")
    counts = state.counts(OWNER)
    assert (counts.unexpected, counts.declared_event) == (1, 1)
    assert state.pending_event(OWNER) is None


@pytest.mark.asyncio
async def test_a_rejected_send_records_nothing_and_keeps_the_declared_event():
    wire, state = _Wire(status=400), PromptCacheState()
    model = _native(wire)
    state.declare(OWNER, "agent_rebuild")

    with pytest.raises(BadRequestError) as caught:
        await _native_request(model, _context(model, state), [FIRST])

    assert len(wire.bodies) == 1  # Rendering adds no retry of its own.
    assert state.snapshots.latest(OWNER) is None
    assert state.pending_event(OWNER) == "agent_rebuild"
    # The official endpoint's fields are no user declaration to take back.
    assert prompt_cache_error_hint(caught.value) is None


async def _refused(model, context, *, stream: bool):
    """Send one request of ``context``'s owner that its endpoint refuses; return the error."""
    with pytest.raises(Exception) as caught, request_context_scope(context):
        if stream:
            [event async for event in model.stream_response(**_args([FIRST]))]
        else:
            await model.get_response(**_args([FIRST]))
    return caught.value


def _assert_names_the_declaration(error, protocol: str) -> None:
    hint = prompt_cache_error_hint(error)
    assert hint is not None and f"endpoint_protocol {protocol};" in hint
    assert "KODER_PROMPT_CACHE_ENDPOINT_PROTOCOL back to unknown" in hint
    # Both error displays carry it: the returned turn text and the TUI notice.
    assert _format_execution_error(error).endswith(f"\n\n{hint}")
    assert _execution_error_copy(error).hint == hint


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["get", "stream"])
@pytest.mark.parametrize("status", [400, 422])
async def test_x10_a_refused_declaration_is_named_and_the_request_not_resent(stream, status):
    wire, state = _Wire(status=status), PromptCacheState()
    model = _native(wire, base_url=GATEWAY)
    context = _context(model, state, settings=_settings(endpoint_protocol="openai_breakpoints"))

    error = await _refused(model, context, stream=stream)

    assert type(error) is {400: BadRequestError, 422: UnprocessableEntityError}[status]
    [body] = wire.bodies  # Refused once and never resent.
    assert body["prompt_cache_key"] == KEY
    assert "prompt_cache_breakpoint" in body["input"][0]["content"][0]
    _assert_names_the_declaration(error, "openai_breakpoints")
    assert state.snapshots.latest(OWNER) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "settings"),
    [
        pytest.param(401, _settings(endpoint_protocol="openai_key_only"), id="auth-failure"),
        pytest.param(429, _settings(endpoint_protocol="openai_key_only"), id="rate-limit"),
        # Nothing of the declaration's went out.
        pytest.param(400, _settings(endpoint_protocol="implicit_prefix"), id="no-fields"),
        pytest.param(
            400, _settings("passthrough", endpoint_protocol="openai_key_only"), id="passthrough"
        ),
        pytest.param(400, _settings(), id="undeclared"),
    ],
)
async def test_other_refusals_of_a_gateway_name_no_declaration(status, settings):
    wire = _Wire(status=status)
    model = _native(wire, base_url=GATEWAY)

    error = await _refused(
        model, _context(model, PromptCacheState(), settings=settings), stream=False
    )

    assert len(wire.bodies) == 1 and prompt_cache_error_hint(error) is None
    assert "endpoint_protocol" not in _format_execution_error(error)
    assert "endpoint_protocol" not in _execution_error_copy(error).hint


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["get", "stream"])
async def test_a_context_overflow_on_a_declared_endpoint_stays_an_overflow(stream):
    # The declared fields went out, but the endpoint says the input is too long:
    # no hint, so the scheduler compacts instead of blaming the declaration.
    message = "This model's maximum context length is 8192 tokens."
    wire = _Wire(status=400, message=message)
    model = _native(wire, base_url=GATEWAY)
    context = _context(
        model, PromptCacheState(), settings=_settings(endpoint_protocol="openai_key_only")
    )

    error = await _refused(model, context, stream=stream)

    [body] = wire.bodies
    assert body["prompt_cache_key"] == KEY
    assert prompt_cache_error_hint(error) is None
    assert _is_context_overflow_error(error)


@pytest.mark.asyncio
async def test_diagnostics_failures_never_fail_the_request(monkeypatch):
    wire, state = _Wire(), PromptCacheState()
    model = _native(wire)

    def broken(*_args, **_kwargs):
        raise RuntimeError("synthetic diagnostics failure")

    monkeypatch.setattr(state.snapshots, "save", broken)
    monkeypatch.setattr(state.prefixes, "record", broken)

    response = await _native_request(model, _context(model, state), [FIRST])

    assert response.output and wire.bodies[0]["prompt_cache_key"] == KEY


@pytest.mark.asyncio
async def test_a_context_applies_only_to_the_wrapper_it_was_bound_for():
    wire, state = _Wire(), PromptCacheState()
    parent, child = _native(wire), _native(wire)
    context = _context(parent, state)

    with request_context_scope(context):
        await child.get_response(**_args([FIRST]))
        with request_context_scope(None):
            await parent.get_response(**_args([FIRST]))

    assert all("prompt_cache_key" not in body for body in wire.bodies)
    assert all("prompt_cache_breakpoint" not in json.dumps(body) for body in wire.bodies)
    assert state.snapshots.latest(OWNER) is None


@pytest.mark.asyncio
async def test_the_observation_hook_receives_the_decision_and_prefix_fields(observation):
    wire, state = _Wire(), PromptCacheState()
    model = _native(wire)
    context = _context(model, state)

    for items in ([FIRST], [FIRST, _call("c1", "a.txt"), _output("c1")]):
        await _native_request(model, context, items)

    notes = observation.notes
    first, second = notes
    assert (first["decision"], first["reason"]) == ("applied", "openai_api")
    assert first["prefix"]["compared"] is False
    assert second["prefix"] == {
        "lane": "main",
        "compared": True,
        "event": None,
        "classification": None,
        "divergence": None,
        "input_count": 3,
    }
    assert FIRST["content"][0]["text"] not in json.dumps(notes)  # No content.


def test_prefix_only_on_an_endpoint_without_breakpoints_fails_before_any_request():
    wire = _Wire()
    with pytest.raises(PromptCacheConfigError, match="prefix_only"):
        _context(
            _native(wire, model="gpt-4.1"),
            PromptCacheState(),
            settings=_settings("prefix_only"),
            model_settings=ModelSettings(),
        )
    assert wire.bodies == []


# -- LiteLLM chat -----------------------------------------------------------------


def _chat_response(text="ok"):
    return sdk.litellm.ModelResponse(
        id="chat-wiring",
        model="provider-model",
        choices=[
            {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}
        ],
        usage={"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
    )


@pytest.fixture
def chat_calls(monkeypatch):
    calls: list[dict] = []

    async def acompletion(**kwargs):
        calls.append(kwargs)
        return _chat_response()

    monkeypatch.setattr(sdk.litellm, "acompletion", acompletion)
    return calls


def _litellm(model: str, base_url: str | None = None):
    return RetryingLitellmModel(
        model=model, base_url=base_url, api_key="sk-synthetic", context_window=128_000
    )


async def _chat_request(model, context, items, model_settings=None):
    with request_context_scope(context):
        return await model.get_response(**_args(items, model_settings))


ANTHROPIC = "anthropic/claude-sonnet-4-5"


@pytest.mark.asyncio
async def test_c03_anthropic_marks_system_context_and_tail(chat_calls):
    state = PromptCacheState()
    model = _litellm(ANTHROPIC)
    items = [FIRST]

    await _chat_request(model, _context(model, state), items)

    [call] = chat_calls
    messages = call["messages"]
    assert messages[0]["role"] == "system"
    assert messages[0]["content"] == [
        {"type": "text", "text": INSTRUCTIONS, "cache_control": {"type": "ephemeral"}}
    ]
    assert _markers(messages) == [(0, 0), (1, 0), (1, 1)]
    assert [point.name for point in state.snapshots.latest(OWNER).breakpoints] == [
        B_SYSTEM,
        B_CONTEXT,
        B_TAIL,
    ]
    assert items == [FIRST] and "cache_control" not in json.dumps(FIRST)


@pytest.mark.asyncio
async def test_c03_a_parallel_batch_anchors_previous_where_the_last_request_wrote_its_tail(
    chat_calls,
):
    state = PromptCacheState()
    model = _litellm(ANTHROPIC)
    context = _context(model, state)
    turn_one = [
        FIRST,
        _call("c1", "alpha.txt"),
        _output("c1"),
        {"role": "assistant", "content": "Read."},
    ]
    ask = {"role": "user", "content": "Compare beta with gamma."}
    batch = [_call("c2", "beta.txt"), _call("c3", "gamma.txt"), _output("c2"), _output("c3")]

    await _chat_request(model, context, [*turn_one, ask])
    await _chat_request(model, context, [*turn_one, ask, *batch])

    messages = chat_calls[-1]["messages"]
    ask_index = next(i for i, m in enumerate(messages) if m.get("role") == "user" and i > 1)
    tools = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
    beta, gamma = (i for i in tools if messages[i]["tool_call_id"] in {"c2", "c3"})
    # The SDK split the batch into assistant/tool pairs; the marker is at the
    # previous request's tail, not on the batch's first result.
    assert _markers(messages) == [(0, 0), (1, 0), (ask_index, 0), (gamma, None)]
    assert messages[gamma]["tool_call_id"] == "c3" and "cache_control" not in messages[beta]
    assert [point.name for point in state.snapshots.latest(OWNER).breakpoints] == [
        B_SYSTEM,
        B_CONTEXT,
        B_PREVIOUS,
        B_TAIL,
    ]
    assert all(len(_markers(call["messages"])) <= 4 for call in chat_calls)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route", "base_url", "markers", "fields"),
    [
        pytest.param(
            "openrouter/anthropic/claude-sonnet-4.5",
            None,
            True,
            {"session_id": KEY},
            id="openrouter",
        ),
        pytest.param("bedrock/anthropic.claude-sonnet-4-5", None, True, {}, id="bedrock-claude"),
        pytest.param("vertex_ai/claude-sonnet-4-5", None, True, {}, id="vertex-claude"),
        pytest.param("vertex_ai/gemini-2.5-pro", None, False, {}, id="vertex-gemini"),
        pytest.param(
            "azure/gpt-5.6",
            "https://wiring.openai.azure.com",
            False,
            {"prompt_cache_key": KEY},
            id="azure-v1",
        ),
        pytest.param("openai/koder-gateway", GATEWAY, False, {}, id="undeclared-gateway"),
    ],
)
async def test_x10_platform_routes_render_their_capabilities(
    chat_calls, monkeypatch, route, base_url, markers, fields
):
    monkeypatch.setenv("AZURE_API_VERSION", "v1")
    state = PromptCacheState()
    model = _litellm(route, base_url)

    await _chat_request(model, _context(model, state), [FIRST])

    [call] = chat_calls
    assert bool(_markers(call["messages"])) is markers
    cache_fields = {
        name: call[name]
        for name in ("prompt_cache_key", "session_id", "prompt_cache_options")
        if name in call
    }
    assert cache_fields == fields
    assert state.snapshots.latest(OWNER) is not None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("route", "protocol", "base_url", "markers", "key"),
    [
        pytest.param(
            "openai/koder-gateway", "openai_key_only", GATEWAY, False, True, id="key-only"
        ),
        pytest.param(
            "openai/koder-gateway", "openai_breakpoints", GATEWAY, True, True, id="breakpoints"
        ),
        pytest.param(
            "anthropic/claude-sonnet-4-5", "anthropic_blocks", GATEWAY, True, False, id="blocks"
        ),
        # A declaration describes the configured base URL, never another endpoint.
        pytest.param(
            "openai/koder-gateway",
            "openai_key_only",
            "https://other.invalid/v1",
            False,
            False,
            id="other-endpoint",
        ),
        # Never cache_control on a Gemini route: LiteLLM would create paid cachedContents.
        pytest.param(
            "gemini/gemini-2.5-pro", "anthropic_blocks", GATEWAY, False, False, id="gemini"
        ),
    ],
)
async def test_x10_declared_endpoint_protocol_applies_to_its_own_endpoint(
    chat_calls, route, protocol, base_url, markers, key
):
    state = PromptCacheState()
    model = _litellm(route, base_url)
    context = _context(model, state, settings=_settings(endpoint_protocol=protocol))

    await _chat_request(model, context, [FIRST])

    [call] = chat_calls
    serialized = json.dumps(call["messages"])
    assert ("cache_control" in serialized or "prompt_cache_breakpoint" in serialized) is markers
    assert (call.get("prompt_cache_key") == KEY) is key
    if markers and protocol == "openai_breakpoints":
        assert call["messages"][1]["content"][0]["prompt_cache_breakpoint"] == {"mode": "explicit"}


def _refusing_litellm(monkeypatch, status: int = 400):
    """LiteLLM's dispatch as an endpoint that refuses each request; returns the calls."""
    calls: list[dict] = []
    error_type = {400: sdk.litellm.BadRequestError, 401: sdk.litellm.AuthenticationError}[status]

    async def acompletion(**kwargs):
        calls.append(kwargs)
        raise error_type(
            message="Unrecognized request field supplied",
            model="koder-gateway",
            llm_provider="openai",
        )

    monkeypatch.setattr(sdk.litellm, "acompletion", acompletion)
    return calls


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["get", "stream"])
@pytest.mark.parametrize(
    ("route", "protocol", "field"),
    [
        pytest.param("openai/koder-gateway", "openai_key_only", "prompt_cache_key", id="key"),
        pytest.param(ANTHROPIC, "anthropic_blocks", "cache_control", id="blocks"),
    ],
)
async def test_x10_a_refused_chat_declaration_is_named_and_not_resent(
    monkeypatch, stream, route, protocol, field
):
    calls = _refusing_litellm(monkeypatch)
    model = _litellm(route, GATEWAY)
    context = _context(model, PromptCacheState(), settings=_settings(endpoint_protocol=protocol))

    error = await _refused(model, context, stream=stream)

    assert isinstance(error, sdk.litellm.BadRequestError)
    [call] = calls  # Neither Koder's retry loop nor LiteLLM's sent it again.
    assert field in json.dumps(call, default=str)
    _assert_names_the_declaration(error, protocol)


@pytest.mark.asyncio
async def test_an_auth_failure_of_a_declared_chat_endpoint_names_no_declaration(monkeypatch):
    calls = _refusing_litellm(monkeypatch, status=401)
    model = _litellm("openai/koder-gateway", GATEWAY)
    declared = _context(
        model, PromptCacheState(), settings=_settings(endpoint_protocol="openai_key_only")
    )

    error = await _refused(model, declared, stream=False)

    # The request carried the declared key, but a 401 is not the field's fault.
    assert len(calls) == 1 and calls[0]["prompt_cache_key"] == KEY
    assert prompt_cache_error_hint(error) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_settings", "caller_fields"),
    [
        (
            ModelSettings(extra_args={"prompt_cache_key": "caller-key"}),
            {"prompt_cache_key": "caller-key"},
        ),
        (
            ModelSettings(extra_body={"cache_control": {"type": "ephemeral"}}),
            {"extra_body": {"cache_control": {"type": "ephemeral"}}},
        ),
    ],
    ids=["caller-key", "caller-automatic"],
)
async def test_c05_chat_caller_cache_fields_leave_the_request_untouched(
    chat_calls, model_settings, caller_fields
):
    state = PromptCacheState()
    model = _litellm("openrouter/anthropic/claude-sonnet-4.5")

    await _chat_request(model, _context(model, state), [FIRST], model_settings)

    [call] = chat_calls
    # No Koder marker and no sticky session id: the caller manages caching.
    assert _markers(call["messages"]) == [] and "session_id" not in call
    assert {name: call[name] for name in caller_fields} == caller_fields
    assert state.snapshots.latest(OWNER) is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_a_bound_passthrough_request_sends_exactly_the_sdk_arguments(monkeypatch, stream):
    captured = []

    async def acompletion(**kwargs):
        captured.append(kwargs)
        return _chat_response()

    monkeypatch.setattr(sdk.litellm, "acompletion", acompletion)
    settings = ModelSettings(
        temperature=0.2,
        max_tokens=512,
        parallel_tool_calls=True,
        tool_choice="read_file",
        include_usage=True,
        top_logprobs=2,
        extra_headers={"X-Fixture": "header"},
        extra_body={"fixture_body": 1},
        extra_query={"q": "1"},
        metadata={"source": "koder"},
        extra_args={"seed": 9},
    )
    items = [FIRST, _call("c1", "a.txt"), _output("c1")]
    args = {**_args(items, settings), "span": SimpleNamespace(span_data=GenerationSpanData())}
    args["stream"] = stream
    koder = RetryingLitellmModel(
        model="openai/koder-gateway", base_url=GATEWAY, api_key="sk", context_window=128_000
    )
    context = _context(koder, PromptCacheState())
    assert context.capabilities(caller_managed=False).effective_mode == "passthrough"

    # Koder's own fetch, bound to its owner, which the SDK's is compared with.
    with request_binding_scope(RequestBinding(context)):
        await OAuthAwareLitellmModel._fetch_response(koder, **args)
    await sdk.LitellmModel("openai/koder-gateway", base_url=GATEWAY, api_key="sk")._fetch_response(
        **args
    )

    ours, sdks = captured
    assert ours == sdks
    assert context.state.snapshots.latest(OWNER) is not None


@pytest.mark.asyncio
async def test_chat_preflight_estimates_the_rendered_request(chat_calls, monkeypatch):
    estimated = []
    original = agent_module.estimate_model_request_preflight

    def estimate(**kwargs):
        estimated.append(kwargs["input_items"])
        return original(**kwargs)

    monkeypatch.setattr(agent_module, "estimate_model_request_preflight", estimate)
    model = _litellm(ANTHROPIC)

    await _chat_request(model, _context(model, PromptCacheState()), [FIRST])

    assert estimated == [chat_calls[0]["messages"]]
    assert _markers(estimated[0])


@pytest.mark.asyncio
async def test_chat_stream_renders_for_its_owner(monkeypatch):
    captured = []

    async def chunks():
        yield ChatCompletionChunk(
            id="chat-stream",
            created=1,
            model="provider-model",
            object="chat.completion.chunk",
            choices=[
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop",
                }
            ],
        )
        yield ChatCompletionChunk(
            id="chat-stream",
            created=1,
            model="provider-model",
            object="chat.completion.chunk",
            choices=[],
            usage={
                "prompt_tokens": 900,
                "completion_tokens": 3,
                "total_tokens": 903,
                "prompt_tokens_details": {"cached_tokens": 700},
            },
        )

    async def acompletion(**kwargs):
        captured.append(kwargs)
        return chunks()

    monkeypatch.setattr(sdk.litellm, "acompletion", acompletion)
    state = PromptCacheState()
    model = _litellm(ANTHROPIC)
    before = dict(vars(model))
    owner = UsageOwner(tracker=UsageTracker(), session_id=OWNER)

    with usage_scope(owner, MAIN), request_context_scope(_context(model, state)):
        events = [event async for event in model.stream_response(**_args([FIRST]))]

    assert events[-1].type == "response.completed"
    [call] = captured
    assert call["stream"] is True and _markers(call["messages"]) == [(0, 0), (1, 0), (1, 1)]
    assert vars(model) == before
    assert state.counts(OWNER).requests == 1
    # The rendered path still hands LiteLLM's raw usage to the call's observation.
    [record] = owner.tracker.recent_requests()
    assert (record["input_total"], record["cache_read"]) == (900, 700)


@pytest.mark.asyncio
async def test_oauth_routes_pass_through_but_are_snapshotted_and_diagnosed(monkeypatch):
    captured = []

    async def acompletion(**kwargs):
        captured.append(kwargs)
        return _chat_response()

    monkeypatch.setattr(oauth_routing, "acompletion", acompletion)
    state = PromptCacheState()
    model = _litellm("claude/claude-sonnet-4")

    await _chat_request(model, _context(model, state), [FIRST])

    [call] = captured
    assert "cache_control" not in json.dumps(call["messages"])
    assert "prompt_cache_key" not in call and "session_id" not in call
    snapshot = state.snapshots.latest(OWNER)
    assert snapshot is not None and snapshot.cache_key is None
    assert state.counts(OWNER).requests == 1


@pytest.mark.asyncio
async def test_an_oauth_stream_is_recorded_once_its_first_chunk_arrives(monkeypatch):
    # An OAuth handler sends the request only when its stream is first read.
    recorded_before_send = []
    failures = [RuntimeError("401 from the handler"), None]

    async def lazy_stream(failure):
        recorded_before_send.append(state.counts(OWNER).requests)
        if failure is not None:
            raise failure
        yield ChatCompletionChunk(
            id="oauth-stream",
            created=1,
            model="provider-model",
            object="chat.completion.chunk",
            choices=[
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop",
                }
            ],
        )

    async def acompletion(**kwargs):
        assert kwargs["stream"] is True
        return lazy_stream(failures.pop(0))

    monkeypatch.setattr(oauth_routing, "acompletion", acompletion)
    state = PromptCacheState()
    model = _litellm("claude/claude-sonnet-4")
    state.declare(OWNER, "agent_rebuild")

    with pytest.raises(RuntimeError), request_context_scope(_context(model, state)):
        [event async for event in model.stream_response(**_args([FIRST]))]

    # The failed send reached no provider: nothing recorded, the event still pending.
    assert state.snapshots.latest(OWNER) is None
    assert state.counts(OWNER).requests == 0
    assert state.pending_event(OWNER) == "agent_rebuild"

    with request_context_scope(_context(model, state)):
        events = [event async for event in model.stream_response(**_args([FIRST]))]

    assert events[-1].type == "response.completed"
    assert recorded_before_send == [0, 0]
    assert state.snapshots.latest(OWNER) is not None
    assert state.counts(OWNER).requests == 1
    assert state.pending_event(OWNER) is None


@pytest.mark.asyncio
async def test_litellm_responses_path_passes_through_but_is_snapshotted(monkeypatch):
    captured = []

    async def aresponses(**kwargs):
        captured.append(kwargs)
        return ResponsesAPIResponse(id="resp_copilot", created_at=1, status="completed", output=[])

    monkeypatch.setattr(agent_module.litellm, "aresponses", aresponses)
    state = PromptCacheState()
    model = _litellm("github_copilot/gpt-5-codex")

    await _chat_request(model, _context(model, state), [FIRST])

    [call] = captured
    assert "prompt_cache_key" not in call
    assert "prompt_cache_breakpoint" not in json.dumps(call["input"])
    assert state.snapshots.latest(OWNER).settings()["model"] == "github_copilot/gpt-5-codex"


# -- declared events, ownership and children -----------------------------------------


def test_declared_events_report_the_one_that_changes_the_earliest_part():
    state = PromptCacheState()
    state.declare(OWNER, "model_switch")
    state.declare(OWNER, "compaction")
    assert state.pending_event(OWNER) == "model_switch"
    state.declare("other", "rewind")
    state.declare("other", "agent_rebuild")
    assert state.pending_event("other") == "agent_rebuild"
    # A saved output that was shortened changes the latest part of the history.
    state.declare("third", "rewind")
    state.declare("third", "storage_truncation")
    assert state.pending_event("third") == "rewind"
    with pytest.raises(ValueError):
        state.declare(OWNER, "restart")


@pytest.mark.asyncio
async def test_forgetting_an_owner_drops_its_snapshots_baselines_events_and_counts(chat_calls):
    state = PromptCacheState()
    model = _litellm(ANTHROPIC)
    context = _context(model, state)
    await _chat_request(model, context, [FIRST])
    state.declare(OWNER, "rewind")

    state.forget(OWNER)
    await _chat_request(model, context, [{"role": "user", "content": "Unrelated."}])

    assert state.pending_event(OWNER) is None
    counts = state.counts(OWNER)
    assert (counts.requests, counts.compared) == (1, 0)  # No baseline survived.


def _scheduler():
    from koder_agent.core.scheduler import AgentScheduler

    session = AsyncMock()
    session.session_id = "scheduler-owner"
    session.db_path = ":memory:"
    with (
        patch("koder_agent.core.scheduler.get_all_tools", return_value=[]),
        patch("koder_agent.core.scheduler.get_display_hooks"),
        patch("koder_agent.core.scheduler.ApprovalHooks"),
        patch("koder_agent.core.scheduler.EnhancedSQLiteSession", return_value=session),
    ):
        return AgentScheduler(session_id="scheduler-owner")


@pytest.mark.asyncio
async def test_scheduler_declares_rebuilds_model_switches_and_history_rewrites():
    from koder_agent.agentic.request_context import prompt_cache_state

    state = prompt_cache_state()
    scheduler = _scheduler()
    owner = "scheduler-owner"
    try:
        scheduler.dev_agent = SimpleNamespace(model=None)
        await scheduler.reset_agent()
        assert state.pending_event(owner) == "agent_rebuild"

        scheduler._note_prompt_cache_endpoint(SimpleNamespace(model=_litellm(ANTHROPIC)))
        scheduler._note_prompt_cache_endpoint(SimpleNamespace(model=_litellm(ANTHROPIC)))
        assert state.pending_event(owner) == "agent_rebuild"  # Same endpoint: a rebuild.
        scheduler._note_prompt_cache_endpoint(SimpleNamespace(model=_litellm("openai/gpt-4.1")))
        assert state.pending_event(owner) == "model_switch"

        state.forget(owner)
        scheduler.session.replace_items = AsyncMock()
        await scheduler._replace_session_items([{"role": "user", "content": "Summary."}])
        assert state.pending_event(owner) == "compaction"
        state.forget(owner)
        await scheduler._replace_session_items([], prefix_event=None)  # An exact restore.
        assert state.pending_event(owner) is None
        await scheduler._replace_session_items([], prefix_event="rewind")
        assert state.pending_event(owner) == "rewind"
    finally:
        await scheduler.cleanup()
    assert state.pending_event(owner) is None  # Retiring the session forgets it.


@pytest.mark.asyncio
async def test_retiring_a_replaced_scheduler_keeps_its_replacements_state():
    from koder_agent.agentic.request_context import prompt_cache_state

    state = prompt_cache_state()
    owner = "scheduler-owner"
    # A quick switch away and back: the first scheduler retires while its
    # replacement for the same session id already serves turns.
    retiring = _scheduler()
    retiring.dev_agent = SimpleNamespace(model=None)
    replacement = _scheduler()
    try:
        state.declare(owner, "compaction")

        await retiring.cleanup()

        # Neither forgotten nor overridden by the retiring agent's rebuild.
        assert state.pending_event(owner) == "compaction"
    finally:
        await replacement.cleanup()
    assert state.pending_event(owner) is None  # The holder's retirement forgets it.


@pytest.mark.asyncio
async def test_scheduler_context_uses_the_confirmed_layout_else_the_staged_one(monkeypatch):
    scheduler = _scheduler()
    model = _litellm(ANTHROPIC)
    scheduler.dev_agent = SimpleNamespace(model=model, model_settings=ModelSettings())
    confirmed = []

    async def layout(_session):
        return confirmed[0] if confirmed else None

    monkeypatch.setattr("koder_agent.core.scheduler.confirmed_layout", layout)
    try:
        staged = await scheduler._prompt_cache_context(LAYOUT)
        confirmed.append(object())
        later = await scheduler._prompt_cache_context(LAYOUT)
    finally:
        await scheduler.cleanup()

    assert staged.layout is LAYOUT and later.layout is confirmed[0]
    assert staged.owner_id == "scheduler-owner" and staged.model is model
    assert staged.cache_key == session_prompt_cache_key("scheduler-owner")
    scheduler.dev_agent = object()  # A test double gets no context at all.
    assert await scheduler._prompt_cache_context() is None


def test_task_delegate_children_send_their_own_session_key(monkeypatch, tmp_path):
    """A child shares no history with its parent: its own key (design 4.4, D2)."""
    from agents.models import _openai_shared

    from koder_agent.core import session as session_module
    from koder_agent.tools.task import TaskModel, _task_delegate_impl

    wire = _Wire()
    azure = AsyncOpenAI(
        api_key="sk-synthetic",
        base_url="https://wiring.openai.azure.com/openai/v1",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(wire)),
    )
    monkeypatch.setattr(_openai_shared, "_default_openai_client", azure)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("KODER_SIMPLE", "1")
    for name in (
        "KODER_SUBAGENT_MODEL",
        "KODER_PROMPT_CACHE_MODE",
        "KODER_PROMPT_CACHE_ENDPOINT_PROTOCOL",
    ):
        monkeypatch.delenv(name, raising=False)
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
    sessions = []
    real_session = session_module.EnhancedSQLiteSession

    def recording_session(*args, **kwargs):
        session = real_session(*args, **kwargs)
        sessions.append(session.session_id)
        return session

    monkeypatch.setattr(session_module, "EnhancedSQLiteSession", recording_session)
    tasks = [
        TaskModel(description="Audit parser", prompt="Read parser.py."),
        TaskModel(description="Audit renderer", prompt="Read renderer.py."),
    ]

    output = asyncio.run(_task_delegate_impl(tasks))

    assert output.count("done") == 2
    keys = sorted(body["prompt_cache_key"] for body in wire.bodies)
    assert keys == sorted(task_delegate_prompt_cache_key(session_id) for session_id in sessions)
    assert len(set(keys)) == 2  # Siblings never share one key.

"""OAuth adapters merge every system/developer message into the provider system field.

The system prompt is message 0 and auto-compaction appends re-read files as further
system items, so an adapter that keeps only one system message loses the prompt.
"""

import asyncio
import copy
import json
import logging

import pytest
from agents import ModelSettings

from koder_agent.agentic.oauth_model import OAuthAwareLitellmModel
from koder_agent.auth.constants import (
    ANTHROPIC_OAUTH_SYSTEM_PREFIX,
    ANTIGRAVITY_SYSTEM_INSTRUCTION,
    CLAUDE_INTERLEAVED_THINKING_HINT,
)
from koder_agent.auth.providers.antigravity import AntigravityOAuthLLM
from koder_agent.auth.providers.claude import ClaudeOAuthLLM
from koder_agent.auth.providers.google import GoogleOAuthLLM

PROJECT = "synthetic-project"
# Antigravity is built with both header styles; only "antigravity" adds its own prompt.
MODELS = {
    "google": "google/gemini-2.5-pro",
    "antigravity-gemini-cli": "antigravity/gemini-3-flash",
    "antigravity-antigravity": "antigravity/gemini-3-flash",
    "claude": "claude/claude-sonnet-4-5",
}
ADAPTERS = list(MODELS)

SYSTEM_PROMPT = "You are Koder, a terminal coding assistant."
ATTACHMENT_A = "[Post-compact file restoration] a.py:\nprint('a')"
ATTACHMENT_B = "[Post-compact file restoration] b.py:\nprint('b')"
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    }
]


def _compacted_history():
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Refactor a.py"},
        {"role": "assistant", "content": "Done."},
        {"role": "system", "content": ATTACHMENT_A},
        {"role": "system", "content": ATTACHMENT_B},
    ]


def _request(adapter, messages, model=None, **kwargs):
    """Build one request offline and return (system field, conversation)."""
    model = model or MODELS[adapter]
    if adapter == "claude":
        body = asyncio.run(ClaudeOAuthLLM()._build_request_body(model, messages, **kwargs))
        return body["system"], body["messages"]
    if adapter == "google":
        body = GoogleOAuthLLM()._build_request_body(model, messages, PROJECT, **kwargs)
    else:
        body = AntigravityOAuthLLM()._build_request_body(
            model,
            messages,
            PROJECT,
            header_style=adapter.removeprefix("antigravity-"),
            **kwargs,
        )
    return body["request"]["systemInstruction"], body["request"]["contents"]


def _texts(system):
    blocks = system["parts"] if isinstance(system, dict) else system
    return [block["text"] for block in blocks]


def _expected(adapter, texts):
    """Add the fixed text each adapter places ahead of the message texts."""
    if adapter == "claude":
        return [ANTHROPIC_OAUTH_SYSTEM_PREFIX, *texts]
    if adapter == "antigravity-antigravity":
        return [f"{ANTIGRAVITY_SYSTEM_INSTRUCTION}\n\n{texts[0]}", *texts[1:]]
    return texts


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_compacted_history_keeps_every_system_message_in_order(adapter):
    system, conversation = _request(adapter, _compacted_history())

    assert _texts(system) == _expected(adapter, [SYSTEM_PROMPT, ATTACHMENT_A, ATTACHMENT_B])
    assert "Post-compact" not in json.dumps(conversation)


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_sdk_converted_history_keeps_the_system_prompt(adapter):
    items = [
        {"role": "user", "content": "Refactor a.py"},
        {"role": "assistant", "content": "Done."},
        {"role": "system", "content": ATTACHMENT_A},
        {
            "type": "message",
            "role": "system",
            "content": [{"type": "input_text", "text": ATTACHMENT_B}],
        },
    ]
    messages, _ = OAuthAwareLitellmModel(model=MODELS[adapter])._converted_chat_request(
        SYSTEM_PROMPT, items, ModelSettings(), [], []
    )

    system, _ = _request(adapter, messages)

    assert _texts(system) == _expected(adapter, [SYSTEM_PROMPT, ATTACHMENT_A, ATTACHMENT_B])


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_list_content_is_expanded_block_by_block(adapter, caplog):
    history = _compacted_history()
    history[-1] = {
        "role": "system",
        "content": [
            {"type": "text", "text": "B1"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
            {"type": "text", "text": "B2"},
        ],
    }

    with caplog.at_level(logging.DEBUG, logger="koder_agent.auth.tool_utils"):
        system, _ = _request(adapter, history)

    assert _texts(system) == _expected(adapter, [SYSTEM_PROMPT, ATTACHMENT_A, "B1", "B2"])
    assert "image_url" not in json.dumps(system)
    assert "Skipping non-text system content block: image_url" in caplog.text


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_developer_messages_merge_into_the_system_field(adapter):
    history = _compacted_history()
    history.insert(2, {"role": "developer", "content": "Prefer small diffs."})

    system, conversation = _request(adapter, history)

    assert _texts(system) == _expected(
        adapter, [SYSTEM_PROMPT, "Prefer small diffs.", ATTACHMENT_A, ATTACHMENT_B]
    )
    assert "Prefer small diffs." not in json.dumps(conversation)


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_same_history_builds_identical_system_bytes(adapter):
    history = _compacted_history()
    history[-1] = {"role": "system", "content": [{"type": "text", "text": ATTACHMENT_B}]}
    snapshot = copy.deepcopy(history)

    first, _ = _request(adapter, history)
    second, _ = _request(adapter, history)

    assert json.dumps(first) == json.dumps(second)
    assert _texts(first) == _expected(adapter, [SYSTEM_PROMPT, ATTACHMENT_A, ATTACHMENT_B])
    assert history == snapshot


def test_antigravity_thinking_hint_still_lands_on_the_last_system_part():
    # The hint and Antigravity prompt edit parts in place; list-content blocks must
    # not be shared with the caller's history, or rebuilds would stack hints.
    history = _compacted_history()
    history[-1] = {"role": "system", "content": [{"type": "text", "text": ATTACHMENT_B}]}
    snapshot = copy.deepcopy(history)

    builds = [
        _request(
            "antigravity-antigravity",
            history,
            model="antigravity/claude-sonnet-4-5-thinking",
            tools=TOOLS,
        )[0]
        for _ in range(2)
    ]

    assert _texts(builds[0])[-3:] == [
        SYSTEM_PROMPT,
        ATTACHMENT_A,
        f"{ATTACHMENT_B}\n\n{CLAUDE_INTERLEAVED_THINKING_HINT}",
    ]
    assert json.dumps(builds[0]) == json.dumps(builds[1])
    assert history == snapshot


def test_claude_list_content_keeps_a_single_vendor_prefix():
    history = [
        {
            "role": "system",
            "content": [
                {"type": "text", "text": ANTHROPIC_OAUTH_SYSTEM_PREFIX},
                {"type": "text", "text": SYSTEM_PROMPT},
            ],
        },
        {"role": "user", "content": "Refactor a.py"},
    ]

    system, _ = _request("claude", history)

    assert system == [
        {"type": "text", "text": ANTHROPIC_OAUTH_SYSTEM_PREFIX},
        {"type": "text", "text": SYSTEM_PROMPT},
    ]


# X12 (design 7.5): the same history built twice gives the same provider request,
# except these registered, time-dependent differences (signature rework is M6).
# ``requestId``: Antigravity's per-request envelope id, outside ``request``.
# ``thoughtSignature``: added to a functionCall part from in-memory caches (per
# call, TTL 300 s; Antigravity per session, TTL 2 h, keyed by the handler's
# shared ``_session_id``), so it appears, changes or disappears over time.
# Antigravity's Claude thinking toggle, decided from those caches: the
# ``thinkingConfig``, the ``maxOutputTokens`` it raises and the interleaved
# thinking hint on the last system part.
KNOWN_ENVELOPE_FIELDS = ("requestId",)
KNOWN_PART_FIELDS = ("thoughtSignature",)
KNOWN_GENERATION_FIELDS = ("thinkingConfig", "maxOutputTokens")
X12_MODELS = {
    **{name: MODELS[name] for name in ADAPTERS if name != "claude"},
    "antigravity-claude-thinking": "antigravity/claude-sonnet-4-5-thinking",
}
SIGNATURE = "s" * 64


def _tool_history():
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Read a.py"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path": "a.py"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_1", "name": "read_file", "content": "print('a')"},
        {"role": "user", "content": "Now refactor it."},
    ]


def _provider_body(adapter, handler, messages):
    """Build the provider request as the handler's send path does, offline."""
    model = X12_MODELS[adapter]
    if adapter == "google":
        return handler._build_request_body(model, messages, PROJECT, tools=TOOLS)
    header_style = "antigravity" if adapter == "antigravity-antigravity" else "gemini-cli"
    return handler._build_request_body(
        model,
        messages,
        PROJECT,
        header_style=header_style,
        session_id=handler._session_id,
        tools=TOOLS,
    )


def _without_known_differences(body):
    body = copy.deepcopy(body)
    for field in KNOWN_ENVELOPE_FIELDS:
        body.pop(field, None)
    request = body["request"]
    for content in request["contents"]:
        for part in content["parts"]:
            for field in KNOWN_PART_FIELDS:
                part.pop(field, None)
    generation = request.pop("generationConfig", {})
    for field in KNOWN_GENERATION_FIELDS:
        generation.pop(field, None)
    if generation:
        request["generationConfig"] = generation
    for part in request.get("systemInstruction", {}).get("parts", ()):
        part["text"] = part["text"].replace(f"\n\n{CLAUDE_INTERLEAVED_THINKING_HINT}", "")
    return body


@pytest.fixture
def signature_caches():
    from koder_agent.auth.tool_utils import clear_thought_signature_cache

    clear_thought_signature_cache()
    yield
    clear_thought_signature_cache()


@pytest.mark.parametrize("adapter", list(X12_MODELS))
def test_same_history_builds_the_same_request_except_registered_differences(
    adapter, signature_caches
):
    from koder_agent.auth.tool_utils import cache_session_signature, cache_thought_signature

    handler = GoogleOAuthLLM() if adapter == "google" else AntigravityOAuthLLM()
    history = _tool_history()
    snapshot = copy.deepcopy(history)

    first = _provider_body(adapter, handler, history)
    second = _provider_body(adapter, handler, history)
    # Same cache state: identical bytes but for the envelope id.
    assert json.dumps({**first, "requestId": None}) == json.dumps({**second, "requestId": None})
    assert ("requestId" in first) == adapter.startswith("antigravity")

    # Time passes: the streamed reply cached signatures for the call and session.
    cache_thought_signature("call_1", "read_file", SIGNATURE)
    cache_session_signature(handler._session_id, SIGNATURE, 3, model=X12_MODELS[adapter])
    later = _provider_body(adapter, handler, history)

    assert json.dumps(later) != json.dumps({**first, "requestId": later.get("requestId")})
    assert json.dumps(_without_known_differences(later)) == json.dumps(
        _without_known_differences(first)
    )
    assert history == snapshot

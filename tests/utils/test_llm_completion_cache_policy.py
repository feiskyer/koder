"""One-shot prompt-cache policy of ``llm_completion`` (design 4.3, X09).

Auxiliary requests are never reused, so they must pay for no cache write.
Bodies are captured where LiteLLM 1.102 hands the finished request to httpx,
below every provider client, and answered without I/O: they are the bytes a
provider would receive.
"""

import copy
import json

import httpx
import litellm
import pytest
import yaml

from koder_agent.agentic.prompt_cache import PromptCacheConfigError
from koder_agent.config import reset_config_manager
from koder_agent.config.manager import ConfigManager
from koder_agent.utils.client import llm_completion

EXPLICIT = {"mode": "explicit"}
ANSWER = "Parser fix"
MESSAGES = [
    {"role": "system", "content": "Title the conversation."},
    {"role": "user", "content": "A long conversation about the parser."},
]
OPENAI_CHAT = "https://api.openai.com/v1/chat/completions"
GATEWAY = "https://llm-gateway.example.test/v1"
OTHER_PROXY = "https://other-proxy.example.test/v1"
AZURE_BASE = "https://koder-test.openai.azure.com"
BREAKPOINTS_DECLARED = {"endpoint_protocol": "openai_breakpoints"}
# Settings that would otherwise leak routes, keys, or cache policy into a call.
_SCRUBBED_ENV = (
    "KODER_MODEL",
    "KODER_API_KEY",
    "KODER_BASE_URL",
    "KODER_SMALL_MODEL",
    "KODER_CONTEXT_WINDOW",
    "KODER_SMALL_MODEL_CONTEXT_WINDOW",
    "KODER_PROMPT_CACHE_MODE",
    "KODER_PROMPT_CACHE_ENDPOINT_PROTOCOL",
    "OPENAI_BASE_URL",
    "OPENAI_API_BASE",
    "ANTHROPIC_BASE_URL",
    "ANTHROPIC_API_BASE",
    "DEEPSEEK_BASE_URL",
    "DEEPSEEK_API_BASE",
    "OPENROUTER_BASE_URL",
    "OPENROUTER_API_BASE",
    "CHATGPT_BASE_URL",
)
_SYNTHETIC_KEYS = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "DEEPSEEK_API_KEY",
    "OPENROUTER_API_KEY",
    "AZURE_API_KEY",
)


@pytest.fixture
def configure(monkeypatch, tmp_path):
    """Write the synthetic model config that ``llm_completion`` resolves."""
    path = tmp_path / ".koder" / "config.yaml"
    path.parent.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(ConfigManager, "DEFAULT_CONFIG_PATH", path)
    for name in _SCRUBBED_ENV:
        monkeypatch.delenv(name, raising=False)
    for name in _SYNTHETIC_KEYS:
        monkeypatch.setenv(name, "synthetic-key")
    monkeypatch.setattr(litellm, "api_base", None)

    def write(**model):
        path.write_text(yaml.safe_dump({"model": model}), encoding="utf-8")
        reset_config_manager()

    yield write
    reset_config_manager()


def _answer(url, body):
    if url.path.endswith("/messages"):
        return {
            "id": "msg_fixture",
            "type": "message",
            "role": "assistant",
            "model": body["model"],
            "content": [{"type": "text", "text": ANSWER}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 12, "output_tokens": 3},
        }
    return {
        "id": "chatcmpl-fixture",
        "object": "chat.completion",
        "created": 0,
        "model": body["model"],
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": ANSWER},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
    }


@pytest.fixture
def sent(monkeypatch):
    """Requests as LiteLLM sends them, each answered in its provider's format."""
    requests = []

    async def send(_client, request, **_kwargs):
        body = json.loads(request.content)
        requests.append((str(request.url), body))
        return httpx.Response(200, json=_answer(request.url, body), request=request)

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    return requests


def cache_fields(body):
    """Top-level cache fields of ``body`` and the number of cache markers inside it."""
    text = json.dumps(body)
    markers = text.count('"cache_control"') + text.count('"prompt_cache_breakpoint"')
    return {name: value for name, value in body.items() if "cache" in name}, markers


# GPT-5.6+ protocol: explicit mode without breakpoints, and nothing else.


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_config", "call", "sent_model"),
    [
        ({"name": "gpt-5.6", "provider": "openai"}, {}, "gpt-5.6"),
        (
            {
                "name": "claude-sonnet-4-6",
                "provider": "anthropic",
                "small_model": "openai/gpt-5.6-mini",
            },
            {"use_small": True},
            "gpt-5.6-mini",
        ),
        ({"name": "gpt-4.1", "provider": "openai"}, {"model": "openai/gpt-5.7"}, "gpt-5.7"),
        # use_small without a small model keeps the main model.
        ({"name": "gpt-5.6", "provider": "openai"}, {"use_small": True}, "gpt-5.6"),
    ],
)
async def test_gpt_5_6_auxiliary_request_body_disables_the_implicit_write(
    configure, sent, model_config, call, sent_model
):
    configure(**model_config)
    assert await llm_completion(MESSAGES, **call) == ANSWER
    [(url, body)] = sent
    assert (url, body["model"]) == (OPENAI_CHAT, sent_model)
    # prompt_cache_options is no OpenAI param LiteLLM 1.102 knows; it still
    # reaches the body, with no key, retention, or breakpoint next to it.
    assert cache_fields(body) == ({"prompt_cache_options": EXPLICIT}, 0)
    assert body["messages"] == MESSAGES


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_config", "call", "host", "sent_model"),
    [
        # Models before GPT-5.6 never get the new protocol's field.
        ({"name": "gpt-5.5", "provider": "openai"}, {}, "api.openai.com", "gpt-5.5"),
        ({"name": "gpt-4.1", "provider": "openai"}, {}, "api.openai.com", "gpt-4.1"),
        # The auxiliary model decides, not the main one.
        (
            {"name": "gpt-5.6", "provider": "openai", "small_model": "openai/gpt-5-mini"},
            {"use_small": True},
            "api.openai.com",
            "gpt-5-mini",
        ),
        # Undeclared custom endpoints and other providers pass through.
        (
            {"name": "gpt-5.6", "provider": "openai", "base_url": GATEWAY},
            {},
            "llm-gateway.example.test",
            "gpt-5.6",
        ),
        (
            {"name": "deepseek-chat", "provider": "deepseek"},
            {},
            "api.deepseek.com",
            "deepseek-chat",
        ),
        (
            {"name": "openai/gpt-5.6", "provider": "openrouter"},
            {},
            "openrouter.ai",
            "openai/gpt-5.6",
        ),
    ],
)
async def test_other_chat_routes_send_no_cache_fields(
    configure, sent, model_config, call, host, sent_model
):
    configure(**model_config)
    assert await llm_completion(MESSAGES, **call) == ANSWER
    [(url, body)] = sent
    assert (httpx.URL(url).host, body["model"]) == (host, sent_model)
    assert cache_fields(body) == ({}, 0)
    assert body["messages"] == MESSAGES


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_config", "call"),
    [
        ({"name": "claude-haiku-4-5", "provider": "anthropic"}, {}),
        # A GPT-5.6 main model lends its capabilities to no other auxiliary model.
        (
            {"name": "gpt-5.6", "provider": "openai", "small_model": "anthropic/claude-haiku-4-5"},
            {"use_small": True},
        ),
    ],
)
async def test_anthropic_auxiliary_request_body_has_no_markers(configure, sent, model_config, call):
    configure(**model_config)
    assert await llm_completion(MESSAGES, **call) == ANSWER
    [(url, body)] = sent
    assert (url, body["model"]) == ("https://api.anthropic.com/v1/messages", "claude-haiku-4-5")
    assert cache_fields(body) == ({}, 0)


# The endpoint is the one the call actually reaches.


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_config", "call", "env", "sent_model"),
    [
        ({"name": "qwen3-coder", "provider": "openai", "base_url": GATEWAY}, {}, {}, "qwen3-coder"),
        # A small model on the configured base_url is bound by the declaration too.
        (
            {
                "name": "qwen3-coder",
                "provider": "openai",
                "base_url": GATEWAY,
                "small_model": "qwen3-mini",
            },
            {"use_small": True},
            {},
            "qwen3-mini",
        ),
        # So is another provider's model that KODER_BASE_URL sends there.
        (
            {"name": "qwen3-coder", "provider": "openai"},
            {"model": "deepseek/deepseek-chat"},
            {"KODER_BASE_URL": GATEWAY},
            "deepseek-chat",
        ),
    ],
)
async def test_declared_breakpoints_apply_to_calls_to_the_configured_base_url(
    configure, sent, monkeypatch, model_config, call, env, sent_model
):
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    configure(**model_config, prompt_cache=BREAKPOINTS_DECLARED)
    assert await llm_completion(MESSAGES, **call) == ANSWER
    [(url, body)] = sent
    assert (url, body["model"]) == (f"{GATEWAY}/chat/completions", sent_model)
    assert cache_fields(body) == ({"prompt_cache_options": EXPLICIT}, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("prompt_cache", "expected"),
    [
        # Azure OpenAI v1 takes only the session key, which one-shot requests omit.
        ({}, {}),
        # Breakpoints there are the user's call; LiteLLM's Azure handler keeps the field.
        (BREAKPOINTS_DECLARED, {"prompt_cache_options": EXPLICIT}),
    ],
)
async def test_azure_auxiliary_requests_follow_the_declaration(
    configure, sent, monkeypatch, prompt_cache, expected
):
    # Set beforehand, so the call's provider setup writes nothing into os.environ.
    monkeypatch.setenv("AZURE_API_BASE", AZURE_BASE)
    monkeypatch.setenv("AZURE_API_VERSION", "v1")
    configure(
        name="my-gpt-deployment",
        provider="azure",
        base_url=AZURE_BASE,
        azure_api_version="v1",
        prompt_cache=prompt_cache,
    )
    assert await llm_completion(MESSAGES) == ANSWER
    [(url, body)] = sent
    assert url == f"{AZURE_BASE}/openai/v1/chat/completions"
    assert cache_fields(body) == (expected, 0)


@pytest.mark.asyncio
async def test_declarations_do_not_follow_calls_to_another_endpoint(configure, sent, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_BASE_URL", OTHER_PROXY)
    configure(
        name="qwen3-coder", provider="openai", base_url=GATEWAY, prompt_cache=BREAKPOINTS_DECLARED
    )
    assert await llm_completion(MESSAGES, model="deepseek/deepseek-chat") == ANSWER
    [(url, body)] = sent
    assert url == f"{OTHER_PROXY}/chat/completions"
    assert cache_fields(body) == ({}, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "fallback"),
    [
        ("openai", "OPENAI_API_BASE"),
        ("openai", "litellm.api_base"),
        # Koder reads OPENAI_BASE_URL for openai and custom only, while chatgpt
        # without an OAuth login reaches LiteLLM's OpenAI route as well.
        ("chatgpt", "OPENAI_BASE_URL"),
    ],
)
async def test_litellm_default_base_fallbacks_are_unknown_endpoints(
    configure, sent, monkeypatch, provider, fallback
):
    # Koder passes no base_url here, yet LiteLLM's OpenAI chat handler leaves
    # api.openai.com for the fallback gateway.
    if fallback == "litellm.api_base":
        monkeypatch.setattr(litellm, "api_base", GATEWAY)
    else:
        monkeypatch.setenv(fallback, GATEWAY)
    configure(name="gpt-5.6", provider=provider, api_key="synthetic-key")
    assert await llm_completion(MESSAGES) == ANSWER
    [(url, body)] = sent
    assert url == f"{GATEWAY}/chat/completions"
    assert cache_fields(body) == ({}, 0)


# Modes and caller-managed requests.


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "mode", "expected"),
    [
        ("gpt-5.6", "passthrough", {}),
        ("gpt-5.6", "prefix_only", {"prompt_cache_options": EXPLICIT}),
        # A one-shot request writes no stable prefix, so prefix_only needs no
        # breakpoints and the call still goes out.
        ("gpt-5-mini", "prefix_only", {}),
    ],
)
async def test_one_shot_policy_follows_the_mode(
    configure, sent, monkeypatch, model, mode, expected
):
    monkeypatch.setenv("KODER_PROMPT_CACHE_MODE", mode)
    configure(name=model, provider="openai")
    assert await llm_completion(MESSAGES) == ANSWER
    [(_url, body)] = sent
    assert cache_fields(body) == (expected, 0)


@pytest.mark.asyncio
async def test_caller_cache_markers_stay_untouched(configure, sent):
    configure(name="gpt-5.6", provider="openai")
    part = {"type": "text", "text": "A long conversation.", "prompt_cache_breakpoint": EXPLICIT}
    messages = [MESSAGES[0], {"role": "user", "content": [part]}]
    original = copy.deepcopy(messages)
    assert await llm_completion(messages) == ANSWER
    [(_url, body)] = sent
    # The caller manages caching: no mode joins its breakpoint.
    assert cache_fields(body) == ({}, 1)
    assert body["messages"] == original
    assert messages == original


@pytest.mark.asyncio
async def test_invalid_prompt_cache_setting_fails_before_io(configure, sent, monkeypatch):
    monkeypatch.setenv("KODER_PROMPT_CACHE_MODE", "always")
    configure(name="gpt-5.6", provider="openai")
    with pytest.raises(PromptCacheConfigError, match="Invalid KODER_PROMPT_CACHE_MODE"):
        await llm_completion(MESSAGES)
    assert sent == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model_config", "decision"),
    [
        ({"name": "gpt-5.6", "provider": "openai"}, ("applied", "openai_api", "auto", "auto")),
        (
            {"name": "gpt-4.1", "provider": "openai"},
            ("passthrough", "openai_api", "auto", "passthrough"),
        ),
    ],
)
async def test_the_usage_record_carries_the_one_shot_decision(
    configure, sent, model_config, decision
):
    from koder_agent.core.usage_collector import UsageOwner
    from koder_agent.core.usage_tracker import UsageTracker

    configure(**model_config)
    owner = UsageOwner(tracker=UsageTracker(), session_id="one-shot-owner")

    assert await llm_completion(MESSAGES, usage_owner=owner, operation_kind="title") == ANSWER

    (record,) = owner.tracker.recent_requests()
    assert (
        record["cache_decision"],
        record["cache_decision_reason"],
        record["cache_requested_mode"],
        record["cache_effective_mode"],
    ) == decision

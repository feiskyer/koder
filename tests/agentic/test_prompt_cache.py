"""Prompt-cache capability decisions (design 4.1-4.4): C01, C02, C04, C05, X09, X10."""

import hashlib
import re
import socket
from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import pytest
import yaml
from agents.model_settings import ModelSettings
from agents.run_internal.prompt_cache_key import (
    PromptCacheKeyResolver,
    model_settings_with_prompt_cache_key,
)
from pydantic import ValidationError

from koder_agent.agentic.prompt_cache import (
    CALLER_MANAGED,
    DECLARED_BY_USER,
    ENDPOINT_PROTOCOLS,
    UNKNOWN_ENDPOINT,
    CacheCapabilities,
    PromptCacheConfigError,
    PromptCacheSettings,
    caller_cache_fields,
    fork_prompt_cache_key,
    resolve_cache_capabilities,
    resolve_prompt_cache_settings,
    session_prompt_cache_key,
    task_delegate_prompt_cache_key,
)
from koder_agent.config.manager import ConfigManager
from koder_agent.config.models import ModelConfig, PromptCacheConfig

NATIVE = {"transport": "native_responses", "provider": "openai"}
CHAT = {"transport": "litellm_chat"}
OAUTH = {"transport": "oauth"}
AZURE_V1 = "https://koder-test.openai.azure.com/openai/v1"
GATEWAY = "https://llm-gateway.example.com/v1"
NO_FIELDS = {
    "prompt_cache_key": False,
    "openai_breakpoints": False,
    "anthropic_blocks": False,
    "sticky_session_id": False,
    "top_level_automatic": False,
}


def decide(route: dict, model: str, **kwargs) -> CacheCapabilities:
    return resolve_cache_capabilities(model=model, **route, **kwargs)


def fields(decision: CacheCapabilities) -> dict[str, bool]:
    return {name: getattr(decision, name) for name in NO_FIELDS}


class _DefaultKeyModel:
    """A model on which the SDK Runner generates its default prompt cache key."""

    def _supports_default_prompt_cache_key(self) -> bool:
        return True


def _sdk_key(session_id: str, settings: ModelSettings | None = None) -> str | None:
    return PromptCacheKeyResolver().resolve(
        settings or ModelSettings(),
        model=_DefaultKeyModel(),
        conversation_id=None,
        session=SimpleNamespace(session_id=session_id),
        group_id=None,
    )


# C01: OpenAI new breakpoint protocol on the official API.


@pytest.mark.parametrize(
    ("route", "model", "base_url"),
    [
        (NATIVE, "gpt-5.6", None),
        (NATIVE, "gpt-5.6", "https://api.openai.com/v1"),
        # llm_completion sends native OpenAI models through LiteLLM as openai/<model>.
        (CHAT, "openai/gpt-5.6", None),
    ],
)
def test_c01_auto_keeps_implicit_caching_and_allows_breakpoints(route, model, base_url):
    assert decide(route, model, base_url=base_url) == CacheCapabilities(
        requested_mode="auto",
        effective_mode="auto",
        entry="openai_api",
        reason="openai_api",
        protocol="openai_breakpoints",
        prompt_cache_key=True,
        openai_breakpoints=True,
        history_caching_effective=True,
        one_shot_policy="explicit_no_breakpoint",
    )


def test_c01_prefix_only_marks_only_the_stable_prefix():
    # Explicit mode drops the implicit breakpoint, so the history is not cached.
    assert decide(NATIVE, "gpt-5.6", mode="prefix_only") == CacheCapabilities(
        requested_mode="prefix_only",
        effective_mode="prefix_only",
        entry="openai_api",
        reason="openai_api",
        protocol="openai_breakpoints",
        prompt_cache_key=True,
        openai_breakpoints=True,
        history_caching_effective=False,
        one_shot_policy="explicit_no_breakpoint",
    )


def test_c01_passthrough_adds_nothing_but_keeps_provider_caching():
    assert decide(NATIVE, "gpt-5.6", mode="passthrough") == CacheCapabilities(
        requested_mode="passthrough",
        effective_mode="passthrough",
        entry="openai_api",
        reason="openai_api",
        protocol="openai_breakpoints",
        history_caching_effective=True,
    )


@pytest.mark.parametrize(
    "model",
    ["gpt-5.6", "gpt-5.6-mini", "gpt-5.6-codex", "gpt-5.6-2026-07-15", "GPT-5.7", "gpt-5.10"]
    + ["gpt-6", "gpt-6-pro"],
)
def test_c01_breakpoints_cover_gpt_5_6_and_later_families(model):
    assert decide(NATIVE, model).openai_breakpoints


@pytest.mark.parametrize(
    ("route", "model", "base_url", "entry"),
    [
        (NATIVE, "gpt-5.6", GATEWAY, UNKNOWN_ENDPOINT),
        (CHAT, "openai/gpt-5.6", GATEWAY, UNKNOWN_ENDPOINT),
        # The SDK also treats only HTTPS on api.openai.com as the official client.
        (NATIVE, "gpt-5.6", "http://api.openai.com/v1", UNKNOWN_ENDPOINT),
        (NATIVE, "gpt-5.6", "https://api.openai.com.evil.example/v1", UNKNOWN_ENDPOINT),
        (CHAT, "openrouter/openai/gpt-5.6", None, "openrouter_non_claude"),
        (CHAT, "openai/claude-sonnet-4-6", GATEWAY, UNKNOWN_ENDPOINT),
        (CHAT, "together_ai/anthropic/claude-sonnet-4-6", None, UNKNOWN_ENDPOINT),
    ],
)
def test_model_names_alone_never_grant_cache_fields(route, model, base_url, entry):
    decision = decide(route, model, base_url=base_url)
    assert (decision.entry, decision.protocol) == (entry, "none")
    assert fields(decision) == NO_FIELDS
    assert not decision.history_caching_effective


@pytest.mark.parametrize(
    ("route", "model", "entry"),
    [
        ({**CHAT, "provider": "anthropic"}, "claude-sonnet-4-6", "anthropic_api"),
        ({**OAUTH, "provider": "claude"}, "claude-sonnet-4-6", "claude_oauth"),
        # The routed namespace wins over the configured provider.
        ({**CHAT, "provider": "anthropic"}, "openrouter/anthropic/claude-4.5", "openrouter_claude"),
    ],
)
def test_provider_names_the_namespace_only_when_the_model_has_none(route, model, entry):
    assert decide(route, model).entry == entry


# C02: earlier official OpenAI models and session-level keys (decision D2).


@pytest.mark.parametrize(
    "model",
    ["gpt-5.5", "gpt-5.5-pro", "gpt-5", "gpt-5.1-codex", "gpt-4.1", "gpt-4o", "o3", "o4-mini"]
    + ["chatgpt-4o-latest", "gpt-oss-120b"],
)
def test_c02_earlier_models_get_the_key_and_no_new_protocol_fields(model):
    decision = decide(NATIVE, model)
    assert fields(decision) == {**NO_FIELDS, "prompt_cache_key": True}
    assert decision.protocol == "openai_key_only"
    assert decision.one_shot_policy == "passthrough"
    assert decision.history_caching_effective


def test_c02_session_key_is_stable_per_session_and_distinct_across_sessions():
    key = session_prompt_cache_key("session-a")
    assert key == session_prompt_cache_key("session-a")
    assert key != session_prompt_cache_key("session-b")
    assert key == "agents-sdk:session:" + hashlib.sha256(b"session-a").hexdigest()[:32]


def test_c02_forks_inherit_the_parent_key_and_delegates_use_their_own():
    parent = session_prompt_cache_key("parent-session")
    assert fork_prompt_cache_key("parent-session") == parent
    assert fork_prompt_cache_key("parent-session") != session_prompt_cache_key("fork-session")
    delegate = task_delegate_prompt_cache_key("delegate-session")
    assert delegate == session_prompt_cache_key("delegate-session")
    assert delegate != parent


@pytest.mark.parametrize(
    "session_id",
    ["20260928-120000-3f9a", "  padded-session\n", "会话-é", "x" * 512],
)
def test_session_key_matches_the_installed_sdk_byte_for_byte(session_id):
    assert session_prompt_cache_key(session_id) == _sdk_key(session_id)


def test_koder_key_replaces_the_sdk_default_instead_of_adding_one():
    key = session_prompt_cache_key("session-a")
    settings = model_settings_with_prompt_cache_key(ModelSettings(), key)
    assert settings.extra_args == {"prompt_cache_key": key}
    assert _sdk_key("session-a", settings) is None


@pytest.mark.parametrize("session_id", ["", "   "])
def test_session_key_requires_a_session_id(session_id):
    with pytest.raises(ValueError, match="non-empty session id"):
        session_prompt_cache_key(session_id)
    # Without a session id the SDK falls back to a run-scoped key as well.
    assert _sdk_key(session_id).startswith("agents-sdk:run:")


# C04: custom gateways, subscription routes, and unsupported prefix_only.


@pytest.mark.parametrize(
    ("route", "model", "base_url"),
    [
        (CHAT, "openai/qwen3-coder", GATEWAY),
        (CHAT, "anthropic/claude-sonnet-4-6", "https://claude-proxy.example.com"),
        (CHAT, "vertex_ai/claude-sonnet-4-5@20250929", "https://vertex-proxy.example.com"),
        (CHAT, "ollama/llama3.1", "http://localhost:11434"),
        (NATIVE, "gpt-5.6", GATEWAY),
    ],
)
def test_c04_undeclared_custom_endpoints_pass_through(route, model, base_url):
    assert decide(route, model, base_url=base_url) == CacheCapabilities(
        requested_mode="auto",
        effective_mode="passthrough",
        entry=UNKNOWN_ENDPOINT,
        reason=UNKNOWN_ENDPOINT,
        protocol="none",
    )


@pytest.mark.parametrize(
    ("route", "model", "entry"),
    [
        (OAUTH, "litellm/claude/claude-sonnet-4-6", "claude_oauth"),
        (OAUTH, "litellm/chatgpt/gpt-5.6", "chatgpt_oauth"),
        (OAUTH, "litellm/google/gemini-2.5-pro", "google_oauth"),
        (OAUTH, "litellm/antigravity/claude-sonnet-4-5", "antigravity_oauth"),
        (OAUTH, "litellm/unregistered/model", UNKNOWN_ENDPOINT),
        (CHAT, "litellm/github_copilot/claude-sonnet-4.5", "github_copilot"),
        ({"transport": "litellm_responses"}, "github_copilot/gpt-5.1-codex", "github_copilot"),
    ],
)
@pytest.mark.parametrize("declared", ENDPOINT_PROTOCOLS)
def test_c04_subscription_routes_pass_through_and_ignore_declarations(
    route, model, entry, declared
):
    # KODER_BASE_URL also reaches subscription routes; a declaration still does not.
    decision = decide(route, model, base_url=GATEWAY, endpoint_protocol=declared)
    assert decision == CacheCapabilities(
        requested_mode="auto",
        effective_mode="passthrough",
        entry=entry,
        reason=entry,
        protocol="none",
    )


def test_c04_chatgpt_oauth_session_key_needs_the_internal_flag():
    model = "litellm/chatgpt/gpt-5.6"
    assert not decide(OAUTH, model).prompt_cache_key
    enabled = decide(OAUTH, model, chatgpt_oauth_session_key=True)
    assert fields(enabled) == {**NO_FIELDS, "prompt_cache_key": True}
    assert (enabled.reason, enabled.protocol) == ("chatgpt_oauth", "openai_key_only")
    passthrough = decide(OAUTH, model, chatgpt_oauth_session_key=True, mode="passthrough")
    assert not passthrough.prompt_cache_key
    claude = decide(OAUTH, "litellm/claude/claude-sonnet-4-6", chatgpt_oauth_session_key=True)
    assert fields(claude) == NO_FIELDS


@pytest.mark.parametrize(
    ("route", "model", "base_url", "declared"),
    [
        (CHAT, "openai/qwen3-coder", GATEWAY, "unknown"),
        (CHAT, "openai/qwen3-coder", GATEWAY, "openai_key_only"),
        (OAUTH, "litellm/claude/claude-sonnet-4-6", None, "anthropic_blocks"),
        (OAUTH, "litellm/chatgpt/gpt-5.6", None, "unknown"),
        (CHAT, "github_copilot/gpt-5.6", None, "unknown"),
        (NATIVE, "gpt-4.1", None, "unknown"),
        (NATIVE, "gpt-5.6", AZURE_V1, "unknown"),
        (CHAT, "gemini/gemini-2.5-pro", None, "unknown"),
        (CHAT, "deepseek/deepseek-chat", None, "unknown"),
        (CHAT, "vertex_ai/gemini-2.5-pro", None, "anthropic_blocks"),
        (NATIVE, "gpt-5.6", GATEWAY, "anthropic_blocks"),
    ],
)
def test_c04_prefix_only_without_explicit_breakpoints_fails_before_io(
    monkeypatch, route, model, base_url, declared
):
    def no_network(*_args, **_kwargs):
        raise AssertionError("prompt cache decisions must not open sockets")

    monkeypatch.setattr(socket, "socket", no_network)
    monkeypatch.setattr(socket, "create_connection", no_network)
    with pytest.raises(PromptCacheConfigError) as raised:
        decide(route, model, base_url=base_url, mode="prefix_only", endpoint_protocol=declared)
    message = str(raised.value)
    assert "prefix_only requires explicit cache breakpoints" in message
    assert repr(model) in message
    assert "KODER_PROMPT_CACHE_MODE to auto or passthrough" in message


def test_c04_prefix_only_error_explains_an_inapplicable_declaration():
    with pytest.raises(PromptCacheConfigError, match="declared anthropic_blocks does not apply"):
        decide(
            CHAT,
            "vertex_ai/gemini-2.5-pro",
            mode="prefix_only",
            endpoint_protocol="anthropic_blocks",
        )
    with pytest.raises(
        PromptCacheConfigError, match="or declare model.prompt_cache.endpoint_protocol"
    ):
        decide(CHAT, "openai/qwen3-coder", base_url=GATEWAY, mode="prefix_only")


# C05: caller-provided cache parameters.


@pytest.mark.parametrize(
    ("settings", "expected"),
    [
        (ModelSettings(extra_args={"prompt_cache_key": "caller-key"}), {"prompt_cache_key"}),
        (ModelSettings(extra_body={"prompt_cache_key": None}), {"prompt_cache_key"}),
        (ModelSettings(prompt_cache_options={"mode": "explicit"}), {"prompt_cache_options"}),
        (ModelSettings(prompt_cache_retention="24h"), {"prompt_cache_retention"}),
        (ModelSettings(extra_body={"cache_control": {"type": "ephemeral"}}), {"cache_control"}),
        (
            ModelSettings(
                prompt_cache_retention="24h",
                extra_args={"prompt_cache_retention": "24h", "prompt_cache_key": "k"},
            ),
            {"prompt_cache_retention", "prompt_cache_key"},
        ),
    ],
)
def test_c05_caller_cache_fields_are_detected(settings, expected):
    assert caller_cache_fields(settings) == expected


def test_c05_settings_without_cache_fields_are_not_caller_managed():
    settings = ModelSettings(metadata={"source": "koder"}, max_tokens=100, extra_args={"seed": 1})
    assert caller_cache_fields(settings) == frozenset()
    assert caller_cache_fields(None) == frozenset()


def test_c05_a_present_key_opts_out_of_koder_and_the_sdk_alike():
    settings = ModelSettings(extra_body={"prompt_cache_key": None})
    assert _sdk_key("session-a", settings) is None
    assert caller_cache_fields(settings) == {"prompt_cache_key"}


def test_c05_the_runner_default_and_koder_keys_are_not_caller_fields():
    # The Runner adds its default key to extra_args before a model wrapper sees
    # the settings; without the owner's key it looks like a caller's.
    key = session_prompt_cache_key("session-a")
    injected = model_settings_with_prompt_cache_key(ModelSettings(), _sdk_key("session-a"))
    assert caller_cache_fields(injected) == {"prompt_cache_key"}
    assert caller_cache_fields(injected, generated_prompt_cache_key=key) == frozenset()
    caller_managed = bool(caller_cache_fields(injected, generated_prompt_cache_key=key))
    decision = decide(NATIVE, "gpt-5.6", caller_managed=caller_managed)
    assert (decision.reason, decision.openai_breakpoints) == ("openai_api", True)
    # A fork writes its parent's key itself.
    fork_key = fork_prompt_cache_key("parent-session")
    forked = model_settings_with_prompt_cache_key(ModelSettings(), fork_key)
    assert caller_cache_fields(forked, generated_prompt_cache_key=fork_key) == frozenset()


@pytest.mark.parametrize(
    ("settings", "expected"),
    [
        (ModelSettings(extra_args={"prompt_cache_key": "caller-key"}), {"prompt_cache_key"}),
        (
            ModelSettings(extra_args={"prompt_cache_key": session_prompt_cache_key("session-b")}),
            {"prompt_cache_key"},
        ),
        (
            model_settings_with_prompt_cache_key(
                ModelSettings(prompt_cache_options={"mode": "explicit"}),
                session_prompt_cache_key("session-a"),
            ),
            {"prompt_cache_options"},
        ),
    ],
)
def test_c05_caller_fields_next_to_the_generated_key_still_count(settings, expected):
    key = session_prompt_cache_key("session-a")
    assert caller_cache_fields(settings, generated_prompt_cache_key=key) == expected


@pytest.mark.parametrize(
    "settings",
    [
        ModelSettings(extra_args={"prompt_cache_key": "a"}, extra_body={"prompt_cache_key": "b"}),
        ModelSettings(
            prompt_cache_options={"mode": "explicit"},
            extra_args={"prompt_cache_options": {"mode": "implicit"}},
        ),
        ModelSettings(extra_args={"prompt_cache_options": {"mode": "sometimes"}}),
        ModelSettings(extra_body={"prompt_cache_options": "explicit"}),
    ],
)
def test_c05_contradictory_caller_fields_are_rejected_locally(settings):
    with pytest.raises(PromptCacheConfigError):
        caller_cache_fields(settings)


@pytest.mark.parametrize(
    ("route", "model", "base_url", "mode"),
    [
        (NATIVE, "gpt-5.6", None, "auto"),
        (NATIVE, "gpt-4.1", None, "auto"),
        (NATIVE, "gpt-5.6", AZURE_V1, "auto"),
        (CHAT, "anthropic/claude-sonnet-4-6", None, "prefix_only"),
        (CHAT, "openrouter/anthropic/claude-sonnet-4.5", None, "auto"),
        # Koder adds nothing to a caller-managed request, so prefix_only cannot fail.
        (NATIVE, "gpt-4.1", None, "prefix_only"),
        (CHAT, "gemini/gemini-2.5-flash", None, "prefix_only"),
    ],
)
def test_c05_caller_managed_requests_get_no_koder_fields(route, model, base_url, mode):
    decision = decide(route, model, base_url=base_url, mode=mode, caller_managed=True)
    assert decision.reason == CALLER_MANAGED
    assert decision.entry == decide(route, model, base_url=base_url).entry
    assert decision.requested_mode == mode
    assert decision.effective_mode == "passthrough"
    # No key, marker, or OpenRouter session id is added next to the caller's fields.
    assert fields(decision) == NO_FIELDS
    assert decision.one_shot_policy == "passthrough"
    assert not decision.history_caching_effective


# X09: one-shot auxiliary requests.


@pytest.mark.parametrize(
    ("route", "model", "base_url", "kwargs", "policy"),
    [
        (CHAT, "openai/gpt-5.6", None, {}, "explicit_no_breakpoint"),
        (CHAT, "openai/gpt-5.6", None, {"mode": "prefix_only"}, "explicit_no_breakpoint"),
        (CHAT, "openai/gpt-5.6", None, {"mode": "passthrough"}, "passthrough"),
        (CHAT, "openai/gpt-5.5", None, {}, "passthrough"),
        (CHAT, "openai/gpt-4.1", None, {}, "passthrough"),
        (CHAT, "openai/gpt-5.6", AZURE_V1, {}, "passthrough"),
        (
            CHAT,
            "openai/gpt-5.6",
            AZURE_V1,
            {"endpoint_protocol": "openai_breakpoints"},
            "explicit_no_breakpoint",
        ),
        (CHAT, "anthropic/claude-haiku-4-5", None, {}, "no_markers"),
        (CHAT, "vertex_ai/claude-haiku-4-5@20251001", None, {"mode": "prefix_only"}, "no_markers"),
        (CHAT, "anthropic/claude-haiku-4-5", None, {"mode": "passthrough"}, "passthrough"),
        (CHAT, "gemini/gemini-2.5-flash", None, {}, "passthrough"),
        (CHAT, "deepseek/deepseek-chat", None, {}, "passthrough"),
        (OAUTH, "litellm/claude/claude-haiku-4-5", None, {}, "passthrough"),
        (CHAT, "openai/qwen3-coder", GATEWAY, {}, "passthrough"),
        # prefix_only on a small model without explicit breakpoints.
        (CHAT, "openai/gpt-5-mini", None, {"mode": "prefix_only"}, "passthrough"),
        (CHAT, "openai/gpt-5.6", AZURE_V1, {"mode": "prefix_only"}, "passthrough"),
        (CHAT, "gemini/gemini-2.5-flash", None, {"mode": "prefix_only"}, "passthrough"),
        (OAUTH, "litellm/claude/claude-haiku-4-5", None, {"mode": "prefix_only"}, "passthrough"),
    ],
)
def test_x09_one_shot_policy(route, model, base_url, kwargs, policy):
    decision = decide(route, model, base_url=base_url, one_shot=True, **kwargs)
    assert decision.one_shot_policy == policy


@pytest.mark.parametrize(
    ("route", "model", "base_url", "entry", "protocol", "history"),
    [
        (CHAT, "openai/gpt-5-mini", None, "openai_api", "openai_key_only", True),
        (CHAT, "gemini/gemini-2.5-flash", None, "gemini_api", "implicit_prefix", True),
        (CHAT, "openai/qwen3-coder", GATEWAY, UNKNOWN_ENDPOINT, "none", False),
        (OAUTH, "litellm/claude/claude-haiku-4-5", None, "claude_oauth", "none", False),
    ],
)
def test_x09_unsupported_prefix_only_fails_sessions_but_not_one_shot_requests(
    route, model, base_url, entry, protocol, history
):
    # A one-shot request writes no stable prefix, so its policy needs no breakpoints.
    with pytest.raises(PromptCacheConfigError, match="prefix_only requires"):
        decide(route, model, base_url=base_url, mode="prefix_only")
    decision = decide(route, model, base_url=base_url, mode="prefix_only", one_shot=True)
    assert decision == CacheCapabilities(
        requested_mode="prefix_only",
        effective_mode="passthrough",
        entry=entry,
        reason=entry,
        protocol=protocol,
        history_caching_effective=history,
    )


@pytest.mark.parametrize(
    ("route", "model", "mode"),
    [
        (CHAT, "openai/gpt-5.6", "prefix_only"),
        (CHAT, "anthropic/claude-haiku-4-5", "prefix_only"),
        (CHAT, "openai/gpt-5-mini", "auto"),
        (CHAT, "openai/gpt-5.6", "passthrough"),
    ],
)
def test_x09_one_shot_resolution_otherwise_matches_the_session_one(route, model, mode):
    assert decide(route, model, mode=mode, one_shot=True) == decide(route, model, mode=mode)


# X10: platform entries and user declarations.


@pytest.mark.parametrize(
    ("route", "model", "base_url", "api_version"),
    [
        (NATIVE, "gpt-5.6", AZURE_V1, None),
        (NATIVE, "gpt-5.6", AZURE_V1 + "/", None),
        # llm_completion reaches the same deployment through LiteLLM's OpenAI provider.
        (CHAT, "openai/gpt-5.6", AZURE_V1, None),
        (CHAT, "azure/my-gpt-deployment", "https://koder-test.openai.azure.com", "v1"),
        (CHAT, "azure/my-gpt-deployment", "https://koder-test.openai.azure.com", "preview"),
        (CHAT, "azure/my-gpt-deployment", AZURE_V1, None),
    ],
)
def test_x10_azure_openai_v1_sends_only_the_session_key(route, model, base_url, api_version):
    decision = decide(route, model, base_url=base_url, api_version=api_version)
    assert decision == CacheCapabilities(
        requested_mode="auto",
        effective_mode="auto",
        entry="azure_openai_v1",
        reason="azure_openai_v1",
        protocol="openai_key_only",
        prompt_cache_key=True,
        history_caching_effective=True,
    )


@pytest.mark.parametrize(
    ("route", "model", "base_url", "api_version"),
    [
        # Legacy API versions may reject unknown request fields.
        (CHAT, "azure/my-gpt-deployment", "https://koder-test.openai.azure.com", "2024-10-21"),
        (CHAT, "azure/my-gpt-deployment", None, "v1"),
        (NATIVE, "gpt-5.6", "https://koder-test.openai.azure.com/openai/deployments/x", None),
        (NATIVE, "gpt-5.6", "http://koder-test.openai.azure.com/openai/v1", None),
        (NATIVE, "gpt-5.6", "https://koder-test.openai.azure.com.evil.example/openai/v1", None),
        (NATIVE, "gpt-5.6", "https://koder-test.cognitiveservices.azure.com/openai/v1", None),
    ],
)
def test_x10_azure_entry_needs_an_azure_openai_v1_endpoint(route, model, base_url, api_version):
    decision = decide(route, model, base_url=base_url, api_version=api_version)
    assert decision.entry == UNKNOWN_ENDPOINT
    assert fields(decision) == NO_FIELDS


@pytest.mark.parametrize(
    ("route", "model", "base_url", "api_version"),
    [
        (NATIVE, "gpt-5.6", AZURE_V1, None),
        (CHAT, "azure/my-gpt-deployment", "https://koder-test.openai.azure.com", "v1"),
    ],
)
def test_x10_azure_breakpoints_need_a_declaration(route, model, base_url, api_version):
    decision = decide(
        route,
        model,
        base_url=base_url,
        api_version=api_version,
        endpoint_protocol="openai_breakpoints",
    )
    assert (decision.entry, decision.reason) == ("azure_openai_v1", DECLARED_BY_USER)
    assert fields(decision) == {**NO_FIELDS, "prompt_cache_key": True, "openai_breakpoints": True}
    assert decision.history_caching_effective


@pytest.mark.parametrize(
    ("model", "base_url", "entry"),
    [
        ("anthropic/claude-sonnet-4-6", None, "anthropic_api"),
        ("litellm/anthropic/claude-opus-4-6", "https://api.anthropic.com", "anthropic_api"),
        (
            "anthropic/claude-opus-4-6",
            "https://koder-test.services.ai.azure.com/anthropic",
            "foundry_claude",
        ),
        (
            "azure_ai/claude-sonnet-4-5",
            "https://koder-test.services.ai.azure.com",
            "foundry_claude",
        ),
        ("bedrock/anthropic.claude-3-5-sonnet-20240620-v1:0", None, "bedrock_claude"),
        ("bedrock/us.anthropic.claude-sonnet-4-5-20250929-v1:0", None, "bedrock_claude"),
        (
            "bedrock/converse/global.anthropic.claude-sonnet-4-5-20250929-v1:0",
            "https://bedrock-runtime.us-east-1.amazonaws.com",
            "bedrock_claude",
        ),
        ("vertex_ai/claude-sonnet-4-5@20250929", None, "vertex_claude"),
        (
            "vertex_ai/claude-opus-4-1@20250805",
            "https://us-east5-aiplatform.googleapis.com",
            "vertex_claude",
        ),
        ("openrouter/anthropic/claude-sonnet-4.5", None, "openrouter_claude"),
    ],
)
def test_x10_anthropic_family_entries_allow_block_markers(model, base_url, entry):
    auto = decide(CHAT, model, base_url=base_url)
    sticky = entry == "openrouter_claude"
    assert (auto.entry, auto.reason, auto.protocol) == (entry, entry, "anthropic_blocks")
    assert fields(auto) == {**NO_FIELDS, "anthropic_blocks": True, "sticky_session_id": sticky}
    assert auto.history_caching_effective
    assert auto.one_shot_policy == "no_markers"
    prefix_only = decide(CHAT, model, base_url=base_url, mode="prefix_only")
    assert prefix_only.anthropic_blocks
    assert not prefix_only.history_caching_effective
    passthrough = decide(CHAT, model, base_url=base_url, mode="passthrough")
    assert fields(passthrough) == NO_FIELDS
    assert not passthrough.history_caching_effective


@pytest.mark.parametrize(
    ("model", "base_url", "entry"),
    [
        ("vertex_ai/gemini-2.5-pro", None, "vertex_ai_non_claude"),
        (
            "vertex_ai/gemini-3-pro-preview",
            "https://us-central1-aiplatform.googleapis.com",
            "vertex_ai_non_claude",
        ),
        ("vertex_ai/gemini-2.5-pro", "https://vertex-proxy.example.com", UNKNOWN_ENDPOINT),
        (
            "bedrock/amazon.nova-pro-v1:0",
            "https://bedrock-runtime.us-east-1.amazonaws.com",
            "bedrock_non_claude",
        ),
        (
            "openrouter/google/gemini-2.5-pro",
            "https://openrouter.ai/api/v1",
            "openrouter_non_claude",
        ),
        ("gemini/gemini-2.5-pro", "https://generativelanguage.googleapis.com", "gemini_api"),
    ],
)
@pytest.mark.parametrize("declared", ["unknown", "anthropic_blocks"])
def test_x10_non_claude_models_never_get_cache_control(model, base_url, entry, declared):
    # LiteLLM turns message cache_control on Gemini routes into paid cachedContents.
    decision = decide(CHAT, model, base_url=base_url, endpoint_protocol=declared)
    assert (decision.entry, decision.reason) == (entry, entry)
    assert not decision.anthropic_blocks
    assert fields(decision) == NO_FIELDS
    assert decision.one_shot_policy == "passthrough"


def test_x10_declared_blocks_still_reach_claude_behind_a_platform_proxy():
    decision = decide(
        CHAT,
        "vertex_ai/claude-sonnet-4-5@20250929",
        base_url="https://vertex-proxy.example.com",
        endpoint_protocol="anthropic_blocks",
    )
    assert (decision.entry, decision.reason) == (UNKNOWN_ENDPOINT, DECLARED_BY_USER)
    assert decision.anthropic_blocks


@pytest.mark.parametrize(
    ("model", "entry"),
    [("gemini/gemini-2.5-pro", "gemini_api"), ("deepseek/deepseek-chat", "deepseek_api")],
)
@pytest.mark.parametrize("mode", ["auto", "passthrough"])
def test_x10_implicit_prefix_providers_need_no_fields(model, entry, mode):
    assert decide(CHAT, model, mode=mode) == CacheCapabilities(
        requested_mode=mode,
        effective_mode="passthrough",
        entry=entry,
        reason=entry,
        protocol="implicit_prefix",
        history_caching_effective=True,
    )


@pytest.mark.parametrize(
    ("route", "model", "declared", "expected", "history"),
    [
        (CHAT, "openai/claude-sonnet-4-6", "anthropic_blocks", {"anthropic_blocks": True}, True),
        (CHAT, "openai/qwen3-coder", "openai_key_only", {"prompt_cache_key": True}, True),
        (
            NATIVE,
            "gpt-next",
            "openai_breakpoints",
            {"prompt_cache_key": True, "openai_breakpoints": True},
            True,
        ),
        (CHAT, "openai/qwen3-coder", "implicit_prefix", {}, True),
    ],
)
def test_x10_declared_protocol_applies_to_the_configured_endpoint(
    route, model, declared, expected, history
):
    decision = decide(route, model, base_url=GATEWAY, endpoint_protocol=declared)
    assert (decision.entry, decision.reason, decision.protocol) == (
        UNKNOWN_ENDPOINT,
        DECLARED_BY_USER,
        declared,
    )
    assert fields(decision) == {**NO_FIELDS, **expected}
    assert decision.history_caching_effective is history


def test_x10_declarations_need_a_rendering_position_on_the_transport():
    # The Responses API has no Anthropic block-level markers.
    decision = decide(NATIVE, "gpt-5.6", base_url=GATEWAY, endpoint_protocol="anthropic_blocks")
    assert (decision.reason, decision.protocol) == (UNKNOWN_ENDPOINT, "none")
    assert fields(decision) == NO_FIELDS


def test_x10_declared_anthropic_blocks_follow_the_mode():
    kwargs = {"base_url": GATEWAY, "endpoint_protocol": "anthropic_blocks"}
    assert decide(CHAT, "openai/claude-sonnet-4-6", mode="prefix_only", **kwargs).anthropic_blocks
    passthrough = decide(CHAT, "openai/claude-sonnet-4-6", mode="passthrough", **kwargs)
    assert fields(passthrough) == NO_FIELDS
    assert not passthrough.history_caching_effective


def test_x10_declared_openai_breakpoints_can_override_a_configured_official_endpoint():
    decision = decide(
        NATIVE,
        "gpt-4.1",
        base_url="https://api.openai.com/v1",
        endpoint_protocol="openai_breakpoints",
    )
    assert (decision.entry, decision.reason) == ("openai_api", DECLARED_BY_USER)
    assert decision.openai_breakpoints


@pytest.mark.parametrize(
    ("route", "model", "entry", "declared"),
    [
        # A small model on another provider's default endpoint.
        (CHAT, "anthropic/claude-haiku-4-5", "anthropic_api", "openai_key_only"),
        (CHAT, "gemini/gemini-2.5-flash", "gemini_api", "openai_breakpoints"),
        (NATIVE, "gpt-4.1", "openai_api", "openai_breakpoints"),
        (CHAT, "bedrock/amazon.nova-pro-v1:0", "bedrock_non_claude", "openai_key_only"),
    ],
)
def test_x10_declarations_never_reach_default_endpoints(route, model, entry, declared):
    decision = decide(route, model, endpoint_protocol=declared)
    assert decision == decide(route, model)
    assert decision.reason == entry


# Settings resolution and validation.


def test_capability_resolution_reads_only_its_arguments(monkeypatch):
    monkeypatch.setenv("KODER_PROMPT_CACHE_MODE", "prefix_only")
    monkeypatch.setenv("KODER_PROMPT_CACHE_ENDPOINT_PROTOCOL", "anthropic_blocks")
    decision = decide(CHAT, "openai/qwen3-coder", base_url=GATEWAY)
    assert (decision.requested_mode, decision.reason) == ("auto", UNKNOWN_ENDPOINT)


def test_capability_resolution_rejects_unknown_inputs():
    with pytest.raises(PromptCacheConfigError, match="prompt cache mode"):
        decide(NATIVE, "gpt-5.6", mode="always")
    with pytest.raises(PromptCacheConfigError, match="endpoint_protocol"):
        decide(NATIVE, "gpt-5.6", endpoint_protocol="anthropic")
    with pytest.raises(ValueError, match="transport"):
        resolve_cache_capabilities(transport="websocket", model="gpt-5.6")


def test_capabilities_are_frozen():
    decision = decide(NATIVE, "gpt-5.6")
    with pytest.raises(FrozenInstanceError):
        decision.prompt_cache_key = False


def test_existing_configs_load_unchanged_with_default_prompt_cache(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(
        yaml.safe_dump(
            {"model": {"name": "claude-sonnet-4-6", "provider": "anthropic", "base_url": GATEWAY}}
        ),
        encoding="utf-8",
    )
    model = ConfigManager(path).load().model
    assert (model.name, model.provider, model.base_url) == (
        "claude-sonnet-4-6",
        "anthropic",
        GATEWAY,
    )
    assert model.prompt_cache == PromptCacheConfig(mode="auto", endpoint_protocol="unknown")


def test_prompt_cache_config_round_trips_through_the_config_file(tmp_path):
    path = tmp_path / "config.yaml"
    manager = ConfigManager(path)
    config = manager.load()
    config.model.prompt_cache = PromptCacheConfig(
        mode="prefix_only", endpoint_protocol="anthropic_blocks"
    )
    manager.save(config)
    saved = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert saved["model"]["prompt_cache"] == {
        "mode": "prefix_only",
        "endpoint_protocol": "anthropic_blocks",
    }
    assert ConfigManager(path).load().model.prompt_cache == config.model.prompt_cache


@pytest.mark.parametrize(
    ("section", "allowed"),
    [
        ({"mode": "always"}, "'auto', 'passthrough' or 'prefix_only'"),
        (
            {"endpoint_protocol": "anthropic"},
            "'unknown', 'anthropic_blocks', 'openai_key_only', 'openai_breakpoints' or "
            "'implicit_prefix'",
        ),
    ],
)
def test_prompt_cache_config_rejects_unknown_values(section, allowed):
    with pytest.raises(ValidationError, match=re.escape(allowed)):
        ModelConfig(prompt_cache=section)


def test_prompt_cache_config_treats_null_as_the_default():
    assert ModelConfig(prompt_cache=None).prompt_cache == PromptCacheConfig()
    nulls = {"mode": None, "endpoint_protocol": None}
    assert ModelConfig(prompt_cache=nulls).prompt_cache == PromptCacheConfig()


def test_settings_default_without_env_or_config():
    assert resolve_prompt_cache_settings(ModelConfig(), env={}) == PromptCacheSettings(
        mode="auto", endpoint_protocol="unknown"
    )
    assert resolve_prompt_cache_settings(None, env={}) == PromptCacheSettings()


def test_settings_env_overrides_config_per_field():
    config = ModelConfig(
        prompt_cache={"mode": "prefix_only", "endpoint_protocol": "anthropic_blocks"}
    )
    assert resolve_prompt_cache_settings(config, env={}) == PromptCacheSettings(
        mode="prefix_only", endpoint_protocol="anthropic_blocks"
    )
    assert resolve_prompt_cache_settings(
        config, env={"KODER_PROMPT_CACHE_MODE": "passthrough"}
    ) == PromptCacheSettings(mode="passthrough", endpoint_protocol="anthropic_blocks")
    assert resolve_prompt_cache_settings(
        config, env={"KODER_PROMPT_CACHE_ENDPOINT_PROTOCOL": "implicit_prefix"}
    ) == PromptCacheSettings(mode="prefix_only", endpoint_protocol="implicit_prefix")


def test_settings_read_the_process_environment_by_default(monkeypatch):
    monkeypatch.setenv("KODER_PROMPT_CACHE_MODE", "passthrough")
    monkeypatch.setenv("KODER_PROMPT_CACHE_ENDPOINT_PROTOCOL", "openai_key_only")
    assert resolve_prompt_cache_settings(ModelConfig()) == PromptCacheSettings(
        mode="passthrough", endpoint_protocol="openai_key_only"
    )


@pytest.mark.parametrize(
    ("env", "source"),
    [
        ({"KODER_PROMPT_CACHE_MODE": "always"}, "KODER_PROMPT_CACHE_MODE"),
        # A set variable wins even when empty, so it must be valid.
        ({"KODER_PROMPT_CACHE_MODE": ""}, "KODER_PROMPT_CACHE_MODE"),
        ({"KODER_PROMPT_CACHE_MODE": "AUTO"}, "KODER_PROMPT_CACHE_MODE"),
        (
            {"KODER_PROMPT_CACHE_ENDPOINT_PROTOCOL": "anthropic"},
            "KODER_PROMPT_CACHE_ENDPOINT_PROTOCOL",
        ),
    ],
)
def test_settings_reject_invalid_env_values_by_name(env, source):
    with pytest.raises(PromptCacheConfigError, match=f"Invalid {source}: expected one of"):
        resolve_prompt_cache_settings(ModelConfig(), env=env)


def test_settings_reject_an_invalid_config_value_by_path():
    config = SimpleNamespace(prompt_cache=SimpleNamespace(mode="always", endpoint_protocol=None))
    with pytest.raises(PromptCacheConfigError, match="Invalid model.prompt_cache.mode"):
        resolve_prompt_cache_settings(config, env={})

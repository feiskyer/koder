"""Prompt-cache capability decisions for one resolved model endpoint.

Pure decision layer for docs/specs/2026-09-28-prompt-cache-design.md sections
4.1-4.4: which cache fields Koder may add to the requests of a transport,
endpoint, and model family, decided before any provider I/O. Request builders
render those fields. Nothing here loads the config file, mutates request
settings, or touches the network; only :func:`resolve_prompt_cache_settings`
reads the process environment, and only when called without ``env``.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, NamedTuple, get_args
from urllib.parse import urlsplit

from koder_agent.config.models import PromptCacheEndpointProtocol, PromptCacheMode

TransportKind = Literal["native_responses", "litellm_chat", "litellm_responses", "oauth"]
# What an endpoint accepts as far as Koder knows; "none" means no Koder cache field.
CacheProtocol = Literal[
    "openai_breakpoints", "openai_key_only", "anthropic_blocks", "implicit_prefix", "none"
]
# Cache fields of a one-shot auxiliary request (design 4.3).
OneShotPolicy = Literal["explicit_no_breakpoint", "no_markers", "passthrough"]

TRANSPORT_KINDS: tuple[str, ...] = get_args(TransportKind)
PROMPT_CACHE_MODES: tuple[str, ...] = get_args(PromptCacheMode)
ENDPOINT_PROTOCOLS: tuple[str, ...] = get_args(PromptCacheEndpointProtocol)

PROMPT_CACHE_MODE_ENV = "KODER_PROMPT_CACHE_MODE"
PROMPT_CACHE_ENDPOINT_PROTOCOL_ENV = "KODER_PROMPT_CACHE_ENDPOINT_PROTOCOL"

# Diagnostic reasons besides the platform entry names below.
CALLER_MANAGED = "caller_managed"
DECLARED_BY_USER = "declared_by_user"
UNKNOWN_ENDPOINT = "unknown_endpoint"

# Request fields through which a caller manages caching itself (design 4.4).
CALLER_CACHE_FIELDS = (
    "prompt_cache_key",
    "prompt_cache_options",
    "prompt_cache_retention",
    "cache_control",
)


class PromptCacheConfigError(ValueError):
    """A prompt-cache setting that cannot be honored, reported before provider I/O."""


@dataclass(frozen=True)
class PromptCacheSettings:
    """Effective ``model.prompt_cache`` configuration."""

    mode: PromptCacheMode = "auto"
    endpoint_protocol: PromptCacheEndpointProtocol = "unknown"


def resolve_prompt_cache_settings(
    model_config: Any = None, *, env: Mapping[str, str] | None = None
) -> PromptCacheSettings:
    """Resolve ``model.prompt_cache`` with ENV > config > default precedence.

    As in ``ConfigManager.get_effective_value``, a set environment variable wins
    even when empty. Every effective value must be a supported setting.
    """
    source = os.environ if env is None else env
    configured = getattr(model_config, "prompt_cache", None)
    return PromptCacheSettings(
        mode=_effective_setting(
            source,
            PROMPT_CACHE_MODE_ENV,
            getattr(configured, "mode", None),
            "model.prompt_cache.mode",
            PROMPT_CACHE_MODES,
            default="auto",
        ),
        endpoint_protocol=_effective_setting(
            source,
            PROMPT_CACHE_ENDPOINT_PROTOCOL_ENV,
            getattr(configured, "endpoint_protocol", None),
            "model.prompt_cache.endpoint_protocol",
            ENDPOINT_PROTOCOLS,
            default="unknown",
        ),
    )


def _effective_setting(
    env: Mapping[str, str],
    env_name: str,
    configured: Any,
    config_path: str,
    allowed: tuple[str, ...],
    *,
    default: str,
) -> Any:
    value, source = env.get(env_name), env_name
    if value is None:
        value, source = configured, config_path
    if value is None:
        return default
    _require_choice(source, value, allowed)
    return value


def _require_choice(source: str, value: Any, allowed: tuple[str, ...]) -> None:
    if value not in allowed:
        raise PromptCacheConfigError(
            f"Invalid {source}: expected one of {', '.join(allowed)}; got {value!r}"
        )


@dataclass(frozen=True)
class CacheCapabilities:
    """What Koder may add to one endpoint's requests, decided before any I/O.

    The flags permit a request renderer to add fields; they are no evidence that
    the provider cached anything. ``entry`` names the matched capability-table
    entry and ``reason`` the capability source: ``caller_managed``,
    ``declared_by_user``, the entry name, or ``unknown_endpoint``.
    """

    requested_mode: PromptCacheMode
    # "passthrough" whenever Koder adds no cache field.
    effective_mode: PromptCacheMode
    entry: str
    reason: str
    protocol: CacheProtocol
    # Session-level prompt_cache_key (see session_prompt_cache_key).
    prompt_cache_key: bool = False
    # OpenAI prompt_cache_options and prompt_cache_breakpoint (GPT-5.6+ protocol).
    openai_breakpoints: bool = False
    # Anthropic block-level cache_control.
    anthropic_blocks: bool = False
    # OpenRouter session_id that keeps one upstream provider (design 4.2).
    sticky_session_id: bool = False
    # Top-level automatic caching; this design renders block markers only.
    top_level_automatic: bool = False
    # Later requests of one session can read their history at the cached price.
    history_caching_effective: bool = False
    # For requests whose prefix is unrelated to the main session or whose main
    # cache is cold; a warm same-prefix side job follows the main request.
    one_shot_policy: OneShotPolicy = "passthrough"


@dataclass(frozen=True)
class _Entry:
    name: str
    protocol: CacheProtocol
    sticky_session_id: bool = False
    # Subscription routes use their own endpoints, never the configured base_url
    # that an endpoint_protocol declaration describes.
    subscription: bool = False


# Capability table (design 4.2, sources [S1]-[S8]). Entries are matched on the
# transport, the endpoint host, and the model-family namespace of the route,
# never on a model-name substring alone.
# [S1]: the new breakpoint protocol only for GPT-5.6 and later families.
_OPENAI_API_BREAKPOINTS = _Entry("openai_api", "openai_breakpoints")
_OPENAI_API_KEY = _Entry("openai_api", "openai_key_only")
_AZURE_OPENAI = _Entry("azure_openai_v1", "openai_key_only")  # [S5]; breakpoints if declared
_ANTHROPIC_API = _Entry("anthropic_api", "anthropic_blocks")  # [S2]
_FOUNDRY_CLAUDE = _Entry("foundry_claude", "anthropic_blocks")  # [S6]
_BEDROCK_CLAUDE = _Entry("bedrock_claude", "anthropic_blocks")  # [S7]
_VERTEX_CLAUDE = _Entry("vertex_claude", "anthropic_blocks")  # [S7]
# [S7]; the session_id keeps requests on one upstream provider.
_OPENROUTER_CLAUDE = _Entry("openrouter_claude", "anthropic_blocks", sticky_session_id=True)
_BEDROCK_OTHER = _Entry("bedrock_non_claude", "none")
_VERTEX_OTHER = _Entry("vertex_ai_non_claude", "none")
_OPENROUTER_OTHER = _Entry("openrouter_non_claude", "none")
_GEMINI_API = _Entry("gemini_api", "implicit_prefix")  # implicit caching, no markers
_DEEPSEEK_API = _Entry("deepseek_api", "implicit_prefix")
_UNKNOWN = _Entry(UNKNOWN_ENDPOINT, "none")
_SUBSCRIPTIONS = {
    # Usage policy excludes cache optimization on Claude OAuth (design 4.2, [S8]).
    "claude": _Entry("claude_oauth", "none", subscription=True),
    # A session-level key is an M6 capability behind chatgpt_oauth_session_key.
    "chatgpt": _Entry("chatgpt_oauth", "none", subscription=True),
    "google": _Entry("google_oauth", "none", subscription=True),
    "antigravity": _Entry("antigravity_oauth", "none", subscription=True),
    "github_copilot": _Entry("github_copilot", "none", subscription=True),
}
_UNKNOWN_SUBSCRIPTION = _Entry(UNKNOWN_ENDPOINT, "none", subscription=True)

# Transports on which a declared protocol has a rendering position.
_DECLARATION_TRANSPORTS = {
    "anthropic_blocks": ("litellm_chat",),
    "openai_key_only": ("native_responses", "litellm_chat"),
    "openai_breakpoints": ("native_responses", "litellm_chat"),
    "implicit_prefix": TRANSPORT_KINDS,
}
# LiteLLM's names for the Azure OpenAI v1 surface.
_AZURE_V1_API_VERSIONS = frozenset({"v1", "latest", "preview"})
_GPT_FAMILY = re.compile(r"gpt-(\d+)(?:\.(\d+))?(?:-[a-z0-9][a-z0-9.-]*)?")
_BEDROCK_CLAUDE_MODEL = re.compile(
    r"(?:(?:converse|invoke)/)?(?:[a-z]+(?:-[a-z]+)*\.)?anthropic\.claude"
)


class _Endpoint(NamedTuple):
    scheme: str
    host: str
    path: str


def resolve_cache_capabilities(
    *,
    transport: TransportKind,
    model: str,
    provider: str | None = None,
    base_url: str | None = None,
    api_version: str | None = None,
    mode: PromptCacheMode = "auto",
    endpoint_protocol: PromptCacheEndpointProtocol = "unknown",
    caller_managed: bool = False,
    one_shot: bool = False,
    chatgpt_oauth_session_key: bool = False,
) -> CacheCapabilities:
    """Decide the prompt-cache capabilities of one resolved endpoint.

    ``model`` is the routed identifier the SDK or LiteLLM receives, such as
    ``gpt-5.6``, ``litellm/vertex_ai/claude-sonnet-4-5`` or ``claude/<model>``;
    ``provider`` names the namespace only when ``model`` has none. ``base_url``
    of ``None`` means the route's default endpoint; ``api_version`` is the Azure
    API version of a LiteLLM ``azure/`` route. ``endpoint_protocol`` is the
    user's declaration for the configured base_url: it overrides the table only
    for an explicit ``base_url`` on a transport that can render it, never on a
    subscription route, and never as cache_control for a non-Claude platform
    model; pass ``"unknown"`` for a request to another explicit endpoint.
    ``caller_managed`` marks requests whose caller set cache fields (see
    :func:`caller_cache_fields`). ``one_shot`` resolves the model of one-shot
    auxiliary requests such as ``llm_completion`` calls (design 4.3), which
    write no stable prefix. ``chatgpt_oauth_session_key`` is the internal M6
    flag for a ChatGPT OAuth session key and stays off.

    Raises :class:`PromptCacheConfigError` for an invalid setting, and when
    ``prefix_only`` meets an endpoint without explicit cache breakpoints; a
    one-shot or caller-managed resolution gets no Koder field there instead.
    """
    if transport not in TRANSPORT_KINDS:
        raise ValueError(f"Unknown transport kind: {transport!r}")
    _require_choice("prompt cache mode", mode, PROMPT_CACHE_MODES)
    _require_choice("prompt cache endpoint_protocol", endpoint_protocol, ENDPOINT_PROTOCOLS)

    namespace, model_name = _route_identity(model, provider)
    endpoint = _parse_endpoint(base_url)
    entry = _match_entry(transport, namespace, model_name, endpoint, api_version)
    protocol: CacheProtocol = entry.protocol
    reason = entry.name
    if entry.name == "chatgpt_oauth" and chatgpt_oauth_session_key:
        protocol = "openai_key_only"
    declared = endpoint_protocol != "unknown"
    declaration_applies = (
        declared
        # A declaration describes a configured base_url, never a default endpoint
        # that another provider's model reaches.
        and endpoint is not None
        and not entry.subscription
        and transport in _DECLARATION_TRANSPORTS[endpoint_protocol]
        and not (
            endpoint_protocol == "anthropic_blocks"
            and _cache_control_refused(namespace, model_name)
        )
    )
    if declaration_applies:
        protocol, reason = endpoint_protocol, DECLARED_BY_USER

    unsupported_prefix_only = mode == "prefix_only" and protocol not in (
        "openai_breakpoints",
        "anthropic_blocks",
    )
    if unsupported_prefix_only and not (one_shot or caller_managed):
        note = (
            f" (declared {endpoint_protocol} does not apply to this route)"
            if declared and not declaration_applies
            else ""
        )
        hint = (
            ""
            if declared or entry.subscription
            else ", or declare model.prompt_cache.endpoint_protocol for an endpoint with "
            "explicit cache breakpoints"
        )
        raise PromptCacheConfigError(
            f"Prompt cache mode prefix_only requires explicit cache breakpoints, but model "
            f"{model!r} resolves to {entry.name} with cache protocol {protocol}{note}. Set "
            f"model.prompt_cache.mode or {PROMPT_CACHE_MODE_ENV} to auto or passthrough{hint}."
        )

    if caller_managed:
        reason = CALLER_MANAGED
    active = mode != "passthrough" and not caller_managed and not unsupported_prefix_only
    key = active and protocol in ("openai_key_only", "openai_breakpoints")
    breakpoints = active and protocol == "openai_breakpoints"
    blocks = active and protocol == "anthropic_blocks"
    sticky = active and entry.sticky_session_id
    return CacheCapabilities(
        requested_mode=mode,
        effective_mode=mode if key or breakpoints or blocks or sticky else "passthrough",
        entry=entry.name,
        reason=reason,
        protocol=protocol,
        prompt_cache_key=key,
        openai_breakpoints=breakpoints,
        anthropic_blocks=blocks,
        sticky_session_id=sticky,
        # Koder cannot tell what a caller's own cache fields do to the history.
        history_caching_effective=not caller_managed and _history_cached(protocol, mode),
        one_shot_policy=(
            "explicit_no_breakpoint" if breakpoints else "no_markers" if blocks else "passthrough"
        ),
    )


def _history_cached(protocol: CacheProtocol, mode: PromptCacheMode) -> bool:
    """Whether later requests of a session read their history at the cached price."""
    if protocol == "anthropic_blocks":
        # Only auto renders history breakpoints; prefix_only stops at the Context.
        return mode == "auto"
    if protocol == "openai_breakpoints":
        # prefix_only uses explicit mode, which drops the implicit breakpoint.
        return mode != "prefix_only"
    # The provider caches the prefix itself, also without Koder's fields.
    return protocol in ("openai_key_only", "implicit_prefix")


def _route_identity(model: str, provider: str | None) -> tuple[str | None, str]:
    """Namespace and model name of an identifier the router already produced.

    Routing itself stays in koder_agent.utils.client; this only reads its result.
    """
    name = str(model or "").strip().removeprefix("litellm/")
    namespace, separator, rest = name.partition("/")
    if separator:
        return namespace.lower(), rest
    return (provider or "").strip().lower() or None, name


def _parse_endpoint(base_url: str | None) -> _Endpoint | None:
    """Explicit base URL parts; ``None`` stands for the route's default endpoint."""
    text = str(base_url or "").strip()
    if not text:
        return None
    try:
        parts = urlsplit(text)
        return _Endpoint(parts.scheme.lower(), parts.hostname or "", parts.path.rstrip("/"))
    except ValueError:
        return _Endpoint("", "", "")


def _at_host(endpoint: _Endpoint | None, host: str) -> bool:
    """The route's default endpoint, or an explicit HTTPS URL on ``host``."""
    return endpoint is None or (endpoint.scheme == "https" and endpoint.host == host)


def _https_host_suffix(endpoint: _Endpoint | None, suffix: str) -> bool:
    return endpoint is not None and endpoint.scheme == "https" and endpoint.host.endswith(suffix)


def _under_path(path: str, prefix: str) -> bool:
    return path == prefix or path.startswith(prefix + "/")


def _azure_openai_v1(endpoint: _Endpoint | None, api_version: str | None = None) -> bool:
    return _https_host_suffix(endpoint, ".openai.azure.com") and (
        _under_path(endpoint.path, "/openai/v1") or api_version in _AZURE_V1_API_VERSIONS
    )


def _foundry_anthropic(endpoint: _Endpoint | None, *, allow_root: bool) -> bool:
    """Claude on Microsoft Foundry; LiteLLM's ``azure_ai/`` route adds ``/anthropic``."""
    return _https_host_suffix(endpoint, ".services.ai.azure.com") and (
        _under_path(endpoint.path, "/anthropic") or (allow_root and endpoint.path == "")
    )


def _vertex_endpoint(endpoint: _Endpoint | None) -> bool:
    return _at_host(endpoint, "aiplatform.googleapis.com") or _https_host_suffix(
        endpoint, "-aiplatform.googleapis.com"
    )


def _bedrock_endpoint(endpoint: _Endpoint | None) -> bool:
    return endpoint is None or (
        _https_host_suffix(endpoint, ".amazonaws.com")
        and endpoint.host.split(".", 1)[0] in ("bedrock-runtime", "bedrock-runtime-fips")
    )


def _claude_family(namespace: str | None, model_name: str) -> bool:
    lowered = model_name.lower()
    if namespace == "bedrock":
        return _BEDROCK_CLAUDE_MODEL.match(lowered) is not None
    if namespace == "openrouter":
        return lowered.startswith("anthropic/")
    return lowered.startswith("claude-")


def _cache_control_refused(namespace: str | None, model_name: str) -> bool:
    """Routes where message-level cache_control must never be rendered.

    LiteLLM's Gemini and Vertex paths turn it into paid explicit cachedContents,
    and other non-Claude platform models have no verified marker semantics.
    """
    if namespace == "gemini":
        return True
    return namespace in ("vertex_ai", "bedrock", "openrouter") and not _claude_family(
        namespace, model_name
    )


def _openai_breakpoint_family(model_name: str) -> bool:
    """GPT-5.6 and later families accept prompt_cache_options and breakpoints."""
    match = _GPT_FAMILY.fullmatch(model_name.lower())
    return match is not None and (int(match[1]), int(match[2] or 0)) >= (5, 6)


def _openai_entry(model_name: str, endpoint: _Endpoint | None) -> _Entry:
    if _at_host(endpoint, "api.openai.com"):
        return _OPENAI_API_BREAKPOINTS if _openai_breakpoint_family(model_name) else _OPENAI_API_KEY
    return _AZURE_OPENAI if _azure_openai_v1(endpoint) else _UNKNOWN


def _match_entry(
    transport: str,
    namespace: str | None,
    model_name: str,
    endpoint: _Endpoint | None,
    api_version: str | None,
) -> _Entry:
    subscription = _SUBSCRIPTIONS.get(namespace or "")
    if subscription is not None:
        return subscription
    if transport == "oauth":
        return _UNKNOWN_SUBSCRIPTION
    if transport == "native_responses":
        # The native client serves provider openai/custom without a namespace.
        if namespace in (None, "openai", "custom"):
            return _openai_entry(model_name, endpoint)
        return _UNKNOWN
    if transport != "litellm_chat":
        return _UNKNOWN
    if namespace == "openai":
        return _openai_entry(model_name, endpoint)
    if namespace == "azure":
        return _AZURE_OPENAI if _azure_openai_v1(endpoint, api_version) else _UNKNOWN
    if namespace == "anthropic":
        if _at_host(endpoint, "api.anthropic.com"):
            return _ANTHROPIC_API
        return _FOUNDRY_CLAUDE if _foundry_anthropic(endpoint, allow_root=False) else _UNKNOWN
    if namespace == "azure_ai":
        if _claude_family(namespace, model_name) and _foundry_anthropic(endpoint, allow_root=True):
            return _FOUNDRY_CLAUDE
        return _UNKNOWN
    if namespace == "bedrock":
        if not _bedrock_endpoint(endpoint):
            return _UNKNOWN
        return _BEDROCK_CLAUDE if _claude_family(namespace, model_name) else _BEDROCK_OTHER
    if namespace == "vertex_ai":
        if not _vertex_endpoint(endpoint):
            return _UNKNOWN
        return _VERTEX_CLAUDE if _claude_family(namespace, model_name) else _VERTEX_OTHER
    if namespace == "openrouter":
        if not _at_host(endpoint, "openrouter.ai"):
            return _UNKNOWN
        return _OPENROUTER_CLAUDE if _claude_family(namespace, model_name) else _OPENROUTER_OTHER
    if namespace == "gemini":
        return _GEMINI_API if _at_host(endpoint, "generativelanguage.googleapis.com") else _UNKNOWN
    if namespace == "deepseek":
        return _DEEPSEEK_API if _at_host(endpoint, "api.deepseek.com") else _UNKNOWN
    return _UNKNOWN


def caller_cache_fields(
    model_settings: Any, *, generated_prompt_cache_key: str | None = None
) -> frozenset[str]:
    """Cache fields that a caller set on ``model_settings`` (design 4.4).

    A field counts when present in ``extra_args``/``extra_body``, as in the Agents
    SDK, which then skips its own key; the typed ``prompt_cache_options`` and
    ``prompt_cache_retention`` settings count when not ``None``. The same field
    with different values in two places, or a ``prompt_cache_options`` mode
    other than implicit or explicit, is contradictory and rejected locally.

    ``generated_prompt_cache_key`` is the key Koder uses for the request's owner,
    from :func:`session_prompt_cache_key`, :func:`fork_prompt_cache_key` or
    :func:`task_delegate_prompt_cache_key`. A ``prompt_cache_key`` of that value
    is Koder's own, or the Agents SDK Runner's default for the same session,
    which the Runner adds to ``extra_args`` before a model wrapper sees the
    settings. Any other key counts as the caller's, including the Runner's
    default on a run without a session; such runs can only be told apart by
    checking the settings before the Runner receives them.
    """
    given: dict[str, list[tuple[str, Any]]] = {}
    for name in ("prompt_cache_options", "prompt_cache_retention"):
        value = getattr(model_settings, name, None)
        if value is not None:
            given.setdefault(name, []).append((name, value))
    for container in ("extra_args", "extra_body"):
        extra = getattr(model_settings, container, None)
        if not isinstance(extra, Mapping):
            continue
        for name in CALLER_CACHE_FIELDS:
            if name not in extra:
                continue
            value = extra[name]
            if (
                name == "prompt_cache_key"
                and generated_prompt_cache_key is not None
                and value == generated_prompt_cache_key
            ):
                continue
            given.setdefault(name, []).append((f"{container}.{name}", value))
    for name, sources in given.items():
        if any(value != sources[0][1] for _, value in sources[1:]):
            places = ", ".join(place for place, _ in sources)
            raise PromptCacheConfigError(f"Contradictory {name} values in {places}")
    for place, options in given.get("prompt_cache_options", ()):
        mode = options.get("mode", "implicit") if isinstance(options, Mapping) else None
        if mode not in ("implicit", "explicit"):
            raise PromptCacheConfigError(
                f"Invalid {place}: expected a mapping whose mode is implicit or explicit"
            )
    return frozenset(given)


def session_prompt_cache_key(session_id: str) -> str:
    """The Agents SDK's session-level prompt cache key for ``session_id``.

    Byte-for-byte the value of ``agents.run_internal.prompt_cache_key``: the SDK
    strips the id and keeps 32 hex characters of its SHA-256. Writing it
    explicitly keeps the key unchanged across SDK upgrades and gives side jobs
    the main request's key (design 4.4, decision D2).
    """
    normalized = session_id.strip()
    if not normalized:
        raise ValueError("A session prompt cache key needs a non-empty session id")
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:32]
    return f"agents-sdk:session:{digest}"


def fork_prompt_cache_key(parent_session_id: str) -> str:
    """A fork keeps its parent's key, so its first request reads the parent's history."""
    return session_prompt_cache_key(parent_session_id)


def task_delegate_prompt_cache_key(child_session_id: str) -> str:
    """A task_delegate child shares no history with its parent and uses its own key."""
    return session_prompt_cache_key(child_session_id)

"""Explicit Chat fallback whose migrated Copilot attempts keep Vault authority."""

from __future__ import annotations

import threading
from contextvars import ContextVar

from koder_agent.litellm_cost_map import get_litellm

from . import oauth_routing
from .copilot_session import call_copilot, uses_vault_copilot
from .oauth_routing import _close_stream, _public_model_result
from .oauth_session import OAuthConsumerDeniedError

get_litellm()

from litellm.litellm_core_utils.core_helpers import (  # noqa: E402
    filter_internal_params,
    safe_deep_copy,
)
from litellm.llms.custom_llm import CustomLLM  # noqa: E402
from litellm.utils import custom_llm_setup  # noqa: E402

try:
    from litellm.litellm_core_utils.add_retry_fallback_headers import (  # noqa: E402
        add_fallback_headers_to_response,
    )
except ModuleNotFoundError:  # pragma: no cover - LiteLLM < 1.110 fallback
    from litellm.router_utils.add_retry_fallback_headers import (  # noqa: E402
        add_fallback_headers_to_response,
    )

_PROVIDER = "koder_copilot_vault"
_MODEL_PREFIX = "model-"
_registration_lock = threading.Lock()
_attempt: ContextVar[dict | None] = ContextVar("copilot_fallback_attempt", default=None)
_TRANSPORT_FIELDS = {"api_key", "api_base", "base_url", "client", "transport", "extra_headers"}


def _copilot_model(model, options):
    provider = options.get("custom_llm_provider")
    raw = str(model).removeprefix("litellm/")
    if provider is not None and provider != "github_copilot":
        return None
    if raw.startswith("github_copilot/"):
        return raw
    if provider == "github_copilot":
        return "github_copilot/" + raw
    return None


def needs_managed_fallback(model, request_kwargs) -> bool:
    options = request_kwargs or {}
    fallbacks = options.get("fallbacks")
    if not fallbacks:
        return False
    pending = [(model, options)]
    seen = {}
    while pending:
        current, config = pending.pop()
        if id(config) in seen:
            continue
        seen[id(config)] = config
        if (public := _copilot_model(current, config)) and uses_vault_copilot(public):
            return True
        for fallback in config.get("fallbacks") or ():
            entry = fallback if isinstance(fallback, dict) else {"model": fallback}
            pending.append((entry.get("model", current), entry))
    return False


def _decode_model(value):
    if not value.startswith(_MODEL_PREFIX):
        raise ValueError("Invalid Copilot fallback route")
    try:
        raw = bytes.fromhex(value[len(_MODEL_PREFIX) :]).decode()
    except (ValueError, UnicodeError):
        raise ValueError("Invalid Copilot fallback model") from None
    if not raw or len(raw.encode()) > 4096 or "\x00" in raw:
        raise ValueError("Invalid Copilot fallback model")
    return "github_copilot/" + raw


class _CopilotHandler(CustomLLM):
    async def acompletion(
        self, model, messages, *, optional_params, headers=None, timeout=None, **_
    ):
        context = _attempt.get()
        if context is None:
            raise OAuthConsumerDeniedError("Copilot fallback has no owned request context")
        params = dict(optional_params)
        params.pop("stream", None)
        params.update(context)
        if timeout is not None:
            params["timeout"] = timeout
        return await call_copilot("chat", model=_decode_model(model), messages=messages, **params)

    def astreaming(self, model, messages, *, optional_params, headers=None, timeout=None, **_):
        context = _attempt.get()
        if context is None:
            raise OAuthConsumerDeniedError("Copilot fallback has no owned request context")
        return self._stream(model, messages, optional_params, dict(context), timeout)

    async def _stream(self, model, messages, optional_params, context, timeout):
        params = dict(optional_params)
        params.pop("stream", None)
        params.update(context)
        if timeout is not None:
            params["timeout"] = timeout
        stream = await call_copilot(
            "chat", model=_decode_model(model), messages=messages, stream=True, **params
        )
        try:
            async for chunk in stream:
                usage = getattr(chunk, "usage", None)
                if usage is not None and not any(
                    choice.delta.content
                    or choice.delta.tool_calls
                    or getattr(choice.delta, "reasoning_content", None)
                    for choice in chunk.choices
                ):
                    # The SDK's native-chunk shortcut stops after finish_reason;
                    # its documented generic usage chunk keeps the final usage.
                    yield {
                        "text": "",
                        "is_finished": False,
                        "finish_reason": None,
                        "usage": usage.model_dump(exclude_none=True),
                        "tool_use": None,
                        "index": 0,
                    }
                else:
                    yield chunk
        finally:
            await _close_stream(stream)


_handler = _CopilotHandler()


def _register():
    sdk = get_litellm()
    with _registration_lock:
        found = [entry for entry in sdk.custom_provider_map if entry["provider"] == _PROVIDER]
        if found and any(entry["custom_handler"] is not _handler for entry in found):
            raise ValueError("Copilot fallback provider registration conflict")
        if _PROVIDER in sdk.openai_compatible_providers:
            raise ValueError("Copilot fallback route conflicts with a native provider")
        if not found:
            sdk.custom_provider_map.append({"provider": _PROVIDER, "custom_handler": _handler})
        custom_llm_setup()


class _PublicStream:
    def __init__(self, stream, model, *, observation=None):
        self.stream, self.model = stream, model
        self.iterator = stream.__aiter__()
        self.first = None
        self.observation = observation

    def __getattr__(self, name):
        return getattr(self.stream, name)

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self.first is not None:
            first, self.first = self.first, None
            return first
        try:
            chunk = await anext(self.iterator)
        except BaseException:
            await self.aclose()
            raise
        if self.observation is not None:
            self.observation.observe_chat_usage(getattr(chunk, "usage", None))
        return _public_model_result(chunk, self.model) if self.model is not None else chunk

    async def aclose(self):
        await _close_stream(self.stream)


async def _start_stream(result, public_model):
    # OAuth custom handlers send lazily. Failures before the first chunk still
    # belong to this attempt; after returning, the caller owns stream cleanup.
    stream = _PublicStream(result, public_model)
    try:
        first = await anext(stream)
    except StopAsyncIteration:
        return stream
    stream.first = first
    return stream


async def _copilot_attempt(public_model, messages, options):
    for key in ("api_key", "client", "transport"):
        if options.get(key) is not None:
            raise OAuthConsumerDeniedError("Copilot fallback credentials and transport are managed")
    for name in ("num_retries", "max_retries"):
        if options.get(name) not in (None, 0):
            raise OAuthConsumerDeniedError("Copilot fallback retries are managed")
    if options.get("_skip_mcp_handler") is False:
        raise OAuthConsumerDeniedError("Copilot fallback cannot enable SDK MCP interception")
    headers = options.get("extra_headers") or {}
    if any(key.lower() in {"authorization", "host", "proxy-authorization"} for key in headers):
        raise OAuthConsumerDeniedError("Copilot fallback authentication headers are managed")
    context = {
        key: options[key]
        for key in ("api_base", "base_url", "extra_headers", "extra_query")
        if options.get(key) is not None
    }
    request = {
        key: value
        for key, value in options.items()
        if key not in _TRANSPORT_FIELDS | {"extra_query", "custom_llm_provider"}
    }
    request.update(
        api_key="koder-copilot-managed", custom_llm_provider=_PROVIDER, num_retries=0, max_retries=0
    )
    encoded = _MODEL_PREFIX + public_model.removeprefix("github_copilot/").encode().hex()
    _register()
    token = _attempt.set(context)
    try:
        result = await get_litellm().acompletion(
            model=_PROVIDER + "/" + encoded, messages=messages, **request
        )
    finally:
        _attempt.reset(token)
    if hasattr(result, "__aiter__"):
        return await _start_stream(result, public_model)
    return _public_model_result(result, public_model)


async def managed_fallback(*, model, messages, koder_observation=None, **kwargs):
    """Own only an explicit sequence that includes a migrated Copilot leaf."""
    from koder_agent.utils.client import replay_vetoed

    sdk = get_litellm()
    if sdk.model_fallbacks is not None:
        raise ValueError(
            "Managed Copilot fallback requires per-request fallbacks; this SDK's deprecated global fallback setting recursively reapplies itself"
        )
    if not needs_managed_fallback(model, kwargs):
        raise ValueError("No migrated Copilot in this explicit fallback sequence")
    # Observer objects never enter deepcopy, SDK options, or non-OAuth leaves.
    observer = kwargs.pop("koder_usage_observer", None)
    base = safe_deep_copy(kwargs)
    fallbacks = base.pop("fallbacks")
    error = None
    for index, entry in enumerate([{"model": model}, *fallbacks]):
        explicit = dict(entry) if isinstance(entry, dict) else {"model": entry}
        candidate = explicit.pop("model", model)
        attempt_observer = explicit.pop("koder_usage_observer", observer)
        options = safe_deep_copy(base)
        options.update(safe_deep_copy(explicit))
        candidate_messages = options.pop("messages", messages)
        public = _copilot_model(candidate, options)
        if public and uses_vault_copilot(public):
            if index:
                for name in _TRANSPORT_FIELDS | {"num_retries", "max_retries"}:
                    if name not in explicit:
                        options.pop(name, None)
            options.pop("custom_llm_provider", None)
            if options.get("_skip_mcp_handler") is False:
                raise OAuthConsumerDeniedError(
                    "Copilot fallback cannot enable SDK MCP interception"
                )
        skip_mcp = options.get("_skip_mcp_handler")
        options = filter_internal_params(options)
        if skip_mcp is True:
            # This is an SDK control flag, not a provider body parameter.
            options["_skip_mcp_handler"] = True
        try:
            if needs_managed_fallback(candidate, options):
                result = await managed_fallback(
                    model=candidate,
                    messages=candidate_messages,
                    koder_observation=koder_observation,
                    koder_usage_observer=attempt_observer,
                    **options,
                )
            else:
                oauth = oauth_routing.is_oauth_model(candidate)
                if koder_observation is not None:
                    koder_observation.set_request(
                        model=candidate, transport_kind="oauth" if oauth else "litellm_chat"
                    )
                    koder_observation.begin_attempt()
                    if oauth:
                        attempt_observer = koder_observation.oauth_observer()
                if public and uses_vault_copilot(public):
                    result = await _copilot_attempt(public, candidate_messages, options)
                elif oauth:
                    result = await oauth_routing.acompletion(
                        model=candidate,
                        messages=candidate_messages,
                        koder_usage_observer=attempt_observer,
                        **options,
                    )
                    if hasattr(result, "__aiter__"):
                        result = await _start_stream(result, candidate)
                else:
                    result = await sdk.acompletion(
                        model=candidate, messages=candidate_messages, **options
                    )
                if not oauth and koder_observation is not None and result is not None:
                    if hasattr(result, "__aiter__"):
                        result = _PublicStream(result, None, observation=koder_observation)
                    else:
                        koder_observation.observe_chat_usage(getattr(result, "usage", None))
            if result is not None:
                return add_fallback_headers_to_response(response=result, attempted_fallbacks=index)
        except Exception as caught:
            if replay_vetoed(caught):
                raise
            error = caught
    if error is not None:
        raise error
    raise RuntimeError("All declared fallback models returned no response")

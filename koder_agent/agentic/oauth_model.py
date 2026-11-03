"""Agents SDK chat conversion with a Koder-owned OAuth transport boundary.

The request contract follows the installed LitellmModel._fetch_response.
Run the parity tests against the actual application runtime on upgrades. OAuth
requests, and every request of a prompt-cache owner on any route, go through
Koder's own copy of the SDK conversion, so the owner's cache fields are
rendered after the conversion and before the send (design 4.5); OAuth routes
dispatch to their own handlers, the others to LiteLLM. An unbound non-OAuth
request has nothing to render and keeps the SDK's own fetch. OAuth stream
ownership is replaced; SDK response/event conversion and retry advice stay
inherited. While a wrapper observes the request, each provider call also hands
its usage to that observation: OAuth handlers through a per-request observer,
other routes as raw LiteLLM usage before SDK conversion.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import time
from collections.abc import AsyncIterator
from copy import copy
from dataclasses import dataclass
from typing import Any, Protocol, cast

from agents import _debug
from agents.agent_output import AgentOutputSchemaBase
from agents.extensions.models.litellm_model import LitellmModel, litellm
from agents.handoffs import Handoff
from agents.items import TResponseInputItem, TResponseStreamEvent
from agents.logger import logger
from agents.model_settings import ModelSettings
from agents.models._retry_runtime import should_disable_provider_managed_retries
from agents.models.chatcmpl_converter import Converter as ChatCompletionsConverter
from agents.models.fake_id import FAKE_RESPONSES_ID
from agents.models.interface import ModelTracing
from agents.models.openai_responses import Converter as ResponsesConverter
from agents.tool import Tool
from agents.tracing.span_data import GenerationSpanData
from agents.tracing.spans import Span
from agents.util._json import _to_dump_compatible
from openai import AsyncStream, omit
from openai.types.chat import ChatCompletionChunk
from openai.types.responses import Response

from koder_agent.utils.async_tasks import await_owned_task

from .request_context import ChatRequest, RequestBinding, current_request_binding


class _AsyncCloseable(Protocol):
    async def aclose(self) -> None: ...


@dataclass
class _OwnedOAuthStream:
    """One request's iterator and shared close, used by both Koder and the SDK."""

    transport: _AsyncCloseable | None = None
    _iterator: AsyncIterator | None = None
    _close_task: asyncio.Task | None = None

    def attach(self, transport: Any) -> None:
        self.transport = transport
        self._iterator = transport.__aiter__()

    def __aiter__(self):
        return self

    async def __anext__(self):
        assert self._iterator is not None
        return await anext(self._iterator)

    async def aclose(self) -> None:
        # New SDK releases also close their input stream, sometimes in a
        # background task. Both owners must join the same physical close.
        if self._close_task is None or (
            self._close_task.done()
            and (self._close_task.cancelled() or self._close_task.exception() is not None)
        ):
            transport = self.transport
            if transport is None:
                return
            self._close_task = asyncio.create_task(transport.aclose())
        await await_owned_task(self._close_task)

    async def close_transport(self) -> None:
        await self.aclose()


class _ChatUsageTap:
    """Forward one provider chat stream, handing each reported usage to an observation.

    The SDK fills counters the provider left out when it converts the stream,
    so only this raw usage keeps unknown cache details unknown.
    """

    def __init__(self, stream: Any, observation: Any) -> None:
        self._stream = stream
        self._iterator = stream.__aiter__()
        self._observation = observation

    def __getattr__(self, name):
        return getattr(self._stream, name)

    def __aiter__(self):
        return self

    async def __anext__(self):
        chunk = await anext(self._iterator)
        usage = getattr(chunk, "usage", None)
        if usage is not None:
            self._observation.observe_chat_usage(usage)
        return chunk

    async def aclose(self) -> None:
        close = getattr(self._stream, "aclose", None) or getattr(self._stream, "close", None)
        if close is not None:
            result = close()
            if inspect.isawaitable(result):
                await result


class _SentOnFirstChunk:
    """Forward a lazy OAuth stream, recording its request once the first chunk arrives.

    An OAuth handler sends the request only when its stream is first read, so
    the request is recorded as sent on the first chunk (or a clean end), and a
    send that raises before it records nothing but its rejection.
    """

    def __init__(self, stream: Any, request: ChatRequest, settings: dict[str, Any]) -> None:
        self._stream = stream
        self._iterator = stream.__aiter__()
        self._request: ChatRequest | None = request
        self._settings = settings

    def __getattr__(self, name):
        return getattr(self._stream, name)

    def __aiter__(self):
        return self

    async def __anext__(self):
        request, self._request = self._request, None
        if request is None:
            return await anext(self._iterator)
        try:
            chunk = await anext(self._iterator)
        except StopAsyncIteration:
            request.record_sent(self._settings)
            raise
        except BaseException as error:
            request.record_rejected(error)
            raise
        request.record_sent(self._settings)
        return chunk

    async def aclose(self) -> None:
        close = getattr(self._stream, "aclose", None) or getattr(self._stream, "close", None)
        if close is not None:
            result = close()
            if inspect.isawaitable(result):
                await result


async def _owned_events(
    events: AsyncIterator[TResponseStreamEvent], owner: _OwnedOAuthStream
) -> AsyncIterator[TResponseStreamEvent]:
    try:
        async for event in events:
            yield event
    finally:
        try:
            # SDK generators own tracing ContextVar tokens. Finalize that scope
            # in the consuming context, not a newly created cleanup task.
            await cast(_AsyncCloseable, events).aclose()
        finally:
            # Transport shutdown can wait through repeated cancellation without
            # moving the SDK generator's context-bound scope into another task.
            await await_owned_task(asyncio.create_task(owner.close_transport()))


class OAuthAwareLitellmModel(LitellmModel):
    """Keep public model identity while routing Koder OAuth requests explicitly."""

    def stream_response(
        self,
        system_instructions: str | None,
        input: str | list[TResponseInputItem],
        model_settings: ModelSettings,
        tools: list[Tool],
        output_schema: AgentOutputSchemaBase | None,
        handoffs: list[Handoff],
        tracing: ModelTracing,
        previous_response_id: str | None = None,
        conversation_id: str | None = None,
        prompt: Any | None = None,
        *,
        koder_observation: Any | None = None,
        koder_binding: RequestBinding | None = None,
    ) -> AsyncIterator[TResponseStreamEvent]:
        """Stream one request; ``koder_observation`` receives its provider usage.

        ``koder_binding`` renders the request for its prompt-cache owner.
        """
        from koder_agent.auth.copilot_fallback import needs_managed_fallback
        from koder_agent.auth.copilot_session import uses_vault_copilot
        from koder_agent.auth.oauth_routing import is_oauth_model

        kwargs = dict(
            system_instructions=system_instructions,
            input=input,
            model_settings=model_settings,
            tools=tools,
            output_schema=output_schema,
            handoffs=handoffs,
            tracing=tracing,
            previous_response_id=previous_response_id,
            conversation_id=conversation_id,
            prompt=prompt,
        )
        if (
            not is_oauth_model(self.model)
            and not uses_vault_copilot(self.model)
            and not needs_managed_fallback(self.model, model_settings.extra_args)
        ):
            if koder_observation is None and koder_binding is None:
                return super().stream_response(**kwargs)
            request_model = copy(self)
            request_model._koder_observation = koder_observation
            request_model._koder_binding = koder_binding
            return LitellmModel.stream_response(request_model, **kwargs)

        # Concurrent streams share configuration, not lifecycle state. Do not use
        # a ContextVar token across yields: aclose may run in a different task.
        request_model = copy(self)
        owner = _OwnedOAuthStream()
        request_model._oauth_stream_owner = owner
        request_model._koder_observation = koder_observation
        request_model._koder_binding = koder_binding
        events = LitellmModel.stream_response(request_model, **kwargs)
        return _owned_events(events, owner)

    def _usage_observation(self) -> Any | None:
        """The observation of this provider request: the stream's own, else the awaiting call's."""
        from koder_agent.core.usage_collector import current_request_observation

        observation = getattr(self, "_koder_observation", None)
        if observation is None or not observation.active:
            observation = current_request_observation()
        return observation

    def _request_binding(self) -> RequestBinding | None:
        """The request's prompt-cache binding: the stream's own, else the awaiting call's."""
        binding = getattr(self, "_koder_binding", None)
        return binding if binding is not None else current_request_binding(self)

    def _chat_request(
        self,
        system_instructions: str | None,
        input: str | list,
        model_settings: ModelSettings,
        tools: list,
        handoffs: list,
        *,
        binding: RequestBinding | None = None,
    ) -> ChatRequest:
        """The messages and tools one request sends, shared by the send and its preflight.

        The SDK conversion, rendered for ``binding``'s owner when there is one.
        """
        messages, converted_tools = self._converted_chat_request(
            system_instructions, input, model_settings, tools, handoffs
        )
        if binding is None:
            return ChatRequest(messages, converted_tools)
        return binding.render_chat(
            input,
            messages,
            converted_tools,
            model_settings,
            instructions=system_instructions,
            responses_bridge=lambda: self._litellm_responses_bridge(
                converted_tools, model_settings
            ),
        )

    def _litellm_responses_bridge(self, tools: list, model_settings: ModelSettings) -> bool:
        """Whether LiteLLM sends this chat call through its Responses API bridge.

        Asks ``litellm.main.responses_api_bridge_check`` with the arguments
        ``litellm.completion`` gives it, since the bridge drops cache markers.
        """
        try:
            from litellm.main import responses_api_bridge_check

            model, provider, _key, api_base = litellm.get_llm_provider(
                model=str(self.model), api_base=self.base_url
            )
            if provider not in ("openai", "azure"):
                return False
            info, _model = responses_api_bridge_check(
                model=model,
                custom_llm_provider=provider,
                tools=tools,
                reasoning_effort=self._get_reasoning_effort(model_settings),
                api_base=api_base or self.base_url,
            )
        except Exception:
            return False
        return info.get("mode") == "responses"

    def _converted_chat_request(
        self,
        system_instructions: str | None,
        input: str | list,
        model_settings: ModelSettings,
        tools: list,
        handoffs: list,
    ) -> tuple[list, list]:
        """Shared by actual OAuth requests and the retrying model's preflight."""
        preserve_thinking_blocks = bool(
            getattr(model_settings, "reasoning", None) is not None
            and getattr(getattr(model_settings, "reasoning", None), "effort", None) is not None
        )
        converted_messages = ChatCompletionsConverter.items_to_messages(
            input,
            base_url=getattr(self, "base_url", None),
            preserve_thinking_blocks=preserve_thinking_blocks,
            preserve_tool_output_all_content=True,
            model=self.model,
            should_replay_reasoning_content=getattr(
                self,
                "should_replay_reasoning_content",
                None,
            ),
        )
        if any(name in str(self.model).lower() for name in ["anthropic", "claude", "gemini"]):
            converted_messages = self._fix_tool_message_ordering(converted_messages)
        if "gemini" in str(self.model).lower():
            converted_messages = self._convert_gemini_extra_content_to_provider_specific_fields(
                converted_messages
            )
        if system_instructions:
            converted_messages.insert(0, {"content": system_instructions, "role": "system"})
        converted_tools = (
            [ChatCompletionsConverter.tool_to_openai(tool) for tool in tools] if tools else []
        )
        converted_tools.extend(
            ChatCompletionsConverter.convert_handoff_tool(handoff) for handoff in handoffs
        )
        return _to_dump_compatible(converted_messages), _to_dump_compatible(converted_tools)

    async def _fetch_response(
        self,
        system_instructions: str | None,
        input: str | list[TResponseInputItem],
        model_settings: ModelSettings,
        tools: list[Tool],
        output_schema: AgentOutputSchemaBase | None,
        handoffs: list[Handoff],
        span: Span[GenerationSpanData],
        tracing: ModelTracing,
        stream: bool = False,
        prompt: Any | None = None,
    ) -> litellm.types.utils.ModelResponse | tuple[Response, AsyncStream[ChatCompletionChunk]]:
        # Import at the request boundary, not during package/model discovery.
        from koder_agent.auth.copilot_fallback import managed_fallback, needs_managed_fallback
        from koder_agent.auth.copilot_native import native_call
        from koder_agent.auth.copilot_session import call_copilot, uses_vault_copilot
        from koder_agent.auth.oauth_routing import acompletion, is_oauth_model

        oauth = is_oauth_model(self.model)
        managed_copilot = uses_vault_copilot(self.model)
        managed_fallbacks = needs_managed_fallback(self.model, model_settings.extra_args)
        observation = self._usage_observation()
        binding = self._request_binding()
        if not oauth and not managed_copilot and not managed_fallbacks and binding is None:
            # Nothing to render for an unbound request: the SDK's own, unchanged.
            fetch = super()._fetch_response
            result = await native_call(
                self.model,
                lambda: fetch(
                    system_instructions,
                    input,
                    model_settings,
                    tools,
                    output_schema,
                    handoffs,
                    span,
                    tracing,
                    stream=stream,
                    prompt=prompt,
                ),
                request_kwargs=model_settings.extra_args,
            )
            if observation is None:
                return result
            if isinstance(result, tuple):
                response, chat_stream = result
                return response, _ChatUsageTap(chat_stream, observation)
            observation.observe_chat_usage(getattr(result, "usage", None))
            return result

        request = self._chat_request(
            system_instructions, input, model_settings, tools, handoffs, binding=binding
        )
        converted_messages, converted_tools = request.messages, request.tools
        if tracing.include_data():
            span.span_data.input = converted_messages

        parallel_tool_calls = model_settings.parallel_tool_calls if converted_tools else None
        tool_choice = ChatCompletionsConverter.convert_tool_choice(model_settings.tool_choice)
        response_format = ChatCompletionsConverter.convert_response_format(output_schema)
        if _debug.DONT_LOG_MODEL_DATA:
            logger.debug("Calling LLM")
        else:
            logger.debug(
                "Calling Litellm model: %s\n%s\nTools:\n%s\nStream: %s\n"
                "Tool choice: %s\nResponse format: %s\n",
                self.model,
                json.dumps(converted_messages, indent=2, ensure_ascii=False),
                json.dumps(converted_tools, indent=2, ensure_ascii=False),
                stream,
                tool_choice,
                response_format,
            )

        reasoning_effort = self._get_reasoning_effort(model_settings)
        stream_options = None
        if stream and model_settings.include_usage is not None:
            stream_options = {"include_usage": model_settings.include_usage}

        extra_kwargs: dict[str, Any] = {}
        if model_settings.extra_query:
            extra_kwargs["extra_query"] = copy(model_settings.extra_query)
        if model_settings.metadata:
            extra_kwargs["metadata"] = copy(model_settings.metadata)
        if model_settings.extra_body is not None:
            extra_body = copy(model_settings.extra_body)
            if isinstance(extra_body, dict) and reasoning_effort is not None:
                extra_body.pop("reasoning_effort", None)
                if not extra_body:
                    extra_body = None
            if extra_body is not None:
                extra_kwargs["extra_body"] = extra_body
        if model_settings.extra_args:
            extra_kwargs.update(model_settings.extra_args)
        if converted_tools:
            # These tools were already converted by the Agents SDK; LiteLLM
            # must not run its separate proxy-only MCP discovery on them.
            extra_kwargs.setdefault("_skip_mcp_handler", True)
        if should_disable_provider_managed_retries():
            extra_kwargs["num_retries"] = 0
            extra_kwargs["max_retries"] = 0
        extra_kwargs.pop("reasoning_effort", None)
        if model_settings.top_logprobs is not None:
            extra_kwargs.setdefault("logprobs", True)

        request_kwargs: dict[str, Any] = dict(
            model=self.model,
            messages=converted_messages,
            tools=converted_tools or None,
            temperature=model_settings.temperature,
            top_p=model_settings.top_p,
            frequency_penalty=model_settings.frequency_penalty,
            presence_penalty=model_settings.presence_penalty,
            max_tokens=model_settings.max_tokens,
            tool_choice=self._remove_not_given(tool_choice),
            response_format=self._remove_not_given(response_format),
            parallel_tool_calls=parallel_tool_calls,
            stream=stream,
            stream_options=stream_options,
            reasoning_effort=reasoning_effort,
            top_logprobs=model_settings.top_logprobs,
            extra_headers=self._merge_headers(model_settings),
            api_key=self.api_key,
            base_url=self.base_url,
        )
        # The request's other arguments, as its snapshot keeps them.
        settings = {**request_kwargs, **extra_kwargs}
        for name, value in request.body_fields.items():
            # Top-level body fields of the owner's cache policy; a caller's own win.
            extra_kwargs.setdefault(name, value)
        if oauth and observation is not None and not managed_fallbacks:
            # One observer per provider request; routing hands it to the handler only.
            extra_kwargs["koder_usage_observer"] = observation.oauth_observer()

        dispatch = acompletion if oauth else litellm.acompletion
        try:
            if managed_fallbacks:
                result = await managed_fallback(
                    **request_kwargs, **extra_kwargs, koder_observation=observation
                )
            elif managed_copilot:
                result = await call_copilot("chat", **request_kwargs, **extra_kwargs)
            else:
                result = await native_call(
                    self.model,
                    lambda: dispatch(**request_kwargs, **extra_kwargs),
                    request_kwargs={**request_kwargs, **extra_kwargs},
                )
        except Exception as error:
            request.record_rejected(error)
            raise
        lazy = oauth and stream and not isinstance(result, litellm.types.utils.ModelResponse)
        if lazy and request.binding is not None:
            # A lazy stream: its handler sends the request on the first read.
            # Unbound, nothing is recorded and the caller keeps the stream itself.
            result = _SentOnFirstChunk(result, request, settings)
        else:
            request.record_sent(settings)
        if not oauth and observation is not None and not managed_fallbacks:
            # OAuth handlers report usage themselves; other routes keep LiteLLM's raw usage.
            if isinstance(result, litellm.types.utils.ModelResponse):
                observation.observe_chat_usage(getattr(result, "usage", None))
            else:
                result = _ChatUsageTap(result, observation)
        if isinstance(result, litellm.types.utils.ModelResponse):
            return result

        # Direct _fetch_response callers retain ownership. Only the model clone
        # created by stream_response captures a transport for automatic cleanup.
        owner = getattr(self, "_oauth_stream_owner", None)
        if owner is not None:
            owner.attach(result)
            result = owner

        responses_tool_choice = ResponsesConverter.convert_tool_choice(model_settings.tool_choice)
        if responses_tool_choice is None or responses_tool_choice is omit:
            responses_tool_choice = "auto"
        response = Response(
            id=FAKE_RESPONSES_ID,
            created_at=time.time(),
            model=self.model,
            object="response",
            output=[],
            tool_choice=responses_tool_choice,
            top_p=model_settings.top_p,
            temperature=model_settings.temperature,
            tools=[],
            parallel_tool_calls=parallel_tool_calls or False,
            reasoning=model_settings.reasoning,
        )
        return response, result

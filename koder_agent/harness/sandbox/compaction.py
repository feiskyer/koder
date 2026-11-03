"""SDK compaction of model input while retaining Koder's source transcript."""

from __future__ import annotations

import hashlib
import inspect
import json
from copy import deepcopy
from dataclasses import replace
from typing import Any

from agents import AgentHooks
from agents.run_config import ModelInputData
from agents.sandbox.capabilities import Compaction
from agents.sandbox.capabilities.compaction import CompactionModelInfo, DynamicCompactionPolicy
from pydantic import Field

from koder_agent.agentic.request_context import declare_prefix_event
from koder_agent.harness.prompt_context import PROJECT_CONTEXT, confirmed_layout, first_user_item


class _InputCompaction(Compaction):
    owner: Any = Field(exclude=True)
    preserve_project: bool = True

    def clone(self):
        return self.model_copy(update={"session": None})

    def process_context(self, context):
        # The public final-input filter also sees generated items from this run.
        # Trimming only the SDK's original_input would miss a same-run marker.
        return context


class _CompactionHooks(AgentHooks):
    def __init__(self, owner, wrapped=None):
        self.owner = owner
        self.wrapped = wrapped or AgentHooks()
        self.response = None

    async def on_start(self, *args, **kwargs):
        await self.wrapped.on_start(*args, **kwargs)

    async def on_end(self, *args, **kwargs):
        await self.wrapped.on_end(*args, **kwargs)

    async def on_handoff(self, *args, **kwargs):
        await self.wrapped.on_handoff(*args, **kwargs)

    async def on_tool_start(self, *args, **kwargs):
        if self.response is not None:
            self.owner.observe(self.response.output)
        await self.wrapped.on_tool_start(*args, **kwargs)

    async def on_tool_end(self, *args, **kwargs):
        await self.wrapped.on_tool_end(*args, **kwargs)

    async def on_llm_start(self, *args, **kwargs):
        await self.wrapped.on_llm_start(*args, **kwargs)

    async def on_llm_end(self, context, agent, response):
        await self.wrapped.on_llm_end(context, agent, response)
        self.response = response
        # Invalidate old reads before tools in this response execute, so a
        # subsequent read in the same batch can authorize an edit normally.
        self.owner.observe(response.output)


class SandboxCompaction:
    def __init__(self, runtime):
        self.runtime = runtime
        raw = runtime.policy.raw.get("compaction")
        self.enabled = raw is not None and raw is not False
        if self.enabled:
            if raw is True:
                raw = {}
            if not isinstance(raw, dict) or set(raw) - {"policy"}:
                raise ValueError("sandbox.compaction must be a boolean or an SDK policy object")
            policy = raw.get("policy")
            if isinstance(policy, dict):
                allowed = (
                    {"type", "threshold", "model_info"}
                    if policy.get("type") == "dynamic"
                    else {"type", "threshold"}
                )
                if set(policy) - allowed:
                    raise ValueError("unknown sandbox.compaction policy fields")
                info = policy.get("model_info")
                if isinstance(info, dict) and set(info) - {"context_window"}:
                    raise ValueError("unknown sandbox.compaction model_info fields")
            self.configuration = Compaction.model_validate(raw)
        else:
            self.configuration = None
        self.layout = None
        self.project_blocks = []
        self.todo_provider = None
        self.seen = set()
        self.pins = {}

    def restore(self, record):
        self.seen = set((record or {}).get("compaction_seen", []))
        self.pins = dict((record or {}).get("compaction_pins", {}))

    def stage_layout(self, layout):
        self.layout = layout

    def hooks(self, wrapped=None):
        return _CompactionHooks(self, wrapped)

    def observe(self, items):
        for item in items:
            marker = item if isinstance(item, dict) else item.model_dump(exclude_unset=True)
            if marker.get("type") != "compaction":
                continue
            fingerprint = self._marker_key(marker)
            if fingerprint in self.seen:
                continue
            self.seen.add(fingerprint)
            history = self.runtime.history
            if history is not None:
                history.file_read_state.invalidate_all()
                declare_prefix_event(history.session_id, "compaction")

    @staticmethod
    def _marker_key(marker):
        normalized = {key: value for key, value in marker.items() if key != "created_by"}
        return hashlib.sha256(json.dumps(normalized, sort_keys=True).encode()).hexdigest()

    async def refresh_pins(self):
        if not self.enabled or self.runtime.history is None:
            return
        layout = await confirmed_layout(self.runtime.history)
        if layout is not None:
            self.layout = layout
            self._capture_project(await self.runtime.history.get_items())

    def _capture_project(self, items):
        first = first_user_item(items)
        if self.layout is not None and self.layout.describes(first):
            self.project_blocks = self.layout.content(first, PROJECT_CONTEXT)

    def capability(self, model, settings, *, preserve_project=True):
        from agents.models.openai_chatcompletions import OpenAIChatCompletionsModel

        if isinstance(model, OpenAIChatCompletionsModel):
            raise ValueError("sandbox.compaction requires a Responses API model transport")
        if inspect.getattr_static(model, "prompt_cache_endpoint", None) is not None:
            endpoint = model.prompt_cache_endpoint()
            if endpoint.transport not in {"native_responses", "litellm_responses"}:
                raise ValueError("sandbox.compaction requires a Responses API model transport")
        policy = self.configuration.policy
        # Automatic policy uses the actual configured request budget, including
        # Koder's response reserve, rather than the SDK's model-name catalog.
        window = getattr(model, "context_window", None)
        reserve = getattr(settings, "max_tokens", None) or 0
        if policy is None and type(window) is int and window > reserve:
            policy = DynamicCompactionPolicy(
                model_info=CompactionModelInfo(context_window=window - reserve)
            )
        return _InputCompaction(owner=self, policy=policy, preserve_project=preserve_project)

    def project(self, items, *, preserve_project=True, observe=False):
        if not self.enabled or not isinstance(items, list):
            return items
        if preserve_project:
            self._capture_project(items)
        tail = self.configuration.process_context(items)
        if tail is items:
            return items
        marker = tail[0]
        fingerprint = self._marker_key(marker)
        pins = []
        if preserve_project and fingerprint in self.pins:
            pins = deepcopy(self.pins[fingerprint])
        elif preserve_project:
            if self.project_blocks:
                pins.append({"role": "user", "content": deepcopy(self.project_blocks)})
            todo = self.todo_provider() if self.todo_provider is not None else None
            if self.todo_provider is None:
                from koder_agent.tools.todo import _format_todo_list, get_todo_store_or_none

                store = get_todo_store_or_none()
                if store is not None and store.todos:
                    todo = {
                        "role": "user",
                        "content": _format_todo_list(
                            store.todos, title="Active Plan (pinned across compaction)"
                        ),
                    }
            if todo is not None:
                pins.append(todo)
            if observe:
                # Freeze the compacted head like manual compaction does. New
                # todo tool outputs remain in the tail instead of rewriting a
                # prefix already sent to a cache-aware model.
                self.pins[fingerprint] = deepcopy(pins)
        if observe:
            self.observe([marker])
        return [*pins, *tail]

    async def filter_input(self, data):
        capability = next(
            (
                item
                for item in getattr(data.agent, "capabilities", ())
                if isinstance(item, _InputCompaction)
            ),
            None,
        )
        if capability is None:
            return data.model_data
        return ModelInputData(
            input=capability.owner.project(
                data.model_data.input, preserve_project=capability.preserve_project, observe=True
            ),
            instructions=data.model_data.instructions,
        )

    def bind_config(self, config):
        if not self.enabled:
            return config
        previous = config.call_model_input_filter

        async def apply(data):
            if previous is not None:
                value = previous(data)
                model_data = await value if inspect.isawaitable(value) else value
                data = replace(data, model_data=model_data)
            return await self.filter_input(data)

        return replace(config, call_model_input_filter=apply)

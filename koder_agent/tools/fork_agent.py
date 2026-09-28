"""Fork subagent: what a forked child inherits from its parent.

A fork (``agent_tool(context="fork")`` or a fork skill) continues its parent's
conversation in a session of its own. Within the scope of prompt cache design
7.3.1 it also shares the parent's request prefix: :func:`plan_fork_prefix`
freezes the instructions, tool schemas and order, wire settings and cache key
of the parent's latest request snapshot at spawn, and the child's first request
sends that request's input as it was sent, followed by one fork directive. The
child binds its own tool implementations and MCP connections to those schemas;
the spawning tools stay in the schema and are denied when called. Every other
fork keeps the existing construction: its definition's prompt and tools, and a
copy of the parent's items in their original order (:func:`build_fork_context`).
Why a fork does not share is recorded in the debug log.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from copy import copy, deepcopy
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from ..harness.memory.budget import estimate_text_tokens

if TYPE_CHECKING:
    from ..agentic.prompt_render import RequestSnapshot
    from ..harness.agents.definitions import AgentDefinition

logger = logging.getLogger(__name__)

# Why a fork keeps the existing construction (design 7.3.1).
FORK_PROFILE_DIFFERS = "fork_profile_differs"
FORK_TOOLS_UNAVAILABLE = "fork_tools_unavailable"

# A fork never spawns. The existing construction drops these tools from the
# schema; a fork sharing its parent's prefix keeps them and is denied them
# when it calls one (its subagent permission scope's ``denied_tools``).
SPAWNING_TOOLS = frozenset({"agent_tool", "task_delegate"})
FORK_SPAWN_DENIAL = (
    "a fork cannot spawn sub-agents; complete the task yourself and reply with the result"
)
FORK_DENIED_TOOLS: Mapping[str, str] = MappingProxyType(
    {name: FORK_SPAWN_DENIAL for name in sorted(SPAWNING_TOOLS)}
)

# The user message a sharing fork's first request appends to its parent's input.
FORK_DIRECTIVE = (
    "You are a fork of the conversation above: a sub-agent that continues from its "
    "context in a session of its own. You cannot spawn sub-agents (agent_tool and "
    "task_delegate are denied). Complete the task below yourself, then reply with the "
    "result; your reply is returned to the parent conversation.\n\nTask:\n{task}"
)


@dataclass
class ForkContext:
    """Parent items copied into a fork that keeps the existing construction."""

    system_prompt: str | None = None
    conversation_messages: list[dict] = field(default_factory=list)

    def to_messages(self) -> list[dict]:
        """Reconstruct full message list for child agent."""
        msgs = []
        if self.system_prompt:
            msgs.append({"role": "system", "content": self.system_prompt})
        msgs.extend(self.conversation_messages)
        return msgs

    def estimate_tokens(self) -> int:
        """Estimate total token count of the fork context."""
        total = 0
        if self.system_prompt:
            total += estimate_text_tokens(self.system_prompt)
        for msg in self.conversation_messages:
            content = msg.get("content", "")
            if isinstance(content, str):
                total += estimate_text_tokens(content)
            elif isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and "text" in block:
                        total += estimate_text_tokens(block["text"])
        return total


def build_fork_context(messages: list[dict]) -> ForkContext:
    """Copy the parent's items for a fork, in their original order.

    System items stay where they are: moving one would reorder the history
    the child continues. Incomplete tool call/result pairs are filtered out.
    """
    if not messages:
        return ForkContext()
    conversation = filter_incomplete_tool_calls([deepcopy(msg) for msg in messages])
    return ForkContext(conversation_messages=conversation)


def filter_incomplete_tool_calls(messages: list[dict]) -> list[dict]:
    """Remove tool_calls that don't have matching tool results.

    This prevents the child agent from seeing orphaned tool calls
    that were in-flight when the fork happened.
    """
    # Collect all tool_call_ids that have results
    result_ids = {
        msg["tool_call_id"]
        for msg in messages
        if msg.get("role") == "tool" and "tool_call_id" in msg
    }

    filtered = []
    for msg in messages:
        if msg.get("tool_calls"):
            # Filter to only completed tool calls
            completed = [tc for tc in msg["tool_calls"] if tc.get("id") in result_ids]
            if completed:
                new_msg = {**msg, "tool_calls": completed}
                filtered.append(new_msg)
            elif msg.get("content"):
                # Keep message without tool_calls if it has text content
                new_msg = {k: v for k, v in msg.items() if k != "tool_calls"}
                filtered.append(new_msg)
            # Skip entirely if no completed calls and no content
        else:
            filtered.append(msg)

    # Remove orphaned tool results (tool_call_id not in any remaining assistant's tool_calls)
    remaining_call_ids = set()
    for msg in filtered:
        for tc in msg.get("tool_calls", []):
            remaining_call_ids.add(tc.get("id"))

    filtered = [
        msg
        for msg in filtered
        if msg.get("role") != "tool" or msg.get("tool_call_id") in remaining_call_ids
    ]

    # The Agents SDK persists Responses items, not only Chat Completions
    # tool_calls. Keep their pairing namespace separate from tool_call_id.
    native_calls = {
        msg["call_id"]
        for msg in filtered
        if msg.get("type") == "function_call"
        and isinstance(msg.get("call_id"), str)
        and msg["call_id"]
    }
    native_outputs = {
        msg["call_id"]
        for msg in filtered
        if msg.get("type") == "function_call_output"
        and isinstance(msg.get("call_id"), str)
        and msg["call_id"]
    }
    paired_native_ids = native_calls & native_outputs
    return [
        msg
        for msg in filtered
        if msg.get("type") not in {"function_call", "function_call_output"}
        or (isinstance(msg.get("call_id"), str) and msg["call_id"] in paired_native_ids)
    ]


@dataclass(frozen=True, eq=False)
class ForkPrefix:
    """A fork's share of its parent's request prefix, frozen at spawn (design 7.3.1).

    ``snapshot`` is the parent's latest main-lane request snapshot. ``model`` is
    the child's own copy of the parent's model wrapper and ``model_settings``
    the parent's settings; where the parent's request carried a cache key, the
    inherited ``cache_key`` is written into their ``extra_args``, so the Agents
    SDK does not derive another one from the child's session. A background fork
    keeps all of this through a later ``/model``, ``/effort`` or
    ``/output-style`` of its parent. ``tail_json`` holds the parent items
    persisted after that request: its reply, when a fork skill starts between
    turns.
    """

    snapshot: RequestSnapshot
    model: Any
    model_settings: Any
    cache_key: str
    tail_json: tuple[str, ...] = ()

    @property
    def instructions(self) -> str | None:
        return self.snapshot.instructions

    def seed(self) -> list[Any]:
        """The child's first history: the snapshot's input as sent, then the tail."""
        return [*self.snapshot.input_items(), *(json.loads(text) for text in self.tail_json)]

    def directive(self, task: str) -> str:
        """The fork directive the child's first run sends after its seed."""
        return FORK_DIRECTIVE.format(task=task)

    def bind(self, agent: Any) -> bool:
        """Give ``agent`` the frozen prefix if its own tools reproduce the snapshot's.

        ``agent`` was built for this run with the child's own tool
        implementations and MCP connections, never the parent's tool objects,
        which deliver the parent's steering messages. They are arranged in the
        snapshot's order by public name and must send the snapshot's exact tool
        schemas; the agent then takes the frozen instructions, model and
        settings. Otherwise, for example when an MCP server did not connect,
        the agent is left unchanged and ``False`` returned.
        """
        names = _snapshot_tool_names(self.snapshot)
        by_name: dict[str, Any] = {}
        for tool in getattr(agent, "tools", None) or ():
            name = getattr(tool, "name", None)
            if not isinstance(name, str) or name in by_name:
                return False
            by_name[name] = tool
        if names is None or set(names) != set(by_name):
            return False
        tools = [by_name[name] for name in names]
        try:
            sent = _sent_tools_json(self.model, tools, self.model_settings)
        except Exception:
            logger.debug("Failed to render the fork's tools", exc_info=True)
            return False
        if sent != self.snapshot.tools_json:
            return False
        agent.tools = tools
        agent.instructions = self.snapshot.instructions
        agent.model = self.model
        agent.model_settings = self.model_settings
        return True


def record_fork_fallback(reason: str, detail: str) -> None:
    """Record why a fork keeps the existing construction."""
    logger.debug("Fork keeps the existing construction (%s): %s", reason, detail)


def plan_fork_prefix(
    agent_definition: AgentDefinition,
    *,
    parent_session: Any,
    parent_agent: Any,
    parent_items: Sequence[Any],
    overridden: bool = False,
) -> ForkPrefix | None:
    """The prefix a fork shares with its parent, or ``None`` for the existing construction.

    ``agent_definition`` is the fork's definition after the call's overrides;
    ``overridden`` says the call names a model, isolation, mode or team.
    ``parent_agent`` is the agent whose run spawns the fork, or whose session a
    fork skill forks, and ``parent_items`` its session's current items. Only
    the unchanged built-in general-purpose profile without a subagent model
    shares, in the parent's working directory, where the parent's history is
    read at the cached price, and while the parent's latest request snapshot
    still continues that history. Otherwise the reason is recorded.
    """
    try:
        return _plan_fork_prefix(
            agent_definition,
            parent_session=parent_session,
            parent_agent=parent_agent,
            parent_items=parent_items,
            overridden=overridden,
        )
    except Exception:
        # Sharing is an optimization: the fork still runs, as it always did.
        logger.debug("Failed to freeze the fork parent's prefix", exc_info=True)
        return _fallback(FORK_PROFILE_DIFFERS, "the parent's prefix could not be frozen")


def _plan_fork_prefix(
    agent_definition: AgentDefinition,
    *,
    parent_session: Any,
    parent_agent: Any,
    parent_items: Sequence[Any],
    overridden: bool,
) -> ForkPrefix | None:
    from koder_agent.agentic.prompt_cache import caller_cache_fields, fork_prompt_cache_key
    from koder_agent.agentic.prompt_render import PROMPT_CACHE_KEY, canonical_json
    from koder_agent.agentic.request_context import build_request_context, prompt_cache_state
    from koder_agent.harness.agents.definitions import (
        filter_tools_for_agent_definition,
        resolve_agent_model,
    )
    from koder_agent.tools import get_all_tools

    if (
        overridden
        or not _plain_general_purpose(agent_definition)
        # Also set by KODER_SUBAGENT_MODEL.
        or resolve_agent_model(agent_definition) is not None
    ):
        return _fallback(
            FORK_PROFILE_DIFFERS,
            "only the unchanged general-purpose profile in the parent's directory shares",
        )
    parent_id = getattr(parent_session, "session_id", None)
    model = getattr(parent_agent, "model", None)
    settings = getattr(parent_agent, "model_settings", None)
    if not (isinstance(parent_id, str) and parent_id.strip()) or model is None or settings is None:
        return _fallback(FORK_PROFILE_DIFFERS, "there is no parent agent to share with")
    state = prompt_cache_state()
    snapshot = state.snapshots.latest(parent_id, "main")
    if snapshot is None:
        return _fallback(FORK_PROFILE_DIFFERS, "the parent has no request snapshot")
    if state.pending_event(parent_id) is not None:
        return _fallback(FORK_PROFILE_DIFFERS, "the parent's next request starts a new prefix")
    cache_key = fork_prompt_cache_key(parent_id)
    context = build_request_context(
        owner_id=parent_id, model=model, cache_key=cache_key, model_settings=settings
    )
    managed = caller_cache_fields(settings, generated_prompt_cache_key=cache_key)
    caps = None if context is None else context.capabilities(caller_managed=bool(managed))
    # Without cached history reads a shared prefix only costs full-price tokens.
    if caps is None or not caps.history_caching_effective:
        return _fallback(FORK_PROFILE_DIFFERS, "the parent's history is not cached")
    if snapshot.cache_key not in (None, cache_key):
        return _fallback(FORK_PROFILE_DIFFERS, "the parent's request carried another cache key")
    tail = _history_tail(snapshot, parent_items)
    if tail is None:
        return _fallback(
            FORK_PROFILE_DIFFERS, "the parent's history no longer continues its request snapshot"
        )
    names = _snapshot_tool_names(snapshot)
    own = {
        tool.name for tool in filter_tools_for_agent_definition(agent_definition, get_all_tools())
    }
    if names is None or not own <= set(names):
        return _fallback(FORK_TOOLS_UNAVAILABLE, "the parent's tools differ from the fork's own")
    if snapshot.cache_key is not None and not caps.sticky_session_id:
        extra_args = {**(settings.extra_args or {}), PROMPT_CACHE_KEY: cache_key}
        settings = replace(settings, extra_args=extra_args)
    else:
        settings = replace(settings)
    return ForkPrefix(
        snapshot=snapshot,
        model=copy(model),
        model_settings=settings,
        cache_key=cache_key,
        tail_json=tuple(canonical_json(item) for item in tail),
    )


def _fallback(reason: str, detail: str) -> None:
    record_fork_fallback(reason, detail)
    return None


def _plain_general_purpose(definition: AgentDefinition) -> bool:
    """The built-in general-purpose profile, neither overridden nor narrowed."""
    return (
        getattr(definition, "source", None) == "built-in"
        and getattr(definition, "agent_type", None) == "general-purpose"
        and definition.tools == ["*"]
        and not definition.disallowed_tools
        and not definition.skills
        and not definition.memory
        and not definition.mcp_servers
        and not definition.hooks
        and definition.effort is None
        and not definition.permission_mode
        # A worktree-isolated fork must not act on the parent's absolute paths.
        and not definition.isolation
    )


def _history_tail(snapshot: RequestSnapshot, items: Sequence[Any]) -> list[Any] | None:
    """Parent items persisted after the snapshot's request; ``None`` once the history diverged.

    Mid-turn the parent's session holds at most what its latest request sent;
    between turns it also holds the reply to that request. A compacted or
    rewound history, or a reply with an unanswered tool call, does not continue
    the snapshot.
    """
    from koder_agent.agentic.prompt_render import canonical_json

    sent = snapshot.input_json
    stored = tuple(canonical_json(item) for item in items)
    common = min(len(sent), len(stored))
    if stored[:common] != sent[:common]:
        return None
    tail = [deepcopy(item) for item in items[len(sent) :]]
    return tail if filter_incomplete_tool_calls(tail) == tail else None


def _snapshot_tool_names(snapshot: RequestSnapshot) -> list[str] | None:
    """Public names of the snapshot's tools in order; ``None`` for unnamed or repeated ones."""
    names = []
    for tool in snapshot.tools():
        function = tool.get("function") if isinstance(tool, dict) else None
        name = tool.get("name") if isinstance(tool, dict) else None
        if name is None and isinstance(function, dict):
            name = function.get("name")
        if not isinstance(name, str):
            return None
        names.append(name)
    return names if len(set(names)) == len(names) else None


def _sent_tools_json(model: Any, tools: list[Any], model_settings: Any) -> str | None:
    """The tools ``model`` sends for ``tools``, serialized as its request snapshot keeps them.

    Uses the wrapper's own request conversion: the Responses create kwargs, or
    the chat conversion after the Copilot schema cleaning.
    """
    from koder_agent.agentic.agent import PreflightOpenAIResponsesModel, RetryingLitellmModel
    from koder_agent.agentic.prompt_render import canonical_json
    from koder_agent.agentic.responses_compat import present_request_value

    if isinstance(model, PreflightOpenAIResponsesModel):
        kwargs = model._build_response_create_kwargs(
            system_instructions=None,
            input=[],
            model_settings=model_settings,
            tools=tools,
            output_schema=None,
            handoffs=[],
        )
        payload = present_request_value(kwargs.get("tools"))
    elif isinstance(model, RetryingLitellmModel):
        tools = model._clean_tools_for_github_copilot(tools)
        if model._should_use_responses_api():
            payload = model._converted_responses_request([], tools, [])[1]
        else:
            payload = model._converted_chat_request(None, [], model_settings, tools, [])[1]
    else:
        return None
    return canonical_json(list(payload or ()))

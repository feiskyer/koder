"""Request-boundary prompt-cache rendering and in-memory request snapshots.

Pure renderer for docs/specs/2026-09-28-prompt-cache-design.md sections 4.3-4.5
and 8. It takes one assembled request, the :class:`CacheCapabilities` of its
endpoint, the verified first-turn :class:`PromptLayout`, and the snapshot of the
request it continues, and returns a new request with Koder's cache fields plus
the :class:`CacheDecision` that explains them. Inputs are never mutated: the
containers on the path to a new field are copied and untouched values are
shared, so callers treat both requests as read-only. Markers never enter session
history. Nothing here reads the clock, the environment, or the network; callers
pass the send time and say when a side job's cache is cold.

Native Responses kwargs take the GPT-5.6+ ``prompt_cache_options`` and per-part
``prompt_cache_breakpoint`` (:func:`render_responses_kwargs`). Chat messages
after the Agents SDK conversion take Anthropic block-level ``cache_control`` or
OpenAI-compatible request fields (:func:`render_chat_request`). LiteLLM renders
a marked content part as the marked Anthropic block, and a tool message's own
marker on its whole ``tool_result`` block, a top-level block where parts inside
the result would be nested. A chat request that LiteLLM bridges to the
Responses API loses every marker, so it only gets request fields.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import threading
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any, Literal, NamedTuple, get_args

from openai import NotGiven, Omit
from pydantic import BaseModel

from koder_agent.agentic.prompt_cache import (
    CALLER_CACHE_FIELDS,
    CALLER_MANAGED,
    PROMPT_CACHE_MODE_ENV,
    CacheCapabilities,
    PromptCacheConfigError,
)
from koder_agent.config.models import PromptCacheMode

# main: an owner's own requests; side_job: a same-prefix request of that owner
# that continues its main request (design 7.2.1); auxiliary: auxiliary calls.
# Snapshots and prefix diagnostics share these lanes (design 4.5 and 8).
Lane = Literal["main", "side_job", "auxiliary"]
LANES: tuple[str, ...] = get_args(Lane)

# Content block kinds of a v2 first user turn (design 3.4).
PROJECT_CONTEXT = "project_context"
RECALLED_MEMORY = "recalled_memory"
TASK = "task"
LAYOUT_BLOCK_KINDS = (PROJECT_CONTEXT, RECALLED_MEMORY, TASK)

# Logical breakpoints (design 4.3).
B_SYSTEM = "B_system"
B_CONTEXT = "B_context"
B_PREVIOUS = "B_previous"
B_TAIL = "B_tail"

CACHE_MARKER_KEYS = frozenset({"cache_control", "prompt_cache_breakpoint"})
PROMPT_CACHE_KEY = "prompt_cache_key"
PROMPT_CACHE_OPTIONS = "prompt_cache_options"
# Session-level request field that keeps OpenRouter on one upstream provider.
STICKY_SESSION_FIELD = "session_id"

DecisionOutcome = Literal["applied", "passthrough", "caller_managed"]

_TEXT_PART_TYPES = frozenset({"text", "input_text"})
# Chat parts that LiteLLM renders as cacheable Anthropic blocks, besides text.
_CACHEABLE_MEDIA_PARTS = frozenset({"image_url", "file", "document"})
# Request arguments that are not wire settings of a snapshot: prompt parts kept
# separately, and transport, retry, and credential plumbing.
_NOT_SETTINGS = frozenset(
    {
        "input",
        "instructions",
        "tools",
        "messages",
        "stream",
        "stream_options",
        "extra_headers",
        "extra_query",
        "headers",
        "timeout",
        "api_key",
        "api_base",
        "base_url",
        "api_version",
        "organization",
        "num_retries",
        "max_retries",
        "_skip_mcp_handler",
    }
)

_SESSION = "session"
_SIDE_JOB = "side_job"
_ONE_SHOT = "one_shot"


def _ephemeral() -> dict[str, str]:
    # The five-minute type only (design 4.3): no ttl field, no 1-hour writes.
    return {"type": "ephemeral"}


def _explicit() -> dict[str, str]:
    return {"mode": "explicit"}


def _require_lane(lane: Any) -> None:
    if lane not in LANES:
        raise ValueError(f"Unknown request lane: {lane!r}")


@dataclass(frozen=True)
class PromptLayout:
    """Kinds of the content blocks of a request's first user item (design 3.4).

    Built from the verified ``koder_prompt_layouts`` projection of that item.
    The renderer only checks that the block count still matches the request; a
    mismatch places no ``B_context`` instead of guessing.
    """

    block_kinds: tuple[str, ...]

    def __post_init__(self) -> None:
        kinds = tuple(self.block_kinds)
        unknown = sorted({kind for kind in kinds if kind not in LAYOUT_BLOCK_KINDS})
        if unknown:
            raise ValueError(f"Unknown prompt layout block kinds: {', '.join(unknown)}")
        object.__setattr__(self, "block_kinds", kinds)

    @property
    def context_block(self) -> int | None:
        """Last block of the leading Context run, where ``B_context`` sits."""
        end = None
        for index, kind in enumerate(self.block_kinds):
            if kind != PROJECT_CONTEXT:
                break
            end = index
        return end


class Breakpoint(NamedTuple):
    """One placed marker of a rendered request.

    ``message_index`` indexes the chat messages or Responses input items;
    ``block_index`` indexes that entry's content parts, or is ``None`` for a
    tool message's own marker, which LiteLLM renders on the whole tool result.
    """

    name: str
    message_index: int
    block_index: int | None


class SnapshotBreakpoint(NamedTuple):
    """A snapshot breakpoint in canonical terms.

    ``item_index`` indexes the snapshot's input items, and is ``None`` for the
    system instructions and for messages without a canonical source.
    """

    name: str
    item_index: int | None
    block_index: int | None


@dataclass(frozen=True)
class CacheDecision:
    """What rendering added to one request, for diagnostics and accounting.

    ``effective_mode`` is ``passthrough`` whenever Koder added no cache field.
    ``reason`` is the capability source (see :class:`CacheCapabilities`), or
    ``caller_managed``. ``cache_key_applied`` means the owner's session-level
    key went out, as ``prompt_cache_key`` or as OpenRouter's sticky session id.
    ``one_shot`` marks the one-shot form: no cache write of the request's own
    (design 4.3).
    """

    requested_mode: PromptCacheMode
    effective_mode: PromptCacheMode
    reason: str
    cache_key_applied: bool = False
    breakpoints: tuple[Breakpoint, ...] = ()
    one_shot: bool = False
    caller_managed: bool = False

    @property
    def outcome(self) -> DecisionOutcome:
        """The ``RequestUsageRecord.cache_decision`` value of the request."""
        if self.caller_managed:
            return "caller_managed"
        return "passthrough" if self.effective_mode == "passthrough" else "applied"


@dataclass(frozen=True)
class RenderedResponses:
    """Native Responses create kwargs with Koder's cache fields."""

    create_kwargs: dict[str, Any]
    decision: CacheDecision


@dataclass(frozen=True)
class RenderedChatRequest:
    """Chat messages and tools with Koder's markers.

    ``body_fields`` are top-level request body fields, passed to LiteLLM as
    keyword arguments. LiteLLM 1.102 knows ``prompt_cache_key`` and sends
    unknown ones such as ``prompt_cache_options`` and ``session_id`` as body
    fields too, through ``extra_body`` on OpenAI-compatible providers; a
    request-body fixture must prove that each route keeps them (design 4.3).
    """

    messages: list[Any]
    tools: list[Any]
    body_fields: dict[str, Any]
    decision: CacheDecision


@dataclass(frozen=True)
class CanonicalIndexMap:
    """Rendered chat messages in terms of the canonical input items behind them.

    ``message_items[i]`` is the canonical item index of rendered message ``i``
    for user, system, developer, and tool messages, and ``None`` for the system
    instructions the conversion inserts, for assistant messages (which merge
    several items), and for messages that could not be matched. ``item_chain``
    holds the chained digests of the canonical items (see
    :attr:`RequestSnapshot.input_chain`).
    """

    message_items: tuple[int | None, ...]
    item_chain: tuple[str, ...]

    def message_of(self, item_index: int) -> int | None:
        """Rendered position of canonical item ``item_index``, if it has one."""
        for position, index in enumerate(self.message_items):
            if index == item_index:
                return position
        return None


@dataclass(frozen=True)
class RequestSnapshot:
    """The last rendered request of one owner and lane (design 4.5 and 8).

    The baseline of side jobs and forks and the comparison object of prefix
    diagnostics. Values are canonical JSON text, so a snapshot shares no state
    with live requests or session history. ``settings_json`` holds the wire
    settings without prompt parts, transport and credential plumbing, and the
    cache fields Koder rendered. ``cache_key`` is the session-level key the
    request went out with: its ``prompt_cache_key``, or OpenRouter's sticky
    session id. ``input_json`` holds the normalized input items without cache
    markers, and ``sent_at`` the send time the caller passed.
    """

    lane: Lane
    sent_at: float
    instructions: str | None
    tools_json: str
    settings_json: str
    cache_key: str | None
    input_json: tuple[str, ...]
    breakpoints: tuple[SnapshotBreakpoint, ...] = ()

    def __post_init__(self) -> None:
        _require_lane(self.lane)
        sent_at = self.sent_at
        if isinstance(sent_at, bool) or not isinstance(sent_at, (int, float)):
            raise ValueError(f"A snapshot send time must be a number; got {sent_at!r}")
        if not math.isfinite(sent_at):
            raise ValueError(f"A snapshot send time must be finite; got {sent_at!r}")
        object.__setattr__(self, "sent_at", float(sent_at))
        object.__setattr__(self, "input_json", tuple(self.input_json))
        object.__setattr__(
            self, "breakpoints", tuple(SnapshotBreakpoint(*point) for point in self.breakpoints)
        )

    @property
    def tail_index(self) -> int | None:
        """Input item that received ``B_tail``, where the next request anchors ``B_previous``."""
        for point in self.breakpoints:
            if point.name == B_TAIL:
                return point.item_index
        return None

    @cached_property
    def input_chain(self) -> tuple[str, ...]:
        """Chained digest of each input item: equal at ``i`` means an equal prefix through ``i``."""
        return _chain(self.input_json)

    @cached_property
    def tools_digest(self) -> str:
        return _digest(self.tools_json)

    @cached_property
    def instructions_digest(self) -> str:
        return _digest(canonical_json(self.instructions))

    @cached_property
    def settings_digest(self) -> str:
        return _digest(self.settings_json)

    def input_items(self) -> list[Any]:
        """A fresh copy of the input items, for example as a fork's first input."""
        return [json.loads(text) for text in self.input_json]

    def tools(self) -> list[Any]:
        return json.loads(self.tools_json)

    def settings(self) -> dict[str, Any]:
        return json.loads(self.settings_json)


class SnapshotStore:
    """Latest :class:`RequestSnapshot` per owner and lane (design 4.5).

    Memory only: snapshots end with the process, and :meth:`discard` drops an
    owner's on ``/clear`` or a session switch; side jobs then take their
    existing path.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._latest: dict[tuple[str, str], RequestSnapshot] = {}

    def save(self, owner_id: str, snapshot: RequestSnapshot) -> None:
        if not isinstance(owner_id, str) or not owner_id:
            raise ValueError("A request snapshot needs a non-empty owner id")
        with self._lock:
            self._latest[(owner_id, snapshot.lane)] = snapshot

    def latest(self, owner_id: str, lane: Lane = "main") -> RequestSnapshot | None:
        _require_lane(lane)
        with self._lock:
            return self._latest.get((owner_id, lane))

    def discard(self, owner_id: str) -> None:
        """Forget every lane of ``owner_id``."""
        with self._lock:
            for key in [key for key in self._latest if key[0] == owner_id]:
                del self._latest[key]

    def clear(self) -> None:
        with self._lock:
            self._latest.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._latest)


def render_responses_kwargs(
    create_kwargs: Mapping[str, Any],
    caps: CacheCapabilities,
    layout: PromptLayout | None,
    previous_snapshot: RequestSnapshot | None,
    *,
    lane: Lane,
    one_shot: bool,
    side_job_cold: bool,
    cache_key: str | None = None,
) -> RenderedResponses:
    """Render Koder's cache fields onto native Responses ``create`` kwargs.

    ``cache_key`` is the owner's session-level key (``session_prompt_cache_key``
    and its fork and task_delegate variants); a side job without one reuses the
    key of the snapshot it continues. A request that already carries cache
    fields other than that key, or whose ``caps`` are caller-managed, is
    returned untouched.

    The GPT-5.6+ protocol keeps implicit mode under ``auto`` and marks the last
    part of the Context block (``B_context``) with an explicit breakpoint,
    never the top-level instructions; ``prefix_only`` switches to explicit mode
    and marks only ``B_context``, so without a Context nothing is cached. The
    one-shot form sends explicit mode without breakpoints or key. A side job
    keeps the main request's form while warm and takes the one-shot form when
    ``side_job_cold`` or without ``previous_snapshot``; ``one_shot`` applies to
    the other lanes.
    """
    form = _form(lane, one_shot, side_job_cold, previous_snapshot)
    key = _owner_key(cache_key, lane, previous_snapshot)
    kwargs = dict(create_kwargs)
    if caps.reason == CALLER_MANAGED or _responses_caller_managed(create_kwargs, key):
        return RenderedResponses(kwargs, _caller_managed(caps))
    placed: list[Breakpoint] = []
    options = key_applied = False
    if form == _ONE_SHOT:
        if caps.one_shot_policy == "explicit_no_breakpoint":
            kwargs[PROMPT_CACHE_OPTIONS] = _explicit()
            options = True
    else:
        if caps.openai_breakpoints:
            if caps.effective_mode == "prefix_only":
                kwargs[PROMPT_CACHE_OPTIONS] = _explicit()
                options = True
            position = _responses_context(create_kwargs, layout)
            if position is not None:
                index, block = position
                items = list(create_kwargs["input"])
                item = items[index]
                content = _with_marker(
                    item["content"], block, "prompt_cache_breakpoint", _explicit(), "input_text"
                )
                items[index] = {**item, "content": content}
                kwargs["input"] = items
                placed.append(Breakpoint(B_CONTEXT, index, block))
        if caps.prompt_cache_key and key:
            kwargs[PROMPT_CACHE_KEY] = key
            key_applied = True
    decision = _decision(
        caps,
        applied=options or key_applied or bool(placed),
        key_applied=key_applied,
        placed=placed,
        one_shot=form == _ONE_SHOT,
    )
    return RenderedResponses(kwargs, decision)


def render_chat_request(
    messages: Sequence[Any],
    tools: Sequence[Any] | None,
    caps: CacheCapabilities,
    layout: PromptLayout | None,
    canonical_index_map: CanonicalIndexMap | None,
    previous_snapshot: RequestSnapshot | None,
    *,
    lane: Lane,
    one_shot: bool,
    side_job_cold: bool,
    cache_key: str | None = None,
    responses_bridge: bool = False,
) -> RenderedChatRequest:
    """Render Koder's cache fields onto chat messages after the SDK conversion.

    ``canonical_index_map`` comes from :func:`build_canonical_index_map`; with
    ``None`` the messages are their own canonical items, as for requests built
    directly in chat form. ``cache_key``, caller-managed requests, lanes, and
    one-shot requests follow :func:`render_responses_kwargs`; a message or tool
    that already carries a marker makes the request caller-managed.

    Anthropic block markers (``caps.anthropic_blocks``) go, in order and one per
    position, on ``B_system`` (the leading system message), ``B_context`` (end
    of the Context block of the first user message), ``B_previous`` (where the
    previous request wrote ``B_tail``, found through canonical items, so that
    a parallel batch the SDK split into assistant/tool pairs does not hide it),
    and ``B_tail`` (last cacheable user part or tool result); ``prefix_only``
    stops after ``B_context``. Only five-minute ephemeral markers are used, and
    never on assistant messages, thinking blocks, or blank text. String content
    becomes a single text part only where a marker goes. A warm side job places
    one read marker at the previous ``B_tail`` and nothing on its appended
    instruction; one-shot requests and cold side jobs get none. OpenRouter adds
    the sticky session id. OpenAI-compatible routes get ``prompt_cache_key``,
    and the GPT-5.6+ protocol marks ``B_context`` as Responses does.

    ``responses_bridge`` says that LiteLLM sends the request through its
    Responses API bridge, as ``litellm.main.responses_api_bridge_check``
    decides from the model, provider, tools, reasoning effort, and api_base of
    the call; LiteLLM 1.102 bridges GPT-5.4+ requests with function tools and
    reasoning on to api.openai.com and Azure. The bridge rebuilds each content
    part and tool result without its other keys, so a bridged request gets
    request fields but no marker, and ``prefix_only``, which caches only through
    markers, raises :class:`PromptCacheConfigError` before any I/O.
    """
    form = _form(lane, one_shot, side_job_cold, previous_snapshot)
    key = _owner_key(cache_key, lane, previous_snapshot)
    rendered = list(messages)
    rendered_tools = list(tools or ())
    if (
        caps.reason == CALLER_MANAGED
        or _has_markers(messages)
        or any(_tool_marked(tool) for tool in rendered_tools)
    ):
        return RenderedChatRequest(rendered, rendered_tools, {}, _caller_managed(caps))
    fields: dict[str, Any] = {}
    placed: list[Breakpoint] = []
    key_applied = False
    if form == _ONE_SHOT:
        if caps.one_shot_policy == "explicit_no_breakpoint":
            fields[PROMPT_CACHE_OPTIONS] = _explicit()
    else:
        if responses_bridge and caps.effective_mode == "prefix_only":
            raise PromptCacheConfigError(
                "Prompt cache mode prefix_only requires explicit cache breakpoints, but "
                "LiteLLM sends this chat request through its Responses API bridge, which "
                f"drops them. Set model.prompt_cache.mode or {PROMPT_CACHE_MODE_ENV} to auto "
                "or passthrough."
            )
        if caps.anthropic_blocks:
            if not responses_bridge:
                placed = _anthropic_breakpoints(
                    messages,
                    caps,
                    layout,
                    canonical_index_map,
                    previous_snapshot,
                    side_job=form == _SIDE_JOB,
                )
                _mark_messages(rendered, placed, "cache_control", _ephemeral)
            if caps.sticky_session_id and key:
                fields[STICKY_SESSION_FIELD] = key
                key_applied = True
        elif caps.openai_breakpoints:
            if caps.effective_mode == "prefix_only":
                fields[PROMPT_CACHE_OPTIONS] = _explicit()
            position = None if responses_bridge else _chat_context(messages, layout)
            if position is not None:
                placed = [Breakpoint(B_CONTEXT, *position)]
                _mark_messages(rendered, placed, "prompt_cache_breakpoint", _explicit)
        if caps.prompt_cache_key and key:
            fields[PROMPT_CACHE_KEY] = key
            key_applied = True
    decision = _decision(
        caps,
        applied=bool(fields or placed),
        key_applied=key_applied,
        placed=placed,
        one_shot=form == _ONE_SHOT,
    )
    return RenderedChatRequest(rendered, rendered_tools, fields, decision)


def build_canonical_index_map(
    items: str | Sequence[Any], messages: Sequence[Any]
) -> CanonicalIndexMap:
    """Match chat messages to the canonical input items they were converted from.

    Tool messages match their ``function_call_output`` by call id, because the
    SDK moves each result next to its split call. User, system, and developer
    messages match by order, which the conversion keeps; a leading system
    message beyond the canonical ones is the inserted instructions. Roles whose
    counts disagree, and duplicated call ids, stay unmatched.
    """
    item_list = _item_list(items)
    sources: dict[str, list[int]] = {"user": [], "system": [], "developer": []}
    outputs: dict[str, int | None] = {}
    for index, item in enumerate(item_list):
        if not isinstance(item, Mapping):
            continue
        if item.get("type") == "function_call_output":
            call_id = item.get("call_id")
            if isinstance(call_id, str):
                outputs[call_id] = None if call_id in outputs else index
        elif item.get("type", "message") == "message" and item.get("role") in sources:
            sources[item["role"]].append(index)
    roles = [message.get("role") if isinstance(message, Mapping) else None for message in messages]
    inserted = roles[:1] == ["system"] and roles.count("system") == len(sources["system"]) + 1
    matched = {
        role: roles.count(role) - int(inserted and role == "system") == len(indices)
        for role, indices in sources.items()
    }
    queues = {role: iter(indices) for role, indices in sources.items()}
    message_items: list[int | None] = []
    for position, (message, role) in enumerate(zip(messages, roles, strict=True)):
        if role == "tool":
            message_items.append(outputs.get(message.get("tool_call_id")))
        elif role == "system" and position == 0 and inserted:
            message_items.append(None)
        elif role in queues and matched[role]:
            message_items.append(next(queues[role]))
        else:
            message_items.append(None)
    return CanonicalIndexMap(tuple(message_items), _chain(_items_json(item_list)))


def responses_request_snapshot(
    rendered: RenderedResponses, *, lane: Lane, sent_at: float
) -> RequestSnapshot:
    """Snapshot a rendered Responses request; its input items are canonical."""
    kwargs = rendered.create_kwargs
    decision = rendered.decision
    # Options of a request Koder manages are Koder's; a caller's stay settings.
    owned = (
        {PROMPT_CACHE_KEY} if decision.caller_managed else {PROMPT_CACHE_KEY, PROMPT_CACHE_OPTIONS}
    )
    return RequestSnapshot(
        lane=lane,
        sent_at=sent_at,
        instructions=_instructions_text(_present(kwargs.get("instructions"))),
        tools_json=canonical_json(list(_present(kwargs.get("tools")) or ())),
        settings_json=_settings_json(kwargs, owned),
        cache_key=_wire_key(kwargs),
        input_json=_items_json(_present(kwargs.get("input")) or ()),
        breakpoints=tuple(
            SnapshotBreakpoint(point.name, point.message_index, point.block_index)
            for point in decision.breakpoints
        ),
    )


def chat_request_snapshot(
    rendered: RenderedChatRequest,
    items: str | Sequence[Any],
    canonical_index_map: CanonicalIndexMap | None,
    *,
    instructions: str | None,
    settings: Mapping[str, Any],
    lane: Lane,
    sent_at: float,
) -> RequestSnapshot:
    """Snapshot a rendered chat request in terms of its canonical input ``items``.

    ``items`` and ``canonical_index_map`` are those given to the renderer: the
    SDK input and its map, or the unrendered messages with ``None``.
    ``settings`` are the other request arguments before ``body_fields`` were
    added; credentials and transport plumbing are left out.
    """
    breakpoints = []
    for point in rendered.decision.breakpoints:
        if canonical_index_map is None:
            item_index = point.message_index
        elif point.message_index < len(canonical_index_map.message_items):
            item_index = canonical_index_map.message_items[point.message_index]
        else:
            item_index = None
        breakpoints.append(SnapshotBreakpoint(point.name, item_index, point.block_index))
    keys = (rendered.body_fields.get(name) for name in (PROMPT_CACHE_KEY, STICKY_SESSION_FIELD))
    return RequestSnapshot(
        lane=lane,
        sent_at=sent_at,
        instructions=instructions,
        tools_json=canonical_json(rendered.tools),
        settings_json=_settings_json(settings, {PROMPT_CACHE_KEY}),
        cache_key=next((key for key in keys if isinstance(key, str)), None) or _wire_key(settings),
        input_json=_items_json(items),
        breakpoints=tuple(breakpoints),
    )


def strip_cache_markers(value: Any) -> Any:
    """Return a deep copy of ``value`` without cache markers.

    Removes ``cache_control`` and ``prompt_cache_breakpoint`` keys at any depth,
    which assumes no tool schema or argument uses those names for its own
    fields. A ``content`` list that is exactly one plain text part carrying a
    marker becomes string content again: the renderer converts string content
    into that part only to attach a marker, and providers render both shapes
    as the same text block.
    """
    if isinstance(value, Mapping):
        stripped: dict[Any, Any] = {}
        for key, item in value.items():
            if key in CACHE_MARKER_KEYS:
                continue
            stripped[key] = (
                item[0]["text"]
                if key == "content" and _marker_part(item)
                else strip_cache_markers(item)
            )
        return stripped
    if isinstance(value, list):
        return [strip_cache_markers(item) for item in value]
    if isinstance(value, tuple):
        return tuple(strip_cache_markers(item) for item in value)
    if value is None or isinstance(value, (str, int, float, Omit, NotGiven)):
        return value
    return copy.deepcopy(value)


def canonical_json(value: Any) -> str:
    """Compact JSON in the key order sent.

    Providers render tool schemas, arguments, and structured-output schemas in
    the order sent, so reordering keys would hide a real prefix change.
    """
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=_json_default)


def _json_default(value: Any) -> Any:
    if isinstance(value, BaseModel):
        # How the openai client serializes model values (openai._utils._transform).
        return value.model_dump(mode="json", exclude_unset=True)
    if isinstance(value, (Omit, NotGiven)):
        return None
    return str(value)


def _digest(text: str) -> str:
    # surrogatepass keeps lone surrogates in history, such as tool output, digestible.
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def _chain(texts: Iterable[str]) -> tuple[str, ...]:
    chain: list[str] = []
    previous = ""
    for text in texts:
        previous = _digest(f"{previous}\n{text}")
        chain.append(previous)
    return tuple(chain)


def _item_list(items: Any) -> list[Any]:
    if isinstance(items, str):
        # The SDK's own list form (ItemHelpers.input_to_new_input_list).
        return [{"content": items, "role": "user"}]
    return list(items)


def _items_json(items: Any) -> tuple[str, ...]:
    return tuple(canonical_json(_without_markers(item)) for item in _item_list(items))


def _without_markers(value: Any) -> Any:
    return strip_cache_markers(value) if _has_markers(value) else value


def _has_markers(value: Any) -> bool:
    if isinstance(value, Mapping):
        return any(key in CACHE_MARKER_KEYS or _has_markers(item) for key, item in value.items())
    if isinstance(value, (list, tuple)):
        return any(_has_markers(item) for item in value)
    return False


def _marker_part(content: Any) -> bool:
    """Whether ``content`` is the single marked text part made from string content."""
    if not isinstance(content, list) or len(content) != 1 or not isinstance(content[0], Mapping):
        return False
    part = content[0]
    keys = set(part)
    return (
        part.get("type") in _TEXT_PART_TYPES
        and isinstance(part.get("text"), str)
        and keys - CACHE_MARKER_KEYS == {"type", "text"}
        and bool(keys & CACHE_MARKER_KEYS)
    )


def _present(value: Any) -> Any:
    return None if isinstance(value, (Omit, NotGiven)) else value


def _instructions_text(instructions: Any) -> str | None:
    if instructions is None or isinstance(instructions, str):
        return instructions
    return canonical_json(instructions)


def _settings_json(mapping: Mapping[str, Any], owned: Iterable[str]) -> str:
    """Wire settings with top-level names sorted; nested values keep the order sent."""
    excluded = _NOT_SETTINGS | set(owned)
    settings = {}
    for name in sorted(mapping):
        value = _present(mapping[name])
        if name not in excluded and value is not None:
            settings[name] = value
    return canonical_json(settings)


def _wire_key(mapping: Mapping[str, Any]) -> str | None:
    key = _present(mapping.get(PROMPT_CACHE_KEY))
    if isinstance(key, str):
        return key
    extra_body = _present(mapping.get("extra_body"))
    if isinstance(extra_body, Mapping) and isinstance(extra_body.get(PROMPT_CACHE_KEY), str):
        return extra_body[PROMPT_CACHE_KEY]
    return None


def _form(lane: str, one_shot: bool, side_job_cold: bool, previous: RequestSnapshot | None) -> str:
    _require_lane(lane)
    if lane == "side_job":
        # Warm, a side job reads the main prefix and writes nothing of its own;
        # cold or without a baseline, it is an ordinary one-shot request.
        return _SIDE_JOB if previous is not None and not side_job_cold else _ONE_SHOT
    return _ONE_SHOT if one_shot else _SESSION


def _owner_key(cache_key: str | None, lane: str, previous: RequestSnapshot | None) -> str | None:
    if cache_key:
        return cache_key
    if lane == "side_job" and previous is not None:
        # A side job must reach the same machine as the request it continues.
        return previous.cache_key
    return None


def _caller_managed(caps: CacheCapabilities) -> CacheDecision:
    return CacheDecision(
        requested_mode=caps.requested_mode,
        effective_mode="passthrough",
        reason=CALLER_MANAGED,
        caller_managed=True,
    )


def _decision(
    caps: CacheCapabilities,
    *,
    applied: bool,
    key_applied: bool,
    placed: Sequence[Breakpoint],
    one_shot: bool,
) -> CacheDecision:
    return CacheDecision(
        requested_mode=caps.requested_mode,
        effective_mode=caps.effective_mode if applied else "passthrough",
        reason=caps.reason,
        cache_key_applied=key_applied,
        breakpoints=tuple(placed),
        one_shot=one_shot,
    )


def _caller_field(name: str, value: Any, own_key: str | None) -> bool:
    # The owner's own key, possibly added by the SDK Runner, is not a caller's.
    return not (name == PROMPT_CACHE_KEY and own_key is not None and value == own_key)


def _responses_caller_managed(kwargs: Mapping[str, Any], own_key: str | None) -> bool:
    for name in CALLER_CACHE_FIELDS:
        if name not in kwargs:
            continue
        value = kwargs[name]
        # A key only arrives through extra_args, where a present None opts out of
        # keys as well; the typed options and retention are omitted when unset.
        present = not isinstance(value, (Omit, NotGiven)) and (
            name == PROMPT_CACHE_KEY or value is not None
        )
        if present and _caller_field(name, value, own_key):
            return True
    extra_body = _present(kwargs.get("extra_body"))
    if isinstance(extra_body, Mapping) and any(
        name in extra_body and _caller_field(name, extra_body[name], own_key)
        for name in CALLER_CACHE_FIELDS
    ):
        return True
    return _has_markers(kwargs.get("input"))


def _tool_marked(tool: Any) -> bool:
    if not isinstance(tool, Mapping):
        return False
    function = tool.get("function")
    return "cache_control" in tool or (
        isinstance(function, Mapping) and "cache_control" in function
    )


def _is_text_part(part: Any, text_type: str) -> bool:
    return (
        isinstance(part, Mapping)
        and part.get("type") == text_type
        and isinstance(part.get("text"), str)
        and bool(part["text"].strip())
    )


def _is_cacheable_part(part: Any) -> bool:
    return _is_text_part(part, "text") or (
        isinstance(part, Mapping) and part.get("type") in _CACHEABLE_MEDIA_PARTS
    )


def _context_part(layout: PromptLayout | None, content: Any, text_type: str) -> int | None:
    """``B_context`` block of the first user item's ``content``, if it matches ``layout``."""
    if layout is None or layout.context_block is None:
        return None
    if isinstance(content, str):
        return 0 if len(layout.block_kinds) == 1 and content.strip() else None
    if not isinstance(content, list) or len(content) != len(layout.block_kinds):
        return None
    block = layout.context_block
    return block if _is_text_part(content[block], text_type) else None


def _with_marker(content: Any, block: int, key: str, marker: Any, text_type: str) -> list[Any]:
    if isinstance(content, str):
        # String content has no block to carry a marker.
        return [{"type": text_type, "text": content, key: marker}]
    parts = list(content)
    parts[block] = {**parts[block], key: marker}
    return parts


def _responses_context(
    kwargs: Mapping[str, Any], layout: PromptLayout | None
) -> tuple[int, int] | None:
    if layout is None:
        return None
    # With server-side state the input does not start at the first user turn.
    if any(
        _present(kwargs.get(name)) is not None for name in ("previous_response_id", "conversation")
    ):
        return None
    items = kwargs.get("input")
    if not isinstance(items, list):
        return None
    for index, item in enumerate(items):
        if (
            isinstance(item, Mapping)
            and item.get("role") == "user"
            and item.get("type", "message") == "message"
        ):
            block = _context_part(layout, item.get("content"), "input_text")
            return None if block is None else (index, block)
    return None


def _chat_context(messages: Sequence[Any], layout: PromptLayout | None) -> tuple[int, int] | None:
    if layout is None:
        return None
    for index, message in enumerate(messages):
        if isinstance(message, Mapping) and message.get("role") == "user":
            block = _context_part(layout, message.get("content"), "text")
            return None if block is None else (index, block)
    return None


def _system_position(messages: Sequence[Any]) -> tuple[int, int] | None:
    if not messages or not isinstance(messages[0], Mapping) or messages[0].get("role") != "system":
        return None
    content = messages[0].get("content")
    if isinstance(content, str):
        return (0, 0) if content.strip() else None
    if not isinstance(content, list):
        return None
    for block in range(len(content) - 1, -1, -1):
        if _is_text_part(content[block], "text"):
            return (0, block)
    return None


def _block_position(index: int, message: Any) -> tuple[int, int | None] | None:
    """Where the marker of a user or tool message goes, if it has a cacheable block."""
    if not isinstance(message, Mapping):
        return None
    content = message.get("content")
    if message.get("role") == "tool":
        if isinstance(content, str):
            cacheable = bool(content.strip())
        else:
            cacheable = isinstance(content, list) and any(map(_is_cacheable_part, content))
        return (index, None) if cacheable else None
    if message.get("role") != "user":
        return None
    if isinstance(content, str):
        return (index, 0) if content.strip() else None
    if isinstance(content, list):
        for block in range(len(content) - 1, -1, -1):
            if _is_cacheable_part(content[block]):
                return (index, block)
    return None


def _tail_position(messages: Sequence[Any]) -> tuple[int, int | None] | None:
    for index in range(len(messages) - 1, -1, -1):
        position = _block_position(index, messages[index])
        if position is not None:
            return position
    return None


def _previous_tail(
    messages: Sequence[Any],
    index_map: CanonicalIndexMap | None,
    previous: RequestSnapshot | None,
) -> tuple[int, int | None] | None:
    """Rendered position of the previous request's ``B_tail`` in this request."""
    if previous is None or previous.tail_index is None:
        return None
    item = previous.tail_index
    if index_map is None:
        index_map = CanonicalIndexMap(tuple(range(len(messages))), _chain(_items_json(messages)))
    chain = index_map.item_chain
    # Only an unchanged prefix through that item still holds the previous write.
    if (
        item >= len(chain)
        or item >= len(previous.input_chain)
        or chain[item] != previous.input_chain[item]
    ):
        return None
    position = index_map.message_of(item)
    if position is None or position >= len(messages):
        return None
    return _block_position(position, messages[position])


def _anthropic_breakpoints(
    messages: Sequence[Any],
    caps: CacheCapabilities,
    layout: PromptLayout | None,
    index_map: CanonicalIndexMap | None,
    previous: RequestSnapshot | None,
    *,
    side_job: bool,
) -> list[Breakpoint]:
    previous_tail = _previous_tail(messages, index_map, previous)
    if side_job:
        # One read at the main request's tail, nothing on the appended instruction.
        return [] if previous_tail is None else [Breakpoint(B_PREVIOUS, *previous_tail)]
    candidates = [
        (B_SYSTEM, _system_position(messages)),
        (B_CONTEXT, _chat_context(messages, layout)),
    ]
    if caps.effective_mode == "auto":
        candidates += [(B_PREVIOUS, previous_tail), (B_TAIL, _tail_position(messages))]
    # At most four markers, one per position. The later name wins, so a tail
    # that repeats an earlier position is still recorded as B_tail.
    chosen: dict[tuple[int, int | None], str] = {}
    for name, position in candidates:
        if position is not None:
            chosen.pop(position, None)
            chosen[position] = name
    return [Breakpoint(name, *position) for position, name in chosen.items()]


def _mark_messages(
    messages: list[Any], placed: Sequence[Breakpoint], key: str, marker: Any
) -> None:
    """Attach ``marker()`` at each placed breakpoint of the already copied ``messages``."""
    for point in placed:
        message = dict(messages[point.message_index])
        if point.block_index is None:
            message[key] = marker()
        else:
            message["content"] = _with_marker(
                message.get("content"), point.block_index, key, marker(), "text"
            )
        messages[point.message_index] = message

"""Prefix diagnostics: where a model request stops continuing its predecessor.

Pure local diagnostics for docs/specs/2026-09-28-prompt-cache-design.md section
8 (invariant 0.7, acceptance X01). A fingerprint holds digests of a request's
tools, system text, cache-relevant wire settings and chained input items, taken
after stripping the cache markers that move between requests. Each request is
compared with the previous one of its owner and lane, and a divergence counts
as a declared prefix event or as unexpected. Records keep digests, indices and
classifications, never request content. They show whether the bytes Koder sent
kept the prefix, which is no evidence of a provider cache hit.

Values serialize as compact JSON in the key order sent, without sorting keys:
providers render tool schemas and arguments as sent, so a reordered key breaks
the cache and counts as a change.
"""

from __future__ import annotations

import hashlib
import json
import threading
from bisect import bisect_left
from collections import OrderedDict, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, get_args

from .prompt_render import CACHE_MARKER_KEYS, LANES, Lane
from .responses_compat import present_request_value

# Prefix events a caller declares since the previous request (design 0.7). A
# model switch includes a provider switch; a storage truncation is a tool
# output shortened as it was saved, where history caching is not effective.
PrefixEvent = Literal[
    "compaction", "agent_rebuild", "model_switch", "clear", "rewind", "storage_truncation"
]
DivergenceReason = Literal["tools_changed", "system_changed", "settings_changed", "input_changed"]
Classification = Literal["declared_event", "unexpected"]

PREFIX_EVENTS: tuple[str, ...] = get_args(PrefixEvent)

# Divergence reasons, in the order they are checked.
TOOLS_CHANGED = "tools_changed"
SYSTEM_CHANGED = "system_changed"
SETTINGS_CHANGED = "settings_changed"
INPUT_CHANGED = "input_changed"

DECLARED_EVENT = "declared_event"
UNEXPECTED = "unexpected"

# Wire settings that change what a provider caches, by canonical name.
CACHE_SETTINGS = (
    "model",
    "reasoning_effort",
    "parallel_tool_calls",
    "text_format",
    "verbosity",
    "tool_choice",
)

# Recent records kept: the request-diagnostics cap of design 6.4.
MAX_DIAGNOSTICS = 128
# Lanes whose latest fingerprint is kept. A lane dropped as the least recently
# used starts over like a new one.
MAX_BASELINES = 64

# Part types that string content becomes when a marker needs a part to attach to.
_TEXT_PART_TYPES = frozenset({"text", "input_text", "output_text"})
# Item fields that hold message content or tool output.
_CONTENT_FIELDS = ("content", "output")


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:32]


def _value_digest(value: Any) -> str:
    # ASCII escaping keeps lone surrogates in tool output encodable.
    return _digest(json.dumps(value, separators=(",", ":")))


_EMPTY_DIGEST = _digest("")


def _breakpoint_entry(value: Any) -> bool:
    return isinstance(value, Mapping) and value.get("type") == "prompt_cache_breakpoint"


def _plain(value: Any) -> Any:
    """Copy ``value`` as JSON data without cache markers.

    Marker keys are matched by name at any depth, which assumes no tool schema
    or tool argument uses these names for its own fields. SDK omission
    sentinels count as absent; pydantic values count as the fields the openai
    client sends.
    """
    value = present_request_value(value)
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items() if key not in CACHE_MARKER_KEYS}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value if not _breakpoint_entry(item)]
    if value is None or isinstance(value, (str, int, float)):
        return value
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        return _plain(dump(mode="json", exclude_unset=True))
    raise TypeError(f"Cannot fingerprint a request value of type {type(value).__name__}")


def _text_of(part: Any) -> Any:
    """A plain text part as its text; any other value unchanged."""
    if (
        isinstance(part, dict)
        and part.keys() == {"type", "text"}
        and part["type"] in _TEXT_PART_TYPES
    ):
        return part["text"]
    return part


def _prompt_form(value: Any) -> Any:
    """A plain input item or system block with each plain text part as its text.

    A marker needs a content part to attach to, so string content and a plain
    text part carry the same prompt text and compare equal.
    """
    value = _text_of(value)
    if isinstance(value, dict):
        for name in _CONTENT_FIELDS:
            content = value.get(name)
            if isinstance(content, str):
                value[name] = [content]
            elif isinstance(content, list):
                value[name] = [_text_of(part) for part in content]
    return value


def _field(container: Any, name: str) -> Any:
    """A present entry or attribute, such as the effort of a pydantic Reasoning."""
    if isinstance(container, Mapping):
        return present_request_value(container.get(name))
    return getattr(container, name, None)


def _first(*values: Any) -> Any:
    return next((value for value in values if value is not None), None)


def _cache_settings(settings: Mapping[str, Any] | None) -> dict[str, Any]:
    """CACHE_SETTINGS values under Responses, Chat Completions or canonical names.

    No other field is read, so credentials, headers and ``max_tokens`` never
    reach a fingerprint.
    """
    source = settings or {}
    text, reasoning = _field(source, "text"), _field(source, "reasoning")
    return {
        "model": _field(source, "model"),
        "reasoning_effort": _first(_field(source, "reasoning_effort"), _field(reasoning, "effort")),
        "parallel_tool_calls": _field(source, "parallel_tool_calls"),
        "text_format": _first(
            _field(source, "text_format"),
            _field(source, "response_format"),
            _field(text, "format"),
        ),
        "verbosity": _first(_field(source, "verbosity"), _field(text, "verbosity")),
        "tool_choice": _field(source, "tool_choice"),
    }


@dataclass(frozen=True)
class RequestFingerprint:
    """Digests of one request's cache-relevant parts, taken without cache markers.

    ``tools`` and ``system`` hold one digest per tool and system block, in the
    order sent, and ``settings`` one ``(name, digest)`` pair per CACHE_SETTINGS
    name. ``input_chain[i]`` digests input items 0 through ``i``, so two inputs
    agree through item ``i`` when their chain digests at ``i`` match.
    """

    tools: tuple[str, ...]
    system: tuple[str, ...]
    settings: tuple[tuple[str, str], ...]
    input_chain: tuple[str, ...]

    @property
    def tools_digest(self) -> str:
        return _digest("".join(self.tools))

    @property
    def system_digest(self) -> str:
        return _digest("".join(self.system))

    @property
    def settings_digest(self) -> str:
        return _digest("".join(digest for _, digest in self.settings))

    @property
    def input_digest(self) -> str:
        return self.input_chain[-1] if self.input_chain else _EMPTY_DIGEST


def fingerprint_request(
    *,
    tools: Sequence[Any] | None = None,
    instructions: str | Sequence[Any] | None = None,
    settings: Mapping[str, Any] | None = None,
    input_items: str | Sequence[Any] | None = None,
) -> RequestFingerprint:
    """Fingerprint one request as rendered, or as its request snapshot keeps it.

    ``tools`` are the tool definitions sent, in order. ``instructions`` is the
    system text or a sequence of system blocks. ``settings`` holds the other
    request fields under Responses, Chat Completions (LiteLLM) or
    CACHE_SETTINGS names; only the fields behind CACHE_SETTINGS are read. An
    input divergence is
    located by position in ``input_items``: pass the SDK canonical items, on
    which ``B_tail`` and ``B_previous`` are anchored (design 4.3).

    Raises ``TypeError`` for a value that is neither JSON data nor a pydantic
    model.
    """
    if isinstance(instructions, str):
        instructions = [instructions] if instructions else []
    if isinstance(input_items, str):
        # The SDK's list form of string input (ItemHelpers.input_to_new_input_list).
        input_items = [{"content": input_items, "role": "user"}]
    link, chain = "", []
    for item in _plain(input_items) or ():
        link = _digest(link + _value_digest(_prompt_form(item)))
        chain.append(link)
    values = _cache_settings(settings)
    return RequestFingerprint(
        tools=tuple(_value_digest(tool) for tool in _plain(tools) or ()),
        system=tuple(_value_digest(_prompt_form(block)) for block in _plain(instructions) or ()),
        settings=tuple((name, _value_digest(_plain(values[name]))) for name in CACHE_SETTINGS),
        input_chain=tuple(chain),
    )


@dataclass(frozen=True)
class Divergence:
    """First point where a request stops continuing its baseline.

    For tools and system blocks, ``index`` is the first position whose digests
    differ or that only one side has. The input must repeat every baseline
    item, so ``index`` is the first baseline item it does not repeat, and equal
    to the request's item count when the request dropped the baseline's tail.
    A settings change has no index and names the changed ``settings``.
    """

    reason: DivergenceReason
    index: int | None = None
    settings: tuple[str, ...] = ()


def _first_difference(baseline: tuple[str, ...], current: tuple[str, ...]) -> int | None:
    for index, (before, after) in enumerate(zip(baseline, current, strict=False)):
        if before != after:
            return index
    return None if len(baseline) == len(current) else min(len(baseline), len(current))


def _first_unrepeated(baseline: tuple[str, ...], current: tuple[str, ...]) -> int | None:
    common = min(len(baseline), len(current))
    # A chained digest differs from the first changed item on, so bisect finds it.
    index = bisect_left(range(common), True, key=lambda i: baseline[i] != current[i])
    return index if index < len(baseline) else None


def first_divergence(
    baseline: RequestFingerprint, current: RequestFingerprint
) -> Divergence | None:
    """Return where ``current`` stops continuing ``baseline``, or ``None``.

    Tools, system blocks and cache settings must match, and the input must
    start with every baseline item. Checks run in prompt order (tools, system,
    settings, input), so the reason names the earliest changed part.
    """
    index = _first_difference(baseline.tools, current.tools)
    if index is not None:
        return Divergence(TOOLS_CHANGED, index)
    index = _first_difference(baseline.system, current.system)
    if index is not None:
        return Divergence(SYSTEM_CHANGED, index)
    before, after = dict(baseline.settings), dict(current.settings)
    changed = tuple(name for name in CACHE_SETTINGS if before.get(name) != after.get(name))
    if changed:
        return Divergence(SETTINGS_CHANGED, settings=changed)
    index = _first_unrepeated(baseline.input_chain, current.input_chain)
    if index is not None:
        return Divergence(INPUT_CHANGED, index)
    return None


@dataclass(frozen=True)
class PrefixDiagnostic:
    """One request's comparison with its baseline: digests and indices, no content.

    ``compared`` is false when the lane had no earlier request to continue.
    ``event`` is the prefix event declared since the baseline. ``classification``
    is set for a divergence only: ``declared_event`` after a declared event,
    otherwise ``unexpected``.
    """

    owner: str
    lane: Lane
    tools_digest: str
    system_digest: str
    settings_digest: str
    input_digest: str
    input_count: int
    compared: bool
    event: PrefixEvent | None = None
    divergence: Divergence | None = None
    classification: Classification | None = None


@dataclass(frozen=True)
class PrefixCounts:
    """Cumulative totals, which survive the ring dropping old records.

    ``unexpected`` is the health metric of design 8.
    """

    requests: int = 0
    compared: int = 0
    declared_event: int = 0
    unexpected: int = 0

    def add(self, diagnostic: PrefixDiagnostic) -> PrefixCounts:
        """Return these totals with one more request counted."""
        return PrefixCounts(
            requests=self.requests + 1,
            compared=self.compared + int(diagnostic.compared),
            declared_event=self.declared_event + int(diagnostic.classification == DECLARED_EVENT),
            unexpected=self.unexpected + int(diagnostic.classification == UNEXPECTED),
        )


class PrefixTracker:
    """Compare each request with the previous one of its owner and lane.

    Keeps the latest fingerprint of up to MAX_BASELINES ``(owner, lane)`` pairs,
    dropping the least recently used, and the latest MAX_DIAGNOSTICS records.
    Requests that never continue each other, such as one-shot auxiliary calls,
    need owners of their own.
    """

    def __init__(self) -> None:
        self._baselines: OrderedDict[tuple[str, str], RequestFingerprint] = OrderedDict()
        self._records: deque[PrefixDiagnostic] = deque(maxlen=MAX_DIAGNOSTICS)
        self._counts = PrefixCounts()
        self._lock = threading.Lock()

    def record(
        self,
        fingerprint: RequestFingerprint,
        *,
        owner: str,
        lane: Lane,
        event: PrefixEvent | None = None,
        baseline: RequestFingerprint | None = None,
    ) -> PrefixDiagnostic:
        """Compare ``fingerprint`` with its baseline, then make it the lane's latest.

        ``event`` is the prefix event that happened since the baseline request.
        ``baseline`` replaces the lane's previous request for a request built on
        another one's snapshot, such as a same-prefix side job on the main
        request (design 7.2.1) or a fork's first request on its parent's (7.3.1).
        """
        if lane not in LANES:
            raise ValueError(f"Unknown prefix lane: {lane!r}")
        if event is not None and event not in PREFIX_EVENTS:
            raise ValueError(f"Unknown prefix event: {event!r}")
        key = (owner, lane)
        with self._lock:
            previous = self._baselines.pop(key, None)
            self._baselines[key] = fingerprint
            if len(self._baselines) > MAX_BASELINES:
                self._baselines.popitem(last=False)
            if baseline is None:
                baseline = previous
            divergence = None if baseline is None else first_divergence(baseline, fingerprint)
            classification: Classification | None = None
            if divergence is not None:
                classification = UNEXPECTED if event is None else DECLARED_EVENT
            diagnostic = PrefixDiagnostic(
                owner=owner,
                lane=lane,
                tools_digest=fingerprint.tools_digest,
                system_digest=fingerprint.system_digest,
                settings_digest=fingerprint.settings_digest,
                input_digest=fingerprint.input_digest,
                input_count=len(fingerprint.input_chain),
                compared=baseline is not None,
                event=event,
                divergence=divergence,
                classification=classification,
            )
            self._records.append(diagnostic)
            self._counts = self._counts.add(diagnostic)
        return diagnostic

    def forget(self, owner: str) -> None:
        """Drop ``owner``'s baselines, for example when its session ends."""
        with self._lock:
            for key in [key for key in self._baselines if key[0] == owner]:
                del self._baselines[key]

    @property
    def recent(self) -> tuple[PrefixDiagnostic, ...]:
        """The latest records, oldest first."""
        with self._lock:
            return tuple(self._records)

    @property
    def counts(self) -> PrefixCounts:
        with self._lock:
            return self._counts
